from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import mlx.core as mx

from .attention import scaled_dot_product_attention_grouped
from .basics import linear, silu
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from .embedding import Embedding, QuantizedEmbedding  # noqa: F401 - learner checkpoint dependency
from .kv_cache import TinyKvCache, TinyKvFullCache
from .quantize import QuantizedWeights, dequantize_linear, quantized_linear  # noqa: F401


def _linear(x: mx.array, w: "mx.array | QuantizedWeights") -> mx.array:
    """Dense BF16 weight (kv-cache) -> linear; packed weight (packed-weights onward) -> quantized_linear."""
    return quantized_linear(x, w) if isinstance(w, QuantizedWeights) else linear(x, w)
from .week2_kernels import (
    FastRMSNorm,  # noqa: F401 - learner checkpoint dependency
    FastRoPE,  # noqa: F401 - learner checkpoint dependency
    scaled_dot_product_attention,  # noqa: F401 - learner checkpoint dependency
    swiglu,  # noqa: F401 - learner checkpoint dependency
)


@dataclass(frozen=True)
class Week2CheckpointFeatures:
    bounded_kv_capacity: bool = False
    quantized_weights: bool = False
    fast_rms_norm: bool = False
    fast_rope: bool = False
    fast_swiglu: bool = False
    simdgroup_matvec: bool = False
    simdgroup_matmul: bool = False
    tiled_prefill_attention: bool = False


WEEK2_CHECKPOINT_FEATURES = MappingProxyType(
    {
        "kv-cache": Week2CheckpointFeatures(),
        "packed-weights": Week2CheckpointFeatures(quantized_weights=True),
        "quantized-matvec": Week2CheckpointFeatures(
            quantized_weights=True, simdgroup_matvec=True
        ),
        "simd-matmul": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
        ),
        "rmsnorm": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
        ),
        "rope": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
        ),
        "swiglu": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
        ),
        "tiled-prefill": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
            tiled_prefill_attention=True,
        ),
        "selected": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
            tiled_prefill_attention=True,
        ),
    }
)
WEEK2_CHECKPOINTS = tuple(WEEK2_CHECKPOINT_FEATURES)
# Old cache commands select the same evolving cache, never a second cache policy.
WEEK2_CHECKPOINT_ALIASES = MappingProxyType({"capacity-cache": "kv-cache"})
WEEK2_CHECKPOINT_CHOICES = (*WEEK2_CHECKPOINTS, *WEEK2_CHECKPOINT_ALIASES)


def canonical_week2_checkpoint(checkpoint: str) -> str:
    return WEEK2_CHECKPOINT_ALIASES.get(checkpoint, checkpoint)


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array | QuantizedWeights,
        wk: mx.array | QuantizedWeights,
        wv: mx.array | QuantizedWeights,
        wo: mx.array | QuantizedWeights,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
        use_fast_rms_norm: bool = True,
        use_fast_rope: bool = True,
        use_tiled_prefill_attention: bool = False,
    ):
        self.hidden_size=hidden_size
        self.num_heads=num_heads
        self.num_kv_heads=num_kv_heads
        assert num_heads%num_kv_heads==0
        self.ngroups=num_heads//num_kv_heads
        self.head_dim=head_dim
        self.wq=wq
        self.wk=wk
        self.wv=wv
        self.wo=wo
        self.max_seq_len=max_seq_len
        self.theta=theta
        self.rms_norm_eps=rms_norm_eps
        self.rope = RoPE(self.head_dim, max_seq_len, theta)
        self.q_norm = RMSNorm(head_dim, q_norm, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, k_norm, eps=rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        offsets: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        N,L,E=x.shape
        P_V=_linear(x,self.wv).reshape(N,L,self.num_kv_heads,self.head_dim).swapaxes(1,2)
        P_Q=_linear(x,self.wq).reshape(N,L,self.num_heads,self.head_dim)
        P_K=_linear(x,self.wk).reshape(N,L,self.num_kv_heads,self.head_dim)
        P_Q=self.q_norm(P_Q)
        P_K=self.k_norm(P_K)
        P_Q = self.rope(P_Q, offset=slice(offsets, offsets + L)).swapaxes(1,2)
        P_K = self.rope(P_K, offset=slice(offsets, offsets + L)).swapaxes(1,2)
        P_K, P_V, _, mask = cache.update_and_fetch(P_K, P_V, mask=mask)
        orig_dtype=x.dtype
        x=scaled_dot_product_attention_grouped(
            P_Q.astype(mx.float32),
            P_K.astype(mx.float32),
            P_V.astype(mx.float32),
            scale=1/self.head_dim**0.5,
            mask=mask,
        ).astype(orig_dtype)
        x=x.swapaxes(1,2).reshape(N,L,self.head_dim*self.num_heads)
        return _linear(x,self.wo)


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array | QuantizedWeights,
        w_up: mx.array | QuantizedWeights,
        w_down: mx.array | QuantizedWeights,
        use_fast_swiglu: bool = True,
    ):
        self.dim=dim
        self.hidden_dim=hidden_dim
        self.w_gate=w_gate
        self.w_up=w_up
        self.w_down=w_down

    def __call__(self, x: mx.array) -> mx.array:
        return _linear(silu(_linear(x,self.w_gate))*_linear(x,self.w_up),self.w_down)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array | QuantizedWeights,
        wk: mx.array | QuantizedWeights,
        wv: mx.array | QuantizedWeights,
        wo: mx.array | QuantizedWeights,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array | QuantizedWeights,
        w_up: mx.array | QuantizedWeights,
        w_down: mx.array | QuantizedWeights,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        use_fast_rms_norm: bool = True,
        use_fast_rope: bool = True,
        use_fast_swiglu: bool = True,
        use_tiled_prefill_attention: bool = False,
    ):
        self.wo=wo
        self.input_norm=RMSNorm(hidden_size,w_input_layernorm,rms_norm_eps)
        self.post_norm=RMSNorm(hidden_size,w_post_attention_layernorm,rms_norm_eps)
        self.intermediate_size=intermediate_size
        self.qwen3MLP=Qwen3MLP(hidden_size,intermediate_size,w_gate,w_up,w_down)
        self.qwen3MHA=Qwen3MultiHeadAttention(hidden_size,num_attention_heads,num_kv_heads,head_dim,wq,wk,wv,wo,q_norm,k_norm,max_seq_len,theta,rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        offset: int,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        x_att=self.input_norm(x)
        x_att=self.qwen3MHA(x_att,offset,cache,mask)
        x=x+x_att
        x_att=self.post_norm(x)
        x_att=self.qwen3MLP(x_att)
        x=x+x_att
        return x


class Qwen3ModelWeek2:
    def __init__(
        self,
        mlx_model: Any,
        checkpoint: str = "selected",
        use_mlx_quantized_linear: bool = False,
        use_bounded_kv_capacity: bool | None = None,
        use_register_cached_rms_norm: bool | None = None,
        use_tiled_prefill_attention: bool | None = None,
    ):
        self.num_hidden_layers = mlx_model.args.num_hidden_layers
        self.checkpoint = canonical_week2_checkpoint(checkpoint)
        features = WEEK2_CHECKPOINT_FEATURES[self.checkpoint]
        self.use_bounded_kv_capacity = (
            features.bounded_kv_capacity
            if use_bounded_kv_capacity is None
            else use_bounded_kv_capacity
        )
        args = mlx_model.args
        model = mlx_model.model
        self.hidden_size = args.hidden_size
        self.vocab_size = args.vocab_size
        # kv-cache: False (dense BF16 control). packed-weights onward: True (keep 4-bit packed).
        self.quantized_weights = features.quantized_weights

        def load(mlx_layer):
            """One place for the per-weight choice: keep the layer packed, or expand it to BF16."""
            if self.quantized_weights:
                return QuantizedWeights.from_mlx_layer(
                    mlx_layer,
                    use_simdgroup_matmul=features.simdgroup_matmul,   # False for packed-weights -> simple kernel
                    use_simdgroup_matvec=features.simdgroup_matvec,   # False for packed-weights -> simple kernel
                    use_mlx_quantized_linear=use_mlx_quantized_linear,  # the test's control model sets this
                )
            return dequantize_linear(mlx_layer)

        if self.quantized_weights:
            # Packed table; unpacks only the looked-up rows. Its as_linear is the tied output head.
            self.embedding = QuantizedEmbedding(args.vocab_size, args.hidden_size, load(model.embed_tokens))
        else:
            self.embedding = Embedding(args.vocab_size, args.hidden_size, load(model.embed_tokens))

        self.layers = []
        for i in range(args.num_hidden_layers):
            layer = model.layers[i]
            attn, mlp = layer.self_attn, layer.mlp
            self.layers.append(
                Qwen3TransformerBlock(
                    num_attention_heads=args.num_attention_heads,
                    num_kv_heads=args.num_key_value_heads,
                    hidden_size=args.hidden_size,
                    head_dim=args.head_dim,
                    intermediate_size=args.intermediate_size,
                    rms_norm_eps=args.rms_norm_eps,
                    wq=load(attn.q_proj),
                    wk=load(attn.k_proj),
                    wv=load(attn.v_proj),
                    wo=load(attn.o_proj),
                    q_norm=attn.q_norm.weight,
                    k_norm=attn.k_norm.weight,
                    w_gate=load(mlp.gate_proj),
                    w_up=load(mlp.up_proj),
                    w_down=load(mlp.down_proj),
                    w_input_layernorm=layer.input_layernorm.weight,
                    w_post_attention_layernorm=layer.post_attention_layernorm.weight,
                    max_seq_len=args.max_position_embeddings,
                    theta=args.rope_theta,
                )
            )

        self.norm = RMSNorm(args.hidden_size, model.norm.weight, eps=args.rms_norm_eps)

        self.tie_word_embeddings = args.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.w_lm_head = load(mlx_model.lm_head)   # a projection, not a lookup: packed when quantized

    def create_kv_cache(self, capacity: int | None = None) -> list[TinyKvCache]:
        return [TinyKvFullCache(capacity=capacity) for _ in range(self.num_hidden_layers)]

    def __call__(
        self,
        inputs: mx.array,
        offset: int,
        cache: list[TinyKvCache],
        logits_to_keep: int | None = None,
    ) -> mx.array:
        if cache[0].offset != offset:
            raise ValueError(f"offset {offset} does not match cached length {cache[0].offset}")
        x = self.embedding(inputs)
        for i, layer in enumerate(self.layers):
            x = layer(x, offset, cache[i], mask="causal")
        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:, :]
        x = self.norm(x)
        if self.tie_word_embeddings:
            return self.embedding.as_linear(x)
        return _linear(x, self.w_lm_head)
