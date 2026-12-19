import mlx.core as mx
from .basics import linear, silu
from .attention import scaled_dot_product_attention_grouped
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from typing import Any
from .embedding import Embedding
from .quantize import dequantize_linear


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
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
        pass

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        N,L,E=x.shape
        P_V=linear(x,self.wv).reshape(N,L,self.num_kv_heads,self.head_dim).swapaxes(1,2)
        P_Q=linear(x,self.wq).reshape(N,L,self.num_heads,self.head_dim)
        P_K=linear(x,self.wk).reshape(N,L,self.num_kv_heads,self.head_dim)
        P_Q=self.q_norm(P_Q)
        P_K=self.k_norm(P_K)
        P_Q = self.rope(P_Q, offset=slice(0, L)).swapaxes(1,2)
        P_K = self.rope(P_K, offset=slice(0, L)).swapaxes(1,2)
        orig_dtype=x.dtype
        x=scaled_dot_product_attention_grouped(
            P_Q.astype(mx.float32),
            P_K.astype(mx.float32),
            P_V.astype(mx.float32),
            scale=1/self.head_dim**0.5,
            mask=mask,
        ).astype(orig_dtype)
        x=x.swapaxes(1,2).reshape(N,L,self.head_dim*self.num_heads)
        return linear(x,self.wo)
        pass


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
    ):
        self.dim=dim
        self.hidden_dim=hidden_dim
        self.w_gate=w_gate
        self.w_up=w_up
        self.w_down=w_down
        pass

    def __call__(self, x: mx.array) -> mx.array:
        return linear(silu(linear(x,self.w_gate))*linear(x,self.w_up),self.w_down)
        pass


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
    ):
        self.wo=wo
        self.input_norm=RMSNorm(hidden_size,w_input_layernorm,rms_norm_eps)
        self.post_norm=RMSNorm(hidden_size,w_post_attention_layernorm,rms_norm_eps)
        self.intermediate_size=intermediate_size
        self.qwen3MLP=Qwen3MLP(hidden_size,intermediate_size,w_gate,w_up,w_down)
        self.qwen3MHA=Qwen3MultiHeadAttention(hidden_size,num_attention_heads,num_kv_heads,head_dim,wq,wk,wv,wo,q_norm,k_norm,max_seq_len,theta,rms_norm_eps)
        pass

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        x_att=self.input_norm(x)
        x_att=self.qwen3MHA(x_att,mask)
        x=x+x_att
        x_att=self.post_norm(x)
        x_att=self.qwen3MLP(x_att)
        x=x+x_att
        return x
        pass


class Qwen3ModelWeek1:
    def __init__(self, mlx_model: Any):
        args = mlx_model.args          # the parsed config.json
        model = mlx_model.model        # embed_tokens, layers[...], norm
        self.num_hidden_layers = args.num_hidden_layers
        self.hidden_size = args.hidden_size
        self.vocab_size = args.vocab_size

        # Token embedding table: (vocab_size, hidden_size), stored 4-bit -> dequantize to bf16.
        self.embedding = Embedding(
            vocab_size=args.vocab_size,
            embedding_dim=args.hidden_size,
            weight=dequantize_linear(model.embed_tokens),
        )

        # One block per layer. Projections are QuantizedLinear (dequantize);
        # norms are plain RMSNorm (use .weight directly).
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
                    wq=dequantize_linear(attn.q_proj),
                    wk=dequantize_linear(attn.k_proj),
                    wv=dequantize_linear(attn.v_proj),
                    wo=dequantize_linear(attn.o_proj),
                    q_norm=attn.q_norm.weight,
                    k_norm=attn.k_norm.weight,
                    w_gate=dequantize_linear(mlp.gate_proj),
                    w_up=dequantize_linear(mlp.up_proj),
                    w_down=dequantize_linear(mlp.down_proj),
                    w_input_layernorm=layer.input_layernorm.weight,
                    w_post_attention_layernorm=layer.post_attention_layernorm.weight,
                    max_seq_len=args.max_position_embeddings,
                    theta=args.rope_theta,
                )
            )

        # Final norm on the residual stream before the output head.
        self.norm = RMSNorm(args.hidden_size, model.norm.weight, eps=args.rms_norm_eps)

        # Output head: tied models reuse the embedding table; untied ones have lm_head.
        self.tie_word_embeddings = args.tie_word_embeddings
        if not self.tie_word_embeddings:
            self.w_lm_head = dequantize_linear(mlx_model.lm_head)

    def __call__(
        self,
        inputs: mx.array,
    ) -> mx.array:
        x = self.embedding(inputs)                 # (B, L) -> (B, L, hidden_size)
        for layer in self.layers:
            x = layer(x, mask="causal")            # token i may only see tokens <= i
        x = self.norm(x)
        if self.tie_word_embeddings:
            return self.embedding.as_linear(x)     # (B, L, vocab_size)
        return linear(x, self.w_lm_head)
