import mlx.core as mx
from .basics import softmax, linear

def my_softmax1(x:mx.array,axis:int)->mx.array:
    x=x-mx.max(x,axis=axis,keepdims=True)
    return (mx.exp(x))/mx.sum(mx.exp(x),axis=axis,keepdims=True)
def my_softmax2(x: mx.array, axis: int = -1) -> mx.array:
    shifted = x - mx.max(x, axis=axis, keepdims=True)
    exp_x = mx.exp(shifted)
    return exp_x / mx.sum(exp_x, axis=axis, keepdims=True)


def my_softmax3(x: mx.array, axis: int = -1, block: int = 128) -> mx.array:
    """Online softmax: walks the softmax axis in chunks of `block`.

    Pass 1 reads x once and keeps only a running max `m` and running sum `s`
    per row. Pass 2 reads x again and writes the outputs. This mirrors what a
    fused kernel would do for rows too long to keep on-chip. In Python+MLX
    each chunk is still separate kernels, so this is a correctness model of
    the algorithm, not a fast implementation.
    """
    x = mx.moveaxis(x, axis, -1)  # work on the last axis
    n = x.shape[-1]
    row_shape = (*x.shape[:-1], 1)

    # Pass 1: one read of x -> final max and sum for every row.
    m = mx.full(row_shape, -mx.inf, dtype=x.dtype)
    s = mx.zeros(row_shape, dtype=x.dtype)
    for start in range(0, n, block):
        chunk = x[..., start : start + block]  # last chunk may be shorter
        m_new = mx.maximum(m, mx.max(chunk, axis=-1, keepdims=True))
        # If every value seen so far is -inf (masked), m_new is -inf and
        # exp(-inf - -inf) = nan. Shift by 0 instead: every exp is then
        # exp(-inf) = 0, which is the right contribution.
        m_safe = mx.where(m_new == -mx.inf, 0.0, m_new)
        # Rescale the old sum from base m to base m_new, then add this chunk.
        s = s * mx.exp(m - m_safe) + mx.sum(
            mx.exp(chunk - m_safe), axis=-1, keepdims=True
        )
        m = m_new

    # Pass 2: second read of x -> outputs, using the final m and s.
    inv_s = mx.reciprocal(s)
    out = mx.concatenate(
        [
            mx.exp(x[..., start : start + block] - m) * inv_s
            for start in range(0, n, block)
        ],
        axis=-1,
    )
    return mx.moveaxis(out, -1, axis)


def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    if(scale is None):
        scale=1/query.shape[-1]**0.5
    if(mask is not None):
        sdpa=softmax((query*scale)@mx.swapaxes(key, -2, -1)+mask,axis=-1)@value
    else:
        sdpa=softmax((query*scale)@mx.swapaxes(key, -2, -1),axis=-1)@value
    return sdpa

    pass


class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.hidden_size=hidden_size
        self.num_heads=num_heads
        self.head_dim=wq.shape[0]//num_heads
        self.scale=1/self.head_dim**0.5
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        pass

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        N,L,E=query.shape
        P_Q=linear(query,self.wq).reshape(N,L,self.num_heads,self.head_dim).swapaxes(1,2)
        P_K=linear(key,self.wk).reshape(N,L,self.num_heads,self.head_dim).swapaxes(1,2)
        P_V=linear(value,self.wv).reshape(N,L,self.num_heads,self.head_dim).swapaxes(1,2)
        x=scaled_dot_product_attention_simple(P_Q,P_K,P_V,scale=self.scale,mask=mask)
        x=x.swapaxes(1,2).reshape(N,L,self.num_heads*self.head_dim)
        return linear(x,self.wo)

        pass


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    mask = mx.triu(mx.ones((L, S)), k=S-L+1)
    return mx.where(mask.astype(mx.bool_), -mx.inf, 0).astype(dtype)

    pass

def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    
    *batch, H_q, L, D = query.shape
    *batch_k,H_k, L_k, D_k = key.shape
    assert H_q%H_k==0
    query = query.reshape(*batch, H_k, H_q // H_k, L, D)
    key = key.reshape(*batch_k, H_k, 1, L_k, D_k)
    value = value.reshape(*batch_k, H_k, 1, L_k, D_k)
    if isinstance(mask, str) and mask == "causal":
        assert L_k >= L, "causal attention needs at least as many keys as queries"
        mask = causal_mask(L, L_k, query.dtype)  # (L, S) broadcasts over batch/heads
    elif mask is not None:
        mask = mask.reshape(*batch_k, H_k, H_q // H_k, L, L_k)
    return scaled_dot_product_attention_simple(query, key, value, scale, mask).reshape(*batch, H_q, L, D)

def paged_attention(
    query: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Attend to paged K/V storage without reconstructing a dense cache.

    Week 3 Day 4 owns the correctness-first decode and long-prefill paths for
    both float32 and BF16. Day 5 optimizes the same public boundary.
    """
    pass
