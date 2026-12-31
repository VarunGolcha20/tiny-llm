import math
from typing import Any

import mlx.core as mx

from extensions import tiny_llm_ext


def dequantize_linear(mx_layer: Any) -> mx.array:
    w = mx.dequantize(
        mx_layer.weight,
        mx_layer.scales,
        mx_layer.biases,
        mx_layer.group_size,
        mx_layer.bits,
    )
    return w.astype(mx.bfloat16)


class QuantizedWeights:
    def __init__(
        self,
        scales: mx.array,
        biases: mx.array,
        group_size: int,
        bits: int,
        weight: mx.array,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ):
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.weight = weight
        self.use_simdgroup_matmul = use_simdgroup_matmul
        self.use_simdgroup_matvec = use_simdgroup_matvec
        self.use_split_k_matmul = use_split_k_matmul
        self.use_mlx_quantized_linear = use_mlx_quantized_linear

    @staticmethod
    def from_mlx_layer(
        mlx_layer: Any,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ) -> "QuantizedWeights":
        biases = mlx_layer.biases
        return QuantizedWeights(
            scales=mlx_layer.scales.astype(mx.bfloat16),
            biases=None if biases is None else biases.astype(mx.bfloat16),
            group_size=mlx_layer.group_size,
            bits=mlx_layer.bits,
            weight=mlx_layer.weight,
            use_simdgroup_matmul=use_simdgroup_matmul,
            use_simdgroup_matvec=use_simdgroup_matvec,
            use_split_k_matmul=use_split_k_matmul,
            use_mlx_quantized_linear=use_mlx_quantized_linear,
        )


def mlx_quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    # Control path: MLX's own packed matmul. Weights are stored (out, in), so this is x @ W^T.
    y = mx.quantized_matmul(
        x,
        w.weight,
        w.scales,
        w.biases,
        transpose=True,
        group_size=w.group_size,
        bits=w.bits,
    )
    if bias is not None:
        y = y + bias
    return y


def quantized_matmul(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
    use_simdgroup: bool = False,
    use_split_k: bool = False,
) -> mx.array:
    og_shape=a.shape
    a=a.reshape(-1,a.shape[-1])                          # (..., N) -> (M, N): flatten ALL leading dims
    a=mx.contiguous(a)
    b=mx.contiguous(b)
    scales=mx.contiguous(scales)
    biases=mx.contiguous(biases)
    out=tiny_llm_ext.quantized_matmul(scales,biases,group_size,bits,a,b,transpose_b,use_simdgroup,use_split_k)
    return out.reshape(*og_shape[:-1],out.shape[-1])     # (M, K) -> (..., K)


def dequantize_weights(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    group_size: int,
    bits: int,
) -> mx.array:
    num_quan_per_word=32//bits
    mask=(1<<bits)-1                                     
    # deq_weights=[]
    # for j in range(num_quan_per_word):                   # code j of EVERY word at once (no loop over words)
    #     deq_weights.append((weight>>(bits*j))&mask)      # (..., N/8)
    # q=mx.stack(deq_weights,axis=-1)                      # (..., N/8, 8): word c, code j
    # q=q.reshape(*weight.shape[:-1],-1)                   # (..., N): code j of word c -> column 8c + j
    shifts = mx.arange(num_quan_per_word, dtype=weight.dtype) * bits
    q = (weight[..., None] >> shifts) & mask
    q = q.reshape(*weight.shape[:-1], -1)
    g_scales=mx.repeat(scales,group_size,axis=-1)        # (..., N): column c gets the scale of group c // group_size
    deq_weights=q.astype(scales.dtype)*g_scales          # q * scale, in bf16
    if biases is not None:
        deq_weights=deq_weights+mx.repeat(biases,group_size,axis=-1)   # + bias of the same group
    return deq_weights


def quantized_matvec_custom(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    rows = math.prod(a.shape[:-1])
    if rows > 8:
        raise ValueError(f"quantized_matvec_custom: expects at most 8 rows, got {rows}")
    return quantized_matmul(scales, biases, group_size, bits, a, b, transpose_b, use_simdgroup=True)



def quantized_matmul_vanilla(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    # Always the simple one-thread-per-output kernel: the reference later kernels are compared with.
    return quantized_matmul(scales, biases, group_size, bits, a, b, transpose_b, use_simdgroup=False)


def quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    if w.use_mlx_quantized_linear:
        return mlx_quantized_linear(x, w, bias)
    if math.prod(x.shape[:-1]) <= 8 and w.use_simdgroup_matvec:
        y = quantized_matvec_custom(w.scales, w.biases, w.group_size, w.bits, x, w.weight,
                transpose_b=True)                       # weights stored (out, in) like linear: x @ W^T
    # Course path. Day 2: one kernel for every row count (Day 3 adds a small-row branch).
    else:
        y = quantized_matmul(
        w.scales, w.biases, w.group_size, w.bits, x, w.weight,
        transpose_b=True,                       # weights stored (out, in) like linear: x @ W^T
        use_simdgroup=w.use_simdgroup_matmul,   # False today -> the simple kernel
    )
    if bias is not None:
        y = y + bias
    return y
