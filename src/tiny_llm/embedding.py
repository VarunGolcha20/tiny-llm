import mlx.core as mx
from .quantize import QuantizedWeights, dequantize_weights,quantized_linear


class Embedding:
    def __init__(self, vocab_size: int, embedding_dim: int, weight: mx.array):
        self.vocab_size=vocab_size
        self.embedding_dim=embedding_dim
        self.weight=weight
        pass

    def __call__(self, x: mx.array) -> mx.array:
        out=self.weight[x]
        return out.astype(self.weight.dtype)
        pass

    def as_linear(self, x: mx.array) -> mx.array:
        x=x.astype(self.weight.dtype)
        return x@self.weight.T
        pass


class QuantizedEmbedding:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        weight: QuantizedWeights,
        use_custom_kernel: bool = False,
    ):
        self.vocab_size=vocab_size
        self.embedding_dim=embedding_dim
        self.weight=weight
        self.use_custom_kernel=use_custom_kernel
        pass

    def __call__(self, x: mx.array) -> mx.array:
        return dequantize_weights(
            self.weight.weight[x],
            self.weight.scales[x],
            None if self.weight.biases is None else self.weight.biases[x],
            self.weight.group_size,
            self.weight.bits,
        )
        pass

    def as_linear(self, x: mx.array) -> mx.array:
        return quantized_linear(x, self.weight)
