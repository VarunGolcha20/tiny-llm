import mlx.core as mx


class RMSNorm:
    def __init__(self, dim: int, weight: mx.array, eps: float = 1e-5):
        self.eps=eps
        self.weight=weight
        pass

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype=x.dtype
        x=x.astype(mx.float32)
        x=x/((mx.mean(x**2,axis=-1,keepdims=True)+self.eps)**0.5)
        return(x.astype(orig_dtype)*self.weight)
        pass
