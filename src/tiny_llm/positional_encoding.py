import mlx.core as mx


class RoPE:
    def __init__(
        self,
        dims: int,
        seq_len: int,
        base: int = 10000,
        traditional: bool = False,
    ):
        self.M = dims // 2
        self.traditional = traditional
        freqs = mx.power(
            mx.array(base, dtype=mx.float32),
            -mx.arange(self.M, dtype=mx.float32) / self.M,
        )
        positions = mx.arange(seq_len, dtype=mx.float32)
        angles = positions[:, None] * freqs[None, :]  # (seq_len, M) outer product
        self.cos = mx.cos(angles)
        self.sin = mx.sin(angles)

    def __call__(
        self, x: mx.array, offset: list[slice] | slice | None = None
    ) -> mx.array:
        
        B, L, H, D = x.shape
        orig_dtype = x.dtype
        if offset is None:
            offset = slice(0, L)
        cos = self.cos[offset][:, None, :]
        sin = self.sin[offset][:, None, :]
        if not self.traditional:
            # non-traditional (half-split): dim j pairs with dim j + M
            x1 = x[..., : self.M]  # (B, L, H, M)
            x2 = x[..., self.M :]
            out0 = x1 * cos - x2 * sin
            out1 = x1 * sin + x2 * cos
            out = mx.concatenate([out0, out1], axis=-1)  # (B, L, H, D)
            return out.astype(orig_dtype)

        x = x.reshape(B, L, H, self.M, 2)
        
        x0 = x[..., 0]  # (B, L, H, M)
        x1 = x[..., 1]
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        out = mx.stack([out0, out1], axis=-1)
        return out.reshape(B, L, H, D).astype(orig_dtype)
