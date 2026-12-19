# Online softmax: from memory traffic to FlashAttention

Notes from working through tiny-llm Week 1 Day 1 (`scaled_dot_product_attention_simple`), December 2026.
Code: `tiny-llm/src/tiny_llm/attention.py` (`my_softmax2`, `my_softmax3`).

---

## 1. Starting point: the plain softmax

For one row `x` of length N:

```
m   = max_j x_j
s   = Σ_j exp(x_j − m)
y_i = exp(x_i − m) / s
```

Subtracting `m` doesn't change the result, because it cancels between numerator and denominator. It keeps `exp` from overflowing: every exponent is ≤ 0, so every `exp` is ≤ 1.

The straightforward implementation:

```python
def my_softmax2(x, axis=-1):
    shifted = x - mx.max(x, axis=axis, keepdims=True)
    exp_x = mx.exp(shifted)
    return exp_x / mx.sum(exp_x, axis=axis, keepdims=True)
```

It's correct, and storing `exp_x` once (rather than calling `mx.exp` twice, as `my_softmax1` does) avoids repeating work. So the question was: **if nothing is computed twice, what's left to optimise?**

---

## 2. Where the time goes: memory traffic, not arithmetic

### First guess (wrong): "x is sent between CPU and GPU"

All of these ops already run on the GPU (the stream is `mx.gpu`). Apple Silicon also has unified memory, so there's no CPU↔GPU copy anyway.

### What actually happens

The traffic is between two places **inside the GPU**:

- **DRAM (main memory):** large, comparatively slow.
- **On-chip storage (registers and threadgroup memory):** tiny (Apple GPUs allow 32 KB of threadgroup memory), very fast, and only lives while one kernel runs.

Each MLX op is its own GPU kernel. A kernel loads its inputs from DRAM, computes, and stores its output to DRAM. The next kernel then loads that output again.

Counting full-size (N-element) passes for `my_softmax2`:

| op | reads N | writes N |
|---|---|---|
| `max(x)` | 1 | – (writes one value per row) |
| `x − max` | 1 | 1 |
| `exp(...)` | 1 | 1 |
| `sum(exp_x)` | 1 | – |
| `exp_x / sum` | 1 | 1 |
| **total** | **5** | **3** |

Softmax does only a few math operations per element, and moving a float to or from DRAM costs far more than an `exp`. So the runtime is set by **how many times the data crosses the DRAM boundary**, not by how many FLOPs there are. Softmax is *memory-bound*.

`shifted` and `exp_x` are pure waste in that sense: nothing needs them after the function returns, yet each one is written to DRAM and read back.

**Goal:** read x once, write y once. That's 2 passes instead of 8.

---

## 3. Fusion: one kernel, one row on-chip

### Which values depend on which

- **Rows are completely independent.** The max and the sum run along `axis=-1`, so row 0 never needs anything from row 1. (My first guess was that the sum needs all rows. It doesn't: it needs every element *of its own row*.)
- **Within a row, every output depends on the whole row** through `m` and `s`.

So the natural GPU design is **one threadgroup per row**:

1. Load the row from DRAM into on-chip memory (**1 read**).
2. Threads cooperate on a parallel reduction for `m`, then for `s`. Everything stays on-chip.
3. Each thread computes its `y_i` and stores it (**1 write**).

### Does a row fit on-chip?

- Row of 512 float32 values = **2 KB**. Fits easily, so 1 read + 1 write is achievable.
- Row of 32,000 float32 values (vocabulary-sized logits) = **128 KB**. Doesn't fit in 32 KB, so you can't hold the row while you work out `m` and `s`.

That second case is what online softmax is for.

### Ways to fuse in MLX

- `mx.compile(f)` merges chains of element-wise ops into single kernels. Reductions (`max`, `sum`) still break the chain, so you get fewer passes than `my_softmax2`, but not 2.
- `mx.fast.metal_kernel` lets you write the kernel yourself. `mx.softmax` is a hand-fused Metal kernel of this kind.

---

## 4. Online softmax: max and sum in one pass

The naive method needs the final `m` before it can start summing, which takes 2 passes before any output exists. Online softmax computes both together in **one streaming pass**.

Process the row in chunks. Keep a running max `m` and a running sum `s` that is always expressed relative to the current `m`:

```
s = Σ_{j seen so far} exp(x_j − m)
```

When a new chunk arrives with a larger max `m_new`, the old sum uses the wrong base. One property of `exp` fixes it:

```
Σ exp(x_j − m_new) = Σ exp(x_j − m_old) · exp(m_old − m_new)
                   = s_old · exp(m_old − m_new)
```

So the update for each chunk is:

```
m_new = max(m_old, max(chunk))
s_new = s_old · exp(m_old − m_new) + Σ_{j in chunk} exp(x_j − m_new)
```

The rescale is **one multiply on one number per row**. That's cheap because the running state is tiny and stays in registers.

### Pitfall: masked values (`-inf`)

Start with `m = −inf, s = 0`. If an **entire chunk** is masked (all `-inf`), then `m_new` is still `-inf` and:

```
exp(chunk − m_new) = exp(−inf − (−inf)) = exp(nan) = nan
```

The first draft of `my_softmax3` guarded only the rescale factor, so it passed every test except "first 200 of 300 columns masked", where it returned `nan`. The fix is to shift by a safe base:

```python
m_safe = where(m_new == -inf, 0, m_new)
```

While nothing real has been seen, every `exp(-inf − 0) = 0`, which is the correct contribution. A row that is masked *entirely* still produces `nan`, matching `mx.softmax`. With causal masks this doesn't happen, since every query can see at least itself.

---

## 5. The problem online softmax still has

Online softmax gives the final `m` and `s` after **one** read. Can the outputs be written in that same pass?

Each output is `y_i = exp(x_i − m) / s`, and `m` and `s` are only final at the **end** of the row.

**Try writing early:** after chunk 1, write its outputs using the running `m` and `s`. When a later chunk changes them, every output already written is off by the same factor:

```
exp(m_old − m_new) · s_old / s_new
```

It's fixable, but the values to fix are **N numbers sitting in DRAM**. Repairing them means reading them back and writing them again: 1 read of x + 1 write + 1 read + 1 write. That's worse than just reading x a second time.

**Conclusion:** for rows that don't fit on-chip, standalone softmax needs at least **2 reads of x + 1 write**:

- Pass 1: stream x and compute `m`, `s` (online).
- Pass 2: stream x again and write `exp(x − m) / s`.

### Why fixing `s` is cheap but fixing outputs isn't

| | size | lives in | cost to rescale |
|---|---|---|---|
| running sum `s` | 1 per row | registers | O(1) |
| already-written outputs | N per row | DRAM | N reads + N writes |

**The rescale trick is cheap only when the state you rescale is small and on-chip.**

---

## 6. Why attention escapes: FlashAttention

In attention, the softmax output isn't the final result. It's consumed right away:

```
out = softmax(scores) @ V        # scores: N per query, V: N × D
```

For one query, `out` has **D numbers, not N**:

```
out = Σ_j exp(x_j − m) · v_j / s
```

That's a weighted sum, the same shape of computation as `s`, just with a D-vector in place of a scalar. Keep an unnormalised accumulator:

```
acc = Σ_{j seen} exp(x_j − m) · v_j          # D numbers, in registers
```

When the max changes, rescale it **by the same factor as `s`**:

```
acc = acc · exp(m_old − m_new) + Σ_{j in chunk} exp(x_j − m_new) · v_j
s   = s   · exp(m_old − m_new) + Σ_{j in chunk} exp(x_j − m_new)
```

At the end, `out = acc / s`.

Two consequences:

1. **One pass over K and V.** There's no second read, because the D-sized accumulator is small enough to rescale on-chip. This is exactly the condition from section 5's table.
2. **The N × N matrix never reaches DRAM.** The scores for a tile are computed on-chip (`q · K_tile`), turned into `exp` weights, added into `acc`, and thrown away. Neither the scores nor the probabilities are ever stored.

That is the core of FlashAttention. **Standalone softmax has to *produce* N outputs that depend on statistics of the whole row. Attention *consumes* them immediately into a small accumulator, and a small accumulator can be rescaled cheaply.**

---

## 7. `my_softmax3`: online softmax in plain MLX

```python
def my_softmax3(x: mx.array, axis: int = -1, block: int = 128) -> mx.array:
    x = mx.moveaxis(x, axis, -1)  # work on the last axis
    n = x.shape[-1]
    row_shape = (*x.shape[:-1], 1)

    # Pass 1: one read of x -> final max and sum for every row.
    m = mx.full(row_shape, -mx.inf, dtype=x.dtype)
    s = mx.zeros(row_shape, dtype=x.dtype)
    for start in range(0, n, block):
        chunk = x[..., start : start + block]  # last chunk may be shorter
        m_new = mx.maximum(m, mx.max(chunk, axis=-1, keepdims=True))
        m_safe = mx.where(m_new == -mx.inf, 0.0, m_new)
        s = s * mx.exp(m - m_safe) + mx.sum(
            mx.exp(chunk - m_safe), axis=-1, keepdims=True
        )
        m = m_new

    # Pass 2: second read of x -> outputs, using the final m and s.
    inv_s = mx.reciprocal(s)
    out = mx.concatenate(
        [mx.exp(x[..., start : start + block] - m) * inv_s
         for start in range(0, n, block)],
        axis=-1,
    )
    return mx.moveaxis(out, -1, axis)
```

Notes:

- Every row is handled at once: `m` and `s` have shape `(..., 1)`, one value per row, so the loop only runs over chunks.
- `mx.reciprocal(s)` once, then multiply, replaces N divides with one divide per row plus N multiplies.
- `axis` is supported by moving it to the end and back.

### Correctness (CPU, float32, `rtol=1e-5, atol=1e-6` vs `mx.softmax`)

| case | result |
|---|---|
| row lengths 1, 5, 127, 128, 129, 300, 1024 (chunk ragged / exact / single) | pass, max diff ≤ 6e-8 |
| `block=1` (pure streaming) | pass |
| large logits (`x * 100`) | pass |
| `axis=0`, `axis=1` | pass |
| first 200 of 300 columns masked | pass (failed with `nan` before the `m_safe` fix) |
| entire row masked | `nan`, same as `mx.softmax` |
| float16 | pass (fp16 tolerance) |
| as the softmax inside SDPA vs `mx.fast.scaled_dot_product_attention` | pass |

### Speed (GPU, Apple M6, MLX 0.32.4, input `(8, 32, 512, 512)` float32 = 268 MB)

| implementation | time | effective bandwidth, counting only 1 read + 1 write |
|---|---|---|
| `my_softmax2` | 17.0 ms | 32 GB/s |
| `mx.compile(my_softmax2)` | 12.7 ms | 42 GB/s |
| `my_softmax3` (block=128) | 30.3 ms | 18 GB/s |
| `mx.softmax` | 4.5 ms | 120 GB/s |

How to read this:

- **`mx.softmax` is about 3.8× faster than `my_softmax2`.** That's close to the 8 → 2 pass ratio from section 2, so the memory-traffic model predicts the real gap well.
- **`mx.compile` helps, but not fully.** It fuses element-wise chains, while the reductions still split it into several kernels.
- **`my_softmax3` is the slowest, as expected.** In Python each chunk is still several separate kernels, each with its own DRAM round trip, and pass 1 reads each chunk twice (once for `max`, once for `exp`). In a real kernel the chunk would be loaded on-chip once and used for both. Treat this version as **a correctness model of the algorithm**, not a fast implementation. The speed only appears when the chunk loop runs *inside* one kernel.

---

## 8. Aside: why the hand-written softmax failed the float32 GPU tests

With the provided `softmax` (which is `mx.softmax`), every SDPA test passed. With `my_softmax1` or `my_softmax2`, 1–2 `test_task_1_simple_attention_scale_mask[...-f32-gpu]` cases failed. This wasn't a bug:

1. **Float32 matmul on this GPU has reduced precision:** relative error about 1.2e-3 (≈ 2⁻¹⁰) on GPU versus 1.2e-7 on CPU. The test file mentions this itself for task 2.
2. **Tiny differences get magnified.** My softmax and `mx.softmax` differed by about 6e-8 (normal float32 rounding). After `@ v` on the GPU that grew to about 1.2e-4, because the coarse matmul rounding can push a value across a rounding boundary. On the CPU the difference stayed at 6e-8.
3. **The test tolerance** for float32 is `rtol=1e-5, atol=1e-6`, so 1.2e-4 fails.
4. **The reference matched `mx.softmax` exactly** because `mx.fast.scaled_dot_product_attention` runs the same internal softmax for these shapes, so both paths round identically. Against float64 truth, both are about 6e-4 off. They're no more accurate, just *identically* off.
5. **1 vs 2 failures** between `my_softmax1` and `my_softmax2` came down to random inputs. The two functions give identical results on identical inputs.

Lesson: **to check an implementation, compare against float64 or run on the CPU**, not against a reference that shares a hidden code path with one of the candidates.

---

## 9. Summary

| approach | DRAM reads (N-sized) | DRAM writes (N-sized) | when |
|---|---|---|---|
| `my_softmax2`, unfused | 5 | 3 | baseline |
| `mx.compile(my_softmax2)` | fewer | fewer | element-wise ops fused, reductions still separate |
| fused kernel, row fits on-chip (`mx.softmax`) | **1** | **1** | row ≲ a few thousand floats |
| fused online softmax, row too big | **2** | **1** | long rows, e.g. vocabulary logits |
| "write early, repair later" | 2 | 2 | never: worse than reading x twice |
| FlashAttention | Q, K, V once | output only (N × D) | softmax consumed by `@ V`; N × N never stored |

The idea that carries through all of it: **work out which values have to cross the DRAM boundary, and keep everything else on-chip.** Online softmax makes the statistics streamable. FlashAttention goes further and makes the *output* streamable by never producing the N-sized probabilities at all.

## Next steps

- Write `my_softmax3` as a single Metal kernel with `mx.fast.metal_kernel`, one threadgroup per row, and compare against `mx.softmax`.
- Extend the online update with the `acc` accumulator from section 6 to get a chunked attention in plain MLX, then check it against `scaled_dot_product_attention_simple`.
