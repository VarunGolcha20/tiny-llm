# Rotary Positional Embedding (RoPE)

Notes on what RoPE does, why it works, and how the traditional and non-traditional
layouts differ. Code references point to `tiny-llm/src/tiny_llm/positional_encoding.py`.

---

## 1. The problem RoPE solves

Self-attention on its own has no idea where tokens are. The score between a query
and a key is just a dot product:

```
score(m, n) = q_m · k_n
```

If you shuffle the tokens, every score is shuffled with them, but no score changes.
So "dog bites man" and "man bites dog" look the same to attention unless position
is put in somewhere.

**Older approach: absolute position embeddings.** Add a vector `p_m` to the token
embedding at position `m`. This works, but:
- the model sees *absolute* positions, while language mostly cares about
  *relative* ones ("the word 2 tokens back");
- the position signal is mixed into the content vector and then passes through
  every projection, so the model has to learn to separate them again;
- it generalises poorly to positions longer than any seen during training.

**What we actually want:** a way to change `q` and `k` using their positions such
that the attention score depends only on the content and on the **difference**
`m − n`:

```
score(m, n) = f(q, k, m − n)
```

RoPE gets this with a rotation.

---

## 2. The core idea: rotate in 2-D

Take a 2-D vector and rotate it by angle `α`:

```
R(α) = [ cos α   −sin α ]
       [ sin α    cos α ]
```

Rotations have two properties that matter here:

1. **They keep the length:** `‖R(α) v‖ = ‖v‖`. Position changes the
   *direction*, never the *magnitude*, so the content signal isn't scaled up or down.
2. **Composing them subtracts angles:** `R(a)ᵀ R(b) = R(b − a)`.

Now rotate the query by an angle that depends on its position `m`, and the key
by its position `n`:

```
q' = R(mθ) q
k' = R(nθ) k

q' · k' = (R(mθ) q)ᵀ (R(nθ) k)
        = qᵀ R(mθ)ᵀ R(nθ) k
        = qᵀ R((n − m)θ) k
```

The absolute positions drop out and only `n − m` remains. That's the whole trick.

> **Why "subtract cos/sin" is the wrong picture.** We never subtract cos or sin
> values. Each vector is rotated by its own **absolute** angle (`mθ`, `nθ`). The
> subtraction happens automatically inside the dot product, because rotation
> matrices combine that way. This is also why the `offset` in the code must be the
> token's *true* position: if any vector is rotated by the wrong angle, the
> difference comes out wrong.

### The same thing with complex numbers

Treat the pair `(a, b)` as the complex number `a + ib`. Rotating by `α` is
multiplying by `e^{iα}`:

```
q' = q · e^{imθ},   k' = k · e^{inθ}

Re( q' · conj(k') ) = Re( q · conj(k) · e^{i(m − n)θ} )
```

Again, only `m − n` is left. The original RoFormer paper and Meta's original LLaMA
code use this view: they literally reshape to complex numbers and multiply.

---

## 3. Many frequencies: one per pair

A head vector has `D` dimensions, not 2. RoPE splits it into `M = D/2` pairs, and
rotates **each pair at its own speed**:

```
θ_j = base^(−2j / D) = base^(−j / M),     j = 0 … M−1
angle for pair j at position p = p · θ_j
```

With `base = 10000`:
- pair 0 has `θ_0 = 1`, so it turns 1 radian per token. It's a **fast** hand.
- the last pair has `θ ≈ 1/10000`, so it barely moves. It's a **slow** hand.

**Why use many speeds?** Think of the hands on a clock.
- A single fast hand wraps around every ~6 tokens, so positions 0 and 6 would look
  almost the same. On its own it is ambiguous.
- A single slow hand can tell position 0 from position 5000, but positions 10 and
  11 look almost the same.
- Together, the fast pairs resolve **nearby** offsets and the slow pairs resolve
  **far** ones. The combination is unique over a very long range.

This is the same geometric frequency ladder as the sinusoidal embeddings in the
original Transformer paper. The difference is that RoPE uses it to *rotate*
instead of *add*.

**Other consequences**
- The RoFormer paper shows that the attention score tends to **decay as
  `|m − n|` grows**. Far-apart tokens interact less by default, which is a
  reasonable starting point for language.
- **`base` controls the range.** A larger base gives slower slow hands, so the
  model can tell apart longer distances. Long-context models raise `base`, or
  rescale `θ` (NTK / YaRN-style scaling), for exactly this reason.

**Where RoPE is applied:** to **q and k only**, after their projections, in every
head, with the same table for each head. It is **not** applied to **v**, because
position is only needed to decide *how much* to attend, not *what* is passed along.

---

## 4. Precomputing the tables

The angles depend only on `(position, pair)`, not on the data. So we build them
once:

```
angles[p, j] = p · θ_j            shape (max_seq_len, M)   # an outer product
cos_table    = cos(angles)
sin_table    = sin(angles)
```

In the code this is `positions[:, None] * freqs[None, :]` (broadcasting builds the
outer product), stored as `self.cos` / `self.sin`.

At call time we only **look up rows** for the positions we have:

- no offset: rows `0 … L−1`
- with offset `slice(s, s+L)`: rows `s … s+L−1`

During generation with a KV cache, you feed in 1 new token at a time, at position
`s`. It must be rotated by `s·θ`, not `0·θ`. That is what `offset` is for.

**Broadcasting shape.** `x` is `(B, L, H, D)`. The table slice is `(L, M)`. It
must vary along `L` and be shared across heads, so we make it `(L, 1, M)`:

```
cos:      (L, 1, M)
x-half:   (B, L, H, M)
```

If you forget the `1`, the position axis lines up with the heads axis. That was
the very first bug in this exercise.

---

## 5. Two ways to pick the pairs

Both layouts apply **exactly the same rotation with the same frequencies**. The
only difference is *which two dimensions* make up pair `j`.

Example with `D = 8`, `M = 4`:

```
Traditional (interleaved)             Non-traditional (half-split)
dims:  0 1 | 2 3 | 4 5 | 6 7          dims:  0 1 2 3 | 4 5 6 7
pair:   0  |  1  |  2  |  3           pair:  0 1 2 3 | 0 1 2 3
       adjacent dims are partners            dim j pairs with dim j + M
```

### 5a. Traditional (interleaved): pair j = (x[2j], x[2j+1])

Used by the original RoFormer paper, GPT-J, and Meta's original LLaMA code.

```
x0 = x[2j],  x1 = x[2j+1]

out[2j]   = x0·cos(pθ_j) − x1·sin(pθ_j)
out[2j+1] = x0·sin(pθ_j) + x1·cos(pθ_j)
```

Implementation: reshape `(…, D) → (…, M, 2)`, take `[..., 0]` and `[..., 1]`,
rotate, then `stack` on the last axis and reshape back. This *interleaves* the
results into their original slots.

### 5b. Non-traditional (half-split): pair j = (x[j], x[j+M])

Used by GPT-NeoX, Hugging Face's `rotate_half`, **Qwen2/Qwen3**, and most modern models.

```
x1 = x[..., :M]       # first half
x2 = x[..., M:]       # second half

out[j]     = x1[j]·cos(pθ_j) − x2[j]·sin(pθ_j)
out[j + M] = x1[j]·sin(pθ_j) + x2[j]·cos(pθ_j)
```

Implementation: slice the two halves, rotate, then `concatenate` on the last axis.
There's no reshape, because each half is already `(…, M)`.

The same thing written in the "rotate_half" style you'll see in other codebases:

```
rotate_half(x) = concat(−x2, x1)
out = x · concat(cos, cos) + rotate_half(x) · concat(sin, sin)
```

### Why both exist, and why it matters which one you use

**Mathematically they are equally good.** The two layouts differ only by a fixed
reordering of dimensions, a permutation `P`. Since `q = W_q h`, a model trained with
one layout could learn `P W_q` and behave the same as the other. Neither is more
expressive.

**In practice the choice is locked in by the weights.** A model's `W_q` and `W_k`
were trained expecting one specific pairing. If you use the other one, every pair
gets the wrong partner, the attention scores are garbage, and **nothing raises an
error**. The model just produces nonsense. That's why `RoPE` defaults to
`traditional=False`: Qwen3 was trained with the half-split layout. (When LLaMA
weights were converted to Hugging Face format, the conversion script actually
permuted the rows of `W_q` / `W_k` so that the interleaved weights would work with
the half-split code.)

**Why half-split is popular:** each half is one contiguous slice, so the code is
just "slice, multiply, concatenate". There's no reshape to `(M, 2)` and no
every-other-element (strided) access. That's simpler to write and usually friendlier
to memory.

---

## 6. Worked example (D = 4, position p = 1, base = 10000)

```
M = 2,  θ_0 = 1,  θ_1 = 10000^(−1/2) = 0.01
x = [a, b, c, d]
```

**Traditional:** the pairs are `(a, b)` at θ_0 and `(c, d)` at θ_1.
```
[a·cos1 − b·sin1,  a·sin1 + b·cos1,  c·cos.01 − d·sin.01,  c·sin.01 + d·cos.01]
```

**Non-traditional:** the pairs are `(a, c)` at θ_0 and `(b, d)` at θ_1.
```
[a·cos1 − c·sin1,  b·cos.01 − d·sin.01,  a·sin1 + c·cos1,  b·sin.01 + d·cos.01]
```

The cos/sin values are the same, but different elements are paired up and the
outputs end up in different slots.

---

## 7. Implementation checklist

| Concern | What to do |
|---|---|
| Frequencies | `θ_j = base^(−j/M)`, built once, vectorized (no Python loops) |
| Table | `angles = positions[:, None] * θ[None, :]` → `cos`, `sin`, shape `(max_seq, M)` |
| Positions | the `offset` slice selects table rows; default `slice(0, L)` |
| Broadcast | table slice `(L, M)` → `(L, 1, M)` to share across heads |
| Traditional | reshape `(…, M, 2)`, rotate `[...,0]` / `[...,1]`, `stack`, reshape back |
| Non-traditional | slice halves `[:M]` / `[M:]`, rotate, `concatenate` |
| Sign | the minus goes on the `sin` term of the **first** output: `[[cos, −sin], [sin, cos]]` |
| Dtype | do the math however you like, return `x.dtype` |
| Applies to | q and k only, never v |

---

## 8. Self-check questions

1. Why does rotating q and k by their *absolute* positions give a score that
   depends only on their *relative* position?
2. What breaks if you pass `offset=None` while decoding token 37 with a KV cache?
3. Why would a model using a single frequency be unable to tell some positions apart?
4. You load Qwen3 weights and run them with `traditional=True`. What error do you
   get? (Trick question.)
5. Why does increasing `base` help with long context, and what does it cost at
   short distances?
6. Show that the two layouts differ only by a permutation of the D dimensions.
   Write out `P` for `D = 4`.

---

## 9. Answers

### 1. Absolute rotations, relative score

Each vector is rotated by its own absolute angle: `q' = R(mθ) q`, `k' = R(nθ) k`.
The transpose of a rotation is its inverse, `R(α)ᵀ = R(−α)`, and rotations
combine by adding angles. So:

```
q' · k' = qᵀ R(mθ)ᵀ R(nθ) k = qᵀ R(−mθ) R(nθ) k = qᵀ R((n − m)θ) k
```

The absolute positions `m` and `n` appear only as their difference. This holds
separately for every pair `j`, and the full score is the sum over pairs, so the whole
score depends only on `n − m` and the content of `q` and `k`.

### 2. `offset=None` while decoding token 37

While decoding, the input has `L = 1`. With `offset=None` the code uses
`slice(0, 1)`, so the new token is rotated by **position 0** instead of
position 37. It's not that all rows get used: exactly one row is used, and it's
the wrong one.

Consequences:
- The new query thinks it is at position 0. The cached keys were rotated by
  their true positions `0 … 36`. The relative distance to the key at position
  36 comes out as `36 − 0 = +36` instead of `36 − 37 = −1`. To the model, the
  previous token looks like it is 36 tokens *in the future*.
- The new key is also stored in the cache rotated by 0. Every later step then
  sees a wrong position for it too, so the error accumulates as generation
  continues.
- Nothing crashes: the shapes are all valid. The output just slowly turns into
  nonsense.

### 3. Why one frequency is not enough

With a single angular speed `θ`, the rotation angle of position `p` is `pθ`.
Since an angle only matters modulo `2π`, position `p` looks nearly the same as
position `p + 2π/θ` (one wavelength later). One frequency has to trade off
two things:

- **Large θ (fast):** neighbouring positions differ a lot, which gives good local
  resolution. But it wraps around after `2π/θ` tokens (≈ 6 for `θ = 1`), so
  far-apart positions become **ambiguous**.
- **Small θ (slow):** it doesn't wrap for a very long time, so it covers a long range.
  But neighbouring positions differ by a tiny angle, so it has **poor local
  resolution**.

No single value gets both. Using `M` frequencies spread geometrically from
`1` down to `1/base` gives fine resolution from the fast pairs and long range
from the slow ones. Together they identify positions uniquely over a long span,
like the hour, minute and second hands of a clock.

### 4. Qwen3 weights with `traditional=True`

**No error.** Both layouts take and return `(B, L, H, D)`, so every shape
check passes. But the weights expect dim `j` to be paired with dim `j + M`,
and you would be pairing it with its neighbour. The attention scores are
therefore computed from mismatched pairs, and the model gives fluent-looking
garbage or obvious nonsense. This is a *silent correctness bug*. The only
defence is to know the model's convention and test against a reference.

### 5. Larger `base` for long context, and the cost

`θ_j = base^(−j/M)`, so pair `j` has wavelength `2π / θ_j = 2π · base^(j/M)`.

- **Benefit:** raising `base` makes the slow pairs slower, with longer wavelengths.
  The longest wavelength is about `2π · base`, so positions stay
  distinguishable over a longer distance before any pair wraps around.
- **Cost:**
  - The fastest pair (`j = 0`, `θ = 1`) does not change, but every other
    pair slows down. Fewer pairs rotate quickly enough to separate *nearby*
    positions, so resolution at short and medium distances is spread more
    thinly.
  - The weights were trained with specific frequencies. Changing `base` on a
    trained model shifts every pair's angles, so it usually needs fine-tuning,
    or a careful rescaling scheme (NTK-aware / YaRN) that changes the slow pairs
    and leaves the fast pairs mostly alone.

### 6. The two layouts differ by a permutation

Traditional pair `j` is `(2j, 2j+1)`. Half-split pair `j` is `(j, j+M)`.
Define the permutation `P` that moves each traditional slot to its half-split
slot:

```
2j     → j
2j + 1 → j + M
```

For `D = 4` (`M = 2`): `0→0, 1→2, 2→1, 3→3`, which simply swaps dims 1 and 2:

```
P = [ 1 0 0 0 ]
    [ 0 0 1 0 ]
    [ 0 1 0 0 ]
    [ 0 0 0 1 ]
```

**Check** with `x = [a, b, c, d]`, writing `cⱼ, sⱼ` for `cos(pθ_j), sin(pθ_j)`:

```
RoPE_trad(x)      = [a c₀ − b s₀,  a s₀ + b c₀,  c c₁ − d s₁,  c s₁ + d c₁]
P · RoPE_trad(x)  = [a c₀ − b s₀,  c c₁ − d s₁,  a s₀ + b c₀,  c s₁ + d c₁]

P x               = [a, c, b, d]      → halves x1 = [a, c], x2 = [b, d]
RoPE_half(P x)    = [a c₀ − b s₀,  c c₁ − d s₁,  a s₀ + b c₀,  c s₁ + d c₁]   ✓
```

So `RoPE_half(P x) = P · RoPE_trad(x)` for every position.

**Why this means both are equally expressive:** `P` is orthogonal
(`PᵀP = I`), so it doesn't change dot products. Suppose a model uses traditional
RoPE with weights `W_q, W_k`. Then a model using half-split RoPE with weights
`P W_q, P W_k` produces:

```
RoPE_half(P q) · RoPE_half(P k) = (P RoPE_trad(q)) · (P RoPE_trad(k))
                                = RoPE_trad(q) · RoPE_trad(k)
```

These are identical attention scores. Neither layout can represent anything the
other can't. A model's weights are simply tied to whichever layout it was trained
with, and converting between them means permuting the rows of `W_q` and `W_k` by `P`.
That is exactly what the LLaMA → Hugging Face conversion does.
