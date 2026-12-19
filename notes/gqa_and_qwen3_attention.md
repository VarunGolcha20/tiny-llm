# GQA and Qwen3 attention: the questions behind the code

Notes after Week 1 Day 3 (`scaled_dot_product_attention_grouped`, `Qwen3MultiHeadAttention`), December 2026.
Companions: `rope.md` (RoPE maths), `online_softmax.md`, `attention_parallelism_and_optimality.md`, `causal_masking_at_scale.md`.

Notation: `H_q` query heads, `H_kv` key/value heads, `G = H_q / H_kv` query heads per group, `D` head dimension, `E` hidden size, `S` key/value length, `L` query length.

Measurements: Apple M6, MLX 0.32.4, `H_q = 32`, `D = 128`, float16 unless stated. Single runs; trust the ratios more than the milliseconds.

---

# Part A: questions you answered, written up formally

## A1 (Q3). Which query heads share a KV head?

**Your answer:** no idea yet. Here's the full picture.

### The two conventions

Grouped attention needs a rule `g(h)` that says which KV head query head `h` uses:

| convention | rule | H_kv = 2, G = 3: KV head for query heads 0…5 |
|---|---|---|
| **contiguous** ("repeat-interleave") | `g(h) = ⌊h / G⌋` | `[0, 0, 0, 1, 1, 1]` |
| **interleaved** ("tile") | `g(h) = h mod H_kv` | `[0, 1, 0, 1, 0, 1]` |

(Those lists are real output from `mx.repeat` and `mx.tile` on the KV-head axis.)

### Which one your code uses

You reshape the query head axis as `H_q → (H_kv, G)`, with `H_kv` as the **outer** axis. A reshape fills the last axis fastest, so query head `h` lands at position `(kv, g)` with `h = kv·G + g`. That gives `kv = ⌊h / G⌋`: the **contiguous** convention. It's the same convention as `mx.fast.scaled_dot_product_attention`, Hugging Face's `repeat_kv`, and the course's reference solution, and it's what Qwen3 was trained with.

If you had reshaped to `(G, H_kv)` instead, or "repeated" K/V with `mx.tile`, you'd get the interleaved convention.

### Why the choice is fixed by the weights

Head `h`'s query weights are rows `h·D … (h+1)·D` of `W_q`, and they were **trained together** with the key/value rows of head `g(h)`. Relabelling heads is just reordering rows, so both conventions are **equally expressive**: a model trained with one could be converted to the other by permuting the rows of `W_q` (and the matching columns of `W_o`). It's exactly the situation with the two RoPE layouts (`rope.md` §5).

But a given checkpoint is tied to one convention. Use the other, and every query head attends with the **wrong group's keys and values**.

### How you'd detect a mismatch

You can't from shapes: both conventions produce identical shapes, so **nothing raises an error**. You need a reference:

- **With random weights:** compare against a trusted implementation (the course tests compare against `mx.fast`, which is why your contiguous reshape is verified).
- **With real weights:** the model produces fluent-sounding nonsense, and perplexity on real text shoots up. Comparing per-layer outputs against the Hugging Face model pinpoints the layer.

**A practical bonus of contiguous grouping:** with tensor parallelism, a GPU holding a contiguous block of query heads needs only a contiguous block of KV heads.

---

## A2 (Q8). Why RMSNorm before RoPE?

**Your answer:** "sin(x) and sin(rms(x)) are not the same, and we operate on rms further."

The instinct, that the two operations don't commute, is right, but the mechanism is different. RoPE never takes the sine *of x*. The angle `p·θ_j` depends only on the **position**. RoPE *multiplies* x by `cos`/`sin` of that angle. So RMS never ends up inside a sine. Here's what actually happens.

### Setup

```
RMSNorm(x) = w ⊙ x / rms(x),      rms(x) = sqrt(mean(x²) + ε)
RoPE:       x ↦ R x,              R = block-diagonal 2×2 rotations, one per pair (j, j+M)
```

### Step 1: the "divide by rms" part commutes with RoPE

A rotation preserves length: `‖R x‖ = ‖x‖`, so `rms(R x) = rms(x)`. And dividing by a scalar commutes with any linear map. So:

```
RMSNorm(R x) = w ⊙ (R x) / rms(x)
R · RMSNorm(x) = R (w ⊙ x) / rms(x)
```

These differ **only** in `w ⊙ (R x)` vs `R (w ⊙ x)`, that is, in whether `diag(w)` commutes with `R`.

### Step 2: the learned weight `w` is what breaks it

A 2×2 rotation commutes with `diag(a, b)` only if `a = b`:

```
R(α) diag(a, b) = [a cos α   −b sin α]        diag(a, b) R(α) = [a cos α   −a sin α]
                  [a sin α    b cos α]                          [b sin α    b cos α]
```

They're equal for every angle only when `a = b`. **So the order matters exactly when `w` differs between the two dimensions of a RoPE pair** (`w_j ≠ w_{j+M}` in the half-split layout). That's the book's "the order matters when the normalization weights are nonuniform". With trained weights they're never all equal.

### Step 3: why *norm first* is the correct order

RoPE's whole guarantee is that the score depends only on `n − m` (`rope.md` §2):

```
norm first:  (R_m q̂)·(R_n k̂) = q̂ᵀ R_mᵀ R_n k̂ = q̂ᵀ R_{n−m} k̂        ✓ relative only
```

where `q̂ = RMSNorm(q)` and `k̂ = RMSNorm(k)`. Now apply the weights *after* RoPE instead (write `W = diag(w)`, `Λ = W_q W_k`, and `q̃`, `k̃` for the normalized vectors before the weight is applied):

```
weights after:  (W_q R_m q̃)·(W_k R_n k̃) = q̃ᵀ R_mᵀ Λ R_n k̃ = q̃ᵀ (R_{−m} Λ R_m) R_{n−m} k̃
```

`R_{−m} Λ R_m` equals `Λ` only if `Λ` commutes with rotations. Otherwise it **depends on m, the absolute position**, and the relative-position property is gone. Normalizing first makes RoPE the **last** thing applied before the dot product, so the clean `R_{n−m}` survives.

(It also matters for the KV cache: the cached key is the finished `R_n k̂`, which the next sections rely on.)

---

## A3 (Q10, second half). Why RoPE on Q and K but not V?

**Your answer:** V isn't used to "index" anything, it carries the value. **Correct.** Formally:

```
out_m = Σ_n p_{mn} v_n,       p_{mn} = softmax_n(q_m · k_n / √D)
```

- **Position is needed in `p_{mn}`:** *how much* query m attends to token n should depend on their distance. RoPE on q and k puts `n − m` into exactly that term.
- **`v_n` is *what* gets passed along.** If you rotated it by its absolute position (`v_n → R_n v_n`), the output would mix vectors expressed in **different rotated frames**, one per source position. Two tokens with identical content would contribute differently depending on where they sat. The sum would carry *absolute* position information, the one thing RoPE was designed to avoid. And `W_o` and every later layer would have to undo position-dependent rotations to read the content.

So rotating V adds no useful positional information (that's already in `p`) and corrupts the content. (The relative-position proof itself is in `rope.md` §2 and §9.1.)

---

## A4 (Q13). Why scale by `1/√D`?

**Your answer:** a convention to keep the weights from blowing up. Close: it does stop something blowing up, but it's the **logits** (attention scores), not the weights, and the reason is gradients, not convention.

### The variance argument

Suppose the components of `q` and `k` are independent with mean 0 and variance 1. Then:

```
q · k = Σ_{i=1..D} q_i k_i
E[q·k]   = 0
Var[q·k] = Σ Var(q_i k_i) = Σ E[q_i²] E[k_i²] = D
```

So the raw score has standard deviation **√D**. With D = 128, scores are spread out ~11× more than with D = 1. Dividing by √D brings the variance back to 1, **independent of D**.

### Why the spread matters: softmax saturates

With widely spread logits, softmax becomes nearly **one-hot**. Its Jacobian is

```
∂p/∂z = diag(p) − p pᵀ
```

and for a one-hot `p` every entry of that matrix is 0. So **gradients through the attention weights vanish**: the model can't learn which tokens to attend to, and training stalls or turns unstable. The `1/√D` keeps softmax in the range where gradients flow.

It isn't the only possible choice: some parameterisations (μP) use `1/D`, and some models learn a temperature. But `1/√D` is what the variance calculation gives for unit-variance inputs. With QK-norm (B6) the norms of q and k are controlled by learned weights, and the scale is still applied.

---

# Part B: the rest of the questions

## B1 (Q1). Does GQA reduce FLOPs? Why does it help decode, not prefill?

### FLOPs per token per layer

```
Q projection:      2·E·(H_q·D)
K, V projections:  2 · 2·E·(H_kv·D)        ← the only FLOPs GQA reduces
O projection:      2·(H_q·D)·E
attention core:    4·S·H_q·D               ← every query head still does q·kᵀ and p·v
```

The attention core depends on `H_q`, not `H_kv`. **GQA barely reduces FLOPs.**

### What it does reduce: bytes

```
KV cache per token per layer = 2 · H_kv · D · bytes_per_value
```

That's `G×` smaller. And in decode, each K/V element loaded from memory is used by **G query heads** instead of one, so arithmetic intensity (FLOPs per byte moved) goes up by `G`.

### Measured (H_q = 32, D = 128, S = 8192)

| H_kv | KV cache | decode step (1 query) | prefill (L = S = 8192, causal) |
|---|---|---|---|
| 32 (full MHA) | 134 MB | 1.09 ms | 32.2 ms |
| 8 (GQA, G = 4) | 34 MB | **0.40 ms** | 29.8 ms |
| 1 (MQA) | 4 MB | **0.24 ms** | 30.7 ms |

- **Decode:** memory-bound, so ¼ of the bytes gives 2.7× faster. It doesn't reach 4× because fixed overheads remain.
- **Prefill:** compute-bound, with the same attention FLOPs, so the time barely moves.

The real payoff in serving is bigger than one step: a 4× smaller cache fits **4× more sequences** in memory, so batches are bigger and each weight read serves more tokens.

---

## B2 (Q2). Why reshape for broadcasting instead of `mx.repeat`?

`mx.repeat(k, G, axis=heads)` **materialises** G copies of K and V. The broadcast reshape (`(…, H_kv, 1, S, D)` against `(…, H_kv, G, L, D)`) creates a view in which the size-1 axis is reused without copying.

Measured, one decode step, `H_q = 32`, `H_kv = 8`, `S = 8192` (K + V = 34 MB):

| | time | peak memory |
|---|---|---|
| `mx.repeat` K/V | 2.47 ms | 235 MB |
| **broadcast reshape (your approach)** | **0.53 ms** | **101 MB** |

That's 4.6× slower with repeat. Every step it **writes** a 4× larger K/V copy and then **reads** it back, which brings back exactly the memory traffic GQA exists to remove. Since decode is memory-bound (B1), repeating throws away most of GQA's benefit. Fused kernels go further: they load each K/V tile once and use it for all G query heads in the group.

---

## B3 (Q4). How do you choose the number of KV heads?

It's a trade-off between **quality** and **memory/bandwidth**:

| | KV heads | cache size | quality |
|---|---|---|---|
| MHA | `H_q` | largest | best |
| GQA | `1 < H_kv < H_q` | `G×` smaller | close to MHA for moderate G |
| MQA | 1 | smallest | measurable drop; reported to be less stable in training |

The GQA paper (Ainslie et al., 2023) found that an intermediate number of KV heads gets quality close to MHA at speed close to MQA. Practical factors in the choice:

- **Tensor parallelism:** `H_kv ≥` the TP degree avoids replicating KV heads across GPUs (`attention_parallelism_and_optimality.md` §2).
- **Kernel efficiency:** small powers of two for `G` and `H_kv` map cleanly onto hardware tiles.
- **Target context length:** the longer the context, the more the cache dominates, so the more KV-head reduction pays off.

**8 KV heads** is a very common choice in recent models (Llama 3 8B and 70B both use 8).

---

## B4 (Q5). Converting a trained MHA model to GQA ("uptraining")

The GQA paper's recipe:

1. **Mean-pool** the K and V projection heads within each group: `W̄_k = (1/G) Σ_{h ∈ group} W_k^(h)`, and the same for V.
2. **Continue pre-training briefly** (the paper used about 5% of the original compute) so the model adapts.

**Why averaging is a good starting point:** projection is linear, so averaging weights is the same as averaging keys: `k̄ = W̄_k x = (1/G) Σ_h k_h`. Each query head's initial score is then

```
q_h · k̄ = (1/G) Σ_{h'} q_h · k_{h'}
```

the **average** of the scores it would have produced against every original head in its group, including its own. That keeps information from all G heads. Picking one head would discard the others, and random initialisation would discard everything. The paper found mean-pooling better than either.

---

## B5 (Q6). GQA vs MQA vs MLA

KV cache per token, per layer, counted in values (multiply by bytes per value):

| method | stores | per token | trade-off |
|---|---|---|---|
| MHA | full K, V for every head | `2·H_q·D` | baseline |
| GQA | K, V for `H_kv` heads | `2·H_kv·D` | small quality cost at moderate G |
| MQA | one K, one V | `2·D` | largest quality cost |
| **MLA** (DeepSeek-V2) | one compressed latent `c` (dim `d_c`) + a small shared RoPE key (dim `d_R`) | `d_c + d_R` | extra projection compute, more complex |

**How MLA works:** instead of caching K and V, cache a low-rank latent `c = W_down x` and rebuild per-head keys and values with up-projections: `k_h = W_up_k^(h) c`, `v_h = W_up_v^(h) c`. At inference the up-projections can be **absorbed** into `W_q` and `W_o` (matrix products can be regrouped), so the full K and V are never rebuilt.

**The catch is RoPE:** a rotation sits between `W_q` and `W_up_k`, depends on position, and blocks that regrouping. So MLA uses a **decoupled RoPE key**: a small extra key part of dim `d_R` that carries position, stored separately.

DeepSeek-V2 reports `d_c = 512` and `d_R = 64` against 128 heads × 128 dims: 576 values per token instead of 32,768 for MHA. That's about 57× smaller, with quality the paper reports as matching or beating MHA.

---

## B6 (Q7). Why QK-norm?

Qwen3 applies RMSNorm to each query and key head (over the `D` dims) before RoPE. Its technical report says it **removed the QKV biases used in Qwen2 and introduced QK-Norm**, for training stability.

### The problem: attention logit growth

During training, `‖q‖` and `‖k‖` can grow steadily. Scores grow with them, softmax saturates to one-hot (A4), gradients through the attention weights vanish, and training can diverge or show loss spikes. The ViT-22B work (Dehghani et al., 2023) identified this "attention logit growth" in large models and fixed it by normalising queries and keys. Several recent LLMs do the same.

### Why the norm bounds the logits

After RMSNorm with weight `w`, `q = w ⊙ x̂` with `rms(x̂) = 1`, so `‖x̂‖ = √D` and `‖q‖ ≤ max|w_q| · √D`. RoPE preserves length. So:

```
|score| = |q·k| / √D  ≤  ‖q‖‖k‖ / √D  ≤  max|w_q| · max|w_k| · √D
```

The scores can now grow only if the learned norm weights grow, which is slow and controllable, rather than through any drift in the activations.

**Why per head:** each head computes its own softmax, so each head's logits need bounding separately.

**Why norm before RoPE:** A2.

---

## B7 (Q9). Why run attention in float32 when the model is bfloat16?

### bfloat16 has range but not precision

bf16 keeps float32's 8-bit exponent (the same range, up to about 3·10³⁸) but only **8 significant bits**, a relative precision of about `2⁻⁸ ≈ 0.4%`. (float16 is the opposite: more precision, but overflows above 65,504, so large raw scores can overflow to `inf`.) For bf16, three things go wrong:

1. **Logit rounding becomes probability error.** A score near 16 has a bf16 spacing of 0.125, so it can be off by up to 0.0625. Since `exp(z + δ) = exp(z)·e^δ`, that's up to **6% error** in that token's weight. The absolute error grows with the score's magnitude.
2. **Summation swamping.** Summing S probabilities of about `1/S` each into an accumulator near 1 (bf16 spacing near 1 is `2⁻⁷ ≈ 0.008`): once the sum is large, a small term below half that spacing rounds away **entirely**. With S = 32k, every term is about 3·10⁻⁵, so most additions do nothing.
3. **The `P @ V` accumulation** has the same swamping problem across S terms.

### Measured (CPU, softmax and `P @ V` computed in each dtype, error vs float64)

| S | logit std | dtype | max prob error (rel. to max p) | \|Σp − 1\| | output rel. error |
|---|---|---|---|---|---|
| 4096 | 4 | bf16 | 4.5e-2 | **0.12** | 5.5e-2 |
| 4096 | 4 | f32 | 8.1e-7 | 1.1e-6 | 2.0e-6 |
| 32768 | 4 | bf16 | 1.1e-1 | **0.30** | **1.7e-1** |
| 32768 | 4 | f32 | 8.9e-6 | 1.2e-5 | 1.2e-5 |
| 4096 | 12 | bf16 | 5.0e-2 | 0.018 | 5.4e-2 |
| 4096 | 12 | f32 | 7.3e-7 | 4.8e-7 | 8.2e-7 |

At S = 32k in bf16, the probabilities sum to as much as **1.3 instead of 1**, and the attention output is off by 17%. In float32 it's around 10⁻⁵. The error gets worse with longer context, which is exactly where the model needs precision.

### What production systems do

They don't usually cast everything up the way the course does. Fused kernels **keep inputs in bf16** (for bandwidth) but keep the **softmax statistics (max, sum) and the output accumulator in float32**, and round once at the end. MLX's `mx.softmax` has a `precise=True` option that does the exp and sum in float32 for half-precision input. The course's "cast Q, K, V to float32" is the simple, always-correct version of the same idea.

---

## B8 (Q11). RoPE and the KV cache: positions are baked in

The cache stores the **finished** key: `k_n^cached = R(nθ) · RMSNorm(W_k x_n)`. Consequences:

1. **`offset` must be the true position** when computing new keys and queries (`rope.md` §9.2). Otherwise new tokens get the wrong distance to every cached key.
2. **Prefix caching works (`causal_masking_at_scale.md` Q8).** A shared prefix always starts at position 0, so its rotated keys are identical in every request and can be reused as they are.
3. **Moving cached keys to a different position is cheap.** For example, reusing a cached document chunk at another offset, or renumbering positions after evicting old tokens. Rotations compose, `R(Δθ) R(nθ) = R((n+Δ)θ)`, so you can **re-rotate the cached key by Δ** without recomputing the projection. This works only because the norm comes *before* RoPE (A2): the cached key is a pure rotation of a position-free vector. Some systems instead store keys **before** RoPE and rotate on the fly, so positions can be reassigned freely, at the cost of rotating every step.
4. **Eviction needs care.** If you drop old tokens (sliding window, or keeping a few early "attention sink" tokens plus recent ones), the remaining keys still carry their original positions. Systems either accept growing gaps or re-rotate keys into a compact range (point 3).

---

## B9 (Q12). Why `theta = 1,000,000`, and how is context extended?

The basics are in `rope.md` §3 and §9.5: a larger base gives slower slow pairs and a longer range, at the cost of short-range resolution. Some numbers for D = 128 (M = 64 pairs):

```
slowest pair: θ_min = base^(−63/64),   wavelength = 2π / θ_min
base = 10,000     → wavelength ≈ 54,000 tokens
base = 1,000,000  → wavelength ≈ 5,000,000 tokens
```

With base 10,000, even the slowest pair completes a full turn within about 54k tokens, close to the context lengths modern models target, so distant positions start to look alike. Base 10⁶ keeps every pair far from wrapping across Qwen3's native context (the course's `max_seq_len` default is 32,768).

### Extending context beyond the training length, at inference time

With scale factor `s = L_new / L_train`:

| method | change | effect |
|---|---|---|
| **Position Interpolation** | use positions `p / s` | every frequency slows by `s`; fits the range, but blurs the fast pairs that resolve nearby tokens |
| **NTK-aware scaling** | raise the base: `base' = base · s^(D/(D−2))` | the fast pairs are almost unchanged, the slow pairs are interpolated by about `s` |
| **YaRN** | per-pair ramp: high-frequency pairs untouched, low-frequency pairs interpolated, a blend in between; plus a small attention temperature `√(1/t) = 0.1·ln(s) + 1` | best quality of the three; Qwen's model cards describe enabling YaRN to reach about 131k tokens |

The common thread: **don't disturb the fast pairs** (the model relies on them for local word order). Only stretch the slow pairs, which control long range.

---

## B10 (Q14). Why a fixed `head_dim` (often 128) independent of hidden size?

The course test already exercises this (`hidden_size = 12` with 4 heads × 4 = 16). Qwen3-0.6B, for example, has hidden size 1024 but 16 query heads × 128 = 2048. Reasons to fix the head size:

1. **Kernels.** Fused attention kernels are written and tuned for a few head sizes (64 and 128 are the most common). A fixed `D = 128` means every model size in a family hits the fast path.
2. **RoPE resolution.** `D = 128` gives 64 frequency pairs, enough to cover both fine local and long-range positions (B9). A small model with `E / H = 64` would get only 32.
3. **Capacity per head.** Each head's subspace has to represent its queries and keys well. Shrinking D as models get smaller makes each head weaker.
4. **Decoupling.** Attention width (`H_q · D`) and residual width (`E`) become separate knobs. A small model can afford relatively more attention capacity than its residual width would allow, and `W_q` and `W_o` simply map between the two sizes.

That's why `head_dim` has to come from the weights or the config, never from `hidden_size // num_heads`.

---

# Summary

| question | short answer |
|---|---|
| Which query heads share a KV head? | Contiguous, `⌊h/G⌋`, in your reshape and in Qwen3. The convention is fixed by the weights, and a mismatch fails silently. |
| Why norm before RoPE? | Only the learned weight `w` fails to commute with rotation. Norm first leaves RoPE last, so the score stays a function of `n − m`. |
| Why not rotate V? | Position belongs in *how much* to attend (`p`), not *what* is passed along. Rotating V would mix content in position-dependent frames. |
| Why `1/√D`? | `Var(q·k) = D`. Unscaled scores saturate softmax, and its gradient `diag(p) − ppᵀ → 0`. |
| Does GQA cut FLOPs? | Barely. It cuts KV bytes by G: decode 1.09 → 0.40 ms (G = 4); prefill unchanged. |
| `repeat` vs reshape? | Repeat copies K/V G times: 4.6× slower, 2.3× the memory. Broadcasting uses a view. |
| How many KV heads? | Quality vs memory. 8 is common; consider TP degree and target context. |
| MHA → GQA? | Mean-pool K/V heads per group, then about 5% more pre-training. |
| GQA vs MQA vs MLA? | Per token: `2·H_kv·D` vs `2·D` vs `d_c + d_R` (about 57× smaller than MHA in DeepSeek-V2), with decoupled RoPE. |
| Why QK-norm? | Bounds the logits (`≤ max\|w_q\| max\|w_k\| √D`), preventing softmax collapse. Replaced Qwen2's QKV biases. |
| Why float32 attention? | bf16 has 8 significant bits: at 32k tokens, Σp off by up to 0.3 and the output by 17%. Kernels keep stats and accumulators in f32. |
| RoPE + KV cache? | Positions are baked in. Prefix caching works as-is; moving keys is a cheap re-rotation thanks to norm-before-RoPE. |
| Why `theta = 10⁶`? | Slowest wavelength about 5M tokens vs 54k for 10⁴. Extend with PI / NTK / YaRN, sparing the fast pairs. |
| Why fixed `head_dim = 128`? | Kernel fast paths, 64 RoPE pairs, capacity per head, and decoupling attention width from hidden size. |
