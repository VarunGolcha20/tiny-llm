# RMSNorm and the SwiGLU MLP at scale

Notes after Week 1 Day 4 (`RMSNorm`, `silu`, `Qwen3MLP`), December 2026.
Companions: `attention_parallelism_and_optimality.md`, `gqa_and_qwen3_attention.md`, `online_softmax.md`.

Measurements: Apple M6 GPU, MLX 0.32.4, float16, hidden size E = 4096, intermediate size I = 12288 (= 3E) unless stated. Single runs; trust the ratios more than the milliseconds.

---

## 1. Where Day 4's layers sit, and why they matter

A Qwen3 decoder block (Day 5 puts it together) is:

```
h   = x + Attention(RMSNorm₁(x))
out = h + MLP(RMSNorm₂(h))           MLP(y) = W_down( SiLU(W_gate y) ⊙ W_up y )
```

The two Day 4 components could hardly be more different:

| | RMSNorm | MLP |
|---|---|---|
| parameters | E (one weight vector) | 3·E·I (three matrices) |
| work per element | a handful of ops | thousands of multiply-adds |
| bottleneck | **always memory** | **compute** in prefill, **memory (weights)** in decode |
| share of the block | tiny FLOPs, but a full pass over the activations | most of the parameters and most of the FLOPs |

So the optimisation questions are different too. For RMSNorm: *how few times can we touch the activations?* For the MLP: *how do we keep the matrix units busy, and how do we read fewer weight bytes?*

---

# Part A: RMSNorm

## A1. How your RMSNorm compares

Input `(1, 2048, 4096)` in float16 = 16.8 MB:

| | time | effective bandwidth (1 read + 1 write) |
|---|---|---|
| your `RMSNorm` | 2.49 ms | 13 GB/s |
| `mx.compile(your RMSNorm)` | 1.65 ms | 20 GB/s |
| `mx.fast.rms_norm` | **0.39 ms** | **86 GB/s** |

Yours is correct and bit-identical to `mx.fast.rms_norm` in fp16/bf16 (checked on Day 4), but **6.3× slower**. It's the same story as `my_softmax2`: your version is about 6 separate kernels (cast, square, mean, add ε, sqrt-and-divide, cast, multiply), each a full DRAM round trip. The fused kernel loads a row, computes the sum of squares on-chip, and writes once. `mx.compile` merges the element-wise parts, but the `mean` reduction still splits it into several kernels.

**The ideal:** one read of x (plus the tiny weight vector) and one write, about 34 MB at ~110 GB/s ≈ 0.3 ms. `mx.fast` is close to that.

## A2. Why the statistics must be float32: overflow, not just precision

The Day 4 test with the largest float16 value shows the real danger:

```
x = [60000, 60000] in float16
mean(x²) in float16  → inf          (60000² = 3.6·10⁹, far above the float16 max of 65,504)
mean(x²) in float32  → 3.6·10⁹
```

`x²` overflows float16 whenever `|x| > 256`. LLM activations do get that large: a few hidden dimensions carry very large values, so-called **outlier features**, or "massive activations". One overflowing element turns the whole row's RMS into `inf`, and the output into zeros or NaN. In bfloat16 the square doesn't overflow (float32 range), but summing E = 4096 squares at 8 bits of precision loses accuracy badly (the swamping effect from `gqa_and_qwen3_attention.md` B7). So: **squares, sum and rsqrt in float32; only the result goes back to the model dtype.**

## A3. Why cast back *before* multiplying by the weight?

This is a **compatibility** choice, not an accuracy one: weighting in float32 is slightly more accurate (that's why your first version failed the test). Casting first matches MLX's fused kernel, so the layer reproduces what the real model computes. When your goal is "match the reference", **the order of rounding is part of the spec** (the same lesson as the scale order in attention).

## A4. RMSNorm vs LayerNorm: what's dropped and why it's fine

```
LayerNorm(x) = γ ⊙ (x − μ) / sqrt(σ² + ε) + β          μ = mean(x), σ² = var(x)
RMSNorm(x)   = w ⊙ x / sqrt(mean(x²) + ε)
```

RMSNorm drops **mean-centring** and the **bias β**. The invariances, ignoring ε:

- Both are **scale-invariant**: `Norm(αx) = Norm(x)` for α > 0. This is the property that stabilises training: activations can drift in magnitude without changing the normalised output.
- Only LayerNorm is **shift-invariant**: `Norm(x + c·1) = Norm(x)`.

Zhang & Sennrich (2019) argued that the scale invariance is what matters and the shift invariance isn't needed, and found RMSNorm matched LayerNorm's quality while being faster in their setups.

**How much faster really?** By FLOP count, RMSNorm does one reduction instead of two. But both are **memory-bound** (A1), and a fused LayerNorm can compute mean and variance in **one pass** (Welford's algorithm, or Σx and Σx² together). So on modern hardware the speed difference is smaller than the op count suggests. The cleaner formulation and one less parameter vector matter about as much.

## A5. What's ε for?

It stops division by zero (or a huge blow-up) when a row is all zeros or nearly so: `x / sqrt(0 + ε)` stays finite. It sits **inside** the square root, so it acts like a floor on the variance. Qwen3 uses `1e-6`. It's added in float32, where `1e-6` is far above the precision limit. In float16, `1e-6` is a subnormal, about 17× the smallest representable value, so it would survive, but with poor precision. That's one more reason to accumulate in float32.

## A6. Fusing RMSNorm with the residual add

In the block, every norm comes straight after a residual add, and both results are needed (`h` for the next residual, `norm(h)` for the next layer):

```
h   = x + r          # read x, read r, write h
out = norm(h)        # read h, write out
```

That's 5 passes. A fused **add + RMSNorm** kernel reads x and r once and writes both h and out in the same pass: 4 passes, and one launch instead of two.

| measured, (1, 2048, 4096) f16 | time |
|---|---|
| separate: `x + r`, then `mx.fast.rms_norm` | 0.81 ms |
| `mx.compile(add + your norm)` | 2.01 ms |
| ideal fused kernel (4 × 16.8 MB at ~110 GB/s) | ≈ 0.6 ms |

`mx.compile` can't reach the ideal here, because your norm's reduction still breaks the fusion. Production inference engines ship hand-written fused add+norm kernels for exactly this reason. Since there's one in front of every attention block and every MLP, it adds up over dozens of layers.

## A7. Folding the RMSNorm weight into the next layer

The norm's output only feeds **linear layers** (Q/K/V after `RMSNorm₁`, gate/up after `RMSNorm₂`). With `x̂ = x / rms(x)`:

```
W · (w ⊙ x̂) = W · diag(w) · x̂ = (W diag(w)) · x̂
```

So you can **fold `w` into W** once, offline: scale column j of W by `w_j`. Then the norm at inference is just `x / rms(x)`, one multiply fewer per element. Quantisation pipelines rely on this. Methods like QuaRot and SpinQuant fold norm weights into the next layer so they can then rotate the activations to remove outliers before quantising.

**Two caveats:**

- It changes the rounding (A3's cast-before-weight order is no longer the same), so it isn't bit-exact with the reference.
- It **can't be done for Qwen3's `q_norm`/`k_norm`**. What follows them is RoPE, a position-dependent rotation, and `R diag(w) ≠ diag(w) R` unless w is equal within each RoPE pair (`gqa_and_qwen3_attention.md` A2). The same non-commuting fact shows up again.

## A8. RMSNorm under tensor parallelism: redundant work and sequence parallelism

In Megatron-style tensor parallelism (`attention_parallelism_and_optimality.md` §2), the activations entering each norm are **replicated**: every GPU holds the full `(tokens × E)` tensor after the all-reduce. So every GPU computes the **same** norm on the **same** data. That's redundant compute and, during training, redundant activation memory.

**Sequence parallelism** (Korthikanti et al., 2022) fixes this. In the regions between the tensor-parallel matmuls (norms, dropout, residual adds), split the activations **along the sequence**: each of G GPUs handles `tokens / G` rows. RMSNorm is per token, so it needs no communication at all. The all-reduce after each block is replaced by a **reduce-scatter** (leaving each GPU with its sequence slice) and, before the next matmul, an **all-gather**. That's the same total communication volume as one all-reduce, while norm compute and activation memory both drop by G.

(If instead you sharded the **hidden** dimension E across GPUs, RMSNorm would need communication: each GPU computes a partial Σx² and they all-reduce it, a tiny message per token, but a synchronisation point. That's why norms are split along the sequence, never along E.)

---

# Part B: SiLU

## B1. Your stable SiLU, and a correction

Your version: `z = exp(−|x|)`, then `sigmoid = where(x < 0, z/(1+z), 1/(1+z))`. Neither branch can overflow, because `z ∈ (0, 1]`.

**Correction to what I told you earlier.** I claimed the simple form `x / (1 + e^{−x})` was fine because overflow "lands on the right limit". That's **wrong in float16**:

| x (float16) | true SiLU | your stable form | `x / (1 + e^{−x})` |
|---|---|---|---|
| −12 | −7.37·10⁻⁵ | −7.37·10⁻⁵ ✓ | **−0** ✗ |
| −5 | −0.0335 | −0.03345 | −0.03348 |
| 12 | 12 | 12 | 12 |

At x = −12, `e^{12} ≈ 162,755` overflows float16 (max 65,504) to `inf`, so the simple form returns 0. But the true value −7.4·10⁻⁵ is perfectly representable in float16: the "limit" kicks in far too early. `test_task_2_silu_low_precision_tails` checks exactly this (`output[0] != 0`). In float16 the simple form is wrong for roughly −20 < x < −11: above −11, `e^{−x}` doesn't overflow; below about −20, the true value is itself too small for float16 and rounds to 0 anyway. (`x * mx.sigmoid(x)` is fine, because MLX's sigmoid is itself computed stably.)

## B2. The cost of stability, and how fusion removes it

On `(1, 2048, 12288)` in float16 (50 MB, the shape of the MLP's intermediate tensor):

| | time |
|---|---|
| your `silu` (abs, neg, exp, where with two branches, multiply) | 9.86 ms |
| `x * mx.sigmoid(x)` | 2.31 ms |
| **`mx.compile(your silu)`** | **1.05 ms** |
| ideal (1 read + 1 write, 100 MB at ~110 GB/s) | ≈ 0.9 ms |

Uncompiled, the numerically careful version is **4× slower** than the plain one, because every extra op is another full pass over 50 MB (and `where` computes both branches). Compiled, all those element-wise ops fuse into **one kernel**, and it becomes the *fastest* option, near the bandwidth floor.

**Lesson:** in a fused kernel, extra element-wise arithmetic is almost free (the data is already in registers). So the numerically safest formulation costs nothing. Unfused, each op costs a full memory pass. The same principle as `online_softmax.md`: **count passes over memory, not operations.**

---

# Part C: The SwiGLU MLP

## C1. Where the FLOPs and parameters go

Per token per layer (2 FLOPs per multiply-add), with GQA group size G and `H_q·D = E`:

```
attention projections:  2·E·E (Q) + 2·2·E·(E/G) (K, V) + 2·E·E (O)  = 4E² + 4E²/G
attention core:         4·S·E                                         (grows with context S)
MLP:                    3 matmuls × 2·E·I                             = 6·E·I
```

With I = 3E and G = 4: the projections are 5E², the MLP **18E²**. So **the MLP is about 78% of the matmul FLOPs and parameters** at short context. The attention core overtakes the MLP only when `4SE > 18E²`, that is S > 4.5E (about 18k tokens for E = 4096).

**Consequence:** for typical context lengths, making the MLP fast (and reading fewer MLP weight bytes) matters more than any attention trick.

## C2. Why I ≈ 8E/3 (or around 3E)? Parameter matching

The original Transformer FFN has 2 matrices, `E × 4E` each: **8E²** parameters. SwiGLU has 3 matrices (`gate`, `up`, `down`), each `E × I`: **3EI** parameters. Shazeer (2020, "GLU Variants Improve Transformer") kept the parameter count and compute equal:

```
3·E·I = 8·E²   →   I = 8E/3 ≈ 2.67·E
```

and found the gated variants gave better quality **at the same cost**. Real models round I to a multiple of 64/128/256 for kernel efficiency (Llama 7B: E = 4096, I = 11008 ≈ 2.69E), and some choose larger ratios.

## C3. Why gating, and why SiLU?

- **Gating** makes the hidden layer the **product of two linear projections**: `(W_gate x)_i · (W_up x)_i`, passed through SiLU on one side. A product of two linear functions of x is quadratic in x, so each hidden unit can express feature *interactions* (x_a · x_b-type terms) that a single `activation(Wx)` builds only indirectly. It also gives the model an input-dependent way to switch channels on and off.
- **SiLU** (`x·σ(x)`) is smooth, has non-zero gradient for all x (unlike ReLU's dead zone), and is slightly non-monotonic (a small negative dip near x ≈ −1.28).

Gated MLPs reliably train to better quality than plain ones at the same parameter count. The precise "why" is partly empirical.

## C4. How your MLP compares, and what helps

| tokens | yours | fused gate+up matmul | fused gate+up + compiled activation |
|---|---|---|---|
| 1 (decode) | 2.64 ms | 2.65 ms | 2.61 ms |
| 16 | 2.92 ms | 2.96 ms | 2.87 ms |
| 2048 (prefill) | 75.6 ms | 54.6 ms | **44.7 ms** |

**Prefill (compute-bound): 1.7× from two changes.**

1. **Fused gate+up:** concatenate `W_gate` and `W_up` into one `2I × E` matrix, do one matmul, and split. That's one big matmul instead of two, x is read once, and the hardware is better used. (It's the same effect as fused QKV in the attention notes.) 75.6 → 54.6 ms.
2. **Compiled SwiGLU activation:** `silu(g) * u` becomes one fused element-wise kernel instead of about 9 passes over a `2048 × 12288` tensor. That removes ~10 ms, which matches B2's standalone SiLU timing almost exactly. 54.6 → 44.7 ms.

That's 8.2 TFLOP/s for yours vs ~13.8 TFLOP/s fused.

**Decode (memory-bound): nothing helps.** One token takes 2.64 ms. Reading 300 MB of weights at that speed is **114 GB/s**, the machine's memory bandwidth, so the MLP is just reading weights. 16 tokens take 2.92 ms: **16× the work for 1.1× the time**. Fusion can't speed up a weight read. What *does* help decode:

- **Fewer bytes:** int8/int4 weight quantisation (`quantize.py`) cuts the 300 MB to 150/75 MB, close to a 2×/4× speed-up per token. Since the MLP is ~78% of the weights (C1), quantising it is the biggest single decode win.
- **More tokens per byte:** batching (continuous batching, `batch.py`) and speculative decoding.

## C5. The MLP under tensor parallelism, and a classic pitfall

The Megatron split for the MLP needs **one all-reduce and nothing else**:

```
GPU g holds:  rows [g·I/P, (g+1)·I/P) of W_gate and W_up      (column-parallel)
              the matching columns of W_down                    (row-parallel)

each GPU:     g_s = W_gate_s x,  u_s = W_up_s x                 its slice of the I hidden units
              h_s = SiLU(g_s) ⊙ u_s                             element-wise: needs no other GPU
              partial = W_down_s h_s
then:         out = Σ_g partial_g                               one all-reduce
```

**Why split along I and not E:** SiLU and the gate product are **element-wise over I**, so a slice of I can be finished locally. Splitting along E would mean each GPU has only partial sums of `W_gate x` *before* the non-linearity, and SiLU of a partial sum isn't the partial of the SiLU. You'd need an all-reduce *before* the activation as well.

**The pitfall with fused gate+up weights:** if you store `[W_gate; W_up]` as one `2I × E` matrix (C4) and naively give each GPU a contiguous block of rows, GPU 0 gets *only gate rows* and the last GPU *only up rows*, and `SiLU(g) ⊙ u` pairs the wrong things. Each GPU needs **its own** gate slice *and* the matching up slice. Fused weights have to be sharded per component (or interleaved at load time). This is a real, silent bug in model-loading code.

## C6. Mixture of Experts: scaling the MLP without scaling compute

Since the MLP holds most of the parameters, the main way to grow models without growing per-token compute is to make it **sparse**: replace one MLP with N "expert" MLPs and a small **router** that sends each token to its top-k experts (`moe.py` in the repo).

- Parameters grow ×N, FLOPs per token only ×k (e.g. k = 2 of N = 64).
- **Decode becomes trickier:** a single token reads only k experts' weights, but a batch of tokens tends to touch *all* experts, so batching helps less than for dense models.
- **Distribution:** expert parallelism puts different experts on different GPUs and moves tokens with **all-to-all** communication (`attention_parallelism_and_optimality.md` §3). Load balancing (keeping the router from overloading a few experts) becomes a training-time concern, usually handled with an auxiliary loss.

## C7. Activation sparsity: ReLU vs SiLU

With ReLU, many hidden units are **exactly 0** for a given token, and the matching columns of `W_down` contribute nothing and can be skipped. Systems like Deja Vu and PowerInfer predict which units will be active and load only those weights, a big decode win on memory-bound hardware. With SiLU, values are small but **not exactly zero**, so skipping them is an approximation. Some work fine-tunes SiLU models back to ReLU ("ReLUfication") to recover exploitable sparsity. A quality/speed trade-off, and an active research area.

## C8. Training memory: the MLP's intermediates dominate

For backpropagation, the forward pass keeps `W_gate x`, `W_up x` and their product, each `tokens × I` (I ≈ 3E). Per layer that's about 9× the size of the block's input. For long sequences and large batches, these MLP activations are the biggest memory consumer in training. Standard fixes: **activation checkpointing** (discard them and recompute the MLP during the backward pass: about 33% more compute for far less memory), and the sequence parallelism from A8, which divides the stored activations by the number of GPUs.

---

# Summary

| question | short answer |
|---|---|
| Your RMSNorm vs fused? | 2.49 vs 0.39 ms (6.3×): ~6 kernels vs 1. Compile gets 1.65 ms; the reduction blocks full fusion. |
| Why float32 statistics? | `x²` overflows float16 for \|x\| > 256 (outlier features are that big); bf16 sums lose precision. |
| Why cast before the weight? | Matches MLX's fused kernel bit for bit. The rounding order is part of the spec. |
| RMSNorm vs LayerNorm? | Drops mean-centring and bias; keeps scale invariance, the part that matters. Real speed gain is modest (both memory-bound). |
| Fused add + norm? | Saves a full pass and a launch, before every attention block and MLP. Engines hand-write it. |
| Fold the norm weight? | `W diag(w)` offline, for the norms before linear layers. Not for q/k norms (RoPE doesn't commute). |
| Norm + tensor parallelism? | Replicated → redundant. Sequence parallelism splits it along tokens at the same communication cost. |
| Your stable SiLU? | Needed in float16 (the simple form gives 0 at x = −12). Uncompiled it's 4× slower than `x·σ(x)`; compiled it's the fastest (1.05 ms, near the bandwidth floor). |
| MLP share of the work? | ~78% of matmul FLOPs/params at short context; attention overtakes beyond S ≈ 4.5E. |
| Why I ≈ 8E/3? | Three matrices with the same parameter count as the classic 4E FFN. |
| Your MLP vs optimised? | Prefill 75.6 → 44.7 ms (fused gate+up, compiled SwiGLU). Decode: no change, it's a 300 MB weight read at 114 GB/s. |
| What speeds decode? | Fewer weight bytes (int4/int8), more tokens per byte (batching, speculative decoding). |
| MLP + tensor parallelism? | Split along I (element-wise gate, no communication), one all-reduce. Shard fused gate/up per component. |
| Scaling the MLP further? | MoE: ×N parameters for ×k compute; expert parallelism with all-to-all. |
