# Week 2 Day 3 notes: the decode matvec (one SIMD group splits each dot product)

Written after Week 2 Day 3 (the `quantized_matvec_x4_fast_w4a16_g128` kernel, its `eval_gpu` branch, `quantized_matvec_custom`, the `quantized-matvec` checkpoint), December 2026.
Companions: `week2_day2_notes_packed_weights.md` (the packed format, indexing basics §3, the improved Day 2 kernel §10, which is today's control), `week2_day1_notes_kvcache.md` (roofline and benchmark method).

**Setup for every measurement here:** MacBook Pro (Mac18,1), Apple M6, 12 GPU cores, 16 GB, macOS 27.3.1, Xcode 27.3, Python 3.14.10, MLX 0.32.4, mlx-lm 0.32.2. Model `qwen3-0.6b` (`Qwen/Qwen3-0.6B-MLX-4bit`), batch 1, greedy decoding.

**How these notes are organised.** Part A (§2–§5) is about *understanding* the kernel. It is built around the questions that actually came up while correcting the first attempt, written as problems: the tempting answer, why it fails, the right picture with numbers, and a check question (answers at the end of each problem). Part B (§6–§8) is the results and the tuning sweep. Part C (§9–§11) is improvements, scalability Q&A, and remaining items.

---

## 1. What was built

| piece | file | what it does |
|---|---|---|
| `quantized_matvec_x4_fast_w4a16_g128` | `quantized_matmul.metal` | one SIMD group computes **4 outputs**; its 32 lanes split the length-N dot product (16 inputs per lane per step), keep partial sums, and `simd_sum` adds them; lane 0 writes |
| matvec branch in `QuantizedMatmul::eval_gpu` | `quantized_matmul.cpp` | `use_simdgroup_ && M <= 8` → load the matvec kernel and dispatch `M × ceil(K/8)` threadgroups of 64 threads; otherwise Day 2's kernel and grid. The buffer bindings are shared (both kernels take buffers 0–7) |
| `quantized_matvec_custom` | `quantize.py` | counts rows with `math.prod(a.shape[:-1])`, raises `ValueError` above 8, calls `quantized_matmul(..., use_simdgroup=True)` |
| `quantized_linear` routing | `quantize.py` | `rows <= 8 and w.use_simdgroup_matvec` → `quantized_matvec_custom`; otherwise Day 2's `quantized_matmul` |
| `quantized-matvec` checkpoint | `qwen3_week2.py` | nothing new to write: Day 2's `load()` already passed `use_simdgroup_matvec=features.simdgroup_matvec`, which is false for `packed-weights` (the fair control) and true from `quantized-matvec` on |

The `quantized-matvec` model generates the same 16 greedy tokens as before: *"A large language model (LLM) is a type of artificial intelligence (AI"*.

---

# Part A: understanding the kernel

## 2. The idea in one picture

**Day 2 (one thread per output).** For decode (M = 1), output `k` is a dot product of length N, and one thread walks it alone:

```
thread k:   out[k] = Σ_{n=0}^{N-1} a[n] · W[k, n]          (N = 1024 → 1024 multiply-adds, 128 word loads, one thread)
```

The 32 threads of a SIMD group are 32 *different* outputs, so in one load instruction they read 32 words from 32 different rows, N/8 words (512 bytes at N = 1024) apart. That is the uncoalesced pattern from Day 2 §3.9 and §10.4.

**Day 3 (one SIMD group per 4 outputs).** The same dot product is cut into 32 pieces, one per lane, and the pieces are added at the end:

```
lane L:      partial_L[k] = Σ over the inputs lane L owns of  a[n] · W[k, n]
SIMD group:  out[k] = simd_sum(partial_L[k])   = Σ_{L=0}^{31} partial_L[k]
```

Now in one load instruction the 32 lanes read 32 *neighbouring* pieces of the **same** row: one contiguous block. On top of that, each SIMD group does this for 4 rows at once and reuses the activations it loaded for all 4.

The three levels and who owns what:

| level | how many | what it owns | index in the kernel |
|---|---|---|---|
| grid | `M × ceil(K/8)` threadgroups | everything | — |
| threadgroup (64 threads) | 1 per (row m, tile of 8 outputs) | one activation row, 8 consecutive outputs | `group_id.x = m`, `group_id.y = tile` |
| SIMD group (32 lanes) | 2 per threadgroup | 4 of those 8 outputs | `simdgroup` ∈ {0, 1} |
| lane | 32 per SIMD group | a slice of **N** (16 inputs per step) for all 4 outputs | `lane` ∈ {0..31} |

Notice what the lane does **not** own: an output. That's the single most important fact in this kernel (Problem 2).

---

## 3. Problems built from the questions that came up

### Problem 1. What type are `simdgroup` and `lane`, and what names can the kernel read?

**Tempting answer:** `uint2 simdgroup [[simdgroup_index_in_threadgroup]]`, like `uint2 group_id`, and then read `simdgroup_index_in_threadgroup.x` in the body.

**Why it fails.**
- Threadgroups and threads *within a threadgroup* can be laid out in 2-D or 3-D (you chose that shape in the dispatch), so those attributes come as `uint2`/`uint3`. **SIMD groups and lanes are always numbered in 1-D.** Metal takes the threadgroup's threads in linear order (`x + y·size_x + …`, Day 2 §3.5), puts threads 0–31 in SIMD group 0, threads 32–63 in SIMD group 1, and so on. Inside a SIMD group, the lane is the position 0–31. One number each → `uint`.
- `[[simdgroup_index_in_threadgroup]]` is an **attribute**: a label telling Metal what to put into the parameter. The **variable** is the name you wrote before it (`simdgroup`). The body can only use the variable. `simdgroups_per_threadgroup` is also an attribute (`[[simdgroups_per_threadgroup]]`), and you'd have to declare a parameter for it before using it. The kernel uses a `const int simdgroups_per_threadgroup = 2;` instead, because the dispatch fixes it.

**The right picture** for a 64-thread threadgroup:

```
thread_position_in_threadgroup :  0  1 ... 31 | 32 33 ... 63
simdgroup (simdgroup_index...)  :  0  0 ...  0 |  1  1 ...  1
lane (thread_index_in_simdgroup):  0  1 ... 31 |  0  1 ... 31
```

**Check 1.** If the dispatch used threadgroups of shape `(32, 2, 1)` instead of `(64, 1, 1)`, would `simdgroup` and `lane` change for the thread at position `(5, 1)`?
<details><summary>Answer</summary>Linear index = 5 + 1·32 = 37 → simdgroup 1, lane 5. Same as thread 37 of a (64, 1, 1) threadgroup. The SIMD numbering only depends on the linear index.</details>

---

### Problem 2. Why must all 32 lanes work on the same outputs?

**Tempting answer:** extend Day 2's mapping and fold the lane in: `m = (group·simdgroups + simdgroup)·32 + lane`, so each lane gets its own row or output, as on Day 2.

**Why it fails.** `simd_sum(x)` returns, to every lane, **the sum of `x` over the lanes of the SIMD group**. That sum only means something if every lane's `x` is a piece of **the same** quantity. If lane 0 holds a partial of `out[0]` and lane 1 a partial of `out[1]`, their sum is garbage: it's neither output. So the lanes must share outputs and differ in *which inputs* they cover.

A toy with 4 lanes and N = 8, one output:

```
inputs:            n = 0 1 | 2 3 | 4 5 | 6 7
lane:                  0   |  1  |  2  |  3
partial_L      =  a0w0+a1w1 | a2w2+a3w3 | a4w4+a5w5 | a6w6+a7w7
simd_sum       =  a0w0 + a1w1 + ... + a7w7  = out    (every lane receives it; lane 0 writes it)
```

So in the kernel:
- `m = group_id.x` (one activation row per threadgroup),
- `k_out = (group_id.y · 2 + simdgroup) · 4` (the first of this SIMD group's 4 outputs),
- and `lane` appears **only** in the N slice: `n = lane · 16`.

**Check 2.** In the 4-lane toy, what does `simd_sum` give if lanes 0–1 computed partials of output 0 and lanes 2–3 partials of output 1?
<details><summary>Answer</summary>(partial of out0 over n=0..3) + (partial of out1 over n=4..7): half of each output, mixed. Neither output is correct, and nothing in the hardware warns you.</details>

---

### Problem 3. Where does `M × ceil(K/8)` come from, and which threads own output k?

It's in the book ([week2-03-decode-matvec.md](../tiny-llm/book/src/week2-03-decode-matvec.md), Task 1: *"Two SIMD groups per threadgroup gives eight outputs per threadgroup. For M rows and K outputs, the grid has M × ceil(K/8) threadgroups of 64 threads each"*). It follows from three choices:

```
outputs per SIMD group      = 4
SIMD groups per threadgroup = 2       → 64 threads
outputs per threadgroup     = 4 × 2 = 8
threadgroups along K        = ceil(K / 8)          (round up: a partial last tile still needs a threadgroup)
threadgroups along M        = M                    (one activation row each)
```

**Going backwards** (from output k to the threads that compute it): `tile = k / 8`, `simdgroup = (k % 8) / 4`, `r = k % 4`.

| K | grid (x × y) | threadgroups | note |
|---:|---|---:|---|
| 5 | 1 × 1 | 1 | SIMD group 0: rows 0–3; SIMD group 1: row 4 real, rows 5–7 don't exist |
| 65 | 1 × 9 | 9 | last tile: only row 64 real |
| 1024 (k_proj) | 1 × 128 | 128 | |
| 151,936 (head) | 1 × 18,992 | 18,992 | |

Example: output k = 13 → tile 1 (threadgroup `group_id.y = 1`), `(13 % 8)/4 = 1` → SIMD group 1, `r = 13 % 4 = 1` → that SIMD group's `acc[1]`. Check: `k_out = (1·2 + 1)·4 = 12`, and `12 + r = 13` ✓.

**Check 3.** With K = 1024 and M = 1, how many SIMD groups run in total, and how many of the 12 GPU cores can that keep busy?
<details><summary>Answer</summary>128 threadgroups × 2 = 256 SIMD groups, so about 21 per core. Plenty to spread across all 12 cores and hide memory latency. Compare Day 2's first version, which put the whole projection in one threadgroup on one core.</details>

---

### Problem 4. How much of N does one lane own? (`(M/32)·4`, `(N/32)·4`, `N/32`, or 16?)

**Tempting answer 1: `(M/32)·4`.** The slice runs along the **dot product**, which has length **N**. M is the number of activation rows. In decode M = 1, so `(1/32)·4 = 0` in integer division, and every lane would own nothing.

**Tempting answer 2: `(N/32)·4`.** The `·4` comes from "4 outputs". But the 4 outputs **reuse the same inputs**: lane L dots the same activations with 4 different weight rows. More outputs means more *weights* per lane, never more *inputs*. The number of inputs a lane covers doesn't depend on the number of outputs at all (Problem 7).

**Tempting answer 3: a contiguous chunk of `N/32` per lane.** That's correct as maths (32 chunks still tile the row), but it fails on this format and on memory:

| N | N/32 | problem |
|---:|---:|---|
| 1024 | 32 | works (4 words, inside one group of 128) |
| 384 (a test shape) | 12 | 12 isn't a multiple of 8: lane 0 gets 1.5 words, so lanes 0 and 1 both need word 1 |
| 2560 (Qwen3-4B hidden) | 80 | lane 1 covers inputs 80–159 and crosses the group boundary at 128: two scales, two biases |
| 3072 (down_proj input) | 96 | lane 1 covers 96–191, crosses 128 |

And coalescing: with contiguous chunks, at step t lane L reads word `L·(N/256) + t`, so neighbouring lanes are N/256 words apart (10 words = 40 bytes at N = 2560). The 32 lanes' reads spread over ~1.3 KB instead of one block.

**The answer: a fixed 16 inputs per lane per step, interleaved.** Lane L's first slice starts at `L·16`. The SIMD group as a whole covers 32·16 = 512 inputs per step, so every lane then jumps by 512:

```
for (n = lane·16;  n < N;  n += 512) { ...this lane's 16 inputs: n .. n+15... }
```

**Check 4.** For N = 3072, how many loop steps does each lane take, and is the last step complete for every lane?
<details><summary>Answer</summary>3072 / 512 = 6 steps exactly; every lane does 6 full steps. (N = 2560 → 5 steps; N = 384 → lanes 0–23 do 1 step and lanes 24–31 do none.)</details>

---

### Problem 5. Why does lane i start at `i·16`, and why 16?

**Where 16 comes from.** It's a choice, the book's reference schedule: *"each lane loads two adjacent packed words of a row, which is 16 activations"*. 2 words × 8 codes = 16. Two rules decide which sizes are even possible:

1. **A whole number of weight words** (a multiple of 8), because a `uint32` word is loaded as one unit. Splitting its 8 codes between two lanes means both lanes load it.
2. **It must divide 128**, so a slice never crosses a quantization group, and one scale and one bias per row cover it.

That leaves 8, 16, 32, 64, 128:

| per lane | words | steps at N = 1024 | lanes with work at N = 256 | register cost |
|---:|---:|---:|---:|---|
| 8 | 1 | 4 | 32 / 32 | smallest |
| **16** | **2** | **2** | **16 / 32** | **16 floats of activations + 4 accumulators** |
| 32 | 4 | 1 | 8 / 32 | 32 floats |
| 64 | 8 | 1 (half the lanes idle) | 4 / 32 | 64 floats |

**Why `i·16`.** If each lane's slice is 16 long and the slices sit side by side, lane i's slice starts after i slices: at `i·16`. For N = 1024 (128 words per row):

| step | lane | inputs | words of the row | group `n/128` |
|---|---:|---|---|---:|
| 1 (n = lane·16) | 0 | 0–15 | 0, 1 | 0 |
| | 1 | 16–31 | 2, 3 | 0 |
| | 7 | 112–127 | 14, 15 | 0 |
| | 8 | 128–143 | 16, 17 | 1 |
| | 31 | 496–511 | 62, 63 | 3 |
| 2 (n += 512) | 0 | 512–527 | 64, 65 | 4 |
| | 31 | 1008–1023 | 126, 127 | 7 |

In step 1 the 32 lanes read words 0–63 of the row: **one contiguous 256-byte block per load instruction** (each lane takes 8 bytes). That's the coalescing Day 3 is for. Your original comment "`+32` to ensure contiguous reads" had the right goal; the missing piece was putting **`lane` in the address**.

**Check 5.** At N = 1024, which lane reads word 37 of a row, at which step, and with which group's scale?
<details><summary>Answer</summary>Word 37 = inputs 296–303. Step 1 (since 296 < 512), lane = 296 / 16 = 18 (its slice is 288–303, words 36–37), group 296 / 128 = 2.</details>

---

### Problem 6. "Group" means three different things here

| word | meaning | size |
|---|---|---|
| **quantization group** | 128 consecutive inputs of one weight row that share a scale and a bias | 128 inputs = **16 words** |
| **SIMD group** | 32 lanes that run in lockstep and can `simd_sum` | 32 threads |
| **threadgroup** | threads that run on one core and can share threadgroup memory | 64 threads here = 2 SIMD groups |

Your kernel's `words_per_group = 16` was correct: it's words per **quantization** group (128 / 8). The 64 you were thinking of is a different, also real, number: words per **SIMD-group step** (32 lanes × 2 words). All the "per" quantities in one place:

| quantity | value | formula |
|---|---:|---|
| codes per word | 8 | 32 bits / 4 |
| words per quantization group | 16 | 128 / 8 |
| words per lane per step | 2 | the choice in Problem 5 |
| inputs per lane per step | 16 | 2 × 8 |
| words per SIMD-group step (one row) | 64 | 32 × 2 |
| inputs per SIMD-group step | 512 | 32 × 16 |
| quantization groups per SIMD-group step | 4 | 512 / 128 |
| lanes per quantization group | 8 | 128 / 16 |

The old loop `for (w = 0; w < words_per_group; w += 32)` runs once (only w = 0 is below 16). Even with 64 there, it would run for w = 0 and 32 with `b[b_loc]` the same for all lanes: every lane would compute the same thing. And because one step covers 4 quantization groups, the "outer loop per group, inner loop per word" shape can't fit. Each lane computes its own group per step instead: `g = n / 128` (lanes 0–7 → 0, 8–15 → 1, 16–23 → 2, 24–31 → 3, then +4 every step).

**Check 6.** Why is it safe to load just one scale and one bias per row per lane per step?
<details><summary>Answer</summary>A lane's 16 inputs start at a multiple of 16, and 16 divides 128, so they never cross a multiple of 128: all 16 are in group n/128.</details>

---

### Problem 7. Weights are packed, activations are not ("there can only be 4 in 2 words")

**The worry:** two 32-bit words of bf16 hold only 4 activations, so how can a lane have 16?

**The resolution:** "2 words" always means 2 **weight** words of `b`. Activations aren't packed and aren't read as words: `a` is a `bfloat16_t*`, and `a[i]` is input i (2 bytes). The lane's slice is *defined* by its weights, and then it needs one activation per weight:

| operand | type | what a lane reads per step | bytes |
|---|---|---|---:|
| weights, **per output row** | `uint32_t*` (8 codes per element) | 2 elements | 8 → 16 weights |
| activations, **shared** | `bfloat16_t*` (1 value per element) | 16 elements | 32 → 16 activations |

Measured in 32-bit words, the activations are 8 words' worth of memory, 4× the weights for the same 16 inputs, which is just 16 bits vs 4 bits.

**The indexing**, one term at a time:

```
a[  m·N        +  n                 +  w·8 + j  ]
    row m         this lane's slice    input 0..15 inside the slice
                  start (lane·16 + 512·step)
```

It's written as `w·8 + j` (instead of a flat p = 0..15) so it lines up with the weights: input `w·8 + j` of the slice multiplies **code j of weight word w** of the slice. Example: N = 1024, m = 0, lane 1, step 1 (n = 16), w = 1, j = 3 → `a[0 + 16 + 8 + 3] = a[27]` → `a_lane[11]`. It meets code 3 of word 3 in each of the 4 weight rows.

**Check 7.** At m = 2 (an M = 8 decode batch), N = 1024, lane 5, step 2, w = 0, j = 6: which element of `a`?
<details><summary>Answer</summary>n = 5·16 + 512 = 592; index = 2·1024 + 592 + 0 + 6 = 2646.</details>

---

### Problem 8. Why 16 activations and not 4 × 4, and why load them separately from the weights?

**The worry:** "the 16 activations are for all 4 rows, hence 16 of them?"

**Not quite.** The 16 comes from the **slice** (16 input positions), not the rows. It would still be 16 with 1 output per SIMD group, or 8. What the 4 rows change is how many times those 16 are *used*:

```
activations a[16..31]            ← 16 values, loaded ONCE per step
                × each row's own weights:
row k_out     words 2,3 of row k_out   → 16 weights → partial for out[k_out]
row k_out+1   words 2,3 of row k_out+1 → 16 weights → partial for out[k_out+1]
row k_out+2   ...
row k_out+3   ...
```

Loads per lane per step: 16 activations (once) + 4 × (2 words + 1 scale + 1 bias).

So the kernel has **two stages per step**:
1. **Shared stage:** gather what all 4 rows have in common, the 16 activations, plus Σa for the bias term, into registers.
2. **Per-row stage:** for each of the 4 rows, load that row's 2 words, scale and bias, and multiply-accumulate against the registers.

Multiplying by a weight during stage 1 would tie the activations to one row, and the other 3 rows would have to reload them. Without the "×4" design, 4 separate SIMD groups would each load the same 16 activations: 4× the activation traffic for the same outputs. (The activation row is small and cached, so this is mostly instructions and L1 traffic, not DRAM. Still, Problem 9 shows the shared stage also absorbs the arithmetic.)

**Check 8.** With 8 outputs per SIMD group, how many activation loads and weight-word loads per lane per step?
<details><summary>Answer</summary>Still 16 activations; 8 × 2 = 16 weight words (plus 8 scales and 8 biases). More reuse of the activations, more registers for the accumulators.</details>

---

### Problem 9. The two inner-loop tricks, and the three C++ traps they hide

**Trick 1: bias once per group.** For one row and one group:

```
Σ_n a_n · (q_n · s + b)  =  s · Σ_n a_n·q_n  +  b · Σ_n a_n
```

So a lane keeps `acc_q = Σ a·q` (per row) and `acc_sum = Σ a` (shared, so it goes in stage 1) and does `acc[r] += s·acc_q + b·acc_sum` once per slice. That identity was right in the first attempt.

**Trick 2: skip the shift.** Masking without shifting, `packed & (0xF << 4j)`, gives `q · 16^j` instead of q. Divide the matching activation by `16^j` and the factor cancels: `(a / 16^j) · (q · 16^j) = a · q`. The factor depends only on `j` (the code's position in its word), **not on the row**, so the division goes into the shared stage: done once per lane per step, used by all 4 rows. That's why the trick changes the *activations* rather than shifting the *weights*: shifting would repeat for every row's words.

**Trap 1: `16^j` is XOR, not a power.** In C, C++ and Metal, `^` is bitwise XOR: `16^1 = 17`, `16^2 = 18`, `16^7 = 23`. Every activation would have been divided by roughly 16–23 instead of 1, 16, 256, …, 2^28. Use `1u << (4·j)`, since 16^j = 2^(4j). Python has the same trap (`16^2 == 18`; the power is `16**2`).

**Trap 2: `0xF << 28` overflows a signed int.** `0xF` is an `int`. Shifting it by 28 gives 0xF0000000, which doesn't fit in a signed 32-bit int: that's undefined behaviour in C++. Write `0xFu`.

**Trap 3: do the arithmetic in float.** `a[...]` is bf16. Convert first, `float(a[...])`, so the division and accumulation happen in float32.

**Why the full-word version is exact in float32.** The kernel uses full 32-bit words (8 codes, factors up to 2^28), where the book uses 16-bit half-words (4 codes, factors up to 4096).
- Dividing by a power of 2 only changes the exponent, so `a / 2^(4j)` is exact (barring a subnormal result for an absurdly small activation, which contributes ~0 anyway).
- `q · 2^(4j)` has only 4 significant bits, so `float(packed & mask)` is exact even at 15 · 2^28.

The book's half-words keep every factor ≤ 4096, which also fits in **half** precision. That matters if you ever do this arithmetic in `half`.

**Check 9.** What is `float(0x7620u & 0x0F00u)`, and which activation factor cancels it?
<details><summary>Answer</summary>0x0600 = 1536 = 6 · 256, so q = 6 for code 2. The activation is pre-divided by 16² = 256.</details>

---

### Problem 10. Partial tiles, early returns and `simd_sum`

Three places where a thread might want to leave:

1. **`if (m >= M) return;`** at the top. `m = group_id.x` is the same for all 64 threads of a threadgroup, so a whole threadgroup leaves together. With the grid exactly M wide it never fires; it's a guard.
2. **The last tile (`if (k >= K) break;`).** With K = 5 there's one threadgroup. SIMD group 0 has rows 0–3; SIMD group 1 has `k_out = 4`, so row 4 is real and rows 5–7 are skipped. `k` depends only on `simdgroup` and `r`, so **all 32 lanes of a SIMD group make the same decision**. They break together, and all of them still reach the final `simd_sum` loop, where the `k_out + r < K` check stops writes for rows that don't exist.
3. **Lanes with no inputs.** At N = 384, lanes 24–31 start at n ≥ 384, so they run zero loop steps. They keep `acc = 0`, which adds nothing to `simd_sum`.

**Precisely what `simd_sum` requires.** The Metal spec defines `simd_sum` as the sum over the **active** lanes of the SIMD group, returned to every active lane. A lane that has returned is inactive and contributes nothing. So unlike `threadgroup_barrier` (where a missing thread is undefined behaviour and can hang), an early per-lane return doesn't deadlock `simd_sum`. It silently drops that lane's partial sum. The rule that keeps this kernel correct is:

> every lane holding part of an output must still be active at the `simd_sum`, and all the lanes there must hold parts of the **same** outputs.

The first attempt's comment (*"We cannot do an early return on basis of columns … simd_sum will not work correctly otherwise"*) captured the right worry. The reason it's wrong is "lost partial sums", not "hang".

**Check 10.** Would `if (lane * 16 >= N) return;` at the top of the kernel be correct?
<details><summary>Answer</summary>Yes, in this kernel. Those lanes would contribute 0 anyway, and the remaining lanes still hold partials of the same 4 outputs. It saves nothing, though (those lanes run zero loop steps already), and it makes the code easier to break later, for example if someone moves work before the return.</details>

---

### Problem 11. The Python side (Task 2)

| line | problem | fix |
|---|---|---|
| `mx.prod(a.shape[:-1])` | `mx.prod` takes an `mx.array`; `a.shape[:-1]` is a tuple of ints → `TypeError` | `math.prod(a.shape[:-1])` (and `math.prod(()) == 1` for a 1-D input) |
| `mx.prod(x[:-1])` | `x[:-1]` slices the **data** (drops the last entry of axis 0), and `mx.prod` multiplies activation **values** | `math.prod(x.shape[:-1])` |
| `assert rows <= 8` | `python -O` strips asserts, and too many rows is bad *input*, not a "can't happen" bug | `raise ValueError(...)` |
| `w.use_simdgroup_matmul` | that's Day 4's prefill flag | `w.use_simdgroup_matvec` |
| result not assigned, `pass` | `y` undefined at `y + bias` | `y = quantized_matvec_custom(...)` |
| `use_simdgroup=True` passed to `quantized_matvec_custom` | it has no such parameter → `TypeError`; it sets the flag itself | drop the argument |

**Check 11.** For `x` of shape (1, 1, 1024) (batch 1, one decode token), what are `math.prod(x.shape[:-1])` and `x[:-1].shape`?
<details><summary>Answer</summary>1, and (0, 1, 1024): slicing off the last element of axis 0, which has size 1, leaves an empty array. Its product is 1 (the empty product), so decode would have taken the matvec branch by accident. But for a 128-token prefill, x[:-1] has shape (0, 128, 1024), whose product is also 1, so prefill would have been sent to the matvec too, where the row check raises. The bug would have shown up as a crash in prefill, far from its cause.</details>

---

## 4. One lane's life, end to end

Take K = 5, N = 1024, M = 1. Grid 1 × 1, so one threadgroup. Follow **thread 41 → SIMD group 1, lane 9**.

| step | what happens | values |
|---|---|---|
| setup | `m = 0`, `k_out = (0·2 + 1)·4 = 4`, `acc[0..3] = 0` | owns rows 4, 5, 6, 7 (only row 4 is real) |
| step 1, shared | `n = 9·16 = 144`; load `a[144..159]` into `a_lane`, divide by 16^j, `acc_sum = Σ a[144..159]` | |
| step 1, group | `g = 144 / 128 = 1` | |
| step 1, r = 0 (row 4) | `b_loc = 4·128 + 144/8 = 530` → words 530, 531; `sb_loc = 4·8 + 1 = 33`; `acc[0] += s·acc_q + b·acc_sum` | |
| step 1, r = 1 | `k = 5 ≥ K` → break (all 32 lanes of SIMD group 1 break here) | |
| step 2, shared | `n = 144 + 512 = 656`; load `a[656..671]` | |
| step 2, group | `g = 5` | |
| step 2, r = 0 | words `4·128 + 82 = 594, 595`; `sb_loc = 37` | |
| step 3 | `n = 1168 ≥ 1024` → loop ends | |
| reduce | `simd_sum(acc[0])` = all 32 lanes' partials of out[4]; `simd_sum(acc[1..3]) = 0` | every lane gets the totals |
| write | lane 0 only: `out[0·5 + 4] = bf16(total)`; r = 1..3 fail `k_out + r < K` | |

Meanwhile SIMD group 0 (threads 0–31) does the same for rows 0–3, with no breaks.

---

## 5. How the launch matches the kernel (`eval_gpu`)

```cpp
const bool use_matvec = use_simdgroup_ && M <= 8;
auto kernel = d.get_kernel(use_matvec ? "quantized_matvec_x4_fast_w4a16_g128"
                                      : "quantized_matmul_vanilla_w4a16_g128", library);
// same set_input_array / set_output_array / set_bytes for buffers 0..7
if (use_matvec)
    dispatch_threadgroups(MTL::Size(M, ceil(K/8), 1), MTL::Size(64, 1, 1));
else
    // Day 2's (ceil(M/x), ceil(K/y)) grid of (x, y) threadgroups
```

| kernel expects | launch provides |
|---|---|
| `group_id.x` is the row m, `< M` | grid x = M |
| `group_id.y` is an 8-output tile | grid y = ceil(K/8) |
| `simdgroup ∈ {0,1}`, `lane ∈ 0..31` | 64 threads per threadgroup in x; Metal splits them into 2 SIMD groups |
| `simdgroups_per_threadgroup = 2`, `outputs_per_simdgroup = 4` | constants that must agree with 64 threads and 8 outputs per threadgroup: change one side, change the other (the sweep in §8 does exactly that) |

**How to confirm the branch really runs.** The `task_1` test only compares values, so it would pass even if the Day 2 kernel ran. The book suggests a temporary `throw`. Here it was confirmed by timing instead: different code, different time (§6.4).

---

# Part B: results

## 6. Measurements

### 6.1 Route check (does the model really use the kernel?)

Counting calls with wrappers around `quantized_matvec_custom` and `quantized_matmul` (9-token prompt, then 2 decode steps):

| checkpoint | phase | rows | path (calls per forward) |
|---|---|---:|---|
| `packed-weights` | prefill | 9 | `quantized_matmul`, `use_simdgroup=False` × 197 |
| `packed-weights` | decode | 1 | `quantized_matmul`, `use_simdgroup=False` × 197 |
| `quantized-matvec` | prefill | 9 | `quantized_matmul`, `use_simdgroup=False` × 197 (> 8 rows → Day 2 kernel) |
| `quantized-matvec` | decode | 1 | `quantized_matvec_custom` → `quantized_matmul(use_simdgroup=True)` × 197 → matvec |

197 = 28 layers × 7 projections + the head. `packed-weights` stays a clean control.

### 6.2 Benchmark (`week2-day3-matvec.json`)

`--input-len 128 --output-len 129 --warmup 2 --repeats 2 --prefill-logits last`, fresh processes, order alternated (packed → matvec → MLX, then MLX → matvec → packed).

| checkpoint | sample 1 / 2: prefill tok/s | median | sample 1 / 2: decode tok/s | median | peak MLX MiB |
|---|---|---:|---|---:|---:|
| 2.2 `packed-weights` (Day 3's control) | 1295.63 / 1299.44 | 1297.54 | 127.05 / 124.36 | 125.71 | 973.04 |
| 2.3 **`quantized-matvec`** | 1297.81 / 1293.06 | 1295.44 | 133.08 / 138.21 | **135.65** | 973.03 |
| MLX | 5273.12 / 5158.00 | 5215.56 | 264.06 / 268.09 | 266.08 | 586.84 |

| | packed | **matvec** | MLX |
|---|---:|---:|---:|
| time per decode token | 7.96 ms | **7.37 ms** (−0.58 ms, −7.3%) | 3.76 ms |
| decode vs control | — | **+7.9%** | |
| implied weight read rate (0.317 GB per step) | 39.8 GB/s | **43.0 GB/s** | 84.3 GB/s |
| prefill vs control | — | −0.2% (noise: same kernel) | |
| roofline for the weights alone (0.317 GB at ~137 GB/s) | 2.31 ms | 2.31 ms | 2.31 ms |

### 6.3 Profiler replays

**Decode** (`week2-day3-attribution.json`, 128 cached tokens):

| group | `packed-weights` | **`quantized-matvec`** | change |
|---|---:|---:|---:|
| projections | 3,648.0 µs (41.5%) | **3,128.6 µs (37.5%)** | **−519 µs (−14.2%)** |
| normalization, position and activation | 4,184.5 µs (47.6%) | 4,248.8 µs (**50.9%**) | noise |
| attention | 694.1 µs | 694.6 µs | — |
| KV cache update | 264.0 µs | 275.6 µs | noise |
| replay total | 8,790.6 µs | 8,347.6 µs | −5.0% |

**Prefill** (`week2-day3-prefill.json`, `quantized-matvec`, 128 tokens):

| group | µs | share |
|---|---:|---:|
| projections | 91,711.5 | **85.3%** |
| normalization, position and activation | 11,490.3 | 10.7% |
| attention | 3,808.1 | 3.5% |
| KV cache update | 557.0 | 0.5% |

Projections lead the prefill by far, because 128 rows still go to the one-thread-per-output kernel, which unpacks every weight once per row (Day 2 notes, "why 128 times"). **That's Day 4's starting point**, as the book predicted.

### 6.4 The kernel by itself

Two measurement traps first. (1) Independent calls in one `mx.eval` **overlap** on the GPU, so for small shapes "time per call" is meaningless: two runs of the same small shape gave 22.8 and 29.1 µs. (2) One call per eval is dominated by ~100 µs of eval overhead. So the measurements below are either **large shapes** (GPU-bound, where overlap doesn't matter) or a **dependent chain** (`x = qmm(x)` 200 times, which can't overlap and is what the model sees layer to layer). Best of 7, two runs each:

| shape (M = 1) | Day 2 kernel | **matvec** | MLX `quantized_matmul` |
|---|---:|---:|---:|
| 4096 → 16384 (32 MiB packed) | 337–354 µs (~103 GB/s) | **259–264 µs (~136 GB/s)** | 231–250 µs (~148 GB/s) |
| head 1024 → 151,936 (82.7 MB) | 732–767 µs (~110 GB/s) | **599–632 µs (~134 GB/s)** | 571–610 µs (~140 GB/s) |
| chained 1024 → 1024, per call | 7.46 µs | **4.29 µs** | 3.90 µs |
| bytes of one 1024×1024 at 130 GB/s | 4.29 µs | 4.29 µs | 4.29 µs |

**The matvec runs at the memory bandwidth limit** (~137 GB/s measured with `mx.sum` on Day 1) on every shape, including the small chained one: 4.29 µs per call is exactly the time to read its 557 KB at 130 GB/s. The kernel itself has no slack left for decode.

**At M = 1 the matvec matches MLX's own kernel** on large shapes (259–264 vs 231–250 µs; the run-to-run spread is ±5%). MLX is ~9% quicker per call on the small chained shape (3.90 vs 4.29 µs), probably lower fixed cost per launch, not faster reading.

**Across M = 1..8** (4096 → 16384, µs per call, best of 7, two runs):

| M | Day 2 kernel | matvec | MLX | matvec ÷ (matvec at M = 1) |
|---:|---:|---:|---:|---:|
| 1 | 314–326 | **253–260** | 254–261 | 1.0× |
| 2 | 325–328 | **251–256** | 258–267 | 1.0× |
| 4 | 403–408 | 376–378 | **252–264** | 1.5× |
| 8 | 793–804 | 749–751 | **461–468** | 2.9× |

At M = 2 the second row's weight reads come out of cache, so they're free. From M = 4 they don't, and the matvec time grows with M because **each row's threadgroups read the whole weight matrix again** (grid x = M). MLX stays flat to M = 4. See Q2.

---

## 7. The book's three questions, and why +8% and not more

1. **Did the projections group fall?** Yes, by 14% in the replay (3.65 → 3.13 ms).
2. **Did the request get faster?** Yes, decode is +7.9% (7.96 → 7.37 ms per token). The replay predicted −0.52 ms and the request saved −0.58 ms, so they agree.
3. **Does the model call the new path?** Yes (§6.1): all 197 decode projections go to the matvec, and prefill stays on the simple kernel.

**Why a kernel that's 1.3–1.7× faster moves the request only 8%.** Amdahl's law, plus how much the kernel had left to fix:

- **Projections were only ~40% of a decode step.** Cutting 40% by a seventh cuts the whole step by ~6–7%. The other 60% (normalization, RoPE, activation, attention, the KV cache, sampling, Python) didn't change.
- **Day 2's improved kernel was already decent on decode.** At ~103–110 GB/s on large shapes, it was about 75–80% of the bandwidth limit. Day 3 takes it to ~98%. The book's older number (projections −69%, decode 24 → 59 tok/s) was measured against a much slower one-thread-per-output kernel and on Qwen3-4B, whose matrices are ~6× larger, so projections were a much bigger share.
- **0.6B's matrices are small.** A 1024×1024 projection is 557 KB, ~4 µs of reading. At that size, per-call launch and dependency costs are comparable to the work itself, which no kernel change can remove. Fusing (Day 5) or fewer, larger launches can.

**Where the remaining decode time is.** At 7.37 ms per token against a 2.31 ms weight-reading bound (MLX: 3.76 ms), the replay says the largest group is now **normalization, position and activation at 51%** (4.25 ms). That's Day 5's target. The projections themselves (3.13 ms in the synchronised replay, ~2.4 ms of pure reading) are close to done for decode.

---

## 8. Optional: tuning the schedule

The book's optional task: change one knob at a time and measure the **whole model**. Each configuration was built as a temporary edit of the two constants in the kernel (`outputs_per_simdgroup`, `simdgroups_per_threadgroup`) and the matching dispatch (`outputs_per_threadgroup = opsg × sgs`, `threads = 32 × sgs`). Each was rebuilt, checked with the Day 3 tests (9/9 pass for every configuration), timed with the kernel measurements from §6.4, and benchmarked as `week2-quantized-matvec` alone (`--repeats 2`, same lengths). Afterwards the original sources were restored (byte-identical, rebuilt, 9/9 again).

| outputs per SIMD group × SIMD groups per threadgroup | threads per TG | outputs per TG | TGs for K = 1024 | chained 1024², µs per call | 4096→16384, µs | head, µs | **decode tok/s** (samples → median) |
|---|---:|---:|---:|---:|---:|---:|---|
| **4 × 2 (the course's choice)** | 64 | 8 | 128 | **4.30** | 236 | 660 | 140.67 / 141.21 → **140.94** |
| 2 × 2 | 64 | 4 | 256 | 4.85 | 240 | 591 | 138.30 / 141.18 → 139.74 |
| 8 × 2 | 64 | 16 | 64 | 5.03 | 238 | 592 | 140.73 / 137.79 → 139.26 |
| 4 × 4 | 128 | 16 | 64 | 4.38 | 235 | 595 | 139.10 / 140.34 → 139.72 |
| 4 × 8 | 256 | 32 | 32 | 4.33 | 254 | 603 | 137.68 / 140.63 → 139.16 |
| 4 × 16 | 512 | 64 | 16 | 4.99 | 247 | 575 | 138.52 / 140.54 → 139.53 |

**Reading it.**
- **Whole model: no measurable difference.** All six medians are within 139.2–140.9 tok/s, a 1.2% spread, smaller than the spread between two samples of the same configuration (up to 2.9 tok/s). On 0.6B, the schedule isn't what limits decode: the kernel is at the bandwidth limit, and the projections are a minority of the step (§7).
- **Large shapes: no difference either** (235–254 µs, all ~140–150 GB/s). Once there are thousands of threadgroups, any reasonable schedule saturates memory.
- **Small shapes are where the knobs show** (chained 1024 → 1024, where only ~4 µs of reading happens per call):
  - *2 outputs per SIMD group* (4.85 µs): half the activation reuse, and twice as many threadgroups to launch and schedule for the same work.
  - *8 outputs per SIMD group* (5.03 µs): only 64 threadgroups × 2 = 128 SIMD groups for 12 cores, about 11 each, less to hide memory latency with. Also 8 accumulators per lane instead of 4.
  - *16 SIMD groups per threadgroup* (4.99 µs): 64 outputs per threadgroup leaves just **16 threadgroups for 12 cores**, so 4 cores get two and the rest wait for them.
  - *4 × 2, 4 × 4, 4 × 8* (4.30–4.38 µs): the flat optimum, at the byte-reading time.
- The kernel measurements wander by ~±5% between runs (the head for 4 × 2: 660 µs here, 599–632 µs in §6.4), so differences under ~10% in those columns aren't real.

**Why this sweep's decode numbers are higher than §6.2's** (140.9 vs 135.65 for the same 4 × 2 kernel): different sessions, so different thermal and background state. That's why the book says to compare configurations *within* one run of one command. The sweep is internally comparable, and §6.2 (packed vs matvec vs MLX in alternating order) is the result to quote.

**Selected:** 4 × 2, unchanged. The book's reasoning holds: more outputs per SIMD group means more reuse but more registers and fewer SIMD groups to spread around, and more SIMD groups per threadgroup means fewer threadgroups. At 0.6B neither knob matters for the request, and 4 × 2 sits in the flat optimum for small shapes, which matter most at this model size.

---

# Part C: improvements, scalability, remaining items

## 9. How to improve the implementation

| idea | what it changes | expected effect here |
|---|---|---|
| Half-word masks (the book's version) | 4 codes per 16-bit half-word, factors ≤ 4096 | same speed in float32 (the kernel is bandwidth-bound); needed if the inner loop ever moves to `half` |
| Vector loads (`uint2` for the 2 words, packed bf16×4 for activations) | fewer, wider load instructions | small; loads are already coalesced |
| Read activations through threadgroup memory | one copy of the row per threadgroup | the book warns against it: adds a barrier per projection, and the row is already cached. Only keep it if the whole model gets faster |
| Pre-scale activations once per projection, not per threadgroup | today every threadgroup re-divides the same activations | removes redundant ALU, but the kernel is memory-bound, so ~0 |
| Larger M batches (M = 2..8) | today each row has its own threadgroups, so the weights are read **M times** (from cache if lucky) | see §10, Q2; a kernel that loops over the M rows inside one SIMD group reads each weight once |
| Fusion (Day 5) | fewer launches per layer; norm, RoPE and activation as single kernels | targets the 51% group |
| Prefill (Day 4) | tiles that unpack each weight once per tile | targets the 85% prefill projections |

---

## 10. Scalability and design: questions and answers

### Q1. Why split the dot product across a SIMD group, and not across a whole threadgroup?
A SIMD group's 32 lanes can add their values with one instruction (`simd_sum`) through registers: no memory, no barrier. Splitting across a 64- or 256-thread threadgroup needs threadgroup memory and `threadgroup_barrier` to combine the SIMD groups' partial sums. That's more instructions, and a barrier that every thread must reach. For N = 1024, 32 lanes × 16 inputs × 2 steps already covers the row, so there's nothing for more threads to do. Threadgroup-wide reductions start paying off when N is much longer, or as split-K (Day 7).

### Q2. What happens for M = 2..8 (batched or speculative decode)?
The grid gets M rows of threadgroups, and each row's threadgroups read the **same** weights. So the weights are requested M times. Whether that hits DRAM M times depends on whether the earlier row's reads are still in the GPU's cache. Measured (§6.4): at M = 2 the second read is free (cache), at M = 4 the call costs 1.5×, and at M = 8 2.9× the M = 1 time, while MLX's kernel costs 1.0× at M = 4 and 1.8× at M = 8. A kernel built for small M would keep up to 8 rows' activations in registers and loop over the rows inside the per-row stage, reading each weight word once (the same "load once, reuse" idea as the 4 outputs, now applied to rows).

### Q3. How does this scale to bigger models (Qwen3-4B, 8B)?
Better. Qwen3-4B has N = 2560 (5 steps per lane), intermediate 9728, and ~6× the bytes per layer, so each call does far more work per launch, and the launch costs that hide the gain at 0.6B matter less. The book's older 4B measurement shows projections falling 69%. The roofline still applies: decode tok/s ≈ bandwidth ÷ weight bytes per token, so at 4B (~2.2 GB at W4) the ceiling here is ~60 tok/s.

### Q4. What if N is small, or not a multiple of 512?
N only has to be a multiple of 128 (checked in C++). Each lane does `ceil((N − lane·16) / 512)` steps; when N isn't a multiple of 512, the lanes past the end of the last partial step just stop early. At N = 256, half the lanes do nothing, so you're using 16 lanes per SIMD group. For such small N, 8 inputs per lane (1 word) would keep all 32 busy. That's a schedule choice, and the sweep in §8 measures the related ones.

### Q5. Why `simd_sum` and not atomics into `out`?
Atomic adds on floats are slow, the order they happen in is nondeterministic (so results differ run to run in the last bits), and Metal has no atomic bf16. `simd_sum` is a fixed-order register reduction: one instruction, deterministic.

### Q6. Does the matvec give the same output as the Day 2 kernel?
Not bit for bit. The sum is added in a different order: 32 partials, then a tree inside `simd_sum`, against one long running sum. Float addition isn't associative. Measured: max |matvec − vanilla| is 0 on small shapes and 0.25 on one output of magnitude ~200 (1 bf16 ulp at that size) at (5 × 3072 → 1000). Both are within the tests' tolerance against an fp32 reference, and the generated text is identical.

### Q7. How would this split across GPUs?
Exactly like any linear layer. **Column parallel:** each GPU owns a slice of the K outputs, and the activations are broadcast; each GPU runs this kernel on its rows, with no communication until the outputs are gathered. **Row parallel:** each GPU owns a slice of N; each computes partial sums for all outputs, then an all-reduce adds them. That's `simd_sum` again, at the network level. Megatron-style layers alternate the two so each MLP needs one all-reduce.

### Q8. Why is the threshold M ≤ 8?
At small M, the matvec wins because it reads weights coalesced and puts many SIMD groups on few outputs. As M grows, re-reading weights once per row (Q2) and the lack of tile reuse make it lose to a matrix kernel that unpacks each weight once per tile and reuses it across rows (Day 4). 8 is the course's crossover point; the real crossover depends on the kernels on both sides and is worth measuring once Day 4 exists.

---

## 11. Remaining items

| where | item | status |
|---|---|---|
| kernel | decode loads uncoalesced (Day 2) | **done**: lanes split N, so each load instruction reads one contiguous block |
| kernel | decode projections at the bandwidth limit | **done** for M = 1 (~134–137 GB/s on large shapes, 4.29 µs on 1024×1024 = bytes time) |
| kernel | M = 2..8 reads the weights once per row | open (Q2); a row loop inside the SIMD group would fix it |
| prefill | 85% of the prefill replay is projections on the simple kernel | open → **Day 4** (SIMD-group matrix tiles) |
| model | normalization, RoPE and activation: 51% of the decode replay | open → **Day 5** (fused kernels) |
| decode overall | 7.37 ms per token vs MLX's 3.76 ms and the 2.31 ms weight bound | Days 4–5 |
| from Day 1 | `logits_to_keep=1` in the generation loop, float32 log-sum-exp, the final `print()`, `materialize()` | open |

**Day 4's control** is today's `week2-day3-matvec.json` / `week2-day3-prefill.json`.
