# Week 2 Day 2 notes: packed W4 weights and your first Metal kernel

Written after Week 2 Day 2 (`dequantize_weights`, `QuantizedEmbedding`, the `quantized_matmul` operator and its Metal kernel, the `packed-weights` checkpoint), December 2026.
Companions: `week2_day1_notes_kvcache.md` (the roofline, benchmark method, Day 1 results), `rmsnorm_and_mlp_at_scale.md`, `gqa_and_qwen3_attention.md`.

**Setup for every measurement here:** MacBook Pro (Mac18,1), Apple M6, 12 GPU cores, 16 GB, **macOS 27.3.1** (Day 1 was 27.2.1), Xcode 27.3, Python 3.14.10, MLX 0.32.4, mlx-lm 0.32.2. Model `qwen3-0.6b` (`Qwen/Qwen3-0.6B-MLX-4bit`), batch 1, greedy decoding.

> **Update, same day:** the kernel was then improved, still within Day 2's "one thread per output" premise. **§4–§6 and §8 describe the first version** (13.6 tok/s decode). **§10 describes the improved version** (124.9 tok/s decode, faster than `kv-cache`), its results, and the updated remaining items. The first version's measurements are kept because they explain *why* the changes in §10 work.

---

## 1. What was built

| piece | file | what it does |
|---|---|---|
| `dequantize_weights` | `quantize.py` | unpacks `uint32` words with shifts and masks, then `q * scale + bias` per group of 128, all vectorised, any number of leading dimensions |
| `QuantizedEmbedding` | `embedding.py` | a lookup gathers only the requested rows' packed words, scales and biases, then unpacks just those; `as_linear` is the tied output head through `quantized_linear` |
| `mlx_quantized_linear` | `quantize.py` | the control: `mx.quantized_matmul(..., transpose=True)` |
| `quantized_matmul` (C++) | `quantized_matmul.cpp` | validates (group 128, 4 bits, one shared dtype, `uint32` words, 2-D, matching shapes; `ValueError`s, not `assert`s), returns a lazy `(M, K)` array |
| `QuantizedMatmul::eval_gpu` | `quantized_matmul.cpp` | contiguity and bf16 checks, allocates the output, binds 8 buffers, dispatches M × K threads |
| `quantized_matmul_vanilla_w4a16_g128` | `quantized_matmul.metal` | one thread per output: loop over N, unpack, dequantize in `float`, accumulate in `float`, one bf16 write |
| `quantized_matmul` / `quantized_linear` (Python) | `quantize.py` | flatten leading dims, `mx.contiguous`, call the extension, reshape back; `quantized_linear` picks the MLX control or your kernel |
| `packed-weights` checkpoint | `qwen3_week2.py` | one `load(layer)` keeps every projection, the embedding and an untied head packed when `quantized_weights` is on; `_linear` routes packed weights to `quantized_linear`. `kv-cache` is unchanged |

The `packed-weights` model generates the same 16 greedy tokens as `kv-cache`: *"A large language model (LLM) is a type of artificial intelligence (AI"*.

---

## 2. The packed format in one page

```
logical weight W : K × N        (K = output features, N = input features; stored (out, in) like linear)
packed words     : K × N/8      uint32, eight 4-bit codes per word, code 0 in the LOWEST 4 bits
scales, biases   : K × N/128    one per group of 128 consecutive inputs in a row (bf16)
W[k, n] = q[k, n] · scale[k, n/128] + bias[k, n/128]
```

- **The scale can be negative.** Then code 0 is the top of the range, not the bottom. Use the stored scale and bias as they are, never a rebuilt min/max. (Checked: your `dequantize_weights` matches `mx.dequantize` exactly on an encoding with every scale's sign flipped.)
- **Bytes per weight** = 4 bits + (2 + 2 bytes) / 128 = 0.5 + 0.03125 = **0.53125 bytes**, against 2 for bf16 (3.76× fewer).

---

## 3. Indexing in kernels, from basic to layered

A GPU kernel gets **raw pointers**: no shapes, no strides. Every array access is a flat index you compute yourself. That's why the course requires `mx.contiguous` in Python and checks `row_contiguous` in C++: the formulas below are only valid for row-major memory.

### 3.1 Row-major flat index

An `R × C` array stores row 0, then row 1, and so on, so element `(r, c)` is at

```
flat(r, c) = r · C + c
```

Example: in a 4 × 5 array, `(2, 3)` is at `2·5 + 3 = 13`.

**N dimensions:** for shape `(d0, d1, d2)`, element `(i0, i1, i2)` is at `(i0 · d1 + i1) · d2 + i2`. The strides are `(d1·d2, d2, 1)`: how far one step along each axis moves in memory.

### 3.2 Finding one weight in the packed format

For logical weight `(k, n)`, three indices:

```
word   = k · (N/8)   + n / 8          which uint32
shift  = 4 · (n % 8)                  which nibble inside it
scale  = k · (N/128) + n / 128        which scale and bias
```

**Worked example, K = 3, N = 256** (32 words and 2 groups per row):

| `(k, n)` | word = k·32 + n/8 | `n % 8` → shift | group = n/128 | scale index = k·2 + group |
|---|---|---|---|---|
| `(0, 0)` | 0 | 0 → 0 | 0 | 0 |
| `(0, 127)` | 15 | 7 → 28 | 0 | 0 |
| `(0, 128)` | 16 | 0 → 0 | 1 | 1 |
| `(2, 137)` | 64 + 17 = **81** | 1 → **4** | 1 | 4 + 1 = **5** |

Two patterns to notice: one group is exactly **16 words** (128 / 8), and all 8 codes in a word share a group, because 8 divides 128. That's why your first dequantize kernel could pick the scale once per word.

### 3.3 Mapping a thread to an output

With a 1-D grid of `M · K` threads and output `out` of shape `(M, K)`:

```
t = thread_position_in_grid
m = t / K        k = t % K        out index = t        (row-major, so no extra arithmetic)
```

Example: M = 3, K = 4. Thread 9 → `m = 2, k = 1` → writes `out[9]`, which is `out[2, 1]`.

### 3.4 The layout bug from Day 2, and why it couldn't crash

Your first matmul kernel read the weights as if they were `(N, K/8)`, packed along the **outputs**:

```
wrong:   word = n · (K/8) + k/8     shift = 4 · (k % 8)     scale = n · (K/128) + k/128
right:   word = k · (N/8) + n/8     shift = 4 · (n % 8)     scale = k · (N/128) + n/128
```

With the test's K = 64, N = 256, for output `k = 10`, input `n = 137`:

| | word | shift | scale index |
|---|---|---|---|
| right | 10·32 + 17 = **337** | 4 | 10·2 + 1 = **21** |
| wrong | 137·8 + 1 = 1097 | 8 | 137·**0** + 0 = **0** |

Two lessons:
1. **Same total size, so no crash.** An `(N, K/8)` array has exactly as many words as a `(K, N/8)` one, so every wrong index stays in bounds. The kernel silently computes a reinterpretation of the weights. (In my Day 2 review I said it "could run past the end of `b`". That was wrong: same-size reinterpretations never do, which makes this kind of bug harder to catch.)
2. **Integer division hides edge cases.** `K/128 = 0` when K = 64, so the wrong formula used `scales[0]` for **every** weight. Check every `/` in an index for small sizes.

### 3.5 Layered example A: a 2-D grid with threadgroups

The book launches "a 2-D grid with one thread per output" using `dispatchThreadgroups`. Each axis then satisfies

```
global = threadgroup_position_in_grid · threads_per_threadgroup + thread_position_in_threadgroup
```

Take x = outputs K = 3000, y = rows M = 5, and threadgroups of (32, 4):
- threadgroups launched: `ceil(3000/32) × ceil(5/4) = 94 × 2 = 188`;
- the thread at threadgroup `(93, 1)`, position `(31, 3)`: x = 93·32 + 31 = **3007**, y = 1·4 + 3 = **7**. Both are past the end (3000 and 5).

The grid is rounded **up** to whole threadgroups, so a bounds check (`if (k >= K || m >= M) return;`) is mandatory. (Your 1-D `dispatch_threads` launches exactly M·K threads, so the guard is insurance there. With `dispatchThreadgroups` it's required.)

### 3.6 Layered example B: leading dimensions and the reshape back

`quantized_matmul` flattens `a` of shape `(B, L, N)` into `(B·L, N)`, so row `m = b·L + l`. The output `(B·L, K)` is reshaped back to `(B, L, K)`. With B = 2, L = 3: `(b = 1, l = 2)` is row m = 5, and output element `(1, 2, k)` is at flat index `5K + k`. The kernel never sees B or L, only M = 6.

### 3.7 Layered example C: an embedding gather into the packed table

`QuantizedEmbedding` with ids `[[1, 4]]` and N = 256 (32 words, 2 groups per row):
- id 4 → row 4 → words `4·32 … 4·32 + 31` = **128…159**, scales and biases at **8 and 9**;
- the gathered arrays are `(1, 2, 32)` words and `(1, 2, 2)` scales, which unpack to `(1, 2, 256)`.

Here the index chain has one extra level: **token id → table row → word**. The first step is data-dependent, so it's a "gather".

### 3.8 Layered example D: one thread handling several outputs

When one thread owns 4 outputs, there are two common assignments. With T = 256 threads and K = 1024:

| scheme | thread 3 handles `k =` |
|---|---|
| blocked: `k = t·4 + i` | 12, 13, 14, 15 |
| strided: `k = t + i·T` | 3, 259, 515, 771 |

Which one is better depends on **what neighbouring threads read at the same moment** (next example).

### 3.9 Layered example E: coalescing, and why your kernel leaves bandwidth unused

The GPU serves a SIMD group's 32 lanes fastest when they read **neighbouring addresses** at the same time ("coalesced": a few wide memory transactions). In your kernel, at loop step `n` lane `k` reads word `k·(N/8) + n/8`. For N = 1024, neighbouring lanes are **128 words = 512 bytes apart**, so each lane needs its own transaction, and each loaded word is used for one code and then reloaded 7 more times.

Day 3's idea (described here only for indexing) flips which dimension the lanes cover. **One SIMD group computes one output `k`**, and lane `l` takes the words `w = l, l + 32, l + 64, …` of row `k`:
- word index `k·(N/8) + l + 32i`: at each step, neighbouring lanes read **neighbouring words** (128 contiguous bytes, coalesced);
- for N = 1024 (128 words per row) each lane takes 4 words. Lane 5 takes words 5, 37, 69, 101, which are inputs `n` = 40–47, 296–303, 552–559 and 808–815, in groups 0, 2, 4 and 6;
- each lane keeps a partial sum, and the 32 partial sums are combined at the end with a SIMD reduction.

Same maths, different index mapping, very different memory behaviour.

### 3.10 Layered example F: tiles for prefill

With M = 128 rows (prefill), your kernel re-reads every weight for every row: 128 times. A **tile** assigns one threadgroup an 8 × 8 block of outputs. Its tile is `m0 = tg.y · 8`, `k0 = tg.x · 8`, and thread `(tx, ty)` handles `(m0 + ty, k0 + tx)`. The threadgroup loads each needed weight word **once** into fast threadgroup memory and all 8 rows reuse it. For M = 128, K = 2048 that's a grid of `256 × 16` tiles. (Day 4's subject.)

### 3.11 Layered example G: the KV cache seen from a kernel

The Day 1 cache stores `(B, H_kv, capacity, D)`. Element `(b, h, s, d)` is at

```
((b · H_kv + h) · capacity + s) · D + d
```

**The stride uses `capacity` (allocated slots), not `offset` (tokens written).** With H_kv = 8, capacity = 512, D = 128, element `(0, 3, 200, 5)` is at `(3·512 + 200)·128 + 5 = 222,213`. Using `offset` as the stride would work until the first time `offset ≠ capacity`, then read the wrong head's data. It's the kernel-level version of Day 1's "never work out the logical length from the storage's shape". With GQA, query head `hq` reads KV head `hq / G`, the same contiguous grouping as your Python reshape.

---

## 4. Results

### 4.1 Benchmark: `week2-day2-packed.json`

128 prompt tokens, 129 output tokens, `--prefill-logits last`, warmup 2, 2 repeats, fresh processes. Order: `kv-cache → packed → mlx`, then `mlx → packed → kv-cache`.

| checkpoint | sample | prefill tok/s | decode tok/s | output tok/s | peak MLX MiB |
|---|---|---:|---:|---:|---:|
| 2.1 Reuse the prefix (`kv-cache`) | 1 / 2 | 4601.85 / 4647.16 | 77.65 / 78.55 | 76.95 / 77.84 | 2113.87 |
| | median | **4624.51** | **78.10** | 77.40 | **2113.87** |
| 2.2 Keep W4 packed (`packed-weights`) | 1 / 2 | 130.55 / 130.00 | 13.57 / 13.56 | 12.39 / 12.37 | 973.06 |
| | median | **130.28** | **13.57** | 12.38 | **973.06** |
| MLX | 1 / 2 | 5345.44 / 5321.86 | 268.15 / 269.46 | 257.28 / 258.45 | 586.84 |
| | median | **5333.65** | **268.80** | 257.87 | **586.84** |

The runner's summary: `kv-cache` prefill is 13.3% and decode 70.9% slower than MLX; `packed-weights` prefill is 97.6% and decode 95.0% slower than MLX. The samples within each checkpoint agree to within 1%.

### 4.2 Phase times and the roofline

| checkpoint | prefill time | decode time (128 steps) | time per decode step | decode share | weight bytes per token | bound at 139 GB/s | implied read rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kv-cache` | 27.7 ms | 1.639 s | 12.80 ms | 98.3% | 1.192 GB (bf16) | 8.58 ms | 93.1 GB/s |
| `packed-weights` | 982.5 ms | 9.436 s | **73.72 ms** | 90.6% | **0.317 GB** (W4) | 2.28 ms | **4.3 GB/s** |
| MLX | 24.0 ms | 0.476 s | 3.72 ms | 95.2% | 0.317 GB (W4) | 2.28 ms | 85.1 GB/s |

The 139 GB/s comes from the Day 1 `mx.sum` bandwidth measurement. Weight bytes use the Day 1 count of 595,984,384 streamed weights.

### 4.3 Profiler replay: `week2-day2-attribution.json`

| group | `kv-cache` | `packed-weights` | change |
|---|---:|---:|---:|
| projections | 8,971.7 µs (63.9%) | **11,583.4 µs (69.6%)** | **+29.1%** |
| normalization, position and activation | 4,067.2 µs | 4,065.5 µs | −0.0% |
| attention | 724.2 µs | 736.1 µs | +1.6% |
| KV cache update | 269.3 µs | 266.4 µs | −1.1% |
| replay total | 14,032.4 µs | 16,651.4 µs | +18.7% |

### 4.4 Route check: does the model really use your kernel?

`test_task_4_packed_model_uses_the_simple_kernel_for_prefill_and_decode` passes. Wrapping `quantized_matmul` (without editing it) during a real run:

| step | `quantized_matmul` calls | `a` rows per projection | head rows | any `use_simdgroup` |
|---|---:|---:|---:|---|
| prompt (10 tokens) | 197 | 10 | 1 | no |
| decode step 1 | 197 | 1 | 1 | no |
| decode step 2 | 197 | 1 | 1 | no |

That's 197 = 28 layers × 7 projections + 1 output head, on every step.

### 4.5 Per-projection timings, one Qwen3-0.6B layer (ms, each call synchronised on its own)

| projection | M = 1: dense `linear` | your kernel | MLX | M = 128: dense | your kernel | MLX |
|---|---:|---:|---:|---:|---:|---:|
| q_proj 2048×1024 | 0.182 | 0.756 | 0.133 | 0.177 | 4.105 | 0.271 |
| k_proj 1024×1024 | 0.118 | 0.333 | 0.118 | 0.170 | 2.255 | 0.227 |
| o_proj 1024×2048 | 0.135 | 0.732 | 0.113 | 0.176 | 5.720 | 0.279 |
| gate_proj 3072×1024 | 0.148 | 0.328 | 0.124 | 0.174 | 6.224 | 0.197 |
| down_proj 1024×3072 | 0.138 | 1.033 | 0.139 | 0.200 | 9.151 | 0.344 |
| head 151936×1024 | 2.388 | 2.632 | 0.773 | 3.488 | 292.8 | 2.308 |

Your kernel at M = 1 reads 0.6–1.7 MB per projection at **1.5–5 GB/s**. At M = 128, one layer's 7 projections add up to ≈ 36 ms, and × 28 layers ≈ 1.0 s, which matches the measured prefill time (982 ms).

### 4.6 Whole decode step (S = 128, `logits_to_keep = 1`)

| | time |
|---|---:|
| `kv-cache` | 12.52 ms |
| `packed-weights` | 73.57 ms |

---

## 5. Answering the book's three questions

*For the first version of the kernel. The improved kernel's answers are in §10.6.*

**1. Did packing change the replayed projections group, and by how much?** It got **29% slower** in the replay (8.97 → 11.58 ms), even though it reads 3.76× fewer bytes.

**2. Did whole-request decode change?** Yes, it **dropped 5.8×**: 78.1 → 13.6 tok/s, from 12.8 to 73.7 ms per step. Prefill dropped 35× (4,625 → 130 tok/s).

**3. Did peak allocation fall?** **Yes, by 1,141 MiB** (2,114 → 973 MiB, −54%). That matches the dense bf16 weight copies the `kv-cache` checkpoint held (1,137 MiB). Both of your checkpoints keep the same ≈ 670 MiB of other memory (the KV cache, activations, the allocator's cache) on top of the 302 MiB 4-bit checkpoint.

So this is the book's third outcome, **"the request got slower"**, and its predicted reason applies: *"one thread per output reads fewer bytes, but on a single decode row it leaves most of the GPU idle."*

### Why the replay and the request disagree (+29% vs ×5.8)

The replay times each group's calls **from fixed, independent inputs** and evaluates them together, so the GPU can overlap separate projections. In the real model every projection waits for the previous one. The same projection called 28 times:

| 28 calls of k_proj (1024×1024) | independent (like the replay) | chained (like the model) |
|---|---:|---:|
| your kernel | 1.12 ms | **5.98 ms** (5.3×) |
| dense `linear` | 0.28 ms | 0.36 ms |

A kernel that keeps the whole GPU busy barely notices the difference. Yours occupies a small part of it per call, so independent calls fill in each other's idle time, which the real model can't do. **The Day 1 rule "a share is not a prediction" applies twice over here.** Only the whole-request benchmark answers whether the change helped.

### Why each call is slow: two measured causes

**Cause 1: too few threadgroups.** `eval_gpu` uses threadgroups of `min(M·K, 1024)` threads. A 1024-output projection is then **one threadgroup**, which runs on **one** of the 12 GPU cores. That's why the M = 1 times in §4.5 follow the loop length N rather than the number of outputs (k 0.33, o 0.73, down 1.03 ms).

**Cause 2: a runtime loop bound.** M, N and K arrive as runtime values (`set_bytes`). The identical kernel body with N known at compile time runs much faster. Most likely the compiler can then unroll the loop and keep several loads in flight.

Measured on your exact kernel body (k_proj shape, M = 1, 28 chained calls, per-call time):

| M/N/K | threadgroup 1024 (1 group) | threadgroup 64 (16 groups) |
|---|---:|---:|
| runtime, as in your extension | **0.213 ms** | 0.070 ms |
| compile-time constants | 0.041 ms | 0.021 ms |

0.213 ms per call reproduces your extension's measured per-call time (5.98 ms ÷ 28). `mx.contiguous` is **not** a cause: on already-contiguous inputs it doesn't copy (0.019 ms on a 78 MB array, and no change when removed).

---

## 6. How to improve the implementation

All measured on k_proj (M = 1, N = K = 1024), 28 chained calls, with identical outputs to yours:

| change | per call | vs yours |
|---|---:|---:|
| yours (1 threadgroup, runtime N) | 0.213 ms | 1× |
| smaller threadgroups (64 threads → 16 groups) | 0.065–0.070 ms | ~3× |
| read each packed word **once**, then its 8 codes in a fixed-count inner loop | 0.036 ms | 5.9× |
| both together | **0.022 ms** | **9.7×** |
| for reference: dense bf16 `linear` | ~0.013 ms (0.36 ms ÷ 28) | |

In order of effort:
1. **Launch more threadgroups.** It's a one-line change in `eval_gpu`. Keep the bounds check, since the last threadgroup may be partial.
2. **Load each word once.** Your Day 2 *dequantize* kernel already did this: unpack the 8 codes from one load. The inner loop's count is a constant (8), so it unrolls even when N is a runtime value.
3. **Load the scale and bias once per group** (every 16 words) instead of per value.
4. **Day 3: one SIMD group per output**, with lanes reading neighbouring words (§3.9). That fixes coalescing and gives every decode projection enough parallel work.
5. **Day 4: tiles for prefill**, so each weight word is loaded once per 8 rows instead of once per row (§3.10). That's the 35× prefill loss.
6. **Compile-time specialisation** (function constants or templates for N) is real, as measured. But a model has only a handful of distinct N values, so production kernels usually get the same effect from points 2–4 instead.

---

## 7. Scalability: questions and answers

### Q1. Why quantize weights at all, if today's kernel made things slower?

Decode is a weight read: the bound drops from 8.6 ms to 2.3 ms per token when bytes per weight go from 2 to 0.53. MLX reaches 85 GB/s with the same 0.317 GB and decodes at 269 tok/s. Today's slowdown is the kernel's organisation (§5), not the format. And the memory saving is real now: −1,141 MiB.

### Q2. What does the group size trade off?

The overhead per weight is `4 bytes (scale + bias) / group_size`:

| group size | 32 | 64 | 128 |
|---|---:|---:|---:|
| bytes per weight | 0.625 | 0.5625 | 0.53125 |

Smaller groups fit each group's range more tightly (better accuracy, especially around outlier weights) but read more bytes per token. Qwen's MLX checkpoints use 128.

### Q3. W4 vs other formats?

- **W8:** twice the bytes of W4, near-lossless.
- **FP8 / FP4 (E2M1):** floating-point codes, with hardware support on newer GPUs.
- **NF4:** codes placed for normally distributed weights.
- **GPTQ / AWQ:** smarter ways to *choose* the 4-bit codes (activation-aware, error-compensating). The storage looks similar; the reconstruction maths can differ.

Whichever format, the kernel question is the same: unpack in registers, right before use.

### Q4. Does quantization help prefill?

Not by itself. Prefill is compute-bound, and dequantizing adds work per weight. It pays off only if each unpacked weight is **reused** across many rows (tiles, Day 4). Without reuse, as in today's kernel, prefill unpacks every weight 128 times (§4.5: 292 ms for the head at M = 128 vs 2.3 ms for MLX).

### Q5. What about activations (W4A8, W8A8)?

Quantizing activations too lets the matmul run on integer units, which matters for compute-bound prefill and large batches. It's harder than weights: activations have outlier channels (the "massive activations" from `rmsnorm_and_mlp_at_scale.md` A2), which methods like SmoothQuant move into the weights before quantizing.

### Q6. How do packed weights split across GPUs?

- **Tensor parallelism splitting along K** (output rows): each row's words, scales and biases stay together. That's the Megatron column split, and it's clean.
- **Splitting along N** (row-parallel, e.g. `o_proj` and `down_proj`): the cut must land on a **group boundary** (multiples of 128 inputs, hence of 16 words), or a group's scale and bias would be split across devices.

### Q7. How large a model fits on this 16 GB Mac?

Weights × bytes per weight: Qwen3-4B's 4.02 billion streamed weights take **8.0 GB in bf16** but **2.1 GB in W4**. That's what makes a 4B model practical on 16 GB, with room left for the KV cache (`week2_day1_notes_kvcache.md` Q1).

### Q8. Can the KV cache be quantized the same way?

Yes: the same "codes + per-group scale" idea, applied to K and V. Day 1 showed the cache read beats the weight read beyond about 2,760 tokens once weights are W4. So at long context, KV quantization becomes the next lever.

### Q9. Does quantization change the output?

A little, and measurably. W4 introduces rounding of up to half a step per weight. In this run the `packed-weights` model gives the same greedy text as `kv-cache` and passes the Task 4 test against the MLX control. Since `kv-cache` was itself built from the same 4-bit checkpoint, the dequantized values are identical and only rounding order differs. Comparing against an original bf16 model would show the quantization error itself.

---

## 8. Remaining items in the code

*For the first version of the kernel. Superseded by §10.7: the first two rows are now done.*

| where | item | status |
|---|---|---|
| `quantized_matmul.cpp` `eval_gpu` | threadgroups of `min(M·K, 1024)`: one core for 1024 outputs (§5, §6 item 1) | open, the cheapest speed-up |
| `quantized_matmul.metal` | re-reads each packed word 8 times; the scale and bias are reloaded per value (§6 items 2–3) | open |
| `quantized_matmul.cpp` | 1-D `dispatch_threads` instead of the book's 2-D `dispatchThreadgroups`; works, guard in place | fine |
| `quantized_matmul.cpp` | `use_simdgroup` ignored (always the vanilla kernel) | correct for Day 2 |
| `quantized_matmul.cpp` | front check allows any shared dtype; `eval_gpu` rejects non-bf16 for this kernel | deliberate |
| from Day 1 | `logits_to_keep=1` in the generation loop, float32 log-sum-exp, the final `print()`, `materialize()` | open |

---

## 9. Optional GPU appendix: why there's no capture this time

*Explanations only.*

**What was attempted.** The same procedure as Day 1, on the `packed-weights` checkpoint: `capture-week2` (through the symlink workaround), then `gpudebug … profile run`, then the reducer.

**What happened:**
1. **The capture worked:** 1.2 GB, half of Day 1's 2.4 GB, since the weights in GPU memory are now packed. The capture metadata and manifest are kept in `tiny-llm/out/` (`packed-weights-decode-128.capture.json`, `.trace-manifest.sha256`).
2. **`gpudebug` could not open it:** `cannot open trace: Assertion failed: archive != NULL`. The same error came from an **untouched** capture (no symlink workaround) and with the replay device named explicitly. The trace's internal file names have also changed since Day 1 (hex names like `13176C35BCFF12F8` alongside `MTLBuffer-*`).
3. **The most likely cause is the OS update:** Day 1's capture opened fine under macOS 27.2.1, and this machine is now on 27.3.1 with Xcode 27.3 and `gpudebug` 1.0. Nothing in the course code can work around it. The book's guidance for this case applies: *"If you cannot capture… that does not block anything in Week 2."*
4. **Cleanup:** both traces (about 2.4 GB) and the empty profiler stream were deleted, and the four `gpudebug` sessions the failed attempts left open were closed.

**What stood in for it.** The question a capture answers ("which kernel, and is the GPU busy?") was answered more directly by targeted measurements:
- the route check (§4.4) confirms every projection reaches your kernel;
- the independent-vs-chained experiment (§5) shows the GPU is mostly idle per call;
- the threadgroup and compile-time experiments (§5, §6) identify the two causes;
- the implied read rate (4.3 GB/s vs 93 GB/s on Day 1) is the number Day 1's bandwidth counter would have shown dropping.

**What a working capture would add.** For comparison with Day 1's appendix: GPU time per step (expected near 74 ms), the timeline read-bandwidth series (expected far below Day 1's 93 GiB/s average), and kernel names (`quantized_matmul_vanilla_w4a16_g128` instead of `gemv_bfloat16`). Worth retrying after the next Xcode update, with the same commands and new file names.

---

## 10. The improved kernel (still one thread per output)

After the measurements in §5–§6, the kernel and its launch were rewritten along the lines of the course's reference solution. Day 2's premise was kept: **one thread computes one output**, there are no SIMD-group tricks (Day 3) and no tiles (Day 4). The maths is unchanged, and every original line is still in the files as an `// OLD` comment for comparison.

### 10.1 The three changes at a glance

| # | where | before | after | fixes cause (§5) |
|---|---|---|---|---|
| 1 | kernel | 1-D: `index` → `m = index / K`, `k_out = index % K` | 2-D: `m` from the x axis, `k_out` from the y axis, each `group · size + position` | (needed by change 3) |
| 2 | kernel | one loop iteration per input value `n`, recomputing indices and reloading the word and the scale | loop per **group** → per **word** → per **code**; each value loaded once, running offsets | cause 2 (the runtime loop) and the 8× re-reads |
| 3 | `eval_gpu` | `dispatch_threads(M·K)`, threadgroups of up to 1,024 → a 1,024-output projection is **one** threadgroup on **one** core | `dispatch_threadgroups` over a 2-D grid, threadgroups of `min(M,16)` rows × 64 outputs → **16** threadgroups for 1,024 outputs | cause 1 (too few threadgroups) |

### 10.2 Change 1: thread → output in 2-D

With a 2-D launch, Metal hands every thread three `uint3` values: its threadgroup's position in the grid, its position inside the threadgroup, and the threadgroup's size. Per axis, the global coordinate is the same formula as §3.5:

```
m     = group_id.x · threads_per_threadgroup.x + thread_id.x      (which activation row)
k_out = group_id.y · threads_per_threadgroup.y + thread_id.y      (which output feature)
if (m >= M || k_out >= K) return;                                 (the grid is rounded UP to whole threadgroups)
out[m · K + k_out] = …                                            (row-major write, §3.1)
```

**Worked example, decode** (M = 1, K = 1024, threadgroups of 1 × 64): the grid is `1 × 16` threadgroups. The thread at `group_id = (0, 5)`, `thread_id = (0, 37)` computes `m = 0`, `k_out = 5·64 + 37 = 357`.

**Worked example, a ragged edge** (M = 17, K = 130, threadgroups of 16 × 64): the grid is `ceil(17/16) × ceil(130/64) = 2 × 3`. The thread at `group_id = (1, 2)`, `thread_id = (3, 10)` gets `m = 16 + 3 = 19 ≥ 17` and returns. Its neighbour at `thread_id = (0, 1)` gets `m = 16`, `k_out = 129`, which is the very last output, so it's computed. Both shapes were in the correctness check (§10.5).

### 10.3 Change 2: load each value once

The first version did, **for every single input value**:

```
word  = k_out · (N/8) + n/8          ← index arithmetic (division, modulo, multiply)
shift = 4 · (n % 8)
load b[word]                         ← the same word reloaded 8 times
scale = k_out · (N/128) + n/128
load scales[scale], biases[scale]    ← the same pair reloaded 128 times
load a[m · N + n]
```

That's about **4 loads per value** plus a dozen integer operations, and a loop whose length (N) the compiler only learns at run time.

The improved loop walks the row in the order the data is laid out (§2):

```
sb_loc = k_out · (N/128),  b_loc = k_out · (N/8),  a_loc = m · N        ← computed ONCE
for each group g of the row:                     (N/128 times)
    scale, bias = scales[sb_loc], biases[sb_loc]                        ← once per 128 values
    for each of the group's 16 words:
        packed = b[b_loc]                                               ← once per 8 values
        for j in 0..7:                           (fixed count: 8)
            acc += a[a_loc + j] · ( ((packed >> 4j) & 0xF) · scale + bias )
        b_loc += 1;  a_loc += 8                                         ← just step forward
    sb_loc += 1
```

Per value, that's **1 activation load + 1/8 of a word load + 2/128 of a scale/bias load ≈ 1.14 loads**, and no divisions inside the loop. The innermost loop has a **constant** trip count (8), so the compiler can unroll it even though N is a runtime value. §5 measured the runtime-N loop alone as about 5× slower than a compile-time one, and this restructuring recovers most of that (§6: 5.9× on its own).

**Check the running offsets with numbers** (K = 3, N = 256, thread `k_out = 2`, `m = 0`):
- start: `sb_loc = 2·2 = 4`, `b_loc = 2·32 = 64`, `a_loc = 0`;
- group 0: scale and bias index 4, words 64…79, activations 0…127;
- group 1: scale and bias index 5, words 80…95, activations 128…255.

Input `n = 137` is group 1, word `80 + (137 − 128)/8 = 81`, code `137 % 8 = 1`: exactly the `(2, 137)` row of the §3.2 table (word 81, shift 4, scale index 5).

### 10.4 Change 3: the launch shape, and why not copy the reference exactly

Each threadgroup runs on one GPU core, so the number of threadgroups bounds how many cores can work at once. The new launch:

```
x_size = min(M, 16)                           rows per threadgroup
y_size = min(64, max_threads / x_size)        outputs per threadgroup
grid   = ceil(M / x_size) × ceil(K / y_size)  threadgroups
```

| case | threadgroup | grid of threadgroups |
|---|---|---|
| decode, k_proj (M = 1, K = 1024) | 1 × 64 | 1 × 16 = **16** (was 1) |
| decode, head (M = 1, K = 151,936) | 1 × 64 | 1 × 2,374 |
| prefill, q_proj (M = 128, K = 2048) | 16 × 64 | 8 × 32 = 256 |

**Why the shape matters inside a threadgroup:** Metal numbers a threadgroup's threads **x-first** (`linear = x + y · size_x`) and packs every 32 consecutive ones into a SIMD group.
- **Reference shape (16 × 64) in decode:** only rows `x = 0` exist (M = 1), so each SIMD group (linear 0–31 = `y` 0–1 × `x` 0–15) holds **2 working lanes out of 32**.
- **This shape (1 × 64) in decode:** linear = y, so each SIMD group is **32 consecutive outputs**, all working.
- **This shape in prefill (16 × 64):** each SIMD group is 16 rows × 2 outputs. The 16 lanes that share an output read the **same** packed word at the same moment, so one load serves all 16 (a broadcast).

This is why `x_size` comes from M instead of being a fixed 16.

**What change 3 does *not* fix:** in decode, the 32 lanes of a SIMD group compute 32 different outputs, so at each step they read words from 32 different rows, `N/8` words apart (§3.9). Those loads are still not coalesced. Fixing that means splitting one output's N across the lanes, which is Day 3.

### 10.5 Correctness

All tests still pass: Day 2 9 of 9, Day 1 12 of 12. Against a float32 reference (dequantize in float32, matmul in float32), on deliberately awkward shapes through the real extension:

| M | N | K | `allclose(2e-2)` | outputs ≠ float32 reference rounded to bf16 |
|---:|---:|---:|:---:|---:|
| 1 | 256 | 64 | ✓ | 0 / 64 |
| 3 | 256 | 100 | ✓ | 0 / 300 |
| 17 | 384 | 130 | ✓ | 0 / 2,210 |
| 130 | 1024 | 2048 | ✓ | 23 / 266,240 (summation order) |
| 1 | 3072 | 1000 | ✓ | 0 / 1,000 |

### 10.6 Results

**Benchmark** (`week2-day2-packed-improved.json`; same command and settings as §4.1, fresh processes, alternating order):

| checkpoint | sample | prefill tok/s | decode tok/s | peak MLX MiB |
|---|---|---:|---:|---:|
| `kv-cache` | 1 / 2 | 4561.19 / 4606.89 | 77.64 / 79.19 | 2113.87 |
| | median | 4584.04 | 78.41 | 2113.87 |
| `packed-weights` (improved) | 1 / 2 | 1290.41 / 1298.46 | 123.82 / 126.00 | 973.03 |
| | median | **1294.43** | **124.91** | **973.03** |
| MLX | 1 / 2 | 5321.34 / 5336.99 | 268.66 / 267.53 | 586.84 |
| | median | 5329.16 | 268.10 | 586.84 |

**Before vs after** (medians, plus direct timings with the same scripts as §4.5–4.6):

| | `kv-cache` | packed, first version | **packed, improved** | MLX |
|---|---:|---:|---:|---:|
| decode tok/s | 78.4 | 13.6 | **124.9** (9.2× vs first, **1.6× vs `kv-cache`**) | 268.1 |
| time per decode step (benchmark) | 12.8 ms | 73.7 ms | **8.0 ms** | 3.7 ms |
| decode step, direct timing (S = 128) | 12.6 ms | 73.6 ms | **7.5 ms** | |
| implied weight read rate (0.317 GB per step) | (93 GB/s on 1.19 GB) | 4.3 GB/s | **39.6 GB/s** | 85 GB/s |
| prefill tok/s | 4,584 | 130 | **1,294** (9.9× vs first, 3.5× behind `kv-cache`) | 5,329 |
| peak MiB | 2,114 | 973 | **973** | 587 |

**Per projection** (one layer, ms, each call synchronised on its own, so ~0.1 ms of each M = 1 number is synchronisation overhead):

| projection | M = 1: first | **improved** | MLX | M = 128: first | **improved** | MLX |
|---|---:|---:|---:|---:|---:|---:|
| q_proj 2048×1024 | 0.756 | **0.176** | 0.154 | 4.105 | **0.582** | 0.262 |
| k_proj 1024×1024 | 0.333 | **0.133** | 0.106 | 2.255 | **0.362** | 0.213 |
| o_proj 1024×2048 | 0.732 | **0.142** | 0.126 | 5.720 | **0.584** | 0.264 |
| gate_proj 3072×1024 | 0.328 | **0.130** | 0.118 | 6.224 | **0.802** | 0.190 |
| down_proj 1024×3072 | 1.033 | **0.150** | 0.128 | 9.151 | **0.822** | 0.330 |
| head 151936×1024 | 2.632 | **0.980** (84 GB/s) | 0.808 | 292.8 | **29.99** | 2.284 |

**Profiler replay** (`week2-day2-attribution-improved.json`):

| group | `kv-cache` | packed, first | **packed, improved** |
|---|---:|---:|---:|
| projections | 8,894.4 µs (63.5%) | 11,583.4 µs (69.6%) | **3,464.3 µs (40.7%)** |
| normalization, position and activation | 4,145.0 µs | 4,065.5 µs | 4,086.2 µs (**48.0%**, now the largest) |
| attention | 703.5 µs | 736.1 µs | 687.9 µs |
| KV cache update | 274.1 µs | 266.4 µs | 271.9 µs |
| replay total | 14,017.0 µs | 16,651.4 µs | 8,510.3 µs |

**The book's three questions, for the improved kernel:**
1. **The projections group:** shrank **61%** against `kv-cache` (8.89 → 3.46 ms), and 70% against the first version.
2. **Whole-request decode:** **1.6× faster** than `kv-cache` (78.4 → 124.9 tok/s). The replay predicted a 39% smaller total, and the request got 37% faster per step (12.8 → 8.0 ms), so this time the replay and the request agree.
3. **Peak allocation:** fell **1,141 MiB** (2,114 → 973), unchanged from the first version, since the launch and the loop don't affect memory.

This is the book's first outcome: *"the projections group fell and the request got faster"*. The Day 1 hypothesis (decode is bounded by weight bytes, so read fewer of them) survived a test that could have disproved it. It took a kernel that actually keeps the GPU busy.

### 10.7 Remaining items (replaces §8)

| where | item | status |
|---|---|---|
| `eval_gpu` | threadgroups too large → one core | **done** (change 3) |
| kernel | words re-read 8×, scale and bias reloaded per value | **done** (change 2) |
| kernel | decode loads aren't coalesced: the 32 lanes read 32 different rows (§10.4) | open → **Day 3** (one SIMD group per output, lanes split N) |
| kernel | prefill re-reads every weight once per row: 3.5× behind `kv-cache` | open → **Day 4** (tiles, §3.10) |
| model | normalization, RoPE and activation are now the largest replay group (48%) | open → **Day 5** (fused kernels) |
| decode overall | 8.0 ms per step vs the 2.3 ms bound and MLX's 3.7 ms: 39.6 GB/s implied, against 85 GB/s for MLX | the gap Days 3–5 close |
| `eval_gpu` | `use_simdgroup` ignored; bf16 only | correct for Day 2 |
| from Day 1 | `logits_to_keep=1` in the generation loop, float32 log-sum-exp, the final `print()`, `materialize()` | open |

**Day 3's control** is the improved result, `week2-day2-packed-improved.json` (the book: *"Keep the `packed-weights` result: it is Day 3's control"*). The first version's `week2-day2-packed.json` and `week2-day2-attribution.json` stay as the before-picture.
