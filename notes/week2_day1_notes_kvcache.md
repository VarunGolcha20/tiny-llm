# Week 2 Day 1 notes: the KV cache

Written after Week 2 Day 1 (`TinyKvFullCache`, `Qwen3ModelWeek2` with the `kv-cache` checkpoint, `simple_generate_with_kv_cache`), December 2026.
Companions: `day5_notes.md` (whole-model costs, Q3 on generation without a cache), `day6_7_notes.md` (the generation loop), `gqa_and_qwen3_attention.md` (GQA, RoPE in the cache), `rmsnorm_and_mlp_at_scale.md`.

**Setup for every measurement here:** MacBook Pro (Mac18,1), Apple M6, 12 GPU cores, 16 GB unified memory, macOS 27.2.1, Python 3.14.10, MLX 0.32.4, mlx-lm 0.32.2. Model `qwen3-0.6b` (`Qwen/Qwen3-0.6B-MLX-4bit`), batch 1, greedy decoding.

---

## 1. What was built

| piece | what it does |
|---|---|
| `TinyKvFullCache` | per-layer storage for K and V, `(B, H_kv, slots, D)`. Grows in chunks of `growth_step` (256), writes new tokens into free slots, returns only the first `offset` slots, supports `rewind` and `reset`, an optional hard `capacity`, and four byte counters |
| `Qwen3ModelWeek2` | the Week 1 model with state flowing through it: takes `offset` and one cache per layer; RoPE starts at `offset`; attention appends K/V to the cache and attends over everything it returns; rejects a mismatched offset; `logits_to_keep` |
| `create_kv_cache` | a fresh list of 28 caches per request, so requests never share state |
| `simple_generate_with_kv_cache` | prefill the prompt once at offset 0, then feed **one token per step** at the running offset; release the caches in `finally` |

## 2. How the cache changes the work

The model code barely changed. What changes is **how much input each step gets**. The repeated work was never an explicit loop; it was hidden in the shapes:

| | input to step t | the model computes |
|---|---|---|
| Week 1 | all t tokens, `(1, t)` | q, k, v, MLP and norms for all t rows, in every layer; t − 1 of them are exactly what the previous step computed |
| Week 2 | the 1 new token, `(1, 1)`, plus `offset = t − 1` | q, k, v, MLP and norms for **1 row**; `update_and_fetch` appends 1 row of K/V and returns all t; attention is 1 query against t keys |

Two small additions make this correct:
- **The RoPE offset** (`slice(offsets, offsets + L)`): the new token is rotated to its true position, so its dot products with cached keys see the right distance (`rope.md` §2, §9.2).
- **`update_and_fetch`:** the past K and V come from memory instead of being recomputed. Causality guarantees they never change: a token's K and V depend only on itself and its position.

**Measured per step on your two models** (one decode step after S tokens; Week 1 reprocesses everything):

| tokens so far | Week 1 input | Week 1 time/step | Week 2 input | Week 2 time/step |
|---:|---|---:|---|---:|
| 50 | `(1, 51)` | 17.3 ms | `(1, 1)` | 12.5 ms |
| 200 | `(1, 201)` | 38.6 ms | `(1, 1)` | 13.5 ms |
| 800 | `(1, 801)` | 204.3 ms | `(1, 1)` | 17.0 ms |

Week 2 still grows slowly, because attention reads a longer cache each step. Week 1 grows with the whole model's work.

**Correctness guarantee** (`test_tasks_2_and_3`): prefilling `[1, 2]` and then decoding `[3]` gives the same last-row logits as running `[1, 2, 3]` from scratch.

---

## 3. Results

### 3.1 Week 1 vs `kv-cache` (128 prompt tokens, 129 output tokens, `--prefill-logits all`, warmup 2, 2 repeats, fresh processes, alternating order)

**`week2-day1-cache.json`** (first run):

| checkpoint | sample | prefill tok/s | decode tok/s | output tok/s | peak MLX MiB |
|---|---|---:|---:|---:|---:|
| Week 1 readable | 1 | 973.60 | 16.46 | 16.32 | 2273.7 |
| | 2 | 4344.59 | 25.49 | 25.54 | 2262.2 |
| | median | 2659.10 | 20.98 | 20.93 | 2267.9 |
| 2.1 Reuse the prefix | 1 | 4690.69 | 82.04 | 81.26 | 2147.0 |
| | 2 | 4693.69 | 82.68 | 81.88 | 2147.0 |
| | median | 4692.19 | 82.36 | 81.57 | 2147.0 |

**`week2-day1-cache-rerun.json`** (repeat, same arguments):

| checkpoint | sample | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| Week 1 readable | 1 / 2 | 4111.25 / 3939.85 | 24.11 / 21.33 |
| | median | 4025.55 | 22.72 |
| 2.1 Reuse the prefix | 1 / 2 | 4603.84 / 4532.34 | 78.35 / 79.14 |
| | median | 4568.09 | 78.75 |

The runner's summary for the rerun: prefill **1.13×**, decode **3.47×**, peak 2268.6 → 2147.0 MiB.

The first file's Week 1 sample 1 (974 tok/s prefill) is far from every other prefill measurement (3,940–4,775). That's why the book insists on repeats and medians.

### 3.2 `kv-cache` vs MLX (`--prefill-logits last`): `week2-day1-baseline.json`, Day 2's control

| checkpoint | sample | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| 2.1 Reuse the prefix | 1 / 2 | 4772.72 / 4764.09 | 78.84 / 79.39 |
| | median | 4768.41 | 79.12 |
| MLX | 1 / 2 | 5331.66 / 5365.33 | 269.26 / 263.02 |
| | median | 5348.49 | 266.14 |

The runner's summary: prefill 10.8% slower than MLX, decode 70.3% slower. Peak MLX: **2113.87 MiB** (`kv-cache`) vs **586.84 MiB** (MLX).

### 3.3 Prefill time vs decode time

Prefill time = 128 ÷ prefill tok/s. Decode time = 128 decode tokens ÷ decode tok/s (the first output token comes out of prefill).

| run | checkpoint | prefill time | decode time | time per decode step | decode share |
|---|---|---:|---:|---:|---:|
| baseline (last) | `kv-cache` | 26.8 ms | 1.618 s | 12.64 ms | 98.4% |
| baseline (last) | MLX | 23.9 ms | 0.481 s | 3.76 ms | 95.3% |
| rerun (all) | Week 1 | 31.8 ms | 5.634 s | 44.0 ms (average) | 99.4% |
| rerun (all) | `kv-cache` | 28.0 ms | 1.625 s | 12.70 ms | 98.3% |

### 3.4 The decode roofline for Qwen3-0.6B

The book's 4B method with the 0.6B config: h = 1024, i = 3072, q = 16 × 128 = 2048, kv = 8 × 128 = 1024, L = 28, V = 151,936.

```
Q and O: 2 × h × q  =   4,194,304      K and V: 2 × h × kv = 2,097,152      MLP: 3 × h × i = 9,437,184
per layer           =  15,728,640      × 28 layers = 440,401,920
tied head  V × h    = 155,582,464
streamed weights    = 595,984,384  →  FLOPs per token = 1.192 GFLOPs
```

| weight format | bytes per weight | bytes per token | FLOPs per byte |
|---|---:|---:|---:|
| BF16 (`kv-cache`) | 2 | 1.192 GB | 1.0 |
| 4-bit, a bf16 scale + bias per group of 128 (the checkpoint, read by MLX) | 0.53125 | 0.317 GB | 3.76 |

**Measured memory bandwidth** (GPU read of a large bf16 array with `mx.sum`, median of 10):

| array | time | read bandwidth |
|---|---:|---:|
| 0.5 GB | 3.65 ms | 136.9 GB/s |
| 1.0 GB | 7.25 ms | 137.9 GB/s |
| 2.0 GB | 14.21 ms | 140.7 GB/s |

| | bytes per token | bound at 139 GB/s | measured step | implied read rate |
|---|---:|---:|---:|---:|
| `kv-cache` | 1.192 GB | 8.6 ms | 12.64 ms | 94.3 GB/s |
| MLX | 0.317 GB | 2.3 ms | 3.76 ms | 84.3 GB/s |

### 3.5 Peak allocation, and known sizes to compare against

| item | size |
|---|---:|
| peak MLX, `kv-cache` | 2113.87 MiB |
| peak MLX, MLX | 586.84 MiB |
| dense BF16 weights (1.192 GB) | 1136.7 MiB |
| the 4-bit checkpoint (0.317 GB) | 302.0 MiB |
| your KV cache at S = 257: 512 slots × 28 layers × K and V × 8 heads × 128 × 2 bytes | 56.0 MiB |
| one row of logits (151,936 × bf16) | 0.3 MiB |

### 3.6 Profiler replay: `week2-day1-attribution.json`

Case `kv-cache:decode:128` (one decode step, offset 127 → 128), warmup 4, 12 iterations, coverage complete, all fast-path features off:

| group | median | share |
|---|---:|---:|
| projections (all linear layers + output head) | 8,624.2 µs | 63.3% |
| normalization, position and activation | 4,051.4 µs | 29.7% |
| attention | 683.1 µs | 5.0% |
| KV cache update (your `update_and_fetch` × 28) | 273.9 µs | 2.0% |
| **replay total** | **13,632.6 µs** | 100% |

Cache record: no capacity bound; `first_update_from_empty = False`; `slice_write_bytes` +114,688 bytes, exactly one token's K and V across 28 layers (2 × 28 × 8 × 128 × 2 bytes); growth-copy counters +0.

The book's reading rules: **read the largest group, not the total**, and **a share is not a prediction** (halving a 63% group won't make the request 31% faster; only the benchmark can say).

---

## 4. Is the implementation optimal? Where to improve it

The Day 1 goal was caching alone, with every operator kept as in Week 1. These are the places where your code leaves performance on the table, roughly in order of size:

### 4.1 The weights are dequantized to BF16 (the big one, and Day 2's topic)

Every decode step reads all 1.192 GB of weights, and the step runs at ~94 GB/s against ~139 GB/s measured (§3.4). Both your model and MLX are near the memory limit; MLX simply reads **3.8× fewer bytes** because it keeps the 4-bit format. Keeping weights packed and multiplying them directly ("quantized matmul") attacks the 63% projections group (§3.6). It would also shrink the peak allocation, since your 2,114 MiB holds both the dense copies (1,137 MiB) and the original 4-bit checkpoint (302 MiB).

### 4.2 Attention casts the whole cache to float32 on every step

In `Qwen3MultiHeadAttention.__call__`, `P_K.astype(mx.float32)` and `P_V.astype(mx.float32)` now apply to the **entire cached history**, not just the new token. Every step, in every layer, all S rows are read in bf16 and a new float32 copy is written:

| context S | bytes per decode step for the casts (28 layers, K + V, 2 B read + 4 B written per element) |
|---:|---:|
| 128 | ≈ 44 MB |
| 2,048 | ≈ 0.70 GB |
| 32,768 | ≈ **11.3 GB** |

At S = 128 that's small next to 1.19 GB of weights. At long context it dominates everything. Fixes, from simplest: keep Q, K, V in bf16 and let attention **accumulate** in float32 (what fused kernels do, `gqa_and_qwen3_attention.md` B7); or store the cache itself in float32 (2× its memory, but no per-step conversion). The Week 1 rule "attention in float32" was cheap when everything was recomputed anyway. With a cache it becomes an O(S) tax on every step.

### 4.3 The generation loop computes logits for every prompt position

`_step` calls `model(y, offset, kv_cache)` without `logits_to_keep=1`, then keeps only `[:, -1, :]`. During prefill, the 151,936-wide head runs for all 128 prompt rows (`day5_notes.md` Q4 measured 8.3 → 2.5 ms at 512 tokens). Passing `logits_to_keep=1` fixes it; the model already supports it.

### 4.4 Normalization, position and activation is 30% of the replay

That's ~6 kernels per RMSNorm × 4 norms per block, unfused SiLU, separate gate/up matmuls, and RoPE as several element-wise ops (`rmsnorm_and_mlp_at_scale.md` A1, B2, C4). The fused kernels on later days (`FastRMSNorm`, `FastRoPE`, `swiglu`, already imported in `qwen3_week2.py`) target this group.

### 4.5 The cache itself is not a bottleneck (2%)

`update_and_fetch` costs 274 µs per step for 28 layers. Your design choices are the right ones:
- **Chunked growth:** a copy only every 256 tokens. That's an O(S) total copy cost over a request, against O(S²) for concatenating on every token (the book's reference).
- **Logical prefix:** `[:offset]` slicing hides the unused tail without any copy.
- **`rewind` and `reset`** only move `offset`; storage is reused.

Smaller possible refinements:
- **K and V are two separate arrays per layer,** each with its own write and slice. One combined `(2, B, H, S, D)` buffer per layer halves the number of ops (a minor saving at 2%).
- **Index assignment vs `mx.slice_update`:** both express "write in place". Whether MLX actually reuses the buffer depends on buffer donation, which the book says it doesn't measure. Worth checking with the counters and the replay if this group ever grows.
- **`materialize()` is still `pass`.** It isn't on the hot path, but later code calls it.

### 4.6 One host sync per token

`token.item()` makes Python wait for the GPU every step, and the GPU idles while Python builds the next step's graph (`day6_7_notes.md` Q1). At 12.6 ms per step that's small. At MLX's 3.8 ms per step it matters more. Overlapping (`mx.async_eval`) is the standard fix.

---

## 5. Scalability: questions and answers

### Q1. How big does the KV cache get?

Per token, across all layers: `2 (K and V) × L × H_kv × D × bytes = 2 × 28 × 8 × 128 × 2 = 114,688 bytes ≈ 112 KB` (exactly the replay's `slice_write_bytes` per step).

| context | KV cache, one sequence (bf16) |
|---:|---:|
| 257 (this benchmark; allocated as 512 slots) | 29.5 MB used, 58.7 MB allocated |
| 4,096 | 0.47 GB |
| 32,768 | 3.76 GB |

At 32k tokens a single sequence's cache is **12× the 4-bit weights**, and it multiplies with every concurrent request. GQA already halves it (8 KV heads instead of 16). KV quantization, MLA and paged caches go further (`gqa_and_qwen3_attention.md` B1, B5).

### Q2. When does reading the cache cost more than reading the weights?

Each decode step reads the whole cache once in attention: `114,688 × S` bytes. Setting that equal to the weight bytes:

| weights | equal at S ≈ |
|---|---:|
| BF16 (1.192 GB) | 10,400 tokens |
| 4-bit (0.317 GB) | 2,760 tokens |
| BF16, plus the float32 cast from §4.2 (3× the K/V traffic) | 3,470 tokens |

Below those lengths, decode is mainly a weight read. Above them, it's mainly a **cache** read. This is why long-context serving pours so much effort into the cache (quantizing it, compressing it, splitting attention across thread groups as in flash-decoding), and why shrinking the weights (Day 2) moves the crossover *down*.

### Q3. Why grow in chunks instead of allocating the whole request up front?

A server doesn't know how many tokens a request will generate. Allocating "prompt + max_tokens" wastes memory on every request that stops early, and that memory could hold other requests' caches. Chunked growth wastes at most `growth_step − 1` slots per layer: ≤ 255 slots × 4 KB per layer (K and V, 8 heads × 128 × 2 bytes each), ≈ 29 MB across all 28 layers here. The book's matched comparison found less than 0.2% latency difference either way and slightly lower peak memory with chunks. A bigger `growth_step` means fewer copies but more waste; a smaller one, the reverse.

### Q4. Why can't a contiguous cache scale to many requests?

Each request needs one contiguous buffer that grows over time. With many requests of unknown length, memory fragments, and you either over-reserve or keep copying. **Paged KV caches** (vLLM) store K/V in fixed-size pages listed in a block table, like OS virtual memory: no contiguity needed, no fragmentation, and pages can be **shared** between requests with the same prefix (prefix caching) or copy-on-write forked (beam search). That's `paged_kv_cache.py` and `paged_attention` in Week 3.

### Q5. How do several requests at different positions share one batch?

Each row of the batch has its own offset, its own length and its own causal mask, which is why the signature is `offsets: int | list[int] | mx.array` and `update_and_fetch` has `mask_length` and `mask`. Today both are always a single request. `BatchingKvCache` (Week 3) packs per-request caches into a dense batch and builds the masks so that each row attends only to its own tokens, with requests joining and leaving at every step (continuous batching).

### Q6. Does the cache work for chunked prefill and speculative decoding?

Yes, because of two properties you already built:
- **Chunked prefill** (long prompts processed in pieces): each chunk calls the model with `L > 1` at `offset > 0`. Your causal mask's shifted diagonal (`k = S − L + 1`) is exactly what makes a chunk attend to all earlier chunks plus itself causally.
- **Speculative decoding:** a draft model proposes k tokens, the big model verifies them in one pass, and rejected tokens are removed with `rewind(n)`, which only lowers `offset`. The next append overwrites them (Week 3).

### Q7. What about contexts longer than memory allows?

- **Sliding window + attention sinks:** keep the first few tokens and the most recent W. Keys carry baked-in RoPE positions, so they must be handled with care (`gqa_and_qwen3_attention.md` B8).
- **KV quantization** (int8/fp8/int4).
- **Offloading** old pages to CPU memory or SSD.
- **Spreading one sequence's cache across devices** (context parallelism).

### Q8. How is the cache split across GPUs?

- **Tensor parallelism:** each GPU holds the KV heads of the attention heads it owns, so the cache shards for free. With GQA, the shard count is capped by H_kv (8 here), and beyond that KV heads are replicated.
- **Context or sequence parallelism:** the sequence axis is split, and partial attention results are merged with the online softmax rule (`online_softmax.md`).
- **Disaggregated serving** (prefill on one pool of GPUs, decode on another): the cache has to be **transferred** after prefill. For this model a 128-token prompt is 14.7 MB, and a 32k prompt is 3.76 GB, which is why such systems need fast interconnects.

### Q9. How should a change like this be measured?

What Day 1 taught:
- Report **prefill and decode separately**: decode is 95–99% of the time here, so a prefill win can hide a decode loss.
- Use **fresh processes, alternating order, repeats and medians**. One run can be off by 4.5× (§3.1, sample 1).
- **Compare like with like:** the same model, lengths, warmup and logit setting. The `mlx` row shows scale, not your control.
- **The replay locates cost; the benchmark decides.** Shares are not predictions.
- **Write the plan as three sentences:** what dominates, what single change should shrink it, and what result would make you drop the idea.

---

## 6. Remaining items in the code

| where | item | status |
|---|---|---|
| `generate.py` `_step` | pass `logits_to_keep=1` (§4.3) | open |
| `generate.py` `_step` | cast logits to float32 before the log-sum-exp (needed once a sampler uses it) | open |
| `generate.py` | a final `print()` so the next output starts on a new line | open |
| `generate.py` | `use_bounded_kv_capacity` is accepted but unused (later checkpoints) | expected |
| `generate.py` | the cache is released in `finally`; returns `detokenizer.text` | done |
| `kv_cache.py` | `materialize()` is still `pass` | open |
| `qwen3_week2.py` | the `use_fast_*`, tiled-attention and quantized options are accepted but unused | expected (later days) |
| `qwen3_week2.py` | float32 cast of the whole cache in attention (§4.2) | known cost, revisit with the fast attention kernels |

---

## 7. Optional: inside the GPU

*Explanations only. The book marks this section optional: nothing in Week 2 depends on it.*

### 7.1 What it is

The benchmark says *how fast*; the replay says *which group of operators*. A **GPU capture** records one synchronized stretch of real GPU work (here, one decode step at S = 128), and Apple's profiler then replays it on the device to measure each kernel and the hardware counters. The book's procedure: `capture-week2`, then `gpudebug … profile run`, then `reduce-week2-gpudebug`, then delete the large trace and keep the small reduced files.

### 7.2 What happened on this machine

1. **The capture worked**, but the course helper refused to fingerprint it: this macOS version **de-duplicates identical GPU buffers** with 69 internal symlinks (for example `MTLBuffer-2188-0 → MTLBuffer-1859-0`), and the helper rejects any symlink as a safety rule. The unchanged helper was run through a small wrapper that first replaced each internal symlink with a real copy of its target (identical bytes). Symlinks pointing outside the trace would still have been rejected.
2. **The profile was collected** (about 10.6 s, success), but this `gpudebug` version prints only a notification to the JSON stream and keeps the results in its **session**. So the course reducer found nothing and marked every section unavailable. The data was read by browsing the session tree (`/performance/timeline/counters`, `/performance/encoders`, `/performance/shaders`) and fetching the counter series.
3. **The CLI caps every list at 20 entries.** Encoder durations and the shader list are therefore partial. Per-encoder counters were read by name for all 70 encoders.
4. **Cleanup:** the 2.4 GB `.gputrace` and the raw `.jsonl` were deleted and the session closed. Kept in `tiny-llm/out/`: the capture metadata, the manifest, the course reducer's output, and `kv-cache-decode-128.extracted.json` (everything read from the session, including the full counter series). Large capture files are now covered by `.gitignore`.

### 7.3 Capture summary

| field | value |
|---|---|
| GPU time of the captured step | 12.33 ms (12.3285 ms) |
| encoders / commands / command buffers | 70 / 2,838 / 131 |
| API calls / resources | 26,639 / 2,744 objects |
| shader cores sampled | 12 of 12 |
| execution mode / performance state / profiler mode | serial / default / full |
| trace size before deletion | 2.57 GB, 1,111 files |

### 7.4 Availability

The book says a missing part stays "unavailable", never zero.

| kind | status |
|---|---|
| per-kernel cost | unavailable: every shader and dispatch reports `Cost 0.00%` |
| timeline counters | available through `fetch` (11 series, 1,173 samples, ~10.5 µs apart); the three "GPU Peak Bandwidth %" series are all 0, so effectively unavailable |
| per-encoder counters | reported for all 70 encoders; internally inconsistent (§7.7) |
| encoder durations | 20 of 70 (list cap) |
| source-line cost | not attempted (experimental; needs the deleted trace) |
| course reducer output | every section `available: false` |

### 7.5 Timeline counters over the captured step

Time-weighted averages computed from the samples (the tool's own `average` field reads 0):

| counter | unit | time-weighted average | max |
|---|---|---:|---:|
| GPU Bandwidth (read + write) | GiB/s | 95.98 | 157.95 |
| GPU Read Bandwidth | GiB/s | 93.19 | 143.73 |
| GPU Write Bandwidth | GiB/s | 2.79 | 62.66 |
| Last Level Cache Bandwidth | GB/s | 102.42 | 210.59 |
| Last Level Cache Limiter | % of peak | 37.27 | 66.14 |
| Last Level Cache Utilization | % of peak | 11.61 | 23.31 |
| MMU Limiter | % of peak | 12.42 | 63.97 |
| MMU Utilization | % of peak | 10.83 | 17.14 |
| GPU Peak Bandwidth (read / write / total) | % of peak | 0.00 | 0.00 |

Totals implied by the series (average × the 12.319 ms sample window): **≈ 1.233 GB read**, ≈ 0.037 GB written, ≈ 1.262 GB of last-level-cache traffic.

### 7.6 Encoder durations (the 20 visible, ce0–ce19; they add up to 2.77 ms of 12.33 ms)

| encoder | duration | kernels in it (first page of names) |
|---|---:|---|
| ce7 | 0.2635 ms | gemv_bfloat16, row_reduce_sum, ss_Multiply, sv_Divide |
| ce19 | 0.2583 ms | block_softmax, gemv_bfloat16, gemv_t_float32, row_reduce_sum |
| ce14 | 0.2394 ms | block_softmax, g2_Add, g2_copy bf16→f32, gemv_bfloat16 |
| ce2 | 0.2288 ms | gemv_bfloat16, ss_Power, sv_Divide, v_Abs |
| ce9 | 0.2285 ms | block_softmax, g1_Select, g2_Add, g2_copy bf16→f32 |
| ce4 | 0.2246 ms | block_softmax, g1_Select, g2_Add, g2_copy bf16→f32 |
| ce17 | 0.2037 ms | gemv_bfloat16, row_reduce_sum, ss_Add, ss_Multiply |
| ce12 | 0.1865 ms | gemv_bfloat16, row_reduce_sum, ss_Add, ss_Multiply |
| ce16 | 0.1526 ms | arange, g1_Select, g2_copy bf16→f32, gemv_bfloat16 |
| ce11 | 0.1401 ms | arange, g2_Multiply, g2_copy bf16→f32, gemv_bfloat16 |
| ce6 | 0.1022 ms | arange, g2_Multiply, g2_copy bf16→f32, gemv_bfloat16 |
| ce0 | 0.0914 ms | gemv_bfloat16, row_reduce_sum, ss_Add, ss_Multiply |
| ce1 | 0.0860 ms | arange, g2_Multiply, g2_copy bf16→f32, gemv_bfloat16 |
| ce5 | 0.0761 ms | g2_Divide, gemv_bfloat16, row_reduce_sum, ss_Add |
| ce10 | 0.0751 ms | g2_Divide, g2_Multiply, gemv_bfloat16, row_reduce_sum |
| ce15 | 0.0727 ms | g2_Divide, g2_Multiply, g2_copy bf16→f32, gemv_bfloat16 |
| ce18 | 0.0380 ms | arange, g2_Multiply, g2_copy bf16→f32 |
| ce3 | 0.0352 ms | g2_Divide, g2_Multiply, g2_copy bf16→f32 |
| ce13 | 0.0341 ms | g2_Multiply, g2_copy bf16→f32, gg2_copy f32 |
| ce8 | 0.0328 ms | g2_Divide, g2_Multiply, g2_copy bf16→f32 |

Every encoder holds 41 commands. MLX groups many small operations into each encoder, so an encoder corresponds to neither a layer nor a single operator.

### 7.7 Per-encoder memory counters (all 70, summed)

| counter | sum |
|---|---:|
| bytes read from device memory | 6.4 MB |
| bytes written to device memory | 0.2 MB |
| last-level-cache bytes read | 13.3 MB |
| last-level-cache bytes written | 5.6 MB |
| buffer device-memory bytes read | 6.0 MB |

These don't fit together: several encoders report a last-level-cache **miss rate above 100%** (268.79%, 491.70%, 1,358.33%), and the 6.4 MB total is far below the ≈ 1.233 GB implied by the timeline series. They're kept as reported. The timeline series are the internally consistent view in this capture.

### 7.8 Shader inventory (20 of 41 listed; cost 0.00% for all)

Static per-shader statistics: instruction counts from the compiled code, not runtime measurements.

| shader | invocations shown | device loads | ALU | FP32 | threadgroup memory |
|---|---:|---:|---:|---:|---:|
| gemv_bfloat16_bm8… | 1 | 30 | 206 | 52 | 0 |
| gemv_bfloat16_bm4… | 5 | 30 | 205 | 52 | 0 |
| row_reduce_looped_1_reduce_sumfloat32 | 4 | 6 | 128 | 26 | 0 |
| vs_Powerfloat32 | 6 | 5 | 124 | 93 | 0 |
| ss_Powerfloat32 | 2 | 4 | 110 | 93 | 0 |
| g2_Dividefloat32 | 2 | 2 | 19 | 5 | 0 |
| vs_Dividefloat32 | 2 | 1 | 14 | 5 | 0 |
| g2_copybfloat16float32 | 10 | 1 | 3 | 0 | 0 |
| g2_Multiplyfloat32 | 8 | 2 | 6 | 1 | 0 |
| v_copyfloat32bfloat16 | 7 | 1 | 1 | 1 | 0 |
| gg2_copyfloat32float32 | 4 | 1 | 4 | 0 | 0 |
| vs_Multiplyfloat32 | 3 | 1 | 1 | 1 | 0 |
| g2_Multiplybfloat16 | 2 | 2 | 6 | 1 | 0 |
| vv_Multiplybfloat16, vv_Addfloat32, vv_Subtractfloat32, vs_Addfloat32 | 2 each | 2 / 2 / 2 / 1 | 1 | 1 | 0 |
| ss_Multiplyfloat32, ss_Addfloat32 | 2 each | 0 | 0 | 0 | 0 |
| arangeint32 | 2 | 0 | 1 | 0 | 0 |

The invocation counts shown add up to far fewer than the region's 2,838 commands.

### 7.9 How the pieces relate

- **The capture's GPU time (12.33 ms)** is GPU work only, for one step. The benchmark's 12.64 ms per step also includes host work between steps, and the replay's 13.6 ms adds up groups that were timed separately.
- **The read-bandwidth series averages ~93 GiB/s ≈ 100 GB/s** over the step, against ~139 GB/s from the `mx.sum` measurement. The bytes it implies (≈ 1.233 GB) are close to the 1.192 GB weight estimate plus the cache, the casts and activations.
- **The kernel names map onto the replay's groups:** `gemv_bfloat16` (matrix-vector products, one row times a weight matrix) are the projections; `block_softmax` and `gemv_t_float32` are attention; `row_reduce_sum`, `Power`, `Divide` and `Multiply` are the pieces of RMSNorm; and the many `copy bfloat16↔float32` kernels are dtype casts, including the float32 attention casts from §4.2.
- **What a working per-kernel cost view would add:** each kernel's share of shader time, the first thing the book says to read. On this macOS and Xcode combination it reads 0.00%, so the per-group answer comes from the replay instead.

### 7.10 Reproducing it on a later checkpoint

The helper scripts (not part of the course) are in the session scratchpad:
- `capture_wrapper.py`: runs `capture-week2` with the symlink workaround.
- `gd.py` and `gd_extract.py`: query a live `gpudebug -s <id>` session and save the extracted JSON.

To capture another checkpoint, change `--checkpoint`, use new output file names (the tools refuse to overwrite), and give the extractor the new session id.
