# Attention at scale: parallelism, optimality, and modern techniques

Notes after finishing tiny-llm Week 1 Day 1 (`scaled_dot_product_attention_simple` + `SimpleMultiHeadAttention`), December 2026.
Companion to `online_softmax.md`.

Measurements: Apple M6 GPU, MLX 0.32.4, float16, batch 1, H = 32 heads, D = 128 per head (E = 4096). Numbers are single runs on one machine. Trust the *ratios* more than the exact milliseconds.

---

## 1. "Send each head to its own thread": that's already happening

On **one GPU**, the current code already runs all heads in parallel. After the reshape and transpose, Q has shape `N × H × L × D`, and `q @ kᵀ` is a **batched matmul**: MLX treats `N × H` as a batch of independent matrix products and launches **one kernel for all of them**. Inside that kernel the GPU splits the work into many small tiles, spread over thousands of threads. Heads and batch items are just one way the work gets divided.

So the GPU's unit of parallelism is the **tile**, not the head. That's why splitting attention by hand into "one kernel per head" would be **slower**:

- Each head's work is small. In the Day 1 test, one head is an `11 × 9` by `9 × 11` product, far too little to fill a GPU.
- Every extra kernel launch has a fixed overhead.
- A GPU is fast only when one kernel has enough independent work to keep every core busy. Batching all heads (and batch items) into one call is how you give it that.

**Takeaway:** within one device, "parallelise over heads" is what the batched matmul already does, at a finer grain than you'd manage by hand.

---

## 2. Heads across *multiple* GPUs: tensor parallelism

Across **several devices**, splitting by heads is a real, standard technique, called **tensor parallelism**. It's the Megatron-LM scheme, and it fits multi-head attention naturally because **heads don't interact until the output projection**.

With G GPUs and H heads, each GPU gets H/G heads:

```
GPU g holds:  rows of Wq, Wk, Wv for its heads   ("column-parallel": each GPU outputs its own heads)
              the matching columns of Wo          ("row-parallel":    each GPU produces a partial sum)

every GPU:    x (full copy) → its Q, K, V heads → attention on its heads → partial = its_heads @ Wo_slice
then:         output = Σ_g partial_g              ← one all-reduce across GPUs
```

In terms of the Day 1 code: the reshape that splits `H·D` into heads *is* the split point. Each GPU runs the same `__call__` on fewer heads, and the "concat then `@ Wo`" step becomes "each GPU multiplies its slice, then sum across GPUs". Concatenating and then multiplying gives the same result as multiplying each slice and summing.

**Limits:**

| limit | why |
|---|---|
| Parallelism is capped by the number of heads | You can't split 32 heads over 64 GPUs. With **GQA** (few K/V heads, see §6) the cap is effectively the K/V head count, and K/V heads have to be replicated beyond it. |
| One all-reduce per attention block (and per MLP) | That's communication every layer, so it only pays off with a very fast link between GPUs (NVLink inside one server). Across slower networks it's usually a loss. |
| Weak during decode | Generating one token is very little compute per layer, so the per-layer communication becomes a large share of the time. |

So yes, head splitting is "the obvious way", and it's genuinely used. But it's one axis of several, and usually not the first one picked.

---

## 3. The other parallelism axes

| strategy | what gets split | what's communicated | typical use |
|---|---|---|---|
| **Data parallel** | the batch (N) | gradients (training); nothing (inference replicas) | the default; first thing to scale |
| **Tensor parallel** (§2) | heads / weight matrices inside a layer | all-reduce every layer | models too big for one GPU, fast interconnect |
| **Pipeline parallel** | layers (GPU 1 runs layers 1–12, GPU 2 runs 13–24, …) | activations between stages | very large models, slower interconnect; costs "bubbles" of idle time |
| **Sequence / context parallel** | the sequence (L) | K/V blocks (Ring Attention) or an all-to-all (DeepSpeed-Ulysses) | very long contexts that don't fit one device |
| **Expert parallel** | MoE experts | all-to-all token routing | mixture-of-experts models (the repo has a `moe.py`) |

Two of these build directly on things you already know:

- **Ring Attention** splits the sequence across GPUs. Each GPU keeps its query block and passes K/V blocks around a ring, merging each incoming block with the **online softmax** update from `online_softmax.md`. It's the multi-GPU version of FlashAttention's tiling.
- **DeepSpeed-Ulysses** starts with the sequence split, does an all-to-all so each GPU holds *all* positions for *some heads*, runs ordinary attention, then all-to-alls back. That's head splitting again, used as a step inside sequence parallelism.

Real large-scale systems **combine** these ("3D/4D parallelism"): for example tensor parallel within a server, pipeline parallel across servers, data parallel across replicas. Which one to use depends on the bottleneck: memory per device, communication bandwidth, or sequence length.

**On a Mac:** there's one GPU sharing memory with the CPU, so none of this applies inside one machine. MLX does support distributed execution across several Macs, but for this course everything is single-device.

---

## 4. Is the current implementation optimal? No, and here's by how much

### Where the work goes (FLOPs)

For one sequence of length L, embedding E, with H·D = E:

```
projections (Wq, Wk, Wv, Wo):  4 matmuls × 2·L·E·E   = 8·L·E²
attention core (QKᵀ and P·V):  2 matmuls × 2·L²·E    = 4·L²·E
ratio core / projections       = L / (2E)
```

With E = 4096, the attention core only dominates the FLOPs beyond L ≈ 8k (≈ 16k with a causal mask, which halves the useful work). So for short contexts, **projections are most of the arithmetic**, and attention-specific tricks matter less than you'd expect. For long contexts it's the reverse, and the `L²` term in time and memory takes over.

### Measured: our SDPA vs MLX's fused kernel (causal, f16, H = 32, D = 128)

| L | ours | `mx.fast` SDPA, dense mask | `mx.fast` SDPA, `mask="causal"` | ours: peak memory | fast: peak memory |
|---|---|---|---|---|---|
| 1024 | 4.9 ms | 1.4 ms | **0.8 ms** | 0.10 GB | 0.04 GB |
| 4096 | 82 ms | 23 ms | **8.9 ms** | 1.24 GB | 0.17 GB |
| 8192 | 318 ms | 128 ms | **37 ms** | **4.70 GB** | 0.47 GB |

At L = 8192, the all-heads score matrix alone is 32 × 8192² × 2 bytes = **4.3 GB**. Our version writes it to DRAM (more than once). The fused kernel never does.

### What accounts for the gap

1. **The L × L matrix in DRAM → FlashAttention.** Ours materialises scores and probabilities (`N·H·L²` values), so memory grows as **L²** and every pass over them is DRAM traffic. A fused kernel tiles Q, K and V, keeps scores on-chip, and uses online softmax with a rescaled output accumulator. Peak memory drops from 4.7 GB to under 0.5 GB, and it becomes **O(L)**. The full argument is in `online_softmax.md` §6.

2. **Kernel fusion.** Ours is about 5 separate kernels (matmul, scale, add mask, softmax, matmul), each with a DRAM round trip. Fusing them is the same lesson as the softmax notes, now applied across the whole attention.

3. **A dense mask vs a causal mask computed in the kernel: 128 → 37 ms at L = 8192.** A dense mask is an extra `L × L` array to *read*. With `mask="causal"`, the kernel computes "is column > row?" itself, reads nothing, and **skips tiles that are entirely masked**: about half of all tiles, the upper triangle. Never computing what the mask would throw away is a separate win on top of fusion.

4. **Scale Q, not the scores.** `(q @ kᵀ) * scale` multiplies `L × L` values. `(q * scale) @ kᵀ` gives the same result and multiplies `L × D` values. With L = 8192 and D = 128 that's 64× fewer multiplies. In a fused kernel the difference vanishes; unfused, it's a free improvement.

5. **Fused QKV projection** (self-attention only, where query = key = value = x). Concatenate `Wq, Wk, Wv` into one `3E × E` matrix, do one matmul, and split the result:

   | tokens | 3 separate matmuls | 1 fused QKV matmul |
   |---|---|---|
   | 1 (decode) | 0.93 ms | 0.90 ms |
   | 128 | 1.37 ms | 1.33 ms |
   | 2048 (prefill) | 19.9 ms | **12.1 ms** |

   That's a large win for prefill here (consistent across reruns) and roughly nothing for decode. One bigger matmul gives the GPU more work per launch, and the input `x` is read once instead of three times. Why the gap is *this* large at 2048 probably comes down to how MLX tiles and schedules those particular shapes. I haven't verified that.

6. **Lower precision.** float16 or bfloat16 halves the bytes moved and uses faster matrix hardware. Quantised weights (int8/int4) cut it further. Since much of inference is memory-bound (§5), bytes moved translate fairly directly into time. The repo's `quantize.py` covers this.

**Verdict:** the Day 1 implementation is **mathematically right and deliberately simple**. Every one of these optimisations computes the same function. They change *where data lives* and *how much of it moves*, not the math.

---

## 5. Prefill vs decode: two different bottlenecks

LLM inference has two phases, and they're limited by different things:

- **Prefill** processes the whole prompt at once (L large). Big matmuls, **compute-bound**. FlashAttention, fusion and causal tile-skipping (§4) matter most here.
- **Decode** generates one token at a time (1 query vs L cached keys). Tiny matmuls, **memory-bound**: the time goes into *reading* weights and the K/V cache.

Measured decode step (1 query, cache of 8192 tokens, H = 32, D = 128, f16):

| | time | reads 134 MB of K/V at |
|---|---|---|
| ours | 1.26 ms | ~106 GB/s |
| `mx.fast` SDPA | 1.19 ms | ~113 GB/s |

**Nearly identical.** With one query row the score "matrix" is just `H × 1 × L`, so there's no large intermediate to avoid. Both versions spend their time reading K and V, and both run at roughly the same memory bandwidth. **FlashAttention-style fusion barely helps decode.** To speed decode up, you have to **read fewer bytes**, or **get more useful work out of each byte you read**.

The projection numbers make the same point. 1 token took 0.90 ms and 128 tokens took 1.33 ms: **128× the work for 1.5× the time**. Each step has to read all the weights regardless, so the extra tokens are nearly free.

### Techniques that target decode

| technique | idea | effect |
|---|---|---|
| **KV cache** | store each token's K and V, so a new token computes only its own | avoids recomputing O(L) per step; essential, and the baseline everything else builds on (`kv_cache.py`) |
| **GQA / MQA** | several query heads share one K/V head (MQA: all share one) | K/V cache and K/V reads shrink by the group factor; Qwen uses GQA (`scaled_dot_product_attention_grouped`) |
| **MLA** (DeepSeek) | store a compressed low-rank latent instead of full K/V | an even smaller cache, at the cost of extra compute to expand it |
| **KV cache quantisation** | store K/V in int8/fp8/int4 | fewer bytes read per step |
| **Batching / continuous batching** | decode many requests together | the weights read for each step serve many tokens, the 1.5× vs 128× effect above (`batch.py`) |
| **Paged attention** (vLLM) | store the KV cache in fixed-size pages with a block table, like OS virtual memory | no fragmentation or over-allocation, so more sequences fit in a batch; it's about memory *management*, not FLOPs (`paged_kv_cache.py`, `paged_attention`) |
| **Flash-decoding** | split the long K/V sequence across GPU thread groups, then merge the partial results with a log-sum-exp | with batch × heads too small to fill the GPU, parallelises along L instead; same merging math as online softmax |
| **Speculative decoding** | a small draft model proposes several tokens; the big model checks them all in one pass | turns several memory-bound steps into one slightly larger step |

Many of these line up with files already in the repo (`kv_cache.py`, `paged_kv_cache.py`, `batch.py`, `quantize.py`, `scaled_dot_product_attention_grouped`, `paged_attention`). The course seems to work through them in later weeks.

---

## 6. Changing the math (as opposed to optimising it)

Everything above computes **exactly** the same attention. Some modern models change the attention itself to escape the `L²` cost:

- **Sliding-window attention:** each token sees only the last W tokens. Cost O(L·W), and the cache stays bounded. Often alternated with full-attention layers.
- **Sparse / block-sparse patterns:** attend to selected blocks (local plus some global tokens).
- **Linear attention and state-space models** (Mamba-style): replace softmax attention with a recurrence that keeps a fixed-size state. O(L) time, O(1) memory per step, but a different model with different quality trade-offs.
- **Hybrids:** mostly linear or windowed layers, with a few full-attention layers kept for precise long-range lookups.

These are architecture choices, made when the model is trained. They aren't optimisations you can apply to a trained model like Qwen.

---

## 7. Other points worth knowing

- **Why multiple heads at all?** Not for parallelism. That's a happy side effect. Heads let the model attend to several things at once (different positions, different kinds of relationships), each in its own D-dimensional subspace, for the same total cost as one wide head.
- **Self-attention vs cross-attention shapes.** The Day 1 code reshapes K and V using the *query's* length L. That works for self-attention, but in cross-attention (or decode with a KV cache) K and V have a different length S. Use `key.shape` for them, or `-1`. This comes up as soon as the KV cache arrives.
- **`head_dim` from the weights.** `wq.shape[0] // num_heads` is the robust choice. Some models (including some Qwen3 sizes) set `H·D ≠ E`, so `hidden_size // num_heads` would be wrong for them.
- **Benchmark with large shapes.** The test shapes (L = 11, D = 9) are pure launch overhead and tell you nothing about performance.
- **The GPU float32 precision issue** (see `online_softmax.md` §8): on this machine, float32 GPU matmuls run at roughly 2⁻¹⁰ relative precision. Tight float32 tests can fail on GPU even when the code is correct.

---

## 8. Summary

| question | short answer |
|---|---|
| Should I put heads on different threads? | Already done: the batched matmul runs all heads in one kernel, and GPU threads work on tiles. Per-head kernels would be slower. |
| Heads on different GPUs? | Yes: **tensor parallelism**, one all-reduce per layer. Standard inside a server with fast links, capped by the (K/V) head count, weaker for decode. |
| Is it the best parallelism? | One axis of several (data, tensor, pipeline, sequence, expert). Real systems combine them based on memory, bandwidth and sequence length. |
| Is our attention optimal? | No. Prefill is 2.5–9× slower (depending on dense vs in-kernel causal mask) and uses up to 10× more memory than the fused kernel. Main fixes: FlashAttention (no L × L in DRAM), fusion, causal tile-skipping, scaling Q, fused QKV, lower precision. |
| What about generation (decode)? | Memory-bound. Fusion barely helps (1.26 vs 1.19 ms). What helps is reading fewer bytes (GQA, MLA, KV quantisation) and amortising each read (batching, speculative decoding), with paged KV caches to fit bigger batches. |
| Can attention itself be made sub-quadratic? | Only by changing the model: sliding window, sparse, linear/state-space, hybrids. |
