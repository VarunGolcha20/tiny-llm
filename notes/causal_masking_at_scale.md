# Causal masking at scale: not computing what you throw away

Notes after Week 1 Day 3 (`causal_mask`, grouped attention, Qwen3 attention), December 2026.
Companions: `online_softmax.md`, `attention_parallelism_and_optimality.md`.

Measurements: Apple M6 GPU, MLX 0.32.4, float16, batch 1, H = 32, D = 128. Single runs on one machine; trust the ratios more than the milliseconds.

---

## 1. Where the waste actually is

A small correction to the framing first. The zeros in the **mask** are the *allowed* positions. The masked positions hold `-inf`. The waste lives in the `-inf` half, and it turns into zeros only *after* softmax:

```
scores = (q * scale) @ kᵀ        # computes all L × S dot products, including the future ones
scores = scores + mask           # adds -inf to the upper triangle
P      = softmax(scores)         # exp(-inf) = 0, so the upper triangle of P is all zeros
out    = P @ v                   # multiplies those zeros by V and adds them in
```

For `L = S`, the masked region is `L(L−1)/2` of the `L²` entries, **almost exactly half**. Our implementation:

1. **Computes** those dot products in `q @ kᵀ`.
2. **Builds and stores** a dense `L × S` mask array, just to say "ignore the upper triangle".
3. **Reads** that mask and adds it to the scores.
4. **Runs `exp`** on `-inf` values and **multiplies zeros by V**.

So roughly half the FLOPs of both matmuls, plus an `L × S` mask in memory that gets read on every call, all to produce values that don't affect the output.

---

## 2. How real systems handle it

### 2.1 Skip whole tiles (the main trick)

Fused attention kernels (FlashAttention and its descendants, `mx.fast.scaled_dot_product_attention`) already work in **tiles**: a block of queries × a block of keys at a time (see `online_softmax.md` §6). With a causal mask, every tile falls into one of three cases:

```
            key blocks →
          ┌────┬────┬────┬────┐
query  q0 │ ◩  │ ·  │ ·  │ ·  │   ■ fully visible: compute, no mask needed
blocks q1 │ ■  │ ◩  │ ·  │ ·  │   ◩ on the diagonal: compute, apply the mask inside the tile
  ↓    q2 │ ■  │ ■  │ ◩  │ ·  │   · fully masked: SKIP (never loaded, never computed)
       q3 │ ■  │ ■  │ ■  │ ◩  │
          └────┴────┴────┴────┘
```

- **Above the diagonal:** the kernel simply doesn't run that iteration of its loop. Nothing is loaded and nothing is computed.
- **Below the diagonal:** no mask is needed at all, so it's the fast path.
- **On the diagonal:** the only tiles that need per-element masking. Only these still waste some work (about half of each diagonal tile).

With `T = L / block_size` tiles per side, the kernel computes `T(T+1)/2` tiles instead of `T²`. As tiles get smaller relative to L, that approaches **½**.

### 2.2 Never materialise the mask

There's no `L × S` mask array at all. Inside a diagonal tile the kernel computes, for each element:

```
allowed = (key_index <= query_index + (S − L))     # the same shifted diagonal as our causal_mask
```

from the thread's own row and column indices. That's a comparison in registers: zero memory, zero bytes read. (The `+ (S − L)` offset is exactly the `k = S − L + 1` diagonal shift you worked out for `causal_mask`.)

### 2.3 Measured on your machine

| | L = 2048 | L = 8192 |
|---|---|---|
| no mask: full `L × L` work | 4.3 ms | 82.8 ms |
| dense all-zero mask: same work, plus reading a mask | 4.8 ms | 123.8 ms |
| dense causal mask: kernel can't tell what's masked, so no skipping | 4.7 ms | 111.5 ms |
| **`mask="causal"`: computed in the kernel, tiles skipped** | **2.2 ms** | **34.0 ms** |

How to read this:

- **Causal skipping roughly halves the time or better:** 2.0× faster than no mask at 2048 and 2.4× at 8192. Half the tiles explains 2×. I haven't pinned down where the extra beyond 2× at 8192 comes from (plausibly better cache behaviour with less data in flight).
- **A dense mask is worse than no mask, even all zeros.** Reading a 134 MB fp16 mask at ~110 GB/s should cost only about 1–2 ms, yet the dense versions are 30–40 ms slower at 8192. So MLX most likely uses a slower, more general kernel when it receives an arbitrary mask array. Either way, a dense mask array is expensive.
- **A dense mask *containing* a causal pattern gets no benefit.** The kernel can't know the array is triangular, so it can't skip anything. The structure has to be **declared** (`"causal"`), not **encoded** in data.

**Takeaway:** pass structure, not data. Declaring "causal" lets the kernel both skip work and avoid memory traffic.

### 2.4 The same idea for other mask shapes

The general version: **work out which tiles are entirely masked, and skip them.**

- **Sliding-window attention** (each token sees the last W tokens): only tiles in a diagonal band of width ≈ W are computed. Cost goes from O(L²) to O(L·W).
- **Packed sequences / document masking:** several short sequences are concatenated into one long row to avoid padding. The mask is **block-diagonal** (causal within each document, nothing across documents). Variable-length kernels (FlashAttention's "varlen" mode) take the document boundaries as offsets and only compute within each document.
- **PyTorch FlexAttention:** you write the mask as a small function `(batch, head, q_idx, kv_idx) → allowed?`. It precomputes a **block mask** (which tiles are empty, full or partial) and compiles a kernel that skips empty tiles and applies the function only in partial ones. It generalises the causal trick to any pattern.

---

## 3. When the mask costs nothing anyway: decode

During **decode** (one new token at a time with a KV cache), the query is the newest token, so it may see *every* cached key. Its row of the causal mask is all zeros (all allowed).

So in decode, **causality is free**. It's enforced by *what's in the cache* (only past tokens exist yet), not by a mask. The causal-waste problem is purely a **prefill** problem (processing many query positions at once).

**Chunked prefill** sits in between. A long prompt is processed in chunks of C tokens, often interleaved with other users' decode steps so they aren't stalled. Chunk c attends to all earlier chunks (fully visible) plus itself (causal), so its mask is `(C, past + C)`: exactly the `S > L` shifted-diagonal mask from Day 3. Kernels skip the masked tiles the same way.

---

## 4. Why we accept "wasted" causal compute in training

The opposite view is worth knowing. The causal mask is what makes training efficient. One forward pass over a sequence of length L produces **L next-token predictions at once**, all in parallel ("teacher forcing"). Without the mask, you'd need L separate passes over growing prefixes to get the same L training signals. Paying for a half-empty `L × L` matrix (or nothing, with tile skipping) is far cheaper than that.

---

## 5. Related questions on scale and distribution, with answers

### Q1. Exactly how much does causal tile skipping save?

Element-wise, the useful fraction is `L(L+1)/(2L²) ≈ ½`. At tile level with T tiles per side, `T(T+1)/2` of `T²` tiles run, and T diagonal tiles each waste about half their work. For L = 8192 and 128-wide tiles, T = 64: 2080 of 4096 tiles run (50.8%). The savings are about 2× on the attention core (§2.3 measured 2.0–2.4×). Projections and the MLP get no savings, so the end-to-end gain is smaller.

### Q2. Does causality create uneven work, and does that matter?

Yes. Query block `i` does `i + 1` tiles of work, so the last query block does T times as much as the first. **Inside one GPU**, if each threadgroup takes one query block, the threadgroups with early blocks finish quickly and sit idle while the late ones grind on. Kernels counter this by giving each threadgroup a mix of light and heavy work, or by launching the heaviest blocks first so the light ones fill in the gaps at the end. Details vary by kernel.

### Q3. And across GPUs in sequence parallelism?

It gets worse. If GPU g holds a contiguous slice of the sequence, the GPU holding the end of the sequence does far more causal work than the one holding the start. The fix is to **interleave**: give each GPU one chunk from the front and one matching chunk from the back ("zigzag" sharding), or a strided pattern ("striped attention"), so every GPU has the same share of the triangle. With a causal mask, plain contiguous Ring Attention is load-imbalanced. Balanced partitioning is standard.

### Q4. A batch of prompts with different lengths: how is padding waste avoided?

Padding every prompt to the longest wastes compute on pad tokens, and masking them out still costs FLOPs in a naive kernel. Real systems use:

- **Packing:** concatenate sequences into one row with a block-diagonal mask (§2.4).
- **Variable-length kernels:** pass offsets marking where each sequence starts, so no padding exists at all.
- **Continuous batching:** in serving, sequences join and leave the batch at each step instead of waiting for the slowest one (`batch.py` in the repo).

### Q5. Why not compute only the triangle as one smaller computation?

GPUs (and Apple's matrix units) are efficient only on **rectangular tiles** with regular memory access. A "triangular matmul" would have irregular rows (row i has i + 1 entries), bad memory patterns and poor hardware use. Tiling with skipping keeps every computed tile rectangular and dense, and accepts a small waste on the diagonal. **Tile size is the trade-off:** smaller tiles waste less on the diagonal but use the hardware less efficiently.

### Q6. `-inf` or a large negative number in the mask?

`-inf` is exact (`exp(-inf) = 0`) and works in fp16/bf16. But a row that is masked *entirely* gives `softmax` of all `-inf`, which is `0/0 = NaN` (we saw this in `my_softmax3`). Many codebases use a large finite negative instead (the dtype's minimum, or something like `-1e9` in fp32), or explicitly zero such rows. Causal masks never fully mask a row (a query always sees itself), but padding and document masks can.

### Q7. Prefill and decode have different bottlenecks. Do real systems split them?

Increasingly, yes. Prefill is compute-bound (big matmuls). Decode is memory-bound (reading weights and the KV cache, `attention_parallelism_and_optimality.md` §5). Running both on the same GPUs means one interferes with the other: a long prefill stalls everyone's decode. Two approaches:

- **Chunked prefill** (§3): slice prefills into pieces and mix them into decode batches, so each step stays balanced.
- **Disaggregated serving:** separate pools of GPUs, one tuned for prefill and one for decode, with the KV cache transferred between them after prefill.

### Q8. Many requests share the same system prompt. Do we recompute it every time?

No. With **prefix caching**, the KV cache for a shared prefix is computed once and reused by every request that starts with it. SGLang's RadixAttention organises cached prefixes as a tree, so partial matches are reused too. It works because of causality: a token's K and V depend only on the tokens before it, so a shared prefix has the same K/V in every request. Paged KV caches (`paged_kv_cache.py`) make sharing cheap: two requests just point at the same pages.

### Q9. What if the KV cache for one long sequence doesn't fit on one GPU?

Spread it out. **Context-parallel decode** keeps each GPU's share of K/V where it is. Every GPU computes attention of the new query against its share, then the partial results are merged with the same max/sum rescaling as online softmax (flash-decoding's log-sum-exp merge, across devices). The alternatives are **offloading** old KV pages to CPU memory or SSD and fetching them when needed, or shrinking the cache with GQA/MLA/quantisation.

### Q10. Does GQA interact with causal masking?

Only in a helpful way. The mask depends only on (query position, key position), not on the head, so one `(L, S)` mask broadcasts across all heads and groups. That's why your grouped attention could use `causal_mask(L, S)` directly without reshaping. In a fused kernel, the query heads sharing one K/V head can be processed together, so each K/V tile is loaded once and used for G heads. The causal skip decision is the same for all of them.

---

## 6. Summary

| problem | naive cost | what real systems do |
|---|---|---|
| upper-triangle scores computed then discarded | ~½ of attention FLOPs wasted | skip fully masked tiles (`T(T+1)/2` of `T²` computed) |
| dense `L × S` mask array | memory + reads every call, slower kernel path | no mask in memory: compare indices in registers (`mask="causal"`) |
| measured (L = 8192) | 111 ms (dense causal mask) | **34 ms** (in-kernel causal) |
| other structured masks | same waste | tile skipping for sliding window, document/varlen, FlexAttention block masks |
| decode | none: the single query sees everything | causality comes from the cache contents |
| uneven work from causality | idle threads / GPUs | mixed scheduling, zigzag/striped sharding |
| padding in batches | wasted tokens | packing, variable-length kernels, continuous batching |

The idea underneath all of it, the same one as in the other two notes: **give the kernel the *structure* of the problem (causal, windowed, which documents), not a big array describing it.** Structure lets it skip work and avoid moving data. A dense array only adds memory traffic.
