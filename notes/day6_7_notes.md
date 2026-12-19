# Days 6–7 notes: the generation loop and sampling

Written after `simple_generate` (Week 1 Day 6) and `make_sampler` (Week 1 Day 7), December 2026. Qwen3 is the running example, but the ideas apply to any autoregressive language model.
Companions: `day5_notes.md` (whole-model costs, KV cache), `online_softmax.md`, `gqa_and_qwen3_attention.md` (bf16 softmax precision).

Measurements: Apple M6 GPU, MLX 0.32.4, Qwen3-0.6B (4-bit checkpoint), vocabulary V = 151,936, batch 1. Single runs; trust the ratios more than the milliseconds.

---

## 1. The loop, for any autoregressive model

A language model is a function: **prefix of tokens → probability distribution over the next token.** Generation is just calling it repeatedly:

```
ids = tokenize(prompt)                       # chat template already applied
while not stopped:
    logits   = model(ids)[:, -1, :]          # only the last position predicts the next token
    logprobs = log_softmax(logits)           # normalize (in float32)
    next_id  = sampler(logprobs)             # policy: greedy, temperature, top-k, top-p, ...
    if next_id == EOS: break                 # stopping rule
    ids.append(next_id)
    stream(detokenizer.add(next_id))         # incremental text output
flush(detokenizer)                           # release buffered text
```

Everything else in LLM inference falls into one of two kinds:

- **Efficiency:** the same distribution, computed faster. KV cache, quantization, batching, fused kernels, speculative decoding.
- **Policy:** which token to pick from the distribution, and when to stop. Sampling, stop rules, penalties, constrained decoding.

This holds for GPT-style, Llama, Qwen and Mistral models. In encoder–decoder models (T5, Whisper), the decoder runs this loop while the encoder output is computed once and reused. Models that **aren't** autoregressive (diffusion LMs, masked LMs) or that predict several tokens at once (multi-token prediction heads) change the loop itself. For everything else, this is the whole picture.

---

## 2. Prefill and decode, and how to measure them

- **Prefill:** the first call processes the whole prompt at once (many tokens, compute-bound). It sets the **time to first token (TTFT)**.
- **Decode:** each later call adds one token (memory-bound: reading weights, and with a cache, the KV cache). It sets the **inter-token latency (ITL)**, also called time per output token, and from it **tokens per second**.

Users feel TTFT as "how long before it starts" and ITL as "how fast it types". Serving systems tune for both, plus **throughput** (total tokens/s across all users).

### Measured: your loop vs mlx-lm (17-token prompt, 100 new tokens, greedy)

| | first token | step 50 | step 99 | 100 tokens | tok/s |
|---|---|---|---|---|---|
| yours (no KV cache, bf16 weights) | 54 ms* | 23.7 ms | 29.0 ms | 2.27 s | **44** |
| mlx-lm `generate` (KV cache, 4-bit) | | | | 0.49 s | **202** |

\* The first call also pays one-time warm-up costs, so it overstates the real prefill time.

Your steps get **slower as the text grows** (23.7 → 29.0 ms), because each step reprocesses the whole prefix. mlx-lm is 4.6× faster for two reasons covered in `day5_notes.md` Q1 and Q3: a **KV cache** (each step processes only the new token) and **4-bit weights** (3.8× fewer bytes read per step). Week 2 builds both.

---

## 3. Normalizing: why log-probabilities, and why float32

The model outputs **logits**, unnormalized scores. `_step` turns them into log-probabilities:

```
logprobs = logits − logsumexp(logits),     logsumexp(z) = m + log Σ exp(z − m),  m = max(z)
```

**Why log-probabilities rather than probabilities?**
- Filters work naturally in log space: masking is `−inf`, and temperature is a division (§6).
- They avoid underflow: a token with probability 10⁻⁴⁰ is just −92 in log space.
- They add across steps: the log-probability of a whole sequence is the **sum** of per-token log-probs, which beam search, scoring and speculative decoding all use.

**Why float32:** the sum runs over the whole vocabulary, 151,936 terms here. Measured on one row:

| log-softmax computed in | Σ exp(logprobs) |
|---|---|
| bf16 | **0.9767** (2.3% of the probability mass lost) |
| float32 | 1.000000 |

That error is the summation swamping described in `gqa_and_qwen3_attention.md` B7. Greedy decoding doesn't care (argmax isn't affected), but every sampler does. Cast the logits to float32 before normalizing; it costs microseconds.

---

## 4. Stopping rules

- **EOS:** stop when the model **generates** an end token. An EOS that's already in the prompt is just context. In chat models the "end of turn" token is often different from the tokenizer's document-end token (for Qwen it's `<|im_end|>`), and some models list **several** stop ids in their generation config. Real loops check against a set of ids.
- **`max_tokens`:** a hard budget on new tokens, the safety net against loops that never end.
- **Stop strings** (e.g. `"\nUser:"`): these are checked on the **text**, not on token ids, because a string can be split across tokens in many ways. Streaming makes it harder: you have to **hold back** text that might be the beginning of a stop string until you know it isn't, or you'd print half of a stop sequence.

---

## 5. Streaming detokenization

Turning tokens back into text incrementally is harder than it looks:

| tokenizer family | how text is stored | why it buffers |
|---|---|---|
| **byte-level BPE** (GPT-2, Llama 3, Qwen) | tokens are UTF-8 **byte** sequences | a multi-byte character (é, 中, an emoji) can be split across tokens, so incomplete bytes have to wait |
| **SentencePiece** (Llama 2, Mistral, T5) | `▁` marks a word-initial space; byte fallback for rare characters | word boundaries and byte fallbacks need the next token to resolve |

mlx-lm's `BPEStreamingDetokenizer`, used for Qwen, keeps text in an `_unflushed` buffer while the decoded bytes end in an incomplete character (`�`) or the token is a lone space. `last_segment` returns only **released** text. That's why the loop must call `finalize()` and print once more after it exits: otherwise a buffered tail (half an emoji, a trailing space) is silently lost.

**Why incremental:** the naive way, re-decoding the whole token list every step and printing the difference, costs O(n) per step and O(n²) per response. The streaming detokenizer does O(1) work per token.

**Chat templates:** the prompt passed to `simple_generate` already has the chat template applied (role markers, special tokens). That's why encoding uses `add_special_tokens=False`: otherwise the special tokens would appear twice. Every model family has its own template, so use the tokenizer's `apply_chat_template` instead of writing one by hand.

---

# Part 2: Sampling

## 6. Temperature, formally

With log-probabilities `ℓ_i = log p_i`, temperature sampling draws from `softmax(ℓ / T)`:

```
softmax(ℓ/T)_i = exp(log p_i / T) / Σ_j exp(log p_j / T) = p_i^{1/T} / Σ_j p_j^{1/T}
```

So **temperature raises every probability to the power 1/T and renormalizes**:

- `T = 1`: unchanged.
- `T < 1`: sharper. Large p grow relative to small ones. As `T → 0` all the mass goes to the argmax, which is greedy decoding (why `temp == 0` is special-cased).
- `T > 1`: flatter. As `T → ∞` it approaches uniform.

**Dividing log-probs or dividing logits gives the same result:** `ℓ = z − lse(z)`, and dividing by T only scales the constant shift `lse(z)/T`, which softmax ignores. So it doesn't matter which one the sampler receives.

## 7. Truncation filters: top-k, top-p, min-p

Temperature alone can still pick from the long tail of thousands of near-zero tokens, and occasionally does, producing nonsense. Truncation filters cut the tail off first:

| filter | keeps | adapts to the distribution? | needs a sort? |
|---|---|---|---|
| **top-k** | the k most likely tokens | no: k = 50 even when one token has 99% | partial (`argpartition`) |
| **top-p (nucleus)** | the smallest set with cumulative probability ≥ p, **including** the token that crosses p | yes: few tokens when confident, many when unsure | **full sort** |
| **min-p** | tokens with `p_i ≥ min_p · p_max` | yes: the threshold scales with the top token | **no**: one max and one comparison |

**How top-p is implemented** (your `make_sampler`): `argsort` descending → `take_along_axis` (gather into sorted order) → `exp` → `cumsum − probs` (the mass *before* each token) → keep where it's `< p` → `put_along_axis` with the same indices (scatter back to vocabulary order). The pattern "sort, work in sorted order, scatter back" shows up all over ML code.

### The order matters, and libraries differ

The course's order is **top-k → top-p → temperature**. Applying temperature *first* changes which tokens fall inside the top-p set, because temperature reshapes the cumulative sums. Hugging Face's generation code, for example, applies temperature before top-k/top-p by default. So **the same `temperature`/`top_p` settings can give different distributions in different libraries.** Check the order when comparing outputs across frameworks.

## 8. What sampling costs

Measured per token on a `(1, 151,936)` float32 log-prob row:

| sampler | time per token |
|---|---|
| greedy (argmax) | 0.14 ms |
| temperature only | 0.22 ms |
| top-k 50 | 0.42 ms |
| top-p 0.9 (full argsort) | 0.49 ms |
| top-k 50 + top-p 0.9 | 0.62 ms |
| min-p 0.05 (no sort) | 0.27 ms |

Against your 24 ms decode step, that's 1–3%, so it doesn't matter yet. Against mlx-lm's ~5 ms step, top-k + top-p is **~12%** of every token. Once the model is fast, the sampler matters. Ways production systems keep it cheap:

- **Prefilter with top-k before top-p**, so the sort runs on k candidates instead of V.
- **Prefer filters that don't need a sort** (min-p), or use partial sorts.
- **Fuse** normalization, filtering and sampling into one kernel, which avoids several passes over the V-length row (the "count passes over memory" lesson again).

## 9. How a categorical draw works, and the Gumbel-max trick

Two standard ways to sample index i with probability p_i:

1. **Inverse CDF:** draw `u ~ Uniform(0, 1)`, compute the cumulative sum, return the first index where it exceeds u. That needs a scan over V.
2. **Gumbel-max:** draw independent `G_i = −log(−log U_i)` and return **`argmax_i (log p_i + G_i)`**. This gives an exact sample from p.

Gumbel-max turns sampling into "add noise, take an argmax". That's element-wise plus one reduction, so it's trivially parallel and fuses easily. It also makes sampling **distributable** (Q4). Temperature fits right in: `argmax(ℓ_i / T + G_i)`.

## 10. Reproducibility

- **Seeds:** with a fixed random seed, the same inputs give the same samples (the Day 7 seeded test checks this, and that different seeds diverge).
- **But results can still change** with things that "shouldn't" matter: batch size, which other requests share the batch, hardware, or library version. These change the kernel paths and the order of floating-point reductions, so logits differ slightly, and a tiny logit change can flip a sampled token. You've already seen the mechanism: the scale-order rounding on the M6 (Day 3). Making inference truly reproducible regardless of batch composition ("batch invariance") takes deliberate effort in kernel design.

---

# Part 3: Questions on scale and distribution, with answers

### Q1. Why does the loop call `.item()` every step, and what does it cost?

`token.item()` forces MLX to finish computing (MLX is lazy) and copies one number to the CPU, because Python needs it to check for EOS and to feed the detokenizer. While Python builds the next step's graph, the **GPU is idle**, and while the GPU runs, Python waits. For a long step (24 ms) that's minor. For a fast one (a few ms) the gap matters. Production loops **overlap** the two: they start step t+1's computation asynchronously (in MLX, `mx.async_eval`) before reading step t's token, so building the graph and running the GPU happen in parallel. The NVIDIA world does the same with CUDA Graphs and asynchronous scheduling.

### Q2. How does sampling work for a batch of many users?

Each request has its **own** temperature, top-k, top-p, seed, stop rules, penalties and length. A batched sampler works on a `(B, V)` matrix with **per-row** parameters, for example a temperature vector of shape `(B, 1)` broadcast over V. Requests also finish at different times, so instead of waiting for the longest one, **continuous batching** swaps finished requests out and new ones in at every step (`batch.py` in the repo). Your sampler assumes one row `(1, V)`, as the book specifies; the batched version is a later topic.

### Q3. What happens to sampling when the vocabulary is split across GPUs?

With vocabulary parallelism (`day5_notes.md` Q6), each of P GPUs holds logits for V/P tokens. Options:

- **Gather everything:** an all-gather of the full row: `V × 4 bytes ≈ 600 KB` per token per sequence. Simple, but it grows with batch size.
- **Distributed greedy:** each GPU sends its local max value and index, and the global argmax is the max of P candidates. Tiny messages.
- **Distributed sampling with Gumbel-max** (§9): each GPU adds Gumbel noise to its own slice and takes a local argmax. The argmax over the P local winners is an **exact** sample from the full distribution, because the argmax of a union is the argmax of the per-part argmaxes. Tiny messages again.
- **Top-k / top-p:** each GPU finds its local top-k, and the P·k candidates are merged. Top-p needs a global cumulative sum, so it's usually computed on a top-k prefiltered candidate set.

### Q4. How does constrained or structured decoding fit in (JSON, grammars)?

At each step a grammar (often compiled to a finite-state machine over tokens) decides which tokens are **allowed** next, and the rest are masked to `−inf` before sampling. It's the same mechanism as top-k/top-p masking. The cost is computing that mask over all V tokens every step. Libraries like Outlines and XGrammar precompile per-state token masks so it becomes a fast lookup, and some overlap mask computation with the GPU's forward pass.

### Q5. What are repetition and frequency penalties, and what do they cost?

They lower the logits of tokens that have already appeared (repetition penalty) or in proportion to how often they appeared (frequency/presence penalties), to discourage loops. That needs **per-request history**: token counts updated every step and a small scatter into the logits. It's cheap in isolation, but it's per-request state the batched sampler has to carry.

### Q6. Beam search vs sampling?

**Beam search** keeps the B highest-scoring partial sequences (by summed log-prob, §3) and expands each by one token per step. It's good for tasks with one correct answer (translation, speech recognition), and tends to produce dull, repetitive text in open-ended chat, where sampling is standard. It costs B× compute and needs the KV cache to **fork** when beams branch. Paged KV caches make that cheap with copy-on-write pages: beams share their common prefix (`paged_kv_cache.py`).

### Q7. Does speculative decoding change what gets sampled?

No, if it's done correctly. A small draft model proposes several tokens; the big model scores them all in one pass; each token is **accepted or rejected** with a rejection-sampling rule that makes the output distribution exactly the big model's (at any temperature). It changes cost, not the distribution. Greedy is the simple case: accept the draft's tokens while they match the big model's argmax. (`speculative_generate` is a stub in `generate.py` for later.)

### Q8. Why does a long response get slower token by token?

Without a cache, step t reprocesses all t tokens (measured: 23.7 ms at step 50, 29.0 ms at step 99, growing roughly linearly). With a cache, the matmul part of each step is constant and only attention grows with length (∝ t), so steps slow down much more gently. This is also why **TTFT and ITL behave differently**: TTFT grows with prompt length (prefill), while ITL grows slowly with context (decode).

### Q9. Throughput vs latency: can you have both?

Not fully. Bigger batches raise throughput (each weight read serves more tokens, `day5_notes.md`), but each step takes longer, so every user's ITL rises. Long prefills of new requests also stall the decode of running ones, unless prefill is chunked or split onto separate hardware (`causal_masking_at_scale.md` Q7). Serving systems pick an operating point, often a target ITL, and pack as much batch as fits under it.

---

## 11. Summary

| question | short answer |
|---|---|
| What is generation, for any LM? | Repeatedly sample from p(next \| prefix). Everything else is efficiency or policy. |
| Your loop vs mlx-lm? | 44 vs 202 tok/s: no KV cache + bf16 weights vs cache + 4-bit. Your steps slow down with length. |
| Why log-probs, and why float32? | Masking, temperature and sequence scores work in log space; a bf16 sum over 152k loses 2.3% of the probability mass. |
| Stopping? | Newly generated EOS (often a set of ids), `max_tokens`, and stop strings checked on text with held-back streaming. |
| Why the final detokenizer flush? | Byte-level BPE buffers incomplete characters and lone spaces; `finalize()` releases them. |
| What does temperature do? | `p_i → p_i^{1/T}`, renormalized. T → 0 is greedy. Dividing log-probs or logits is the same. |
| top-k vs top-p vs min-p? | Fixed count vs probability mass (full sort) vs relative threshold (no sort). Order vs temperature varies by library. |
| Sampling cost? | 0.14–0.62 ms per token: negligible now, ~12% once steps are ~5 ms. Prefilter, avoid sorts, fuse. |
| Exact parallel sampling? | Gumbel-max: `argmax(log p + G)`, which also works across GPUs with a vocabulary split. |
| Reproducibility? | Seeds fix the noise; batch, hardware and kernel changes can still flip tokens. |
| Scaling up the loop? | Overlap CPU and GPU (async eval), per-row batched sampling, continuous batching, KV cache forking for beams, speculative decoding. |
