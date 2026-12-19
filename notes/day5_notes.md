# Day 5 notes: reading the shapes of any Transformer block

Written after building `Qwen3TransformerBlock` (tiny-llm Week 1 Day 5), December 2026. Qwen3 is the running example, but the point is a way of thinking that carries over to other models and architectures.

---

## 1. The one idea: the residual stream

Every modern Transformer, decoder-only LLM, encoder, vision Transformer, and most of their relatives, is built around a **residual stream**: a tensor of shape

```
(batch…, tokens, E)          E = hidden size / model width / d_model
```

that flows from the embedding layer to the output head. Each block **reads** from the stream, computes something, and **adds** the result back:

```
x = x + Sublayer(Norm(x))
```

**Every sublayer maps E → E.** Inside it can be anything, wider, narrower, split into heads, routed through experts, but what comes out has the same shape as what went in. Two consequences:

1. **The residual add is possible** (you can only add equal shapes).
2. **Blocks stack.** A block's output looks exactly like its input, so you can repeat it N times.

When a model's shapes confuse you, find E first. Everything else is internal detail of one sublayer, and every sublayer starts and ends at E.

---

## 2. Two rules that explain every weight

### Rule 1: weight matrices are stored `(out_features, in_features)`

In **PyTorch** (`nn.Linear.weight`) and **MLX** (`nn.Linear.weight`), a layer mapping `in → out` stores its weight as `(out, in)`, and the layer computes `y = x @ Wᵀ`. That's why `linear` in this course transposes.

**But it isn't universal. Check the framework:**

| framework / format | Dense weight layout |
|---|---|
| PyTorch `nn.Linear`, MLX `nn.Linear` | `(out, in)` |
| JAX / Flax `Dense` (`kernel`) | `(in, out)` |
| TensorFlow / Keras `Dense` (`kernel`) | `(in, out)` |
| Hugging Face GPT-2 (`Conv1D`) | `(in, out)`, a famous gotcha even inside PyTorch |
| checkpoint files (safetensors, GGUF, …) | whatever the source framework used, and converters sometimes transpose or permute |

When loading weights from somewhere else, check the layout. And when a weight is **square** (`E × E`), a wrong transpose doesn't crash; it silently gives wrong numbers.

### Rule 2: a norm's weight is as long as the axis it normalizes

Normalization layers (RMSNorm, LayerNorm) normalize over the **last axis** and then scale it element-wise, so:

| norm | normalizes over | weight shape |
|---|---|---|
| block norms (before attention, before the MLP, final norm) | each token's E features | `(E,)` |
| per-head norms (Qwen3's `q_norm` / `k_norm`, other "QK-norm" models) | each head's D features | `(D,)` |
| LayerNorm (instead of RMSNorm) | same axis | weight `(E,)` **and** bias `(E,)` |

---

## 3. The shape table: general symbols, then the test's numbers

| symbol | meaning | Day 5 test value |
|---|---|---|
| `E` | hidden size (residual stream width) | 32 |
| `H_q` | query heads | 4 |
| `H_kv` | key/value heads (`= H_q` for plain multi-head attention, fewer for GQA, 1 for MQA) | 2 |
| `D` | head dimension (**not necessarily `E / H_q`**) | 12 |
| `I` | MLP intermediate size | 128 |
| `L` | tokens in this call | 10 |

These are the real parameter names and shapes of the mlx-lm Qwen3 block the test compares against:

| weight | general shape | test shape | maps |
|---|---|---|---|
| `input_layernorm.weight` | `(E,)` | `(32,)` | normalizes each token |
| `self_attn.q_proj.weight` | `(H_q·D, E)` | `(48, 32)` | E → all query heads |
| `self_attn.k_proj.weight` | `(H_kv·D, E)` | `(24, 32)` | E → key heads |
| `self_attn.v_proj.weight` | `(H_kv·D, E)` | `(24, 32)` | E → value heads |
| `self_attn.q_norm.weight` | `(D,)` | `(12,)` | normalizes each query head |
| `self_attn.k_norm.weight` | `(D,)` | `(12,)` | normalizes each key head |
| `self_attn.o_proj.weight` | `(E, H_q·D)` | `(32, 48)` | merged heads → back to E |
| `post_attention_layernorm.weight` | `(E,)` | `(32,)` | normalizes each token again |
| `mlp.gate_proj.weight` | `(I, E)` | `(128, 32)` | E → wide hidden layer |
| `mlp.up_proj.weight` | `(I, E)` | `(128, 32)` | E → wide hidden layer |
| `mlp.down_proj.weight` | `(E, I)` | `(32, 128)` | hidden → back to E |

Note `H_q·D = 48 ≠ E = 32`. The test chooses them different on purpose. Many models have `H_q·D = E`, but it's a design choice, not a law (Qwen3, Gemma and others decouple them). **Always read `head_dim` from the config; never compute it as `E // H_q`.**

**A pattern to notice:** each sublayer has an **"in" matrix shaped `(something, E)`** and an **"out" matrix shaped `(E, something)`**. Attention: `q/k/v_proj` in, `o_proj` out. MLP: `gate/up_proj` in, `down_proj` out. The "something" is the sublayer's private internal width (`H_q·D`, `H_kv·D`, `I`). That's the E → E rule written in weight shapes.

---

## 4. The data flow

```
x                         (B, L, E)        (1, 10, 32)   residual stream in
│
├─ h = input_norm(x)      (B, L, E)        (1, 10, 32)
│  attention(h):
│    q = h @ Wqᵀ          (B, L, H_q·D)    (1, 10, 48)  → split → (B, H_q, L, D)    (1, 4, 10, 12)
│    k = h @ Wkᵀ          (B, L, H_kv·D)   (1, 10, 24)  → split → (B, H_kv, L, D)   (1, 2, 10, 12)
│    v = h @ Wvᵀ          (B, L, H_kv·D)   (1, 10, 24)  → split → (B, H_kv, L, D)   (1, 2, 10, 12)
│    q, k ← per-head norm, then RoPE          (shapes unchanged)
│    scores = q @ kᵀ       (B, H_q, L, L)   (1, 4, 10, 10)    (KV heads broadcast over groups)
│    out = softmax(...) @ v (B, H_q, L, D)  (1, 4, 10, 12)
│    merge heads           (B, L, H_q·D)    (1, 10, 48)
│    @ Woᵀ                 (B, L, E)        (1, 10, 32)
x = x + attention(h)      (B, L, E)        (1, 10, 32)   ← residual add #1
│
├─ h = post_norm(x)       (B, L, E)        (1, 10, 32)
│  mlp(h):
│    gate = h @ Wgateᵀ     (B, L, I)        (1, 10, 128)
│    up   = h @ Wupᵀ       (B, L, I)        (1, 10, 128)
│    act  = SiLU(gate) ⊙ up (B, L, I)       (1, 10, 128)
│    @ Wdownᵀ              (B, L, E)        (1, 10, 32)
x = x + mlp(h)            (B, L, E)        (1, 10, 32)   ← residual add #2
│
output                    (B, L, E)        (1, 10, 32)   same shape as the input
```

**What goes where:** the sublayer receives the *normalized* stream (`h`); the residual add uses the *un-normalized* stream (`x`). Mixing the two up, feeding `x` to the sublayer or adding `h` back, still has valid shapes. It just computes a different model.

---

## 5. How to work out the shapes of *any* block

A recipe that works for an unfamiliar architecture:

1. **Find E** in the config (`hidden_size`, `d_model`, `n_embd`, `dim`, `width`, depending on the codebase).
2. **List the sublayers** in one block and their order (attention, MLP, MoE, cross-attention, convolution, …).
3. **For each sublayer, find its internal width(s)** from the config (`num_heads`, `head_dim`, `num_key_value_heads`, `intermediate_size`, number of experts, …).
4. **Write each weight as `(out, in)`** (or `(in, out)`, per framework), with E on the outside: the first matrix of a sublayer takes E in, the last one gives E out.
5. **Check the parameter count** against the published figure (§6). If it matches, your understanding of the shapes is right.
6. **Trace one tensor through with concrete numbers**, choosing every size **different** (E = 32, D = 12, I = 128, …), so a wrong axis produces a shape error instead of a silent wrong answer. Square or equal sizes hide bugs.
7. **When implementing, put `assert x.shape == …` after each step** until it works.

### Reading shape errors

```
[matmul] Last dimension of first input with shape (1,10,32) must match
         second to last dimension of second input with shape (48,32).
```

`a @ b` needs `a.shape[-1] == b.shape[-2]`. Here a tensor with **32** features met a matrix expecting **48** inputs. 32 is E and 48 is `H_q·D`, so a tensor at stream width was fed into a layer that expects merged attention heads. That's exactly the "extra `wo` at the end of the block" bug from Day 5. **Translate each number in the error into a symbol from your table** and the bug usually becomes obvious.

---

## 6. Parameter counting: the best shape check there is

From the table, one Qwen3-style block (no biases) has:

```
params = 2E                     two block norms
       + E·H_q·D                q_proj
       + 2·E·H_kv·D             k_proj, v_proj
       + H_q·D·E                o_proj
       + 2D                     q_norm, k_norm
       + 3·E·I                  gate, up, down
```

For the test block: `64 + 1536 + 1536 + 1536 + 24 + 12288 = 16,984`, which is **exactly** what mlx-lm reports for that block.

**Applied to a published model, Llama 2 7B** (E = 4096, 32 layers, `H_q = H_kv = 32`, D = 128, so `H_q·D = E`; I = 11008; vocabulary 32,000; untied embeddings; no QK-norm):

```
per block   = 2E + 4E² + 3EI = 8,192 + 67.1M + 135.3M ≈ 202.4M
32 blocks   ≈ 6.48B
embeddings  = 32,000 × 4096 ≈ 131M, ×2 (input and output head untied) ≈ 262M
total       ≈ 6.74B
```

That matches Llama 2 7B's published 6.74B parameters. If your count is off, some shape in your mental model is wrong. Typical culprits: GQA (fewer KV heads), untied vs tied embeddings, biases, or `head_dim ≠ E / H`.

---

## 7. How other architectures differ, and what stays the same

The E → E rule holds for all of these. Only the sublayers and their arrangement change.

| variation | what changes | examples |
|---|---|---|
| **Post-norm** | `x = Norm(x + Sublayer(x))`: the norm sits on the stream *after* the add. Harder to train deep; mostly replaced by pre-norm. | original Transformer (2017), original BERT |
| **Pre-norm** | `x = x + Sublayer(Norm(x))`: the norm is applied to the sublayer input only. The stream itself is never normalized until the final norm. | GPT-2 onwards, Llama, Qwen, most modern LLMs |
| **Extra norms ("sandwich")** | a norm on the sublayer **output** too, before the residual add: `x = x + Norm₂(Sublayer(Norm₁(x)))`. More norm weights of shape `(E,)`. | Gemma 2 and some others |
| **Parallel block** | attention and MLP both read the same normalized input and are added together in **one** residual add: `x = x + Attn(Norm(x)) + MLP(Norm(x))`. Fewer sequential steps; the two input projections can be fused. | GPT-J, PaLM |
| **LayerNorm instead of RMSNorm** | the norm has weight **and bias** `(E,)` | GPT-2, BERT, many ViTs |
| **Biases on projections** | extra vectors of shape `(out,)` | GPT-2, Qwen2 (QKV bias) |
| **Classic MLP** | 2 matrices: `(I, E)` up, `(E, I)` down, I usually 4E, with GELU/ReLU | GPT-2, BERT |
| **Gated MLP (SwiGLU/GeGLU)** | 3 matrices: gate and up `(I, E)`, down `(E, I)`, I ≈ 8E/3 | Llama, Qwen, Mistral |
| **Mixture of Experts** | the MLP becomes N expert MLPs (each `(I, E)` / `(E, I)`) plus a router `(N, E)`. Each token still goes E → E. | Mixtral, Qwen3-MoE, DeepSeek |
| **GQA / MQA** | K/V projections shrink to `(H_kv·D, E)` | most recent LLMs |
| **MLA** | K/V come from a compressed latent: down-projection `(d_c, E)`, then per-head up-projections, plus a separate small RoPE key | DeepSeek-V2/V3 |
| **Cross-attention** (encoder–decoder) | Q comes from the decoder stream (L tokens); K/V come from the **encoder output** (S tokens, possibly a different width). Scores are `(L, S)`. The output still maps back to the decoder's E. | original Transformer, T5, Whisper |
| **Encoder-only** | no causal mask (bidirectional); otherwise the same block | BERT, ViT |
| **Vision Transformer** | the "embedding" turns image patches into E-wide vectors (a patch projection). The blocks are standard. | ViT, CLIP's image tower |
| **State-space / recurrent mixers** | the attention sublayer is replaced by a recurrent or convolutional mixer, which still maps E → E inside a residual block | Mamba, RWKV, hybrids like Jamba |

**The general picture:**

```
tokens/patches → embedding → (B, L, E)
               → [ block: x = x + Mixer(Norm(x)); x = x + MLP(Norm(x)) ] × N
               → final norm → output head (E → vocabulary, classes, …)
```

"Mixer" is whatever moves information *between* tokens (self-attention, cross-attention, a state-space layer). "MLP" processes each token *independently*. Almost every architecture you'll meet is a choice of mixer, MLP flavour, norm type and norm placement, all around the same E-wide residual stream.

---

## 8. One implementation trap from Day 5: never modify the input

```python
x += attention(h)        # MLX (and PyTorch): updates the caller's array IN PLACE
x = x + attention(h)     # creates a new array; the caller's x is untouched
```

In the Day 5 test, the same `x` was passed to your block and then to the reference block. The in-place `+=` overwrote it, so the reference processed your output instead of the original input, and every comparison failed even though the block's maths was right.

The rule for any layer: **treat inputs as read-only.** Callers reuse tensors (residual connections, reference comparisons, debugging copies). In PyTorch, in-place ops can also break autograd, which needs the original values for the backward pass.

---

## 9. Checklist

- [ ] Found E, and checked that every sublayer starts and ends at E
- [ ] Weight layout known for this framework (`(out, in)` vs `(in, out)`)
- [ ] Norm weight sizes: `(E,)` for block norms, `(D,)` for per-head norms
- [ ] `head_dim` read from the config, not computed
- [ ] KV head count checked (GQA/MQA shrink K/V)
- [ ] Sublayers get the **normalized** stream; residual adds use the **un-normalized** stream
- [ ] Norm placement matches the model (pre-norm, post-norm, sandwich, parallel)
- [ ] Parameter count matches the published figure
- [ ] Tested with all sizes different, so wrong axes fail loudly
- [ ] No in-place updates of inputs

---

# Part 2: the whole model, scalability and optimality

Covers Day 5 Tasks 2–3 (`Embedding`, `Qwen3ModelWeek1`). Measurements: Apple M6 GPU, MLX 0.32.4, Qwen3-0.6B (4-bit checkpoint), batch 1. Single runs; trust the ratios more than the milliseconds.

## 10. Where the parameters are: Qwen3-0.6B

From `mlx_model.args`: E = 1024, 28 layers, H_q = 16, H_kv = 8, D = 128 (so H_q·D = 2048 ≠ E), I = 3072, V = 151,936, tied embeddings. Using the §6 formula:

| part | parameters | share |
|---|---|---|
| per block: q 2.10M, k 1.05M, v 1.05M, o 2.10M, MLP 9.44M, norms 0.002M | 15.73M | |
| 28 blocks | 440M | 74% |
| embedding table (also the output head, since tied) | 156M | **26%** |
| final norm | 0.001M | |
| **total** | **≈ 596M** | the "0.6B" |

**A quarter of this model is the vocabulary matrix.** That shapes several answers below.

## 11. Measured: your model vs mlx-lm

| | yours | mlx-lm |
|---|---|---|
| weights in memory | **1,192 MB** (bf16, dequantized at load) | **317 MB** (4-bit) |
| forward, L = 1 | 12.2 ms | 3.6 ms |
| forward, L = 16 | 14.7 ms | 8.4 ms |
| forward, L = 128 | 28.1 ms | 26.0 ms |
| forward, L = 512 | 102.3 ms | 41.1 ms |

The pattern changes with length: 3.4× slower at L = 1, nearly equal at L = 128, and 2.5× slower again at L = 512. Each regime has a different cause, explained in Q1 and Q2.

## 12. Questions and answers

### Q1. Why is a single-token forward pass 3.4× slower than mlx-lm?

Because one token is **memory-bound**: the time is spent reading every weight once. Yours reads 1,192 MB of bf16 weights, mlx-lm reads 317 MB of 4-bit weights:

```
ours:   1192 MB / 12.2 ms ≈  98 GB/s
mlx-lm:  317 MB /  3.6 ms ≈  89 GB/s
```

Both run at about the machine's memory bandwidth. The 3.4× gap is almost exactly the 3.8× difference in **bytes**. `dequantize_linear` at load time throws away the 4-bit compression, and every decode step pays for it. The fix is to keep weights packed and use a **quantized matmul** that decodes 4-bit values on the fly inside the kernel (`mx.quantized_matmul`, and the `QuantizedEmbedding` / quantized paths later in the course). The gap is about weight format, not your maths.

### Q2. Why nearly equal at L = 128, then 2.5× slower at L = 512?

At L = 128 the matmuls have enough rows to be **compute-bound**. Reading the bf16 weights no longer dominates, and mlx-lm's on-the-fly decoding itself costs some compute, so the two end up close. By L = 512, the parts of your implementation that are deliberately simple start to show. Each was measured in the earlier notes:

- **Attention:** the full `L × L` scores and probabilities are written to memory, with a dense causal-mask array, in float32 (`attention_parallelism_and_optimality.md` §4, `causal_masking_at_scale.md` §2).
- **RMSNorm:** about 6 separate kernels instead of 1, and there are 4 norms per block (2 block norms, plus q_norm and k_norm), 112 in all (`rmsnorm_and_mlp_at_scale.md` A1).
- **SiLU and the gated MLP:** uncompiled element-wise passes, and separate gate/up matmuls (`rmsnorm_and_mlp_at_scale.md` B2, C4).

None of these is a bug. They're the Week 1 "clear first, fast later" choices, and the later chapters address them.

### Q3. How does generation scale without a KV cache?

Your `Qwen3ModelWeek1` has no cache. To generate each new token, it reruns the **entire** prefix through all 28 layers, recomputing K and V for tokens it has already processed.

Measured forward times grow with the prefix (13.8 ms at L = 10, 27.6 ms at L = 110). Summed over the steps, **a 10-token prompt plus 100 generated tokens takes ≈ 2.0 s (≈ 50 tokens/s).** With a cache, each step would cost about one L = 1 pass (≈ 12 ms) plus a little attention, so about 1.2 s.

The gap widens fast with length. Formally, for N generated tokens:

| | per step at prefix length L | total for N tokens |
|---|---|---|
| no cache: projections and MLP over all L tokens | ∝ L | ∝ N² |
| no cache: attention core | ∝ L² | ∝ **N³** |
| with KV cache: projections and MLP for 1 token | ∝ 1 | ∝ N |
| with KV cache: attention of 1 query over L keys | ∝ L | ∝ N² |

Extrapolating the measured slope (about 12 ms + 0.14 ms per prefix token) to 1,000 generated tokens gives roughly **80 s without a cache**, against something like 15–20 s with one. That's a rough linear estimate, and the true no-cache cost grows faster because of the L² attention term. The KV cache (Week 2) is what makes generation practical.

### Q4. Do we need logits for every position?

It depends on the job:

- **Generation:** only the **last** position's logits pick the next token. Computing all L of them wastes `(L−1)·V·E` multiply-adds.
- **Training:** the loss is computed at **every** position, so all logits are needed.
- **Scoring text** (perplexity, ranking candidate answers): all positions.

Measured on the output head alone (E = 1024 → V = 151,936):

| L | all positions | last position only |
|---|---|---|
| 1 | 2.62 ms | 2.65 ms |
| 512 | 8.31 ms | **2.53 ms** |

For generation, slice `x[:, -1:, :]` before the head. Inference engines do exactly this during prefill.

### Q5. How expensive is a big vocabulary?

The head computes `2·V·E` FLOPs per token and reads the whole `V × E` matrix every decode step. For 0.6B that's 26% of all weight bytes per token (§10). Recent vocabularies are large (Qwen ≈ 152k, Llama 3 ≈ 128k, vs 32k for Llama 2 and ~50k for GPT-2). The trade-off:

- **Bigger vocabulary:** more text per token (better compression), so fewer steps for the same text, and better coverage of other languages and code.
- **But:** a bigger embedding and head. In small models that's a large share of everything, in parameters and per-token compute.

**In training it's worse:** the logits tensor is `B × L × V`. For B = 8, L = 4096, V = 151,936 in float32, that's `8 · 4096 · 151,936 · 4 bytes ≈ 19.9 GB` *just for the logits*. Training stacks therefore use **chunked or fused cross-entropy**: compute the loss a slice of the sequence (or vocabulary) at a time, never materialising all logits. The softmax denominator is combined across chunks with the max/sum rescaling from `online_softmax.md`.

### Q6. How are the embedding and head split across GPUs?

**Vocabulary parallelism** (Megatron-style): split the V rows across P GPUs, V/P each.

- **Embedding lookup:** each GPU looks up the tokens whose ids fall in its range and outputs zeros for the rest. One **all-reduce** then sums the pieces into the full embeddings.
- **Output head:** each GPU computes logits for its V/P slice only. The softmax (or cross-entropy) needs the **global** max and sum over all V. Each GPU computes its local max and its local sum of exponentials, and an all-reduce combines them with exactly the online softmax merge rule: rescale each partial sum to the global max, then add. The full `B × L × V` logits never exist on any one GPU.

### Q7. What does the embedding cost, and what's special about its gradient?

**Forward:** a lookup (gather) reads only the `L × E` rows it needs, a few KB, regardless of V. Measured: 50 lookups took 5.9 ms in total, most of it per-call overhead. That's why only the *head* use of the table is expensive.

**Backward (training):** only rows for tokens present in the batch get a gradient, a sparse scatter-add into the `V × E` table. Plain dense optimizers (Adam) still update momentum for **every** row each step. For very large tables (huge vocabularies, recommender-system embeddings with millions of rows), sparse-aware optimizers and sharded tables matter a lot.

### Q8. How do you split the layers across devices (pipeline parallelism)?

The blocks are a plain list, so splitting is natural: device 1 runs blocks 0–6, device 2 runs 7–13, and so on, passing the `(B, L, E)` residual stream between them.

- **Training:** micro-batches flow through the stages so the devices overlap their work. The idle time at the start and end ("bubbles") shrinks as more micro-batches are used.
- **Inference:** a single token still has to pass through every stage in order, so pipelining adds latency per token. It raises throughput only when many requests are in flight.
- **Balance:** the embedding sits with the first stage and the head with the last. With a big vocabulary the head is heavy (26% of the weights in 0.6B), so the last stage usually gets fewer blocks to compensate.

### Q9. Why can't the 28 layers run in parallel for one token?

Block i+1 needs block i's output. Depth is a **sequential chain**, so per-token latency grows with the number of layers no matter how many GPUs you have. Ways around it:

- **Parallel blocks** (attention and MLP side by side, §7): fewer sequential steps per layer.
- **Batching more requests or tokens** per step: same latency, more throughput.
- **Speculative decoding:** several tokens checked in one pass, so fewer sequential passes per generated token.

This is also why architects trade depth for width at a fixed parameter budget when latency matters.

### Q10. What's the total memory for serving this model?

Weights + KV cache + activations. The KV cache is easy to underestimate:

```
KV cache per token = 2 (K and V) · layers · H_kv · D · bytes
                   = 2 · 28 · 8 · 128 · 2 bytes (bf16) = 114,688 bytes ≈ 112 KB per token
```

At a 32k-token context that's **≈ 3.8 GB for a single sequence**, about **12× the 4-bit weights** (317 MB). For small models with long contexts, the **cache, not the weights**, dominates memory, and it multiplies with every concurrent sequence. That's why GQA (H_kv = 8 instead of 16 halves it), KV-cache quantization and paged KV caches matter so much in serving (`gqa_and_qwen3_attention.md` B1, B5).

### Q11. Dequantize at load, or compute directly on quantized weights?

| | dequantize at load (Week 1) | quantized matmul (later) |
|---|---|---|
| memory | 3.8× more (1,192 vs 317 MB) | small |
| decode (memory-bound) | 3.4× slower | fast: reads 4-bit |
| prefill (compute-bound) | similar, even slightly simpler | needs the decoding inside the kernel to be cheap |
| code | plain `x @ Wᵀ` | needs a quantized kernel |

Week 1 chooses simplicity. Real inference keeps weights packed.

### Q12. Does precision drift across 28 layers?

The residual stream is bf16, and each of the 56 residual adds rounds to 8 significant bits. Small errors accumulate with depth. That's part of why the Task 3 test compares **log-probabilities with a loose tolerance** (`atol = 2.5`) rather than requiring identical logits, and why the attention softmax (and the norm statistics) run in float32 inside each layer. Some training and inference stacks keep the residual stream itself in float32 for very deep models. It costs memory and bandwidth, so it's a deliberate trade-off.

### Q13. Does the Python loop over layers cost anything?

MLX is **lazy**: the loop doesn't compute anything. It builds a graph of operations (28 blocks × a few dozen ops each), which runs when the result is needed. Graph building and launching hundreds of small GPU kernels are a fixed **per-call overhead**. Overhead like this probably accounts for some of the 12 ms single-token time beyond the pure weight read. Compilation (`mx.compile`) fuses the graph and cuts both the ops and the launches. The NVIDIA world has the same problem and solves it with CUDA Graphs (record the launches once, replay them each step). For decode, where each step is small, this overhead matters much more than for long prefills.

## 13. Summary for Part 2

| question | short answer |
|---|---|
| Where are 0.6B's parameters? | 74% in 28 blocks, **26% in the vocabulary matrix** (tied embedding and head). |
| Why is one token 3.4× slower than mlx-lm? | Memory-bound: bf16 weights are 3.8× more bytes than 4-bit. Fix with quantized matmuls. |
| Why slower again at L = 512? | Unfused norms and SiLU, a dense mask, the `L × L` scores in float32: the Week 1 simplicity choices. |
| Generation without a KV cache? | ≈ 50 tok/s for 100 tokens; total cost grows like N² (matmuls) and N³ (attention). The cache brings it down to N and N². |
| Logits everywhere? | Generation needs only the last position (8.3 → 2.5 ms at L = 512). Training needs all, using chunked cross-entropy. |
| Big vocabularies? | Better compression vs a heavy head; training logits can reach about 20 GB without chunking. |
| Embedding and head on many GPUs? | Split the vocabulary; all-reduce the lookup; merge softmax statistics like online softmax. |
| Layers on many GPUs? | Pipeline stages: overlap in training, extra latency in inference. Balance the heavy head. |
| Serving memory? | KV cache ≈ 112 KB/token: 3.8 GB at 32k context, 12× the 4-bit weights. |
