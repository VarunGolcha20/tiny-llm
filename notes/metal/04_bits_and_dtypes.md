# Metal lesson 4: bits and dtypes

Written 29 December 2026 for Week 2 Days 2–6. Subskill 4 on the tutoring skill map.
Previous: `03_mlx_host_side.md`. Diagnostic question this fixes: Q4 in `00_diagnostic.md`.

The book explains the W4 format itself ("Eight Weights, Four Bits Each" and "The Math You Will Implement" in
`book/src/week2-02-quantize-model.md`). This lesson covers the bit-level and floating-point tools you need to
work with it.

## 1. Hex is the right way to look at packed bits

One hex digit is exactly 4 bits, which is exactly one W4 code. So a `uint32` written in hex **is** its eight
codes, read right to left:

```
word = 0xFDBA7620
        ││││││││
code:   76543210        code 0 = 0x0, code 1 = 0x2, code 2 = 0x6, ... code 7 = 0xF
```

Masks you'll see:

| Mask | Binary | Keeps |
|---|---|---|
| `0xF` | `0000 … 0000 1111` | The lowest 4 bits (one code) |
| `0xF0` | `0000 … 1111 0000` | Bits 4–7 (code 1, still in place) |
| `0xFF` | `0000 … 1111 1111` | The lowest 8 bits (two codes) |
| `0xFFFF` | lower 16 bits | Four codes (a half-word) |

## 2. The two operations: shift and mask

| Operation | What it does | Example with `w = 0x7620` |
|---|---|---|
| `w >> s` | Moves every bit **down** by `s`. The bottom `s` bits fall off, and zeros come in at the top (for unsigned) | `w >> 4 = 0x762` |
| `w << s` | Moves every bit **up** by `s`. The top `s` bits fall off, and zeros come in at the bottom | `w << 4 = 0x76200` |
| `w & m` | Keeps only the bits where `m` has a 1 | `0x762 & 0xF = 0x2` |
| `a \| b` | Combines bits from both (used for packing) | `0x7600 \| 0x20 = 0x7620` |

**Extracting code `j`:** shift it down to the bottom, then mask everything else away:

```
(w >> (4 * j)) & 0xF
```

Two rules:
- **Use unsigned types** (`uint`, `uint32_t`). Right-shifting a negative signed value fills the top with ones,
  not zeros.
- Shift **and** mask. A shift alone leaves the higher codes attached; a mask alone (`w & 0xF0`) leaves the code in
  place, multiplied by 16. (Day 3 uses that "left in place" version on purpose, as a trick. Don't use it by
  accident.)

## 3. From a packed word to an input column

The weight array is `(K, N/8)` `uint32`, row-major. For output row `k`:

| You want | Where it is |
|---|---|
| The word holding input column `j` | `packed[k * (N/8) + j / 8]` |
| Which code in that word | `j % 8`, so shift by `4 * (j % 8)` |
| Input columns covered by word `p` of the row | `8p … 8p + 7` |
| Words per group of 128 | `128 / 8 = 16` |
| The group of column `j` (scale and bias index) | `scales[k * (N/128) + j / 128]` |

Write these out before writing a kernel. Nearly every "finite but wrong" result on Day 2 is one of these
indices.

## 4. Floating-point dtypes

| Type (Metal name) | Bits | Exponent | Mantissa | Range | Precision |
|---|---|---|---|---|---|
| `float` | 32 | 8 | 23 | up to ~3e38 | ~7 decimal digits |
| `half` (float16) | 16 | 5 | 10 | up to 65,504 | ~3 digits |
| `bfloat16_t` (MLX's name for `bfloat`) | 16 | **8** | **7** | **up to ~3e38, same as float** | **~2–3 digits** |

bfloat16 is float32 with the bottom 16 bits of the mantissa cut off. It keeps the **range** but loses
**precision**. That's why models use it: no overflow, half the memory.

**Why you accumulate in `float`:** bfloat16 has only 8 significant bits. Between 256 and 512, representable
values are 2 apart, so in bfloat16:

```
256 + 1 = 256   (rounded back)
```

A dot product of 2,560 terms adds small products to a growing sum. In bfloat16, once the sum is large, small
terms just disappear. So:

```metal
float acc = 0.0f;                                        // thread-private, in a register
acc += static_cast<float>(a) * static_cast<float>(w);    // math in float
out[idx] = static_cast<bfloat16_t>(acc);                 // round ONCE, at the end
```

Casting bf16 → float is cheap and exact (it just pads with zero bits). Float → bf16 rounds, so do it once.

## 5. Vector types (preview)

Metal has small vector types: `uint2`, `uint4`, `float4`, `half4`, and so on. Reading a `uint2` loads two
adjacent words in one instruction. Day 3's matvec has each lane read two adjacent packed words. You don't need
these for Day 2's simple kernel.

## Reading

1. Book, `week2-02-quantize-model.md`: "Eight Codes in One `uint32`" and "The Math You Will Implement". Trace
   the pseudocode loop with the index table from section 3 open.
2. In Python, try it: `hex(0xFDBA7620 >> 8)`, `(0xFDBA7620 >> 8) & 0xF`, `hex(0xFDBA7620 & 0xF0)`. Predict
   each one first.
3. Optional: in Python, `mx.array([256.0], dtype=mx.bfloat16) + 1` to see the rounding for yourself.

## Check questions

### Check 1: find one weight's code and scale

**Question.** `N = 256` input columns, group size 128. Output row `k = 3`, input column `j = 203`. (1) Flat
index into the packed `(K, N/8)` array? (2) Shift amount? (3) If the word is `0x9C3E51A7`, what's the code
(expression and result)? (4) Flat index into the `(K, N/128)` scales array?

**My answers.** (1) 121, (2) 12 bits, (3) 0x5, (4) 7. For the expression, in three tries:
`(x>>12)&OxF` → `(word >> ((j % 8) * w))&0xF` → `(w>>(j%8)*4)&0xF`.

**Review.**
- ✅ (1) `3·(256/8) + 203/8 = 96 + 25 = 121`
- ✅ (2) `4·(203 % 8) = 4·3 = 12`
- ✅ (3) Reading `0x9C3E51A7` from the right: 7, A, 1, **5**
- ✅ (4) `3·(256/128) + 203/128 = 6 + 1 = 7`
- The expression took three tries:
  - try 1 hard-coded `12`, which only works for this one column. Inside a kernel the shift must be computed from `j`;
  - try 1 also used the letter `O` in `0xF`, which wouldn't compile;
  - try 2 multiplied by the word instead of by the code width.
- Final: `(w >> ((j % 8) * 4)) & 0xF`. The `* 4` is because each code is 4 bits. `*` binds more tightly than
  `>>`, so the inner brackets are optional, but write them anyway.
- The arithmetic is solid now. Writing the **general expression** is the part to practise.

### Check 2: adding up in bfloat16

**Question.** `bfloat16_t acc = 0;` then 2,560 times `acc += 0.5`. The true sum is 1280. Predict roughly what
`acc` ends up as, and why.

**My answer.** About 256, as the 0.5 will give 256 again and again. After the hint (the gap in [128, 256) is
`2^(7-7)`): the gap is 1, and 128.5 is a tie, so it rounds to even, 128.

**Review.**
- ✅ Mechanism right from the start: the sum stalls once adding 0.5 no longer changes it.
- ❌ Stall point first guessed at 256. The real one is **128**, checked in MLX:
  `bfloat16 → 128.0`, `float32 → 1280.0`.
- Why: gap = `2^(e-7)` for values in `[2^e, 2^(e+1))`. In [64, 128) the gap is 0.5, so adding 0.5 is exact.
  In [128, 256) the gap is 1, so `128 + 0.5` is a tie between 128 and 129, and round-to-nearest-even picks 128
  (last mantissa bit 0). Stuck forever: **10× too small, no error, no NaN.**
- **Rule:** a term vanishes once it's no bigger than **half the gap** at the current sum. Accumulate in `float`
  and cast to `bfloat16_t` once, at the end.

## Skill level after this lesson

`4 Bits & dtypes: 2/5 → 3/5`. Both checks needed follow-ups (the general shift expression; the stall point).
