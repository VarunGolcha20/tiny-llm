# Metal lesson 5: SIMD reductions

Written 30 December 2026, after finishing Day 2 and before Day 3. Subskill 5 on the tutoring skill map. Also
covers divergence (lesson 1, section 5), which hasn't been checked yet.
Previous: `04_bits_and_dtypes.md`. Diagnostic question this starts to fix: Q5 in `00_diagnostic.md`.
Exercise: `exercises/05_row_sum.py`.

## 1. Why one thread per output stops being enough

In my Day 2 kernel, one thread computes one whole output: a loop of `N` multiply-adds (2,560 for Qwen3-4B's
hidden size), one after another. During decode `M = 1`, so a projection with `K = 1024` outputs launches only
1,024 threads, and each of them does a long serial loop. The GPU can keep far more threads in flight than that,
so most of it sits idle while a few threads grind through their loops.

The fix: **split one dot product across the 32 lanes of a SIMD group.** Each lane does 1/32 of the loop, then
the lanes combine their partial sums. That's 32 times more threads working on the same outputs, each with a
32-times-shorter loop.

## 2. SIMD-group facts

| Fact | Detail |
|---|---|
| Size | 32 lanes on Apple GPUs (`threads_per_simdgroup` if you want to read it) |
| Your lane number | `thread_index_in_simdgroup`, 0–31 |
| Which SIMD group in the threadgroup | `simdgroup_index_in_threadgroup` |
| How a threadgroup splits up | Threads 0–31 are SIMD group 0, 32–63 are SIMD group 1, and so on (counting x first, then y) |
| Execution | Lockstep: one instruction for all 32 lanes at a time |

## 3. SIMD-group functions: lanes trading values without memory

Because the 32 lanes run together, the hardware can move values **directly between their registers**. No
`threadgroup` memory and no barrier are needed.

| Function | Every lane gets back |
|---|---|
| `simd_sum(x)` | The sum of `x` over all active lanes |
| `simd_max(x)`, `simd_min(x)` | The max or min over all active lanes |
| `simd_broadcast(x, l)` | Lane `l`'s value of `x` |
| `simd_shuffle(x, l)` | Lane `l`'s value of `x` (`l` can differ per lane) |
| `simd_shuffle_down(x, d)` | The value from lane `my_lane + d` |
| `simd_shuffle_xor(x, m)` | The value from lane `my_lane ^ m` |

**How `simd_sum` works, in principle: a tree in 5 steps.** This is the tree you guessed in diagnostic Q5, but
the hardware does it in registers:

```
step 1: each lane adds the value 16 lanes away    32 values → 16 distinct partial sums
step 2: … 8 lanes away                            → 8
step 3: … 4 lanes away                            → 4
step 4: … 2 lanes away                            → 2
step 5: … 1 lane away                             → 1 total (log2(32) = 5 steps instead of 31 additions in a row)
```

You call `simd_sum`; you don't write the tree yourself. Knowing it's a tree tells you why it's fast, and why
it's still only an **approximately** equal result to a sequential sum (the additions happen in a different
order, so floating-point rounding differs slightly). Compare with a tolerance.

## 4. The reduction pattern

Every SIMD reduction in Week 2 has the same four parts:

```
1. SPLIT     each lane picks its own subset of the work
2. PARTIAL   each lane accumulates its subset into a thread-private float
3. COMBINE   total = simd_sum(partial)          // every lane now has the total
4. WRITE     exactly one lane writes it (usually lane 0)
```

Questions to answer for each one:

- **How do you split?** Two natural choices for lane `l` over a row of `C` values:
  - **strided:** lane `l` takes columns `l, l+32, l+64, …`;
  - **blocked:** lane `l` takes a contiguous chunk `[l·C/32, (l+1)·C/32)`.

  Both give the right sum. They differ in **which addresses the 32 lanes read at the same moment** (section 5).
- **What if the length isn't a multiple of 32?** Some lanes get one fewer element. The loop condition handles it,
  and **every lane still takes part in step 3**.
- **Why only one writer?** After `simd_sum` all 32 lanes hold the same total. Thirty-two identical writes waste
  bandwidth, and if the write were `+=` the result would be 32× too big.

## 5. Coalescing: lanes reading neighbouring addresses

When the 32 lanes of a SIMD group load from memory **in the same instruction**, the hardware groups the
addresses. If they're **adjacent** (lane 0 reads address A, lane 1 reads A+4 bytes, …), the whole SIMD group is
served by a few wide memory transactions. If they're **far apart**, each lane may need its own transaction, and
much of each fetched block is wasted.

Rule of thumb: **at each step of the loop, neighbouring lanes should read neighbouring addresses.** Apply it to
the two splits in section 4 when you do the exercise.

The same rule explains a weakness of one-thread-per-output at decode: neighbouring lanes own neighbouring
**outputs** `k`, so at each step they read packed weights from **different rows**, `N/8` words apart.

## 6. Divergence, and why reductions need every lane

Lesson 1 section 5: when lanes of one SIMD group take different sides of an `if`, the group runs both sides
one after the other, with the non-participating lanes switched off ("inactive").

That has a direct effect on SIMD functions: they combine only **active** lanes.

- If some lanes `return`ed early (say, from a bounds guard) before `simd_sum`, the sum silently covers only the
  lanes that are left. And `simd_shuffle` reading from an inactive lane gives an **undefined** value.
- So in a reduction, **don't return early before the combine**. A lane with nothing to do should contribute
  `0` and still reach `simd_sum`. Put the bounds check on the **write** (or before the whole SIMD group's work, if
  the entire group is out of range).

Cost of divergence: a bounds check at a tail is cheap (it splits one SIMD group, once). An `if` that splits lanes
on **every iteration** of the hot loop makes the group run both sides every time.

## 7. Preview: several outputs per SIMD group (Day 3)

Once 32 lanes share one dot product, a further saving appears. Neighbouring outputs `k` and `k+1` use the
**same activations** `a` (only the weight rows differ). If one SIMD group computes several outputs, each lane
loads its slice of `a` once and reuses it for every weight row. Day 3's book chapter describes the exact
schedule. Here it's enough to know **why** you'd do it: activation loads get shared.

## 8. Exercise

`notes/metal/exercises/05_row_sum.py` uses `mx.fast.metal_kernel`: you write only the kernel **body** as a
Python string. There's no C++ and no rebuild. It sums each row of a `64 × 1000` matrix two ways:

1. one thread per row (a loop);
2. one SIMD group per row (split, partial, `simd_sum`, one writer).

Run it with `pdm run python notes/metal/exercises/05_row_sum.py`. Both lines should say PASS. `C = 1000` is
deliberately not a multiple of 32. Note that `grid` in `metal_kernel` counts **threads** (like
`dispatch_threads`), not threadgroups.

## Reading

1. Book, `week2-03-decode-matvec.md`, Task 1, up to "Launch It from `eval_gpu`": now you can read why each lane
   takes a slice and what `simd_sum` does there. Don't implement it yet.
2. Book, "A Quick Map of the GPU" in `week2-02-quantize-model.md`: re-read the SIMD group bullet.
3. *Metal Shading Language Specification*: the section "SIMD-Group Functions". Read the descriptions of
   `simd_sum`, `simd_shuffle` and `simd_broadcast`, and what it says about active threads.
4. MLX documentation, "Custom Metal Kernels" (`mx.fast.metal_kernel`): the first example only.

## Check questions

### Check 1: the row-sum exercise

**My code** (`exercises/05_row_sum.py`):

```metal
// v1: one thread per row
uint row = thread_position_in_grid.x;
if (row >= (uint)R) return;
float sum = 0.0f;
for (int c = 0; c < C; ++c) sum += x[row * (uint)C + (uint)c];
out[row] = sum;

// v2: one SIMD group per row
uint row = threadgroup_position_in_grid.x;
if (row >= (uint)R) return;
uint lane = thread_index_in_simdgroup;
float acc = 0.0f;
for (int c = lane; c < C; c += 32) acc += x[row * (uint)C + (uint)c];
float row_sum = simd_sum(acc);
if (lane == 0u) out[row] = row_sum;
```

**Output (30 December 2026):**

```
v1 one thread per row        PASS   first 3: [-24.870647430419922, -5.133645534515381, 4.15444278717041]
v2 one SIMD group per row    PASS   first 3: [-24.87064552307129, -5.133656978607178, 4.15444278717041]
expected:                                    [-24.870649337768555, -5.133652687072754, 4.1544389724731445]
```

**Review.** ✅ Both correct, written without help.
- Strided split, `float` accumulator, a single writer (lane 0), and the `C = 1000` tail handled by the loop
  condition.
- v1 and v2 differ in the 5th–6th decimal place: a different order of additions (the tree in `simd_sum` versus
  a sequential loop) gives different rounding. That's expected, and why we compare with a tolerance.

### Check 2: is the early return before `simd_sum` a bug?

**Question.** Section 6 says don't return early before `simd_sum`. v2 does
`if (row >= (uint)R) return;` before the combine. Is that a bug?

**My answer.** I don't know. After a hint (do the 32 lanes have the same `row`?): same row for all lanes, so
it's not a bug.

**Review.** ✅ After the hint.
- `row` comes from `threadgroup_position_in_grid`, and one threadgroup here is exactly one SIMD group, so the
  condition is **uniform**: all 32 lanes return or none do. No divergence, and `simd_sum` sees every lane.
- It **would** be a bug if the condition could differ **between lanes**, for example `if (lane >= C) return;`
  when a row has fewer than 32 values. The fix is for those lanes to contribute 0 and still reach `simd_sum`.
- **Rule:** before any SIMD function, ask whether this condition can differ between lanes of one SIMD group.

### Check 3: strided or blocked split?

**Question.** `C = 1024` (32 columns per lane in the blocked split). At loop step 0, which columns do lanes 0, 1
and 2 read in each split? How many bytes apart are neighbouring lanes' reads? Which split needs the fewest memory
transactions? (Follow-up: blocked is also contiguous, per lane. So what does the hardware actually look at?)

**My answer.** Strided: lane 0 reads 0, 32, …; lane 1 reads 1, 33, …. Blocked: lane 0 reads 0–31, lane 1 reads
32–63. Neighbouring lanes are 4 bytes apart in strided and 128 bytes apart in blocked. Follow-up: strided wins
because one fetch is enough and gets used more; blocked fetches a block for each lane, so 32 times.

**Review.** ✅ Correct, with this made precise:
- At step 0: strided reads columns 0, 1, 2, … (4 bytes apart); blocked reads 0, 32, 64, … (128 bytes apart).
- The hardware merges the addresses **all 32 lanes request in one load instruction**. Strided: 32 consecutive
  floats = 128 bytes, so one or two transactions per step for the whole SIMD group. Blocked: 32 addresses spread
  over 4 KB, so up to 32 transactions per step.
- Blocked's per-lane contiguity is spread across **time** (separate instructions), and hardware doesn't merge
  across instructions. Caches may recover some of it, but don't count on that.
- **Rule:** at each step, neighbouring lanes → neighbouring addresses.

## Skill level after this lesson

`5 SIMD reductions: 1/5 → 3/5`. The exercise was correct without help, but check 2 (uniform early return)
needed a hint. Level 4 waits for a spaced review.
