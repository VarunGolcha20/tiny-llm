# Metal lesson 1: execution hierarchy and indexing

Written 29 December 2026 for Week 2 Days 2–6. Subskill 2 on the tutoring skill map.
Previous: `00_diagnostic.md`.

## 1. A kernel is one function run by thousands of threads

Writing a kernel means writing what **one** thread does. The GPU runs that same function on every thread in
the grid. The threads differ in only one way: each gets its own **ID numbers**, and it uses them to pick which
data to work on.

```
CPU loop:   for (i = 0; i < n; i++) out[i] = f(x[i]);
GPU kernel: out[i] = f(x[i]);   // runs once per thread, i = this thread's ID
```

You don't write the loop. **The grid is the loop.**

## 2. The four levels

| Level | What it is | What it can do |
|---|---|---|
| **Thread (lane)** | One instance of your function, with its own registers | Private variables |
| **SIMD group** | 32 threads that run in lockstep (same instruction at the same time) | Swap values directly between lanes (`simd_sum`, `simd_shuffle`) |
| **Threadgroup** | 1–32 SIMD groups (up to 1,024 threads) placed on one GPU core | Share `threadgroup` memory, and wait for each other at a barrier |
| **Grid** | All threadgroups in one launch | Nothing shared, and no waiting between threadgroups |

**Threadgroups can't talk to each other** during a launch, and they can run in any order.

## 3. How a thread knows who it is

You ask for an ID by adding a kernel parameter with an attribute. The GPU fills it in.

| Attribute | Meaning |
|---|---|
| `thread_position_in_grid` | Global ID across the whole launch |
| `threadgroup_position_in_grid` | Which threadgroup this thread is in |
| `thread_position_in_threadgroup` | ID within its threadgroup |
| `threads_per_threadgroup` | Threadgroup size |
| `thread_index_in_simdgroup` | Lane number, 0–31 |
| `simdgroup_index_in_threadgroup` | Which SIMD group within the threadgroup |

They fit together like this (per dimension):

```
global = threadgroup_position * threads_per_threadgroup + position_in_threadgroup
```

Each attribute can be a `uint`, `uint2` or `uint3`, for 1D, 2D or 3D grids. Day 2's simple matmul uses a
**2D** grid: one dimension picks the output column, the other the row.

## 4. Sizing the launch, and why bounds checks exist

The C++ side chooses the threadgroup size and the number of threadgroups. There are two ways to launch:

- **`dispatchThreadgroups(groups, threads_per_group)`:** you give a whole number of threadgroups. 1,000
  elements in groups of 256 need `ceil(1000/256) = 4` groups, which means **1,024 threads, and all of them run
  the kernel.**
- **`dispatch_threads(total, threads_per_group)`:** you give the exact thread count, and Metal shrinks the
  last threadgroup to fit. `axpby` does this (`src/extensions/src/axpby.cpp`, line 194), which is why its
  kernel has no `if`.

Week 2's kernels use `dispatchThreadgroups`, so threads past the end of the data **will** run your code. The
GPU doesn't skip them, and nothing stops them reading or writing past the end of a buffer: that gives garbage
reads, corrupted memory or a GPU fault. Hence the standard first lines:

```metal
if (i >= M || k >= K) return;   // extra threads leave before touching memory
```

The book's Day 2 instruction "check `i < M` and `k < K` before writing" is exactly this.

## 5. Lockstep has a cost

The 32 lanes of a SIMD group share one instruction stream. If lanes take different sides of an `if`, the group
runs **both** sides one after the other, with the lanes that didn't take each side switched off. A bounds check
at the end of the data is cheap because it only splits one SIMD group. An `if` that splits lanes inside the hot
loop is not.

## Reading

1. Book, "A Quick Map of the GPU" in `book/src/week2-02-quantize-model.md`.
2. `src/extensions/src/axpby.metal`: find the ID attribute and check how one thread picks its element.
3. Apple's *Metal Shading Language Specification* (PDF), section "Kernel Function Input Attributes". Search for
   `thread_position_in_grid` and read only the table.
4. Apple's article "Calculating Threadgroup and Grid Sizes" on developer.apple.com: `dispatchThreads` vs
   `dispatchThreadgroups`.

**The one question to ask of any kernel: which piece of data does this thread own?**

## Check questions

### Check 1: 2D grid sizing for Day 2's simple kernel

**Question.** One thread per output of `C` (`M × K`), `M = 3`, `K = 1000`. 2D grid, `dispatchThreadgroups`,
threadgroups of 32 × 8, with `.x` covering `K` and `.y` covering `M`. How many threadgroups in x and y? How many
threads in total, and how many useful? Which dimension causes most of the waste, and what does that say about
the threadgroup shape?

**My answer.** 125 threadgroups, 32,000 threads, 3,000 useful. `M` causes most of the waste, so the threadgroup
should be bigger along `K` and smaller along `M`.

**Review.** I swapped the mapping (I used x→M, y→K). With that mapping the arithmetic is all correct:

| | My mapping (x→M, y→K) | Mapping asked (x→K, y→M) |
|---|---|---|
| Threadgroups | ⌈3/32⌉ × ⌈1000/8⌉ = 1 × 125 = 125 | ⌈1000/32⌉ × ⌈3/8⌉ = 32 × 1 = 32 |
| Threads | 125 × 256 = 32,000 | 32 × 256 = 8,192 |
| Useful | 3,000 | 3,000 |
| Wasted | 29,000 (91%) | 5,192 (63%) |

- ✅ The conclusion is right either way: put the small dimension on the short side of the threadgroup.
- ⚠️ Read which axis covers which dimension carefully. In `eval_gpu` this is exactly the kind of mistake
  that produces a wrong grid.
- 💡 Even the better shape wastes 63% at `M = 3`, and more at decode's `M = 1`. One thread per output is a
  poor fit for very few rows, which is the motivation for Day 3's matvec.

### Check 2: which output does a thread own?

**Question.** Same setup (32 × 8 threadgroups, x→`k`, y→`i`, `M = 3`, `K = 1000`). Thread A is in threadgroup
(5, 0) at position (7, 2); thread B is in threadgroup (31, 0) at position (31, 4). Which `(i, k)` does each own,
and does it pass `if (i >= M || k >= K) return;`?

**My answer.** A owns (2, 167); B owns the out-of-bounds output (4, 1023).

**Review.** ✅ Correct.
- A: `k = 5·32 + 7 = 167`, `i = 0·8 + 2 = 2`, so it is inside and passes.
- B: `k = 31·32 + 31 = 1023`, `i = 0·8 + 4 = 4`, so it is outside both `K` and `M` and returns.
- The formula used: `global = threadgroup_position × threads_per_threadgroup + position_in_threadgroup`, applied
  separately per dimension.

### Check 3: a guard that checks only the row

**Question.** The guard is only `if (i >= M) return;`, then `C[i * K + k] = result;` (row-major, 3 × 1000).
Thread `i = 0, k = 1010` gets through. Where does it write, and why is that worse than writing far past the end
of the buffer?

**My answer.** It writes to `C[1010]`, which in row-major order is the 11th element (index 10) of the second
row. That element is owned by another thread, so the result is a wrong answer, not just garbage.

**Review.** ✅ Correct. `0 · 1000 + 1010 = 1010 = 1 · 1000 + 10`, so the thread writes to `C[1][10]`, owned by
thread `(1, 10)`.
- Two threads write to the same location: a **race**. Whichever write lands last wins, and the order can change
  from run to run.
- No crash and no error: the value is plausible-looking and wrong, possibly only sometimes. A tail shape test
  (for example `K` not a multiple of 32) is what catches it, which is why the book's tests use shapes like 10 × 97.
- **Rule:** guard **every** dimension you index with. With a flat row-major index, an overflow in the inner
  dimension wraps into the next row instead of leaving the buffer.

## Spaced reviews

### Review 1 (30 December 2026, after finishing Day 2): my own Day 2 launch

**Question.** My `eval_gpu` uses `x_size = min(M, 16)` rows and `y_size = min(64, 1024 / x_size)` outputs
per threadgroup, launched with `dispatch_threadgroups`. For `M = 20`, `K = 1024`: sizes and group counts? Total,
useful and wasted threads? Why does `M = 10` waste nothing?

**My answer.** x_size 16, y_size 64, 2 × 16 threadgroups; 32 × 16 × 64 threads in total, 20 × 1024 useful.
For M = 10 "still some waste but a lot less, since only one threadgroup in x". After a follow-up (what is
`x_size` for M = 10?): x_size is 10 and covers exactly 10 rows, and y divides exactly, so I had miscalculated.

**Review.**
- ✅ 2 × 16 = 32 threadgroups of 1,024 threads = 32,768 threads; 20,480 useful; **37.5% wasted** (I didn't
  give the fraction).
- ❌→✅ M = 10 wastes **nothing**: `min(M, 16)` makes the threadgroup exactly `M` wide whenever `M ≤ 16`, and
  `1024 / 64` is exact.
- The rule for my scheme: waste only when `M > 16` and `M % 16 ≠ 0`. The worst case is `M = 17`: 15 of 32 rows
  idle, about 47%.
- Level stays 3: part 3 needed a follow-up.

## Skill level after this lesson

`2 Execution hierarchy & indexing: 2/5 → 3/5`. Level 4 needs a correct unprompted answer in a later spaced
review, and section 5 (divergence) has not been checked yet.
