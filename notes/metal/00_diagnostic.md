# Metal for Week 2: diagnostic review

Written 29 December 2026, before starting the Week 2 Metal work (Days 2–6).
This is the placement diagnostic from the start of the Socratic tutoring session (`SOCRATES-TUTOR/SKILL.md`):
five questions, my answers as I gave them, the correct answers, and where I went wrong.
The lessons that follow are `01_execution_hierarchy.md` onward.

## Starting skill map

```
Topic: Metal for tiny-llm Week 2               overall: ██░░░░░░░░ 23%
---------------------------------------------------------------------
1 Kernel anatomy & memory spaces  [██░░░░░░░░]  1/5
2 Execution hierarchy & indexing  [████░░░░░░]  2/5
3 MLX host side (eval_gpu)        [██░░░░░░░░]  1/5
4 Bits & dtypes                   [████░░░░░░]  2/5
5 SIMD reductions                 [██░░░░░░░░]  1/5
6 Threadgroup memory & barriers   [██░░░░░░░░]  1/5
7 simdgroup_matrix tiling         [░░░░░░░░░░]  0/5  (not tested)
---------------------------------------------------------------------
Levels: 0 unaware · 1 heard of it · 2 can follow along · 3 can do with help
        4 can do independently · 5 can teach it / handle edge cases
```

---

## Q1. Grid sizing (subskill 2)

**Question.** A kernel processes a 1,000-element array, one element per thread. The C++ side launches
threadgroups of 256 threads. How many threadgroups, how many threads run in total, and what must the
kernel do about the difference?

**My answer.** 4 groups, 1,024 threads, and the remaining 24 threads sit idle and are wasted compute.

**Correct answer.**
- 4 threadgroups (`ceil(1000 / 256)`), 1,024 threads. ✅
- The 24 extra threads do **not** sit idle. Every launched thread runs the whole kernel. Thread 1,000
  would compute `out[1000] = ... x[1000] ...`, reading and writing past the end of the buffers.
- The kernel must guard against it, usually as its first line:
  `if (index >= n) return;`

**Where I went wrong.** I assumed the GPU knows which threads are "extra". It doesn't: only the kernel
code can decide that. The real problem is out-of-bounds memory access, not wasted work (24 of 1,024
threads is negligible).

**Nuance.** The `axpby` example has no guard because it launches with `dispatch_threads(exact_count, …)`,
where Metal shrinks the last threadgroup. Week 2 kernels launch with `dispatchThreadgroups`, which rounds
up, so they need the guard.

---

## Q2. Who can see a variable (subskill 1)

**Question.** Inside a kernel:

```metal
float sum = 0.0f;
threadgroup float partials[8];
```

Thread 5 of threadgroup 0 writes to `sum` and to `partials[0]`. Who can see each value: another thread in
threadgroup 0? A thread in threadgroup 1?

**My answer.** All threads can see `sum`, but only threads in threadgroup 0 can see `partials[0]`, as it is
being used by that threadgroup currently (a guess).

**Correct answer.**

| Variable | Address space | Thread 5's own value | Other threads in threadgroup 0 | Threadgroup 1 |
|---|---|---|---|---|
| `sum` | `thread` (the default for locals) | ✅ | ❌, each has its own `sum` | ❌ |
| `partials` | `threadgroup` | ✅ | ✅, one shared copy per threadgroup (after a barrier) | ❌, it has its **own separate copy** |

**Where I went wrong.**
- `sum` is the opposite of what I said. A plain local variable lives in that thread's registers, and every
  thread has a private copy. Sharing it would need an explicit address-space keyword.
- `partials`: right that threadgroup 1 can't see it, but for the wrong reason. It isn't "in use by group 0
  right now". Every threadgroup gets its **own allocation** of threadgroup memory on its GPU core, which lives
  only as long as that threadgroup.
- Missing piece: even inside threadgroup 0, another thread can only rely on seeing thread 5's write after
  everyone has passed a `threadgroup_barrier(mem_flags::mem_threadgroup)` (subskill 6).

---

## Q3. Lazy evaluation and buffer indices (subskill 3)

**Question.**

```python
y = my_op(x)        # line 1
z = y * 2           # line 2
print(z)            # line 3
```

`eval_gpu` binds the **output** to buffer 0 and the **input** to buffer 1, but the Metal kernel declares
`input [[buffer(0)]]` and `output [[buffer(1)]]`. On which line does the kernel run? What goes wrong, and is
there an error?

**My answer.** Don't know.

**Correct answer.**
1. **Line 3.** MLX is lazy. Lines 1 and 2 only record a graph ("y will come from my_op", "z = y·2").
   Nothing runs until a value is needed: `print`, `mx.eval`, `.item()`, conversion to NumPy. At that point MLX
   calls each primitive's `eval_gpu`, which encodes your kernel.
2. The kernel uses whatever buffer is at each index. It reads its "input" from the output buffer (which holds
   uninitialized memory) and writes its results into the **input** buffer, overwriting `x`.
3. **Usually no error.** Buffers are just pointers to bytes. If the sizes and dtypes are compatible, you get
   silently wrong numbers, plus a corrupted `x` that breaks anything else using it. A wrong-sized mismatch can
   give garbage or a GPU fault, and that would only show up on line 3, far from the cause.

**Lesson.** Bugs show up where evaluation happens, not where they were written. When testing, call
`mx.eval(...)` right after your op, and check that every buffer index in `eval_gpu` matches the kernel signature.

---

## Q4. Unpacking 4-bit codes (subskill 4)

**Question.** A `uint32 w` packs eight 4-bit codes, code 0 in the lowest 4 bits. (1) Write an expression that
extracts code `j`. (2) If `w = 0x00007620`, what are code 1 and code 2?

**My answer.**

```c
arr int[8] j;
for(int i=0;i<8;i++):
j[i]=w-w<<4
w<<4
```

code1 = 0x2, code2 = 0x6.

**Correct answer.**
1. `(w >> (4 * j)) & 0xF`
   - `>> (4*j)` moves code `j` down to the lowest 4 bits.
   - `& 0xF` (binary `1111`) keeps only those 4 bits and zeroes everything above.
2. Reading the hex digits from the right: code 0 = 0, **code 1 = 2, code 2 = 6**, code 3 = 7, codes 4–7 = 0. ✅

**Where I went wrong.**
- **Wrong shift direction.** `<<` moves bits *up*, toward the high end, and they fall off the top. To bring a
  code down to the bottom you need `>>`.
- **No mask.** Without `& 0xF`, the higher codes are still attached above the one you want.
- **Subtraction isn't a bit operation here.** `w - (w << 4)` mixes arithmetic with shifted copies and gives
  neither code. To isolate bits, use shift and mask.
- Also use **unsigned** types (`uint`), so that `>>` shifts in zeros.
- I *read* the codes correctly by eye, so the understanding is there. It's the bit operations that need practice.

---

## Q5. Summing a row with 256 threads (subskills 5 and 6)

**Question.** A threadgroup of 256 threads (8 SIMD groups × 32) sums one row. Each thread already has a local
`partial`. Describe the steps to get one total into `out[row]`: who adds what, where intermediate values live,
and whether threads must wait for each other.

**My answer.** Don't know. My guess was a tree-like sum, with intermediate values at an index decided by a
convention (left or right group) that changes after every level. No waiting, ideally, if all sums finish at the
same time.

**Correct answer.** This is a two-level reduction. The book uses exactly this for the RMSNorm fallback on Day 5.
1. **Inside each SIMD group:** `simd_sum(partial)` adds the 32 lanes' values in hardware. No memory and no
   barrier are needed, because the 32 lanes run in lockstep. Every lane gets the group total.
2. **Publish:** lane 0 of each SIMD group writes its group's total into
   `threadgroup float partials[8]`, at index = its SIMD group number.
3. **Wait:** `threadgroup_barrier(mem_flags::mem_threadgroup)`. All 8 writes must have finished before anyone
   reads them.
4. **Final sum:** SIMD group 0 reads the 8 partials (lanes 0–7 read one each, the other lanes use 0),
   calls `simd_sum` again, and lane 0 writes `out[row]`.

**Where I went wrong.**
- ✅ The tree idea is right. That is what `simd_sum` does inside the hardware, so you don't build it by hand.
- ❌ "No waiting if all finish at the same time." The 8 SIMD groups are **not** in lockstep with each other.
  The GPU schedules them independently, so there's no guarantee they finish together. Without a barrier, group
  0 may read `partials[3]` before group 3 has written it, and you get a wrong total that only *sometimes* shows
  up. Waiting is needed exactly at the boundary between SIMD groups.
- Intermediate values live in two places: **registers** (inside a SIMD group) and **threadgroup memory**
  (between SIMD groups). There's no left/right index convention to manage.
