# Metal lesson 2: kernel anatomy and memory spaces

Written 29 December 2026 for Week 2 Days 2–6. Subskill 1 on the tutoring skill map.
Previous: `01_execution_hierarchy.md`. Diagnostic question this fixes: Q2 in `00_diagnostic.md`.

## 1. The language

Metal Shading Language (MSL) is a restricted dialect of C++ (C++17-based in recent versions). You get
templates, structs, `constexpr`, references and pointers. You do **not** get:

- recursion, `new`/`malloc` or any dynamic allocation (every size is fixed at compile time or passed in);
- exceptions, virtual functions or the C++ standard library (use `#include <metal_stdlib>` and
  `using namespace metal;` instead);
- pointers without an **address space** (see section 3). In MSL every pointer says which memory it points into.

## 2. Anatomy of a kernel

Taken apart from `src/extensions/src/axpby.metal`:

```metal
template <typename T>                                  // (a) written once for any dtype
[[kernel]] void axpby_contiguous(                      // (b) a GPU entry point; always returns void
    device const T* x            [[buffer(0)]],        // (c) input array: read-only device memory, slot 0
    device const T* y            [[buffer(1)]],
    device T*       out          [[buffer(2)]],        // (d) output array: writable device memory, slot 2
    constant const float& alpha  [[buffer(3)]],        // (e) small scalar: constant memory, slot 3
    constant const float& beta   [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {          // (f) filled in by the GPU (lesson 1)
  out[index] = static_cast<T>(alpha) * x[index] + static_cast<T>(beta) * y[index];
}
```

- **(b)** A kernel can't return anything. Its results only exist by being written through a `device` pointer.
- **(c)–(e)** `[[buffer(n)]]` is a numbered slot. The C++ side fills each slot by number
  (`set_input_array(x, 0)`, `set_output_array(out, 2)`, `set_bytes(alpha_, 3)` in
  `src/extensions/src/axpby.cpp`, lines 164–172). The numbers are the **only** link between the two sides:
  nothing checks the names or the types (diagnostic Q3).
- **`const`** on inputs makes the compiler stop you from writing to them by mistake, and helps it optimize.

## 3. The four memory spaces

| Space | Where it lives | Who can see it | Lifetime | Typical use in Week 2 |
|---|---|---|---|---|
| `device` | Main memory (unified with the CPU on Apple silicon) | **Every** thread in the launch, and later launches | As long as the MLX array | Activations, packed weights, scales, outputs |
| `constant` | Main memory through a fast read-only cache | Every thread, **read-only** | One launch | Sizes `M`, `N`, `K`, scalars like `alpha`, eps |
| `thread` | Registers (spills to memory if you use too many) | **Only that thread** | That thread | Loop counters, accumulators, unpacked values. **The default for local variables** |
| `threadgroup` | On-core shared memory, small (32 KB per threadgroup on Apple GPUs) | Every thread in **the same** threadgroup | That threadgroup | Tiles loaded together (Day 4), partial sums between SIMD groups (Day 5) |

Points to remember:

- `float sum = 0;` inside a kernel is `thread`: **each thread has its own `sum`**. There are as many copies as
  threads.
- `threadgroup float partials[8];` gives **one copy per threadgroup**. Threadgroup 1 has its own `partials`,
  unrelated to threadgroup 0's.
- A write to `threadgroup` memory is only safe for other threads to read after a barrier (lesson 6).
- Speed, roughly: registers > threadgroup memory > device memory. Most of Week 2's optimizations move data up
  this list and reuse it there, instead of reading device memory again.
- `constant` is for small values that every thread reads in the same way. Big arrays go in `device`, even if
  they are read-only.

## 4. Templates and instantiation

A template is not a kernel yet. The compiled library (`.metallib`) needs one concrete, **named** function per
dtype. The MLX macro does that:

```metal
instantiate_kernel("axpby_contiguous_float32", axpby_contiguous, float)
instantiate_kernel("axpby_contiguous_bfloat16", axpby_contiguous, bfloat16_t)
```

The C++ side then builds the same string and looks the function up by name (`axpby.cpp`, lines 145–152):

```cpp
kname << "axpby_" << "contiguous_" << type_to_name(out);   // "axpby_contiguous_bfloat16"
auto kernel = d.get_kernel(kname.str(), library);
```

If the strings don't match, or you forgot to instantiate that dtype, **pipeline creation fails**. That is the
first failure type in the book's debugging list. In Week 2 you only instantiate `bfloat16_t`.

## 5. How the `.metal` file gets compiled

`pdm run build-ext` runs CMake, and `mlx_build_metallib(...)` in `src/extensions/CMakeLists.txt` compiles
every `.metal` file listed under `SOURCES` into `tiny_llm_ext.metallib`, next to the Python module. Your
`eval_gpu` loads it with `d.get_library("tiny_llm_ext")`. A Metal syntax error shows up at **build** time. A
wrong kernel name shows up at **run** time.

## Reading

1. `src/extensions/src/axpby.metal` and `axpby.cpp` lines 140–195: match every `[[buffer(n)]]` with the
   `set_*` call that fills it.
2. *Metal Shading Language Specification*: the sections "Address Spaces" (device, constant, thread,
   threadgroup) and "Attribute Qualifiers to Locate Buffers". Skip anything about textures, samplers and
   vertex/fragment functions.
3. MLX documentation, "Custom Extensions in MLX" (the `axpby` tutorial the starter is based on): read the
   "Implementing the GPU Kernel" part.

## Check questions

### Check 1: find the problems in a first kernel

**Question.** Meant to double every element of `x` into `out` and keep a running total across the array:

```metal
[[kernel]] float double_and_total(
    device const float* x   [[buffer(0)]],
    device const float* out [[buffer(1)]],
    device const int&   n   [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  float total = 0.0f;
  if (i >= n) return;
  out[i] = x[i] * 2.0f;
  total += out[i];
  return total;
}
```

**My answers.**
1. `float total` is private to each thread, so threads never see each other's additions.
2. No `void` in the function declaration.
3. `return total` will give an error.
4. `out` can't be const.
5. (After a hint that one more was in the parameter list.) `n` should be `constant`, as it is the same for the
   whole launch.

**Review.**

| # | Problem | Kind |
|---|---|---|
| 1 | `total` is `thread`: one copy per thread, each holding only its own `out[i]` | Compiles; wrong result |
| 2+3 | Kernels must return `void`; `return total;` and the bare `return;` in a `float` function come from the same mistake | Compile error |
| 4 | `device const float* out` can't be written through | Compile error |
| 5 | `n` should be `constant const int&`: small, read-only, the same value for every thread | Compiles and works; poor practice |

- ✅ Found all of them. 2 and 3 are one root cause.
- I needed a hint for #5. Rule: **sizes and scalars go in `constant`, arrays in `device`.**
- A total over the whole array needs combining across threadgroups, which can't share memory during a launch.
  That takes atomics or a second launch (see lessons 5 and 6).

Corrected (doubling only):

```metal
[[kernel]] void double_only(
    device const float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant const int& n   [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  out[i] = x[i] * 2.0f;
}
```

### Check 2: build time or run time?

**Question.** (A) A typo `devcie const uint32_t* b [[buffer(1)]]` in `quantized_matmul.metal`. (B) The kernel is
instantiated as `"..._g128_bf16"`, but `eval_gpu` asks for `"..._g128_bfloat16"`. When does each mistake show
up, during `pdm run build-ext` or only when a test runs the kernel, and why?

**My answer.** A fails at compile time in `pdm run build-ext` because it's invalid syntax. B shows up at run time
because of the wrong kernel name, "possibly due to linking". After a follow-up (what does `get_kernel` receive?):
it just gets a string, so the linker can't check it.

**Review.**
- ✅ A: the Metal compiler rejects it inside `mlx_build_metallib`, so the build fails.
- ✅ B: run time. The first reason I gave ("linking") was wrong. The real reason: the C++ code asks for the kernel
  with a **string** (`d.get_kernel(kname.str(), library)`), from a `.metallib` **file loaded at run time**. No
  compiler or linker ever connects the C++ code to the Metal function, so a mismatch can only be noticed when
  the lookup actually runs.
- 🔗 Connects to diagnostic Q3: the lookup happens inside `eval_gpu`, which runs when the lazy graph is
  **evaluated**. So the error appears at `mx.eval`/`print`, not at the line that called the operator.

## Skill level after this lesson

`1 Kernel anatomy & memory spaces: 1/5 → 3/5`. Both checks needed one follow-up, so level 4 waits for a clean
answer in a later spaced review.
