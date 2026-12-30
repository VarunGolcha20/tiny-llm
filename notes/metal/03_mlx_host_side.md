# Metal lesson 3: the MLX host side (from Python to `eval_gpu`)

Written 29 December 2026 for Week 2 Days 2–6. Subskill 3 on the tutoring skill map.
Previous: `02_kernel_anatomy_memory_spaces.md`. Diagnostic question this fixes: Q3 in `00_diagnostic.md`.

All examples come from the supplied `axpby` operator (`src/extensions/src/axpby.h`, `axpby.cpp`,
`bindings.cpp`). Day 2's `quantized_matmul` follows the same shape; its declarations are already in
`src/extensions/src/tiny_llm_ext.h`.

## 1. The journey of one call

```
Python                      C++ front end                  later, at evaluation             GPU
──────                      ─────────────                  ────────────────────             ───
y = ext.axpby(x, y, a, b)   tiny_llm_ext::axpby(...)       Axpby::eval_gpu(inputs, outputs)  axpby_contiguous_float32
  │  (nanobind binding,       │ check dtypes/shapes          │ allocate output                 runs on every thread
  │   bindings.cpp)           │ build the output's shape     │ choose kernel by name
  └─────────────────────────► │ return a LAZY array ───┐     │ bind buffers 0..n
                              └────────────────────────┘     │ dispatch the grid ──────────────►
                                                             ▲
                              mx.eval / print / .item() ─────┘
```

Two separate C++ pieces, run at two different times:

| Piece | When it runs | Its job |
|---|---|---|
| **Front-end function** (`tiny_llm_ext::axpby`) | Immediately, on the Python line that calls it | Validate the inputs, work out the output's shape and dtype, create the primitive, and return `mx::array(shape, dtype, primitive, inputs)`. **No computation.** |
| **Primitive** (`class Axpby : public mx::Primitive`) | Only when the result is needed | `eval_gpu` (or `eval_cpu`) does the work. Its member variables (`alpha_`, `beta_`; `use_simdgroup_` in `QuantizedMatmul`) carry settings from the front end to evaluation |

The front end returns this (`axpby.cpp`, lines 53–58):

```cpp
return mx::array(out_shape, out_dtype,
                 std::make_shared<Axpby>(to_stream(s), alpha, beta),   // what will compute it
                 broadcasted_inputs);                                  // what it depends on
```

That array is a **node in a graph**, not data. MLX only calls `eval_gpu` when something forces evaluation:
`mx.eval`, `print`, `.item()`, `np.array(...)`, or a later operation that needs it on the CPU.

**Consequence: where an error appears depends on which half throws it.**
- A check in the **front end** fails on the line that called the operator. That's why the book wants
  shape, dtype and group-size checks there.
- Anything in **`eval_gpu`** (a bad kernel name, a wrong grid, a GPU fault) only appears at evaluation, possibly
  many lines later. In tests, `mx.eval(...)` right after the operator brings the two back together.

## 2. Inside `eval_gpu`, step by step

Annotated from `axpby.cpp`, lines 120–195:

| Step | Code | Notes |
|---|---|---|
| 1. Get the inputs and output | `auto &x = inputs[0]; auto &out = outputs[0];` | Order matches the `inputs` vector the front end passed |
| 2. Get the device | `auto &s = stream(); auto &d = mx::metal::device(s.device);` | |
| 3. **Allocate the output** | `out.set_data(mx::allocator::malloc(out.nbytes()));` | The primitive must allocate its own output. Forget this and the kernel writes into nothing |
| 4. Find the kernel | `d.get_kernel(name, d.get_library("tiny_llm_ext"))` | The string must match an `instantiate_kernel` name (lesson 2) |
| 5. Get the encoder | `auto &enc = mx::metal::get_command_encoder(s); enc.set_compute_pipeline_state(kernel);` | |
| 6. Bind arrays | `enc.set_input_array(x, 0); enc.set_output_array(out, 2);` | Index = the kernel's `[[buffer(n)]]`. Input and output must use the right call: MLX also uses them to track which arrays are read and written |
| 7. Bind scalars | `enc.set_bytes(alpha_, 3);` | Copies a small value into a `constant` slot |
| 7b. Bind small vectors | `enc.set_vector_bytes(x.shape(), 5);` | A shape or stride list, for `constant const int*` |
| 8. **Launch** | `enc.dispatch_threads(grid, group)` or `enc.dispatch_threadgroups(groups, group)` | `MTL::Size(x, y, z)`. The `x, y, z` here become `.x .y .z` of the kernel's ID attributes |

The two launch calls take different first arguments (lesson 1):

```cpp
// grid measured in THREADS: Metal trims the last group, so no guard is needed (axpby)
enc.dispatch_threads(MTL::Size(total_threads_x, total_threads_y, 1), MTL::Size(tx, ty, 1));

// grid measured in THREADGROUPS: rounds up, so the kernel needs a guard (Week 2)
enc.dispatch_threadgroups(MTL::Size(groups_x, groups_y, 1), MTL::Size(tx, ty, 1));
```

## 3. Contiguity: Metal sees only bytes

A Metal kernel receives a **raw pointer**. An MLX array can be a strided view (a transpose, a slice, a
broadcast) whose element `[i][j]` is **not** at `i * cols + j`. Unless you also pass the strides (as
`axpby_general` does), the kernel will index the wrong bytes, silently.

Week 2's rule, from Day 2 Task 2:
1. Python: call `mx.contiguous(...)` on each input before calling the extension.
2. C++: check it again (`x.flags().row_contiguous`) and throw a clear error if it doesn't hold.

## 4. The other pieces you'll touch

- **Binding** (`bindings.cpp`): `m.def("name", &tiny_llm_ext::fn, "arg"_a, ...)` exposes the front end to
  Python. On Day 2 it already exists, so you only check that it matches the declaration.
- **`eval_cpu`**: Week 2 operators are GPU-only, so it should just throw a clear error.
- **Rebuild:** any change to `.cpp`, `.h` or `.metal` needs `pdm run build-ext` before Python sees it.

## Reading

1. `src/extensions/src/axpby.cpp` from top to bottom with this lesson's table open. Label each line with a step
   number.
2. `src/extensions/src/tiny_llm_ext.h`: the `quantized_matmul` declaration and `class QuantizedMatmul`. Find the
   member variable that will carry `use_simdgroup` to `eval_gpu`.
3. MLX documentation, "Custom Extensions in MLX": the "Operations and Primitives" and "Implementing the GPU
   Kernel" parts.
4. MLX documentation, "Lazy Evaluation": a short page on when graphs get evaluated.

## Check questions

### Check 1: where does a misplaced check fire?

**Question.** The `group_size == 128` check is inside `eval_gpu`, not the front end.

```python
out = quantized_matmul(scales, biases, 64, 4, a, b)   # line 1: group_size = 64, which is wrong
assert out.shape == (M, K)                            # line 2
mx.eval(out)                                          # line 3
```

Which line raises, and does line 2 pass? What changes if the check moves into the front end?

**My answer.** Line 3 raises and line 2 passes; with the check in the front end, it fails at line 1. After a
follow-up (why does `out.shape` exist before anything runs?): because the shapes are given in the front-end
function, where the checks are.

**Review.** ✅ All three correct.
- Refinement on the why: the front end must compute the output shape and dtype to **build** the lazy node,
  `mx::array(out_shape, out_dtype, primitive, inputs)`. Shape and dtype are metadata stored on that node at
  creation, and only the data waits for `eval_gpu`. That isn't because the checks live there; they just share the function.
- **Testing lesson:** a correct `.shape` proves nothing about the kernel. Always compare **values** after
  `mx.eval`.

### Check 2: find the bugs in an `eval_gpu`

**Question.** A made-up element-wise `Square` operator. Kernel: `x [[buffer(0)]]`, `out [[buffer(1)]]`,
`constant const int& n [[buffer(2)]]`, with an `if (i >= n) return;` guard.

```cpp
void Square::eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) {
  auto& x   = inputs[0];
  auto& out = outputs[0];
  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  auto kernel = d.get_kernel("square_bfloat16", d.get_library("tiny_llm_ext"));
  auto& enc = mx::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);

  enc.set_input_array(x, 0);
  enc.set_input_array(out, 1);
  int n = x.size();
  enc.set_bytes(n, 2);

  enc.dispatch_threadgroups(MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
}
```

**My answers.**
1. It launches `n × 256` threads, which isn't needed.
2. `out` should be bound with `set_output_array`.
3. Don't know. (After a hint, "what memory is behind `out` when it's bound?":) there's no `set_data` call for `out`.

**Review.**

| # | Bug | What happens at run time | Fix |
|---|---|---|---|
| 1 | `dispatch_threadgroups` counts **groups**, so `n` groups × 256 = 256·n threads | Still correct because of the guard, but 255/256 of the threads exit at once: wasted launch work | `MTL::Size((n + 255) / 256, 1, 1)` groups |
| 2 | Output bound with `set_input_array` | The kernel writes to the right buffer (the index is right), but MLX thinks `out` is only **read**, so a later operation may not wait for this kernel: wrong values that appear only sometimes | `enc.set_output_array(out, 1)` |
| 3 | **No allocation** | `out` has a shape and dtype (metadata) but no memory. Binding it gives the kernel nothing valid to write to: a crash or GPU error | `out.set_data(mx::allocator::malloc(out.nbytes()));` before binding |
| 4 (bonus) | No contiguity check on `x` | If `x` is a strided view (transpose, slice), the kernel reads the wrong elements **silently** | Check `x.flags().row_contiguous` (and call `mx.contiguous` in Python) |

- Needed a hint for #3. The key idea: **lazy arrays are metadata until `eval_gpu` allocates them.**

## Skill level after this lesson

`3 MLX host side (eval_gpu): 1/5 → 3/5`. Both checks needed a follow-up, so level 4 waits for a spaced review.
