"""Lesson 5 exercise: sum every row of a matrix, two ways.

Run from the tiny-llm folder:
    pdm run python notes/metal/exercises/05_row_sum.py

mx.fast.metal_kernel compiles a kernel BODY from a string; MLX writes the signature for you. No C++, no rebuild.
- Inputs listed in input_names become `device const float* x` and `constant int& R`, `constant int& C`.
- Outputs listed in output_names become `device float* out`.
- Use the ID attributes by name, for example `thread_position_in_grid.x`, `thread_index_in_simdgroup`,
  `threadgroup_position_in_grid.x`. MLX adds them to the signature when it sees them.
- IMPORTANT: `grid` here counts THREADS (like dispatch_threads), not threadgroups.

x has shape (R, C), row-major, float32. out has shape (R,).
C = 1000 on purpose: it is NOT a multiple of 32.
"""

import mlx.core as mx

R, C = 64, 1000

# Version 1: one thread per row. Each thread loops over all C values of its row.
# Launch: grid = (R, 1, 1) threads, threadgroup = (32, 1, 1).
ONE_THREAD_PER_ROW = """
    // TODO: which row does this thread own? guard it, loop over the row, write out[row].
    uint row = thread_position_in_grid.x;
    if (row >= (uint)R) return;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        sum += x[row * (uint)C + (uint)c];
    }
    out[row] = sum;
"""

# Version 2: one SIMD group (32 lanes) per row. Each lane adds a slice of the row, then simd_sum.
# Launch: grid = (32 * R, 1, 1) threads, threadgroup = (32, 1, 1), so threadgroup g == row g.
# Decide: which columns does lane `l` add up? (Think about which addresses the 32 lanes read at the same step.)
ONE_SIMD_GROUP_PER_ROW = """
    // TODO: row from threadgroup_position_in_grid.x, lane from thread_index_in_simdgroup.
    // TODO: each lane accumulates its slice in a float; simd_sum; exactly one lane writes.
    uint row=threadgroup_position_in_grid.x;
    if (row >= (uint)R) return;
    uint lane = thread_index_in_simdgroup;
    float acc = 0.0f;
    for (int c = lane; c < C;c+=32) {
            acc += x[row * (uint)C + (uint)c];
        }
    float row_sum = simd_sum(acc);
    if (lane == 0u) {
        out[row] = row_sum;
    }
"""


def run(source, name, grid, threadgroup, x):
    kernel = mx.fast.metal_kernel(name=name, input_names=["x", "R", "C"], output_names=["out"], source=source)
    (out,) = kernel(
        inputs=[x, R, C],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(R,)],
        output_dtypes=[mx.float32],
        init_value=0,
    )
    return out


if __name__ == "__main__":
    mx.random.seed(0)
    x = mx.random.normal((R, C))
    expected = mx.sum(x, axis=1)

    v1 = run(ONE_THREAD_PER_ROW, "row_sum_v1", (R, 1, 1), (32, 1, 1), x)
    v2 = run(ONE_SIMD_GROUP_PER_ROW, "row_sum_v2", (32 * R, 1, 1), (32, 1, 1), x)
    mx.eval(expected, v1, v2)

    for label, got in [("v1 one thread per row", v1), ("v2 one SIMD group per row", v2)]:
        ok = mx.allclose(got, expected, rtol=1e-4, atol=1e-3).item()
        print(f"{label:28s} {'PASS' if ok else 'FAIL'}   first 3: {got[:3].tolist()}   expected: {expected[:3].tolist()}")
