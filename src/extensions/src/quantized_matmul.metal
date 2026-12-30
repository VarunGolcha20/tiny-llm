#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"   // bfloat16_t, as in axpby.metal

using namespace metal;

// Starter interface map. Implement the named kernels at these checkpoints;
// their argument lists are defined by the matching C++ encoder you complete.
//
// Week 2, Day 2:
//   quantized_matmul_vanilla_w4a16_g128
[[kernel]] void quantized_matmul_vanilla_w4a16_g128(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a [[buffer(2)]],
    device const uint32_t* b [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant const int &M [[buffer(5)]],
    constant const int &N [[buffer(6)]],
    constant const int &K [[buffer(7)]],
    // OLD (1-D grid): uint index [[thread_position_in_grid]]
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 thread_id [[thread_position_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {
    const int bits = 4;
    const int group_size = 128;
    const int num_items_per_word = 8;

    // OLD (1-D grid, one flat index per output):
    // if (index >= uint(M * K)) return;   // grid may be rounded up past M * K
    // int m = index / K;
    // int k_out = index % K;

    // NEW: one thread owns one output element, now addressed in 2-D:
    // x -> activation row m, y -> output column k_out (global = group * size + position).
    const int m = group_id.x * threads_per_threadgroup.x + thread_id.x;
    const int k_out = group_id.y * threads_per_threadgroup.y + thread_id.y;
    if (m >= M || k_out >= K) return;   // the grid is rounded up to whole threadgroups

    float acc = 0.0f;

    // OLD loop: one iteration per input value n. Every iteration recomputes the word and
    // scale indices and reloads the word (8x per word) and the scale/bias (128x per group).
    //
    // // Reduction over N. b is stored like linear's weights: (K, N/8) packed words,
    // // scales/biases (K, N/group_size). Row k_out, input column n.
    // for (int n = 0; n < N; n++) {
    //
    //     // Packed weight indexing: input n is code (n % 8) of word (n / 8) in row k_out
    //     int packed_col = n / num_items_per_word;
    //     int shift = (n % num_items_per_word) * bits;
    //
    //     uint32_t packed = b[k_out * (N / num_items_per_word) + packed_col];
    //
    //     // Extract quantized weight
    //     uint32_t q = (packed >> shift) & 0xF;
    //
    //     // Group is determined by the input column n (groups run along each row)
    //     int group = n / group_size;
    //
    //     // Scale and bias indexing
    //     int scale_idx = k_out * (N / group_size) + group;
    //
    //     // Dequantize
    //     float w = float(q) * float(scales[scale_idx])
    //                         + float(biases[scale_idx]);
    //
    //     // Multiply and accumulate
    //     acc += float(a[m * N + n]) * w;
    // }

    // NEW loop: same maths, reordered so every value is loaded once:
    //   per group -> load scale and bias once; per word -> load it once; per code -> unpack.
    const int groups_per_row = N / group_size;
    const int words_per_group = group_size / num_items_per_word;   // 16
    int sb_loc = k_out * groups_per_row;                            // first scale/bias of row k_out
    int b_loc = k_out * (N / num_items_per_word);                   // first packed word of row k_out
    int a_loc = m * N;                                              // first activation of row m

    for (int g = 0; g < groups_per_row; g++) {
        const float scale = float(scales[sb_loc]);
        const float bias = float(biases[sb_loc]);
        for (int w = 0; w < words_per_group; w++) {
            const uint32_t packed = b[b_loc];
            for (int j = 0; j < num_items_per_word; j++) {          // fixed count: unrolls even with runtime N
                const float q = float((packed >> (bits * j)) & 0xF);
                acc += float(a[a_loc + j]) * (q * scale + bias);
            }
            b_loc += 1;                                             // next word of the row
            a_loc += num_items_per_word;                            // next 8 activations
        }
        sb_loc += 1;                                                // next group of the row
    }
    // OLD: out[index] = bfloat16_t(acc);
    out[m * K + k_out] = bfloat16_t(acc);
}
// Week 2, Day 3:
//   quantized_matvec_x4_fast_w4a16_g128
// Week 2, Day 4:
//   quantized_matmul_simdgroup_w4a16_g128
// Week 3, Day 4:
//   quantized_embedding_w4a16_g128
//
// The x2/x8 tuning variants in the reference extension are deliberately not
// starter interfaces. Add an experimental variant only while running the
// optional scheduling comparison, then keep the selected course path.
