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
    uint2 group_id [[threadgroup_position_in_grid]],
    uint2 thread_id [[thread_position_in_threadgroup]],
    uint2 threads_per_threadgroup [[threads_per_threadgroup]]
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
[[kernel]] void quantized_matvec_x4_fast_w4a16_g128(device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a [[buffer(2)]],
    device const uint32_t* b [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant const int &M [[buffer(5)]],
    constant const int &N [[buffer(6)]],
    constant const int &K [[buffer(7)]],
    uint2 group_id [[threadgroup_position_in_grid]],
    // WAS: uint2 simdgroup [[simdgroup_index_in_threadgroup]],
    // WAS: uint2 lane [[thread_index_in_simdgroup]])
    // WHY: SIMD groups and lanes are numbered 1-D (a flat list of SIMD groups per threadgroup,
    //      a flat list of 32 lanes per SIMD group), so both attributes are scalar `uint`.
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int bits=4;
    const int group_size=128;
    const int num_items_per_word=8;
    // WAS: const int num_items_per_lane=(M/32)*4;//32 as we are now useing 32 lanes for one row,*4 as we are now doing 4 rows together
    // WHY: the lane's slice is along N (dot-product length), not M (activation rows; decode M=1 -> 0).
    //      Not (N/32)*4 either: the 4 outputs reuse the SAME activations, so they add no inputs per lane.
    //      Not a contiguous N/32 chunk: N=384 -> 12 (splits a word), N=2560 -> 80 (crosses a group at 128),
    //      and lanes would read far-apart words. Fixed 16 (= 2 words, divides 128), interleaved across lanes.
    const int words_per_lane=2;
    const int num_items_per_lane=words_per_lane*num_items_per_word;   // 16
    const int num_lanes=32;
    const int outputs_per_simdgroup=4;        // weight rows that reuse one lane's 16 activations
    const int simdgroups_per_threadgroup=2;   // fixed by the dispatch (64 threads = 2 x 32)
    // WAS: const int m=(group_id.x*simdgroups_per_threadgroup.x+simdgroup_index_in_threadgroup.x)*(num_lanes)+lane.x;
    // WAS: const int k_out=(group_id.y*simdgroups_per_threadgroup.y+simdgroup_index_in_threadgroup.y)*(num_lanes)+lane.y;
    // WHY: (1) those are attribute names, not variables. (2) The lane must NOT pick the output: all 32 lanes
    //      share the SAME outputs and split N between them, which is what simd_sum adds back together.
    //      Book's grid = M x ceil(K/8) threadgroups of 64: x -> one activation row; y -> a tile of 8 outputs
    //      (2 SIMD groups x 4 outputs). Lane is used later, for the N slice.
    const int m=group_id.x;
    const int k_out=(group_id.y*simdgroups_per_threadgroup+simdgroup)*outputs_per_simdgroup;   // first of this SIMD group's 4 outputs
    if(m>=M)return; //We cannot do an early return on basis of columns need to handle that explicitly as simd_sum will not work correctly otherwise
    // (Reasoning above is right; this return is safe because m comes only from group_id, so the whole
    //  threadgroup leaves together and no SIMD group is left half-empty for simd_sum.)
    // WAS: float acc=0.0f;
    // WHY: one SIMD group owns 4 outputs, so each lane keeps 4 partial sums, one per output row.
    float acc[outputs_per_simdgroup]={0.0f,0.0f,0.0f,0.0f};
    //In the loop we will calculate a_q and then multiply scale and add bias later as they are per group
    // WAS: const int groups_per_row=N/128                          (missing ;)
    // WAS: const int words_per_group=group_size/num_items_per_word  (missing ;)  not needed any more
    // WAS: int sb_loc=k_out*groups_per_row;
    // WAS: int b_loc=k_out*(N/num_items_per_word);
    // WAS: int a_loc=m*N;
    // WHY: these were fixed starts for ONE output row. Now there are 4 rows per SIMD group and each lane
    //      starts at a different point in N, so the addresses are computed inside the loop (per row, per lane).
    const int groups_per_row=N/group_size;
    // WAS: for(int g=0;g<groups_per_row;g++){
    // WAS:     const float scale = float(scales[sb_loc]);
    // WAS:     const float bias = float(biases[sb_loc]);
    // WHY: 32 lanes now share one row. Each lane owns num_items_per_lane = 16 inputs per step (book's choice:
    //      2 words; must be a multiple of 8 and divide 128), laid side by side:
    //      lane 0 -> inputs 0-15 (words 0,1), lane 1 -> 16-31 (words 2,3), ... lane 31 -> 496-511 (words 62,63).
    //      So lane i starts at i*16, and after a step all lanes jump by 32*16 = 512. Each step the SIMD group
    //      reads one contiguous block (64 words = 256 bytes). One step spans 4 groups, so scale/bias move
    //      inside (step 7). Lanes whose start is >= N (short rows) do no iterations and keep acc = 0.
    for(int n=lane*num_items_per_lane; n<N; n+=num_lanes*num_items_per_lane){

        // WAS: for(int w=0;w<words_per_group;w+=32){//Done +32 to ensure contigous reads among lanes
        // WAS:     const uint32_t packed = b[b_loc];
        // WHY: words_per_group = 16 (words in one QUANTIZATION group: 128/8), so w+=32 ran once. (64 is a
        //      different number: words one SIMD group covers per step, 32 lanes x 2.) And b_loc ignored lane,
        //      so all 32 lanes loaded the SAME word. The lane's slice now comes from n (step 6a); the weight
        //      load returns per output row (step 7).
        // Stage 1: gather the SHARED operand. The lane covers 16 input positions (2 WEIGHT words x 8 codes),
        // so it needs 16 activations: 16 separate bf16 elements of a (a is NOT packed). The 16 comes from the
        // slice, not from the rows: all 4 output rows use these SAME 16 values, each with its own weights.
        // So load them ONCE into registers; the per-row weights are handled in stage 2 (step 7).
        //   a[ m*N (row m) + n (lane's slice start) + w*8+j (input 0..15 inside slice) ]
        //   w*8+j is written this way so input (w*8+j) lines up with code j of this lane's weight word w.
        //   e.g. N=1024, m=0, lane 1, first step (n=16), w=1, j=3 -> a[27] -> a_lane[11]
        float a_lane[num_items_per_lane];
        float acc_sum=0;   // Σa (raw, undivided) for the bias term; same for all 4 rows
        for(int w=0;w<words_per_lane;w++){
            for(int j=0;j<num_items_per_word;j++){
                const float x=float(a[m*N+n+w*num_items_per_word+j]);
                acc_sum+=x;
                // Skip-the-shift: step 7 masks without shifting (gives q*16^j), so divide by 16^j here, ONCE
                // for all 4 rows (the factor depends only on j, not the row). Your (a/16^j): ^ is XOR in
                // C++/Metal (16^1 = 17), so use 1u<<(4j) = 16^j. Power-of-2 division is exact in float.
                a_lane[w*num_items_per_word+j]=x/float(1u<<(bits*j));
            }
        }
        // This lane's quantization group for this step. 16 divides 128, so all 16 inputs share it
        // (lanes 0-7 -> g=0, lanes 8-15 -> g=1, ... then +4 every step).
        const int g=n/group_size;
        // Stage 2: the per-row part. Same 16 activations (a_lane), each row's own 2 weight words + scale/bias.
        for(int r=0;r<outputs_per_simdgroup;r++){
            const int k=k_out+r;
            if(k>=K)break;   // last tile when K % 8 != 0 (e.g. K=5). k depends only on simdgroup, so all
                             // 32 lanes break together, and simd_sum (after this loop) is still reached by all.
            const int b_loc=k*(N/num_items_per_word)+n/num_items_per_word;   // row k start + this lane's 2 words
            const int sb_loc=k*groups_per_row+g;                              // row k start + this lane's group
            float acc_q=0;
            // WAS: float acc_sum=0;   -> moved to stage 1 (Σa is the same for all 4 rows)
            // WAS: for(int j=0;j<num_items_per_word;j++){
            // WAS:     acc_q+=(a[a_loc + j] / 16^j) * (packed & (0xF << (4 * j)));
            // WAS:     acc_sum+=a[a_loc+j];
            // WAS: }
            // WHY: 2 words per row now (each loaded once per row). Activations come pre-divided from a_lane
            //      (no reload, no division here). 0xF << 28 overflows a signed int -> use 0xFu.
            //      float(q*16^j) is exact (only 4 significant bits); times a/16^j it leaves a*q.
            //      acc_sum is already done in stage 1.
            for(int w=0;w<words_per_lane;w++){
                const uint32_t packed=b[b_loc+w];
                for(int j=0;j<num_items_per_word;j++){
                    acc_q+=a_lane[w*num_items_per_word+j]*float(packed&(0xFu<<(bits*j)));
                }
            }
            // WAS: acc+=scale*acc_q+bias*acc_sum;
            // WHY: the identity was right; now one accumulator per row, with row k's scale/bias for group g.
            acc[r]+=float(scales[sb_loc])*acc_q+float(biases[sb_loc])*acc_sum;
            // WAS: b_loc+=1;
            // WAS: a_loc+=num_items_per_word      (missing ;)
            // WHY: addresses are computed from n and k each time, so nothing to advance.
        }   // end of the per-row loop
        // WAS: sb_loc+=1                   (missing ;)  -> the group is now g = n/128, per step
    }   // end of the for-n loop
    // WAS: out[m * K + k_out] = bfloat16_t(acc);
    // WHY: each lane holds only ITS slice's partial sum per row. simd_sum adds the 32 lanes' values
    //      (every lane must call it, hence no per-lane return/break anywhere). Lane 0 alone writes;
    //      rows past K (last tile) are skipped.
    for(int r=0;r<outputs_per_simdgroup;r++){
        const float total=simd_sum(acc[r]);
        if(lane==0 && k_out+r<K){
            out[m*K+k_out+r]=bfloat16_t(total);
        }
    }
}
// Week 2, Day 4:
//   quantized_matmul_simdgroup_w4a16_g128
// Week 3, Day 4:
//   quantized_embedding_w4a16_g128
//
// The x2/x8 tuning variants in the reference extension are deliberately not
// starter interfaces. Add an experimental variant only while running the
// optional scheduling comparison, then keep the selected course path.
