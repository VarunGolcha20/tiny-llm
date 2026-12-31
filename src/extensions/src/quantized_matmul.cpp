#include <stdexcept>
#include <string>

#include "tiny_llm_ext.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace tiny_llm_ext {

namespace {

[[noreturn]] void checkpoint_todo(const char *function, const char *checkpoint) {
    throw std::runtime_error(std::string(function) + " is a starter stub; implement it in " + checkpoint);
}

}  // namespace

// Week 2, Day 2. Later days extend the dispatch policy behind this API.
mx::array quantized_matmul(const mx::array &scales, const mx::array &biases, int group_size, int bits, const mx::array &a, const mx::array &b, bool transpose_b,
                           bool use_simdgroup, bool use_split_k, mx::StreamOrDevice s) {
    if (group_size != 128) throw std::invalid_argument("quantized_matmul: group_size must be 128");
    if (bits != 4) throw std::invalid_argument("quantized_matmul: bits must be 4");
    if (scales.dtype() != biases.dtype() || scales.dtype() != a.dtype())
        throw std::invalid_argument("quantized_matmul: scales, biases and a must share one dtype");
    if (b.dtype() != mx::uint32) throw std::invalid_argument("quantized_matmul: b must be packed uint32 words");
    if (a.ndim() != 2) throw std::invalid_argument("quantized_matmul: a must be 2-D (M, N)");
    if (b.ndim() != 2) throw std::invalid_argument("quantized_matmul: b must be 2-D (K, N / 8)");
    mx::Shape out_shape;
    if(transpose_b){
        out_shape={a.shape(0),b.shape(0)};   // (M, K): b is stored (out=K, in/8), like linear's weights
    }
    else{
        throw std::invalid_argument("quantized_matmul: only transpose_b=true is supported (weights stored (out, in/8))");
    }
    if (a.shape(1) != b.shape(1) * (32 / bits))
        throw std::invalid_argument("quantized_matmul: a's last dim must equal b's packed width * (32 / bits)");
    if (scales.shape() != biases.shape()) throw std::invalid_argument("quantized_matmul: scales and biases must have the same shape");
    if (scales.ndim() != 2 || scales.shape(0) != b.shape(0) || scales.shape(1) != a.shape(1) / group_size)
        throw std::invalid_argument("quantized_matmul: scales must be (K, N / group_size)");
    return mx::array(out_shape,a.dtype(),std::make_shared<QuantizedMatmul>(mx::to_stream(s), use_simdgroup, use_split_k),{scales, biases, a, b});
    //checkpoint_todo("quantized_matmul", "Week 2, Day 2");
}

void QuantizedMatmul::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Can only be run on gpu");
    //checkpoint_todo("QuantizedMatmul::eval_cpu", "Week 2, Day 2");
}

void QuantizedMatmul::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
#ifdef _METAL_
    // Inputs, in the order quantized_matmul() passed them: {scales, biases, a, b}
    auto &scales = inputs[0];
    auto &biases = inputs[1];
    auto &a = inputs[2];
    auto &b = inputs[3];
    auto &out = outputs[0];

    // Metal receives raw buffers, not strides: every input must be laid out row by row.
    for (auto *arr : {&scales, &biases, &a, &b}) {
        if (!arr->flags().row_contiguous) throw std::runtime_error("quantized_matmul: inputs must be row-contiguous");
    }
    // The vanilla kernel reads bfloat16_t buffers.
    if (a.dtype() != mx::bfloat16) throw std::runtime_error("quantized_matmul: the GPU kernel supports bfloat16 only");

    // Sizes: a is (M, N), packed b is (K, N/8), out is (M, K)
    int M = a.shape(0);
    int N = a.shape(1);
    int K = b.shape(0);

    auto &s = stream();
    auto &d = mx::metal::device(s.device);

    // Allocate the output buffer
    out.set_data(mx::allocator::malloc(out.nbytes()));

    // Day 3: small row counts (decode) go to the SIMD-group matvec when the binding asks for it.
    const bool use_matvec = use_simdgroup_ && M <= 8;

    // Kernel from quantized_matmul.metal
    auto library = d.get_library("tiny_llm_ext");
    // OLD: auto kernel = d.get_kernel("quantized_matmul_vanilla_w4a16_g128", library);
    // Both kernels take the same buffers 0-7, so the bindings below are shared; only the grid differs.
    auto kernel = d.get_kernel(use_matvec ? "quantized_matvec_x4_fast_w4a16_g128" : "quantized_matmul_vanilla_w4a16_g128",
                               library);

    auto &compute_encoder = mx::metal::get_command_encoder(s);
    compute_encoder.set_compute_pipeline_state(kernel);

    // Buffer indices match the kernel signature
    compute_encoder.set_input_array(scales, 0);
    compute_encoder.set_input_array(biases, 1);
    compute_encoder.set_input_array(a, 2);
    compute_encoder.set_input_array(b, 3);
    compute_encoder.set_output_array(out, 4);
    compute_encoder.set_bytes(M, 5);
    compute_encoder.set_bytes(N, 6);
    compute_encoder.set_bytes(K, 7);

    // OLD (1-D grid): one threadgroup of up to 1024 threads -> a 1024-output projection ran on ONE core.
    // // One thread per output element
    // size_t nelem = static_cast<size_t>(M) * K;
    // size_t tgp_size = std::min(nelem, kernel->maxTotalThreadsPerThreadgroup());
    // compute_encoder.dispatch_threads(MTL::Size(nelem, 1, 1), MTL::Size(tgp_size, 1, 1));

    // NEW (2-D grid of threadgroups): still one thread per output; x = rows m, y = outputs k.
    // Small threadgroups along K make many threadgroups, so the work spreads over all GPU cores.
    // x is sized from M so that decode (M = 1) does not launch idle row-lanes.
    if (use_matvec) {
        // Day 3 matvec: M x ceil(K/8) threadgroups of 64 threads.
        //   64 threads = 2 SIMD groups of 32 lanes; each SIMD group owns 4 outputs -> 8 outputs per threadgroup.
        //   grid x = row m (group_id.x), grid y = 8-output tile (group_id.y). Lanes split N inside the kernel.
        constexpr int outputs_per_threadgroup = 8;
        constexpr int threads_per_threadgroup = 64;
        compute_encoder.dispatch_threadgroups(
            MTL::Size(M, (K + outputs_per_threadgroup - 1) / outputs_per_threadgroup, 1),
            MTL::Size(threads_per_threadgroup, 1, 1));
    } else {
    const int x_size = std::min(M, 16);                                          // rows per threadgroup
    const int max_tgp = static_cast<int>(kernel->maxTotalThreadsPerThreadgroup());
    const int y_size = std::max(1, std::min(64, max_tgp / x_size));              // outputs per threadgroup
    compute_encoder.dispatch_threadgroups(
        MTL::Size((M + x_size - 1) / x_size, (K + y_size - 1) / y_size, 1),      // threadgroups (rounded up)
        MTL::Size(x_size, y_size, 1));                                           // threads per threadgroup
    }
#else
    throw std::runtime_error("QuantizedMatmul::eval_gpu requires Metal");
#endif
}

// Week 3, Day 4. The earlier Week 2 checkpoints keep the readable row lookup.
mx::array quantized_embedding(const mx::array &, const mx::array &, const mx::array &, const mx::array &, int, int,
                              mx::StreamOrDevice) {
    checkpoint_todo("quantized_embedding", "Week 3, Day 4");
}

void QuantizedEmbedding::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("QuantizedEmbedding::eval_cpu", "Week 3, Day 4");
}

void QuantizedEmbedding::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("QuantizedEmbedding::eval_gpu", "Week 3, Day 4");
}

}  // namespace tiny_llm_ext
