#pragma once

#include "sonic/types.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace sonic::kernels {

// Returns true for GGML K-quant / IQ / Q2_0 / TQ types handled by kernels_ggml_iq.cu
inline bool is_ggml_iq_or_ext_quant(DType dt) {
    switch (dt) {
        case DType::Q2_0:
        case DType::Q2_K:
        case DType::Q3_K:
        case DType::IQ1_S:
        case DType::IQ1_M:
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::IQ3_XXS:
        case DType::IQ3_S:
        case DType::IQ4_NL:
        case DType::IQ4_XS:
        case DType::TQ1_0:
        case DType::TQ2_0:
            return true;
        default:
            return false;
    }
}

// Exact bit-accurate CPU reference dequantization (matching llama.cpp ggml-quants.c!)
// Used for offline GGUF -> .sonic conversion, CPU fallback, and GPU unit test parity.
bool dequantize_ggml_iq_row_cpu(const void* src_row, DType dtype, float* dst_f32, int K);
bool dequantize_ggml_iq_matrix_cpu(const void* src, DType dtype, float* dst_f32, int N, int K);

// GPU dequantization kernels for all 14 extended GGML quant types (Q2_0, Q2_K, Q3_K, IQ1..IQ4, TQ1..TQ2)
bool dequantize_ggml_iq_to_f32_gpu(const void* src, DType dtype, float* dst_f32, int N, int K, cudaStream_t stream);
bool dequantize_ggml_iq_to_f16_gpu(const void* src, DType dtype, void* dst_f16, int N, int K, cudaStream_t stream);

// Direct GPU GEMV (M = 1..8) for all 14 extended GGML quant types (Y[M, N] = X[M, K] @ W^T)
// Avoids allocating gigabytes of dequantized F16 scratch when running raw GGUFs directly.
bool matmul_ggml_iq_f32_gpu(const void* W, DType dtype, const float* X, float* Y,
                            int M, int N, int K, cudaStream_t stream);

} // namespace sonic::kernels
