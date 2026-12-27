#pragma once

#include "sonic/kv_cache.h"
#include "sonic/types.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sonic::kernels {

// Quantized activation block for sm_89 DP4A dot products (40 bytes, 8-byte aligned)
struct alignas(8) BlockQ8_1 {
    float  d;       // scale = absmax / 127.0f
    float  s;       // d * sum(qs[0..31]) for Q4_K min term
    int8_t qs[32];  // 32 int8 activations (8 int32 words)
};
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 must be 40 bytes");

// Super-block (256-elem) quantized activation for high-TFLOP/s sm_89 INT8 TC prefill (288 bytes, 16-byte aligned!)
struct alignas(16) BlockQ8_K {
    float   d;         // scale = absmax / 127.0f across all 256 elements
    int16_t bsums[8];  // sum of qs[32*j .. 32*j+31] for each 32-elem sub-block
    int16_t pad[6];    // align qs to 32-byte boundary (16B-aligned uint4 loads!)
    int8_t  qs[256];   // 256 int8 activations
};
static_assert(sizeof(BlockQ8_K) == 288, "BlockQ8_K must be 288 bytes");

// Workspace passed to GEMM/GEMV for prefill dequant + cuBLAS Tensor Core path + DP4A Q8_1 scratch
struct MatmulWorkspace {
    cublasHandle_t cublas = nullptr;
    void* f16_weight_scratch = nullptr; // e.g. 64 MiB F16 scratch for tiled dequant
    size_t f16_weight_scratch_bytes = 0;
    void* f16_input_scratch = nullptr;  // e.g. 48 MiB F16 scratch for input conversion
    size_t f16_input_scratch_bytes = 0;
    void* f16_output_scratch = nullptr; // e.g. 24 MiB F16 scratch for 60 TFLOP/s CUBLAS_COMPUTE_16F
    size_t f16_output_scratch_bytes = 0;
    BlockQ8_1* q8_1_scratch = nullptr;  // Scratch buffer for DP4A Q8_1 activations
    size_t q8_1_scratch_blocks = 0;
};

// Quantize F32 activations X[M, K] -> BlockQ8_1[M, K/32]
void quantize_f32_to_q8_1(const float* X, BlockQ8_1* out, int M, int K, cudaStream_t stream);

// Fused RMSNorm -> BlockQ8_1 (optionally also writing F32 output if out_f32 != nullptr)
void rms_norm_to_q8_1(const float* x,
                      const float* weight,
                      float* out_f32,
                      BlockQ8_1* out_q8,
                      int M,
                      int K,
                      float eps,
                      cudaStream_t stream);

// Quantize BF16 weight matrix [N, K] -> FP8_E4M3 [N, K] + per-row float scale [N] (for 2x faster MTP drafter!)
void quantize_bf16_to_fp8_rowwise(const void* src_bf16,
                                  void* dst_fp8,
                                  float* dst_row_scales,
                                  int N,
                                  int K,
                                  cudaStream_t stream);

// Fast 1-load-per-lane M=1 FP8_E4M3 x F32 row-scaled GEMV (2 rows/warp -> 2x faster MTP 262k LM head!)
void matmul_fp8_rowwise_m1(const void* W_fp8,
                           const float* W_row_scales,
                           const float* X,
                           float* Y,
                           int N,
                           int K,
                           cudaStream_t stream);

// DP4A quantized matmul using pre-quantized Q8_1 activations (M = 1..8, single weight read for all M!)
void matmul_q8_1(const void* W,
                 DType w_dtype,
                 const BlockQ8_1* X_q8,
                 float* Y,
                 int M,
                 int N,
                 int K,
                 cudaStream_t stream);

// Vectorized F32 <-> F16 conversions and fused F16 GeGLU for zero-roundtrip Tensor Core prefill
void cast_f32_to_f16(const float* src, void* dst_f16, int64_t n, cudaStream_t stream);
void cast_f16_to_f32(const void* src_f16, float* dst, int64_t n, cudaStream_t stream);
void geglu_f16(const void* gate_f16, const void* up_f16, void* out_f16, int64_t n, cudaStream_t stream);

// Tensor Core GEMM taking pre-converted F16 input X_f16[M, K] and optionally writing F16 output directly
// (avoids redundant F32<->F16 conversions across Q/K/V and Gate/Up/GeGLU/Down in prefill!)
void matmul_f16_prefill(const void* W,
                        DType w_dtype,
                        const void* X_f16,
                        void* Y_out,
                        bool y_is_f16,
                        int M,
                        int N,
                        int K,
                        const MatmulWorkspace& ws,
                        cudaStream_t stream);

// Fused FFN Gate + Up + GeGLU (Q4_K weights x Q8_1 activations) in a single kernel pass!
void matmul_gate_up_geglu_q4_k_q8_1(const void* W_gate,
                                    const void* W_up,
                                    const BlockQ8_1* X_q8,
                                    float* Y,
                                    int M,
                                    int N,
                                    int K,
                                    cudaStream_t stream);

// ============================================================================
// GPU-Native sm_89 Repacked Q4_K / Q6_K (Marlin / Tensor Core MMA Layout)
// Zero global FP16 weight dequantization! Uses 242 TOPS INT8 TC (Q4_K) & 121 TFLOPS FP16 TC (Q6_K)!
// Requires N % 16 == 0, K % 256 == 0 (satisfied by 100% of Gemma 4 matrices).
// ============================================================================
size_t repacked_q4_k_bytes(int N, int K);
size_t repacked_q6_k_bytes(int N, int K);

void repack_q4_k(const void* src_q4k, void* dst_repacked, int N, int K, cudaStream_t stream,
                 float* d_fp8_scale_out = nullptr);
void repack_q6_k(const void* src_q6k, void* dst_repacked, int N, int K, cudaStream_t stream,
                 float* d_fp8_scale_out = nullptr);

void get_rows_repacked_q6_k(const void* repacked_table,
                            const int32_t* d_ids,
                            float* out,
                            int n_rows,
                            int N,
                            int K,
                            float scale,
                            cudaStream_t stream);

void dequant_repacked_q6_k_to_f16(const void* W_repacked, void* dst_f16, int N, int K, cudaStream_t stream);

// sm_89 Native FP8 E4M3 Tensor Core Prefill (123 TFLOPS dense via cublasLtMatmul + dynamic per-tensor scaling!)
void dequant_repacked_q4_k_to_fp8(const void* W_repacked, void* dst_fp8, const float* d_w_scale,
                                  int N, int K, cudaStream_t stream);
void dequant_repacked_q6_k_to_fp8(const void* W_repacked, void* dst_fp8, const float* d_w_scale,
                                  int N, int K, cudaStream_t stream);
void quantize_bf16_to_fp8_tensor(const void* src_bf16, void* dst_fp8, float* d_scale_out,
                                 int64_t n, cudaStream_t stream);
void quantize_f32_to_fp8_tensor(const float* src_f32, void* dst_fp8, float* d_scale_out,
                                int64_t n, cudaStream_t stream);
void quantize_f16_to_fp8_tensor(const void* src_f16, void* dst_fp8, float* d_scale_out,
                                int64_t n, cudaStream_t stream);
void rms_norm_to_fp8_tensor(const float* x, const float* weight, void* dst_fp8,
                            float* d_scale_out, void* f16_tmp,
                            int M, int K, float eps, cudaStream_t stream);
void geglu_f16_to_fp8_tensor(void* gate_f16, const void* up_f16, void* dst_fp8,
                             float* d_scale_out, int64_t n, cudaStream_t stream);
void gelu_mul_f32_to_fp8_tensor(float* x_inout, const float* mul_src, void* dst_fp8,
                                float* d_scale_out, int64_t n, cudaStream_t stream);
void matmul_fp8_cublaslt(const void* W_fp8, const float* d_w_scale,
                         const void* X_fp8, const float* d_x_scale,
                         void* Y_out, bool y_is_f16,
                         int M, int N, int K,
                         void* workspace, size_t ws_bytes,
                         cudaStream_t stream);

// Single-launch wave-saturating Q+K(+V) GEMV for M=1 (eliminates wave quantization & 36 launches!)
// Fused M=2..32 small-M TC kernels (Q+K(+V), Gate+Up+GeGLU->direct Q8_1/F16, PLE 4-in-1, BF16 TC)
void matmul_repacked_q4_k_qkv_tc_small_m(const void* Wq_repacked, int Nq, float* Yq,
                                         const void* Wk_repacked, int Nk, float* Yk,
                                         const void* Wv_repacked, int Nv, float* Yv,
                                         const BlockQ8_1* X_q8, int M, int K, cudaStream_t stream);

void matmul_repacked_q4_k_gate_up_geglu_direct_small_m(const void* W_gate_repacked,
                                                       const void* W_up_repacked,
                                                       const BlockQ8_1* X_q8,
                                                       void* Y_f16_out,
                                                       BlockQ8_1* Y_q8_out,
                                                       int M, int N, int K,
                                                       cudaStream_t stream);

void ple_gate_gelu_mul_small_m(const void* W_ple_gate_repacked,
                               const BlockQ8_1* X_q8,
                               const float* ple_il,
                               void* Y_f16_out,
                               BlockQ8_1* Y_q8_out,
                               int M, int N, int K,
                               cudaStream_t stream);

void matmul_bf16_tc(cublasHandle_t cublas,
                    const void* W_bf16,
                    const float* X_f32,
                    void* x_bf16_scratch,
                    float* Y_f32,
                    int M, int N, int K,
                    cudaStream_t stream);

void cast_bf16_to_f16(const void* src_bf16, void* dst_f16, int64_t n, cudaStream_t stream);
void matmul_f16_tc_f32out(cublasHandle_t cublas,
                          const void* W_f16,
                          const float* X_f32,
                          void* x_f16_scratch,
                          float* Y_f32,
                          int M, int N, int K,
                          cudaStream_t stream);

void matmul_repacked_q4_k_qkv_m1(const void* Wq_repacked, int Nq, float* Yq,
                                 const void* Wk_repacked, int Nk, float* Yk,
                                 const void* Wv_repacked, int Nv, float* Yv,
                                 const BlockQ8_1* X_q8, int K, cudaStream_t stream);

// Single-launch fused M=1 PLE: quantize_x -> ple_inp_gate + gelu_tanh + mul(ple_il) -> BlockQ8_1!
void ple_gate_gelu_mul_to_q8_1_m1(const void* W_ple_gate_repacked,
                                  const float* x_f32,
                                  const float* ple_il,
                                  BlockQ8_1* out_q8,
                                  int N, int K,
                                  cudaStream_t stream);

// Optional --lm-head-q4 helpers (repacked Q6_K -> group-32 INT4 DP4A, 31.5% smaller & ~1.6x faster LM head!)
void quantize_repacked_q6_k_to_q4_g32(const void* W_repacked, void* dst_qs, void* dst_scales_f16,
                                      int N, int K, cudaStream_t stream);
void matmul_q4_g32_q8_1_m1_softcap(const void* W_qs, const void* W_scales_f16,
                                   const BlockQ8_1* X_q8, float* Y,
                                   int N, int K, float softcap, cudaStream_t stream);

// Ultra-fast L2-pinned Assistant MTP kernels (FP8 row-wise GEMV for any K%16==0 + Fused INT4 Top-2 LM Head!)
void matmul_fp8_rowwise_m1_anyk(const void* W_fp8, const float* W_scales,
                                const float* X, float* Y,
                                int N, int K, cudaStream_t stream);
void matmul_fp8_rowwise_concat2_m1(const void* W_fp8, const float* W_scales,
                                   const float* X0, const float* X1, float* Y,
                                   int N, int K_half, cudaStream_t stream);
void matmul_fp8_rowwise_rmsnorm256_m1(const void* W_fp8, const float* W_scales,
                                      const float* X, const float* norm_w, float eps,
                                      float* Y, int N, cudaStream_t stream);
void matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_m1(const void* W_gate_fp8, const float* S_gate,
                                                    const void* W_up_fp8, const float* S_up,
                                                    const float* X, const float* norm_w, float eps,
                                                    float* Y, int N, cudaStream_t stream);
void matmul_fp8_rowwise_gate_up_geglu_m1(const void* W_gate_fp8, const float* S_gate,
                                         const void* W_up_fp8, const float* S_up,
                                         const float* X, float* Y,
                                         int N, int K, cudaStream_t stream);
void quantize_bf16_to_q4_g32(const void* src_bf16, void* dst_qs, void* dst_scales_f16,
                             int N, int K, cudaStream_t stream);
void matmul_q4_g32_lm_top2_m1(const void* W_qs, const void* W_scales_f16,
                              const float* X_f32, int N, int K,
                              void* d_scratch,
                              int32_t* d_top1_a, int32_t* d_top1_b,
                              int32_t* d_top2_out, float* d_margin_out,
                              cudaStream_t stream);
void matmul_fp8_lm_top2_m1(const void* W_fp8, const float* W_scales,
                           const float* X_f32, int N, int K,
                           void* d_scratch,
                           int32_t* d_top1_a, int32_t* d_top1_b,
                           int32_t* d_top2_out, float* d_margin_out,
                           cudaStream_t stream);

// Batched B-wide (B <= 8) L2-pinned Assistant Branch Expansion kernels (1 weight read for ALL B branches!)
void matmul_fp8_rowwise_batched_anyk(const void* W_fp8, const float* W_scales,
                                     const float* X, float* Y,
                                     int B, int N, int K, cudaStream_t stream);
void matmul_fp8_rowwise_gate_up_geglu_batched(const void* W_gate_fp8, const float* S_gate,
                                              const void* W_up_fp8, const float* S_up,
                                              const float* X, float* Y,
                                              int B, int N, int K, cudaStream_t stream);
void matmul_q4_g32_lm_top1_batched(const void* W_qs, const void* W_scales_f16,
                                   const float* X_f32, int B, int N, int K,
                                   void* d_scratch,
                                   int32_t* d_out_a, int32_t* d_out_b,
                                   cudaStream_t stream);

void matmul_repacked_q4_k_q8_1(const void* W_repacked,
                               const BlockQ8_1* X_q8,
                               void* Y_out,
                               bool y_is_f16,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream);

// Super-block Q8_K quantization & 123 TOPS sm_89 INT8 Tensor Core Prefill GEMM!
void quantize_f32_to_q8_k(const float* X, BlockQ8_K* out, int M, int K, cudaStream_t stream);
void quantize_f16_to_q8_k(const void* X_f16, BlockQ8_K* out, int M, int K, cudaStream_t stream);
void rms_norm_to_q8_k(const float* x, const float* weight, BlockQ8_K* out_q8k, int M, int K, float eps, cudaStream_t stream);

void matmul_repacked_q4_k_q8_k(const void* W_repacked,
                               const BlockQ8_K* X_q8k,
                               void* Y_out,
                               bool y_is_f16,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream);

// Dequant RepackedQ4K / Q4_K / Q6_K -> FP8_E4M3 + cublasLt FP8xFP8 Tensor Core (123 TFLOPS dense!)
void dequant_q4_k_to_fp8_per_tensor(const void* src_q4k, void* dst_fp8, float* d_scale, int N, int K, cudaStream_t stream);
void matmul_fp8_cublaslt_bench(const void* W_fp8, const void* X_fp8, void* Y_f16,
                               int M, int N, int K, void* workspace, size_t ws_bytes, cudaStream_t stream);

void matmul_repacked_q4_k_gate_up_geglu_q8_1(const void* W_gate_repacked,
                                             const void* W_up_repacked,
                                             const BlockQ8_1* X_q8,
                                             float* Y_f32,
                                             BlockQ8_1* Y_q8,
                                             int M,
                                             int N,
                                             int K,
                                             cudaStream_t stream);

void matmul_repacked_q6_k_q8_1_m1(const void* W_repacked,
                                  const BlockQ8_1* X_q8,
                                  float* Y,
                                  int N,
                                  int K,
                                  float softcap,
                                  cudaStream_t stream);

// Fused Zero-Logits-Write Greedy Argmax LM Head (100% lossless since softcap is strictly monotone!):
// Eliminates 1-33.6 MB logits write/read, tanhf softcap, and separate argmax passes!
void matmul_repacked_q6_k_q8_1_m1_argmax(const void* W_repacked,
                                         const BlockQ8_1* X_q8,
                                         int32_t* d_out_id,
                                         void* d_scratch,
                                         int N,
                                         int K,
                                         cudaStream_t stream);

void matmul_q4_g32_q8_1_m1_argmax(const void* W_qs,
                                  const void* W_scales_f16,
                                  const BlockQ8_1* X_q8,
                                  int32_t* d_out_id,
                                  void* d_scratch,
                                  int N,
                                  int K,
                                  cudaStream_t stream);

void matmul_repacked_q6_k_f16_argmax(const void* W_repacked,
                                     const void* X_f16,
                                     int32_t* d_out_ids,
                                     void* d_scratch,
                                     int M,
                                     int N,
                                     int K,
                                     cudaStream_t stream);

void matmul_repacked_q6_k_f16(const void* W_repacked,
                              const void* X_f16,
                              void* Y_out,
                              bool y_is_f16,
                              int M,
                              int N,
                              int K,
                              float softcap,
                              cudaStream_t stream);

// Y[M, N] = X[M, K] @ W^T, where W has GGML shape [K, N] (N rows of K elements) in `w_dtype`.
// Automatically uses warp-specialized vectorized GEMV for M <= 8 and tiled F16 dequant + cuBLAS
// Tensor Core GEMM for M > 8 (prefill).
void matmul(const void* W,
            DType w_dtype,
            const float* X,
            float* Y,
            int M,
            int N,
            int K,
            const MatmulWorkspace& ws,
            cudaStream_t stream);

// Dequantize a quantized weight matrix [N rows x K cols] to F16 or F32 (also exposed for unit tests)
void dequantize_to_f32(const void* src, DType dtype, float* dst, int N, int K, cudaStream_t stream);
void dequantize_to_f16(const void* src, DType dtype, void* dst_f16, int N, int K, cudaStream_t stream);

// Gather `n_rows` rows by GPU token IDs from a GPU-resident table `[K, n_vocab]` -> `out[n_rows, K]` (F32)
// Optionally multiplies every output element by `scale`.
void get_rows_f32(const void* table,
                  DType dtype,
                  const int32_t* d_ids,
                  float* out,
                  int n_rows,
                  int K,
                  float scale,
                  cudaStream_t stream);

// Dequantize already-gathered contiguous raw rows `[n_rows, K]` -> `out[n_rows, K]` (F32) with optional scale
void dequant_rows_f32(const void* raw_rows,
                      DType dtype,
                      float* out,
                      int n_rows,
                      int K,
                      float scale,
                      cudaStream_t stream);

// RMSNorm: out[row, i] = (x[row, i] / sqrt(mean(x^2) + eps)) * (weight ? weight[i] * weight_scale : weight_scale)
void rms_norm(const float* x,
              const float* weight, // nullptr for parameter-free RMSNorm (e.g. Gemma 4 V-norm)
              float* out,
              int n_rows,
              int dim,
              float eps,
              float weight_scale,
              cudaStream_t stream);

// Fused RMSNorm -> F16 output (eliminates intermediate F32 write/read during Tensor Core prefill!)
void rms_norm_to_f16(const float* x,
                     const float* weight,
                     void* out_f16,
                     int n_rows,
                     int dim,
                     float eps,
                     cudaStream_t stream);

// Fused Post-Norm + Residual Add (+ optional layer_output_scale multiply on final residual):
// residual[row, i] = (residual[row, i] + rms_norm(x, weight)[row, i]) * (d_out_scale ? *d_out_scale : 1.0f)
void rms_norm_residual_add(const float* x,
                           const float* weight,
                           float* residual_inout,
                           const float* d_out_scale,
                           int n_rows,
                           int dim,
                           float eps,
                           cudaStream_t stream);

// Same as rms_norm_residual_add, reading F16 input directly (zero F16->F32 cast in FP8 prefill!)
void rms_norm_residual_add_f16_in(const void* x_f16,
                                  const float* weight,
                                  float* residual_inout,
                                  const float* d_out_scale,
                                  int n_rows,
                                  int dim,
                                  float eps,
                                  cudaStream_t stream);

// Fused per-head RMSNorm + NeoX RoPE in-place (eliminates 66 launches + global roundtrip per decode step!)
void rms_norm_rope_inplace(float* x,
                           const float* norm_weight,
                           const int32_t* d_positions,
                           const float* rope_freqs,
                           int n_tokens,
                           int n_heads,
                           int head_dim,
                           int rope_dim,
                           float eps,
                           float freq_base,
                           cudaStream_t stream);

// LayerNorm with mean subtraction (used by Gemma 4 audio Conv2D subsampling)
void layer_norm(const float* x,
                const float* weight,
                const float* bias,
                float* out,
                int n_rows,
                int dim,
                float eps,
                cudaStream_t stream);

// Residual add: out[i] = a[i] + b[i] (supports in-place out == a)
void add_f32(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream);

// Residual add with scalar: out[i] = a[i] + scale * b[i]
void add_scaled_f32(const float* a, const float* b, float* out, float scale, int64_t n, cudaStream_t stream);

// Elementwise multiply by scalar: out[i] = x[i] * scale (supports device scalar pointer if d_scale != nullptr)
void scale_f32(const float* x, float* out, float scale, const float* d_scale, int64_t n, cudaStream_t stream);

// Elementwise multiply: out[i] = a[i] * b[i]
void mul_f32(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream);

// Elementwise clamp: out[i] = min(max(x[i], lo), hi)
void clamp_f32(const float* x, float* out, float lo, float hi, int64_t n, cudaStream_t stream);

// GeGLU: out[i] = gelu_tanh(gate[i]) * up[i]
void geglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream);

// SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream);

// Standalone GeLU (tanh approximation), fused GeLU*mul, and SiLU
void gelu_tanh_f32(const float* x, float* out, int64_t n, cudaStream_t stream);
void gelu_mul_f32(float* x_inout, const float* mul_src, int64_t n, cudaStream_t stream);
void silu_f32(const float* x, float* out, int64_t n, cudaStream_t stream);

// Final logit softcapping: out[i] = cap * tanhf(x[i] / cap)
void softcap_f32(float* x, float cap, int64_t n, cudaStream_t stream);

// NeoX half-split RoPE (in-place on `[n_tokens, n_heads, head_dim]`)
// Supports:
// - `d_pos`: device array of `n_tokens` integer positions (CUDA Graph compatible!)
// - `rope_freqs`: optional device array of `rope_dim/2` frequency divisors (Gemma 4 proportional RoPE)
// - `neox`: true for NeoX half-split `(i, i + rope_dim/2)`, false for interleaved `(2i, 2i+1)`
// - `dim_offset`: starting channel offset inside `head_dim` (for 2D Vision RoPE second half)
void rope_inplace(float* x,
                  const int32_t* d_pos,
                  const float* rope_freqs,
                  int n_tokens,
                  int n_heads,
                  int head_dim,
                  int rope_dim,
                  float freq_base,
                  bool neox,
                  int dim_offset,
                  cudaStream_t stream);

// Gemma 4 PLE combine:
// `ple_proj` is `[n_tokens, n_layers, d_ple]` after RMSNorm * (proj_norm / sqrt(2))
// `ple_tok` is `[n_tokens, n_layers, d_ple]` (already scaled by sqrt(d_ple)/sqrt(2))
// Produces `ple_out[layer, tok, d]` = `ple_proj[tok, layer, d] + ple_tok[tok, layer, d]`
void ple_combine_and_transpose(const float* ple_proj,
                               const float* ple_tok,
                               float* ple_out,
                               int n_tokens,
                               int n_layers,
                               int d_ple,
                               cudaStream_t stream);

// Concat two vectors per row: dst[row, 0..d1) = a[row], dst[row, d1..d1+d2) = b[row]
void concat_last_dim(const float* a, int d1,
                     const float* b, int d2,
                     float* dst, int n_rows,
                     cudaStream_t stream);

// FlashAttention Prefill (n_tokens >= 1, causal + optional SWA window, GQA, paged F16/FP8/Q8 KV)
// Optional `ws`: when provided and n_tokens >= 32 on F16 KV, accelerates Q@K^T and P@V with cuBLAS Tensor Cores!
// Optional `d_start_pos`: when non-null, reads start_pos from GPU memory (CUDA Graph compatible!).
void flash_attention_prefill(const float* Q,        // [n_tokens, n_q_heads, head_dim]
                             const PagedKVCache& kv,
                             int layer,
                             float* O,              // [n_tokens, n_q_heads, head_dim]
                             int start_pos,
                             int n_tokens,
                             int n_q_heads,
                             float attn_scale,
                             cudaStream_t stream,
                             const MatmulWorkspace* ws = nullptr,
                             const int32_t* d_start_pos = nullptr,
                             const uint32_t* d_tree_mask = nullptr);

// Split-KV FlashDecoding for single-token decode (CUDA Graph compatible — reads *d_seq_len on GPU!)
// `split_scratch`: device float buffer of size >= n_q_heads * 8 * (head_dim + 2)
void flash_decoding_step(const float* Q,            // [1, n_q_heads, head_dim]
                         const PagedKVCache& kv,
                         int layer,
                         float* O,                  // [1, n_q_heads, head_dim]
                         float* split_scratch,
                         const int32_t* d_seq_len,  // Total KV length including current token
                         int n_q_heads,
                         float attn_scale,
                         cudaStream_t stream);

// Batched multi-sequence Paged FlashDecoding (B = 1..16 independent sequences, CUDA Graph compatible!)
void flash_decoding_batched(const float* Q,         // [B, n_q_heads, head_dim]
                            const PagedKVCache& kv,
                            int layer,
                            float* O,               // [B, n_q_heads, head_dim]
                            const int32_t* d_kv_starts,
                            const int32_t* d_kv_lens,
                            int batch_size,
                            int n_q_heads,
                            float attn_scale,
                            cudaStream_t stream);

// GPU Sampling (Greedy argmax or GPU-native Temperature + Top-K + Top-P + Min-P + Repeat/Presence/Frequency Penalties)
using SampleParams = sonic::SamplingParams;

int32_t sample_token_gpu(const float* d_logits,
                         int vocab_size,
                         const SampleParams& params,
                         const std::vector<int32_t>& recent_tokens,
                         void* d_scratch,
                         size_t scratch_bytes,
                         cudaStream_t stream);

// Zero-sync GPU greedy argmax for M logit rows -> writes M token IDs to `d_out_ids` on GPU
void argmax_batch_gpu(const float* d_logits,
                      int M,
                      int vocab_size,
                      int32_t* d_out_ids,
                      void* d_scratch,
                      cudaStream_t stream);

// Zero-sync single-row GPU argmax writing result into both `d_out_a` and optional `d_out_b`
void argmax_single_to_gpu(const float* d_logits,
                          int vocab_size,
                          void* d_scratch,
                          int32_t* d_out_a,
                          int32_t* d_out_b,
                          cudaStream_t stream);

// Increment a GPU int32 scalar by 1 (for CUDA Graph recurrent loops)
void increment_i32_gpu(int32_t* d_val, cudaStream_t stream);

// MoE Top-K softmax router (for DeepSeek / Qwen MoE / Gemma 4 MoE)
void moe_topk_softmax(const float* router_logits, // [n_tokens, n_experts]
                      int32_t* topk_indices,      // [n_tokens, top_k]
                      float* topk_weights,        // [n_tokens, topk]
                      int n_tokens,
                      int n_experts,
                      int top_k,
                      bool norm_weights,
                      cudaStream_t stream);

// ============================================================================
// High-Throughput sm_89 INT8 TC (121 TOPS) & Coalesced uint4 Prefill Kernels
// ============================================================================
void register_int8_row_scales(const void* w_gpu_ptr, const float* d_row_scales);
const float* lookup_int8_row_scales(const void* w_gpu_ptr);

void compute_repacked_q4_k_row_scales(const void* W_repacked, float* dst_row_scales,
                                      int N, int K, cudaStream_t stream);
void compute_repacked_q6_k_row_scales(const void* W_repacked, float* dst_row_scales,
                                      int N, int K, cudaStream_t stream);

void dequant_repacked_q4_k_to_int8_rowwise(const void* W_repacked, void* dst_i8,
                                           const float* d_row_scales,
                                           int N, int K, cudaStream_t stream);
void dequant_repacked_q6_k_to_int8_rowwise(const void* W_repacked, void* dst_i8,
                                           const float* d_row_scales,
                                           int N, int K, cudaStream_t stream);
void dequant_repacked_q4_k_to_fp8_coalesced(const void* W_repacked, void* dst_fp8,
                                            const float* d_w_scale,
                                            int N, int K, cudaStream_t stream);
void dequant_repacked_q6_k_to_fp8_coalesced(const void* W_repacked, void* dst_fp8,
                                            const float* d_w_scale,
                                            int N, int K, cudaStream_t stream);

void quantize_f32_to_int8_rowwise(const float* src_f32, void* dst_i8, float* dst_row_scales,
                                  int M, int M_pad, int K, cudaStream_t stream);
void rms_norm_to_int8_rowwise(const float* x, const float* weight, void* dst_i8,
                              float* dst_row_scales, int M, int M_pad, int K, float eps,
                              cudaStream_t stream);
void quantize_bf16_to_int8_rowwise(const void* src_bf16, void* dst_i8, float* dst_row_scales,
                                   int N, int K, cudaStream_t stream);
void quantize_f16_to_int8_rowwise(const void* src_f16, void* dst_i8, float* dst_row_scales,
                                  int N, int K, cudaStream_t stream);

void dequant_i32_to_f32_rowcol(const int32_t* src_i32, const float* x_row_scales,
                               const float* w_row_scales, float* dst_f32,
                               int M, int N, cudaStream_t stream);
void dequant_i32_rms_norm_rope(const int32_t* src_i32, const float* x_row_scales,
                               const float* w_row_scales, const float* norm_weight,
                               const int32_t* d_pos, const float* rope_freqs,
                               float* dst_f32, int n_tokens, int n_heads,
                               int head_dim, int rope_dim, float eps, float freq_base,
                               bool do_rope, cudaStream_t stream);
void dequant_i32_k_rope_and_v_norm(const int32_t* src_k_i32, const float* x_row_scales,
                                   const float* w_row_scales, const float* k_norm_weight,
                                   const int32_t* d_pos, const float* rope_freqs,
                                   float* dst_k_f32, float* dst_v_f32,
                                   int n_tokens, int n_kv_heads, int head_dim,
                                   int rope_dim, float eps, float freq_base,
                                   cudaStream_t stream);
void dequant_i32_qkv_split_norm_rope(const int32_t* qkv_i32, int qkv_stride,
                                     const float* x_row_scales,
                                     const float* wq_row_scales,
                                     const float* wk_row_scales,
                                     const float* wv_row_scales,
                                     const float* q_norm_weight,
                                     const float* k_norm_weight,
                                     const int32_t* d_pos,
                                     const float* rope_freqs,
                                     float* dst_q, float* dst_k, float* dst_v,
                                     int n_tokens, int n_q_heads, int n_kv_heads,
                                     int head_dim, int rope_dim, float eps, float freq_base,
                                     bool has_v, cudaStream_t stream);
void rms_norm_residual_add_i32_in(const int32_t* x_i32, const float* x_row_scales,
                                  const float* w_row_scales, const float* weight,
                                  float* residual_inout, const float* d_out_scale,
                                  int n_rows, int dim, float eps, cudaStream_t stream);
void geglu_i32_to_int8_rowwise(const int32_t* gate_i32, const int32_t* up_i32,
                               const float* x_row_scales_in,
                               const float* w_gate_scales, const float* w_up_scales,
                               void* dst_i8, float* dst_x_row_scales,
                               int M, int M_pad, int N, cudaStream_t stream);
void gelu_mul_i32_to_int8_rowwise(const int32_t* gate_i32, const float* x_row_scales_in,
                                  const float* w_gate_scales, const float* mul_src,
                                  void* dst_i8, float* dst_x_row_scales,
                                  int M, int M_pad, int D, cudaStream_t stream);

void matmul_int8_cublaslt(const void* W_i8,
                          const void* X_i8,
                          int32_t* Y_i32,
                          int M, int N, int K,
                          void* workspace, size_t ws_bytes,
                          cudaStream_t stream);

void matmul_fp8_cublaslt_tuned(const void* W_fp8, const float* d_w_scale,
                               const void* X_fp8, const float* d_x_scale,
                               void* Y_out, bool y_is_f16,
                               int M, int N, int K,
                               void* workspace, size_t ws_bytes,
                               cudaStream_t stream);

// Single-pass M=33..64 in-register SuperTileQ4K/Q6K TC kernels (zero global weight dequant!)
void matmul_repacked_q4_k_qkv_mid_m(const void* Wq_repacked, int Nq, float* Yq,
                                    const void* Wk_repacked, int Nk, float* Yk,
                                    const void* Wv_repacked, int Nv, float* Yv,
                                    const BlockQ8_1* X_q8, int M, int K, cudaStream_t stream);
void matmul_repacked_q4_k_q8_1_mid_m(const void* W_repacked, const BlockQ8_1* X_q8,
                                     float* Y_f32, int M, int N, int K, cudaStream_t stream);
void matmul_repacked_q4_k_gate_up_geglu_mid_m_f16(const void* W_gate_repacked,
                                                  const void* W_up_repacked,
                                                  const BlockQ8_1* X_q8,
                                                  void* Y_f16_out,
                                                  int M, int N, int K,
                                                  cudaStream_t stream);
void matmul_repacked_q6_k_f16_mid_m(const void* W_repacked, const void* X_f16,
                                    float* Y_f32, int M, int N, int K, cudaStream_t stream);

// Fast L2-sector-coalesced SuperTileQ4K -> F16 dequant (exact FP16 weights for M=32..127 cuBLAS TC!)
void dequant_repacked_q4_k_to_f16(const void* W_repacked, void* dst_f16,
                                  int N, int K, cudaStream_t stream);

// ============================================================================
// Decode v3: Mega-Fused Residual/Norm/QKV, 4x GQA Single-Launch FlashDecoding,
// Smem-Staged Small-M TC & Continuous Batched High-B (B=32..128) Kernels
// ============================================================================

// Mega-fused Post-Norm + Residual Add (+ optional out_scale) + optional Next RMSNorm -> BlockQ8_1
void rms_norm_residual_add_to_q8_1(const float* x,
                                   const float* post_norm_w,
                                   float* residual_inout,
                                   const float* d_out_scale,
                                   const float* next_norm_w,
                                   float* out_next_f32,
                                   BlockQ8_1* out_q8,
                                   int M, int K, float eps,
                                   bool do_next_norm,
                                   cudaStream_t stream);

// Mega-fused Q RMSNorm+RoPE + K RMSNorm+RoPE + V RMSNorm + Direct Paged KV Append (M = 1..128)
void qkv_norm_rope_append_kv(float* d_q,
                             const float* d_k,
                             const float* d_v,
                             const float* q_norm_w,
                             const float* k_norm_w,
                             const int32_t* d_positions,
                             const float* rope_freqs,
                             PagedKVCache& kv,
                             int layer,
                             const int32_t* d_kv_base_pos,
                             const int32_t* d_kv_slots,
                             int M, int n_q_heads, int head_dim, int rope_dim,
                             float eps, float freq_base,
                             cudaStream_t stream);

// 4x GQA-Grouped Single-Launch FlashDecoding for M=1 (with optional direct BlockQ8_1 output!)
bool flash_decoding_gqa_m1(const float* Q,
                           const PagedKVCache& kv,
                           int layer,
                           float* O_f32,
                           BlockQ8_1* O_q8,
                           float* split_scratch,
                           int32_t* d_counters,
                           const int32_t* d_seq_len,
                           int n_q_heads,
                           float attn_scale,
                           cudaStream_t stream);

// 4x GQA-Grouped Batched FlashDecoding for B = 2..128 (with optional direct BlockQ8_1 / F16 output!)
bool flash_decoding_gqa_batched(const float* Q,
                                const PagedKVCache& kv,
                                int layer,
                                float* O_f32,
                                BlockQ8_1* O_q8,
                                void* O_f16,
                                const int32_t* d_kv_starts,
                                const int32_t* d_kv_lens,
                                int batch_size,
                                int n_q_heads,
                                float attn_scale,
                                cudaStream_t stream);

// 4x GQA-Grouped Tree/Linear Verify Attention for M = 2..32 (with optional direct BlockQ8_1 / F16 output!)
// When `split_scratch` (>= M * n_q_heads * 24 * (head_dim + 2) floats) and `d_counters` (>= 16 ints) are provided,
// uses Fused Shared-KV Multi-Query Tensor Core Split-KV FlashDecoding (reads 128K KV ONCE for all 16*4=64 queries!).
bool flash_attention_verify_gqa(const float* Q,
                                const PagedKVCache& kv,
                                int layer,
                                float* O_f32,
                                BlockQ8_1* O_q8,
                                void* O_f16,
                                const int32_t* d_start_pos,
                                const uint32_t* d_tree_mask,
                                int n_tokens,
                                int n_q_heads,
                                float attn_scale,
                                cudaStream_t stream,
                                float* split_scratch = nullptr,
                                int32_t* d_counters = nullptr);

// Shared-KV Global FlashDecoding for MTP Drafter (B=1 zero-IDIV Marlin Q4_0 & B=2..8 Shared-KV Tensor Core!)
// Reads 128K Global KV ONCE across all B branches (up to 8x less GDDR6 traffic on branch expansion!).
bool flash_decoding_mtp_shared_kv_v3(const float* Q,
                                     const PagedKVCache& kv,
                                     int layer,
                                     float* O,
                                     float* split_scratch,
                                     uint32_t* d_sem,
                                     const int32_t* d_seq_len,
                                     int B,
                                     float attn_scale,
                                     cudaStream_t stream);

// Fused PLE proj RMSNorm + Add(ple_tok) + Transpose [M, L, d_ple] -> [L, M, d_ple]
void ple_norm_combine_transpose(const float* ple_proj,
                                const float* norm_w,
                                const float* ple_tok,
                                float* ple_out,
                                int M, int n_layers, int d_ple,
                                float eps, float weight_scale,
                                cudaStream_t stream);

// Smem-cached M=1 RepackedQ4K & Pre-Packed RepackedQ6K GEMV + Argmax LM Head
void matmul_repacked_q4_k_m1_v3(const void* W_repacked,
                                const BlockQ8_1* X_q8,
                                float* Y_f32,
                                int N, int K,
                                cudaStream_t stream);

void matmul_repacked_q6_k_m1_v3(const void* W_repacked,
                                const BlockQ8_1* X_q8,
                                float* Y_f32,
                                int N, int K,
                                float softcap,
                                cudaStream_t stream);

void matmul_repacked_q4_k_gate_up_geglu_m1_v3(const void* W_gate_repacked,
                                              const void* W_up_repacked,
                                              const BlockQ8_1* X_q8,
                                              float* Y_f32,
                                              BlockQ8_1* Y_q8,
                                              int N, int K,
                                              cudaStream_t stream);

void matmul_repacked_q4_k_gate_up_swiglu_m1_v3(const void* W_gate_repacked,
                                               const void* W_up_repacked,
                                               const BlockQ8_1* X_q8,
                                               float* Y_f32,
                                               BlockQ8_1* Y_q8,
                                               int N, int K,
                                               cudaStream_t stream);

void matmul_repacked_q4_k_qkv_m1_v3(const void* Wq_repacked, int Nq, float* Yq,
                                    const void* Wk_repacked, int Nk, float* Yk,
                                    const void* Wv_repacked, int Nv, float* Yv,
                                    const BlockQ8_1* X_q8, int K, cudaStream_t stream);

void ple_gate_gelu_mul_from_q8_1_m1_v3(const void* W_ple_gate_repacked,
                                       const BlockQ8_1* X_q8,
                                       const float* ple_il,
                                       BlockQ8_1* out_q8,
                                       int N, int K,
                                       cudaStream_t stream);

void matmul_repacked_q6_k_q8_1_m1_argmax_v3(const void* W_repacked,
                                            const BlockQ8_1* X_q8,
                                            int32_t* d_out_id,
                                            void* d_scratch,
                                            int N, int K,
                                            cudaStream_t stream);

// Smem-staged RepackedQ4K & RepackedQ6K TC Kernels scaling M = 2..128 (Single Weight Read!)
void matmul_repacked_q4_k_tc_v3(const void* W_repacked,
                                const BlockQ8_1* X_q8,
                                float* Y_f32,
                                int M, int N, int K,
                                cudaStream_t stream);

void matmul_repacked_q4_k_qkv_tc_v3(const void* Wq_repacked, int Nq, float* Yq,
                                    const void* Wk_repacked, int Nk, float* Yk,
                                    const void* Wv_repacked, int Nv, float* Yv,
                                    const BlockQ8_1* X_q8, int M, int K,
                                    cudaStream_t stream);

void matmul_repacked_q4_k_gate_up_geglu_direct_v3(const void* W_gate_repacked,
                                                  const void* W_up_repacked,
                                                  const BlockQ8_1* X_q8,
                                                  float* Y_f32_out,
                                                  void* Y_f16_out,
                                                  BlockQ8_1* Y_q8_out,
                                                  int M, int N, int K,
                                                  cudaStream_t stream);

void ple_gate_gelu_mul_small_m_v3(const void* W_ple_gate_repacked,
                                  const BlockQ8_1* X_q8,
                                  const float* ple_il,
                                  void* Y_f16_out,
                                  BlockQ8_1* Y_q8_out,
                                  int M, int N, int K,
                                  cudaStream_t stream);

void matmul_repacked_q6_k_tc_v3(const void* W_repacked,
                                const void* X_f16,
                                float* Y_f32,
                                int M, int N, int K,
                                float softcap,
                                cudaStream_t stream);

void matmul_repacked_q6_k_f16_argmax_v3(const void* W_repacked,
                                        const void* X_f16,
                                        int32_t* d_out_ids,
                                        void* d_scratch,
                                        int M, int N, int K,
                                        cudaStream_t stream);

void matmul_repacked_q4_k_q8k_v3(const void* W_repacked,
                                 const BlockQ8_K* X_q8k,
                                 void* Y_out,
                                 bool y_is_f16,
                                 int M, int N, int K,
                                 cudaStream_t stream);

void matmul_repacked_q4_k_qkv_q8k_v3(const void* Wq_repacked, int Nq, float* Yq,
                                     const void* Wk_repacked, int Nk, float* Yk,
                                     const void* Wv_repacked, int Nv, float* Yv,
                                     const BlockQ8_K* X_q8k, int M, int K,
                                     cudaStream_t stream);

void matmul_repacked_q4_k_gate_up_geglu_q8k_v3(const void* W_gate_repacked,
                                               const void* W_up_repacked,
                                               const BlockQ8_K* X_q8k,
                                               void* Y_f16_out,
                                               int M, int N, int K,
                                               cudaStream_t stream);

// ============================================================================
// 100% L2-Cache-Resident Active-Vocab Shortlist MTP, 1-Launch GQA Attention,
// and Single-Launch GPU Batched KV Compaction (kernels_mtp_l2.cu)
// ============================================================================
void quantize_bf16_shortlist_to_q4_g32(const void* src_bf16,
                                       const int32_t* d_ids,
                                       void* dst_qs,
                                       void* dst_scales_f16,
                                       int n_rows,
                                       int K,
                                       cudaStream_t stream);

void quantize_bf16_shortlist_to_q8_g32(const void* src_bf16,
                                       const int32_t* d_ids,
                                       void* dst_qs,
                                       void* dst_scales_f16,
                                       int n_rows,
                                       int K,
                                       cudaStream_t stream);

void quantize_bf16_shortlist_to_fp8_rowwise(const void* src_bf16,
                                            const int32_t* d_ids,
                                            void* dst_fp8,
                                            float* dst_scales,
                                            int n_rows,
                                            int K,
                                            cudaStream_t stream);

void overlay_q4_to_shortlist(const void* src_q4_qs,
                             const void* src_q4_scales_f16,
                             const int32_t* d_overlay_ids,
                             void* dst_data,
                             void* dst_scales,
                             int dst_mode,
                             int n_overlay,
                             int K,
                             cudaStream_t stream);

void matmul_shortlist_lm_top2_lse_m1(const void* W_data,
                                     const void* W_scales,
                                     const int32_t* d_shortlist_ids,
                                     int lm_mode,
                                     const float* X_in,
                                     const float* norm_w,
                                     float eps,
                                     float softcap,
                                     int N,
                                     void* d_scratch,
                                     uint32_t* d_lm_sem,
                                     int32_t* d_top1_a,
                                     int32_t* d_top1_b,
                                     int32_t* d_top2_out,
                                     float* d_logp1_out,
                                     float* d_logp2_out,
                                     cudaStream_t stream,
                                     const void* W_post_q8 = nullptr,
                                     const void* W_post_scales_f16 = nullptr,
                                     float* h_post_out = nullptr,
                                     int d_backbone = 0,
                                     float* d_raw_margin_out = nullptr);

void matmul_fp8_rmsnorm256_wq_qnorm_rope_m1(const void* W_fp8,
                                            const float* W_scales,
                                            const float* X,
                                            const float* attn_norm_w,
                                            const float* q_norm_w,
                                            const int32_t* d_base_pos,
                                            int step_offset,
                                            const float* rope_freqs,
                                            float eps,
                                            float freq_base,
                                            float* Q_out,
                                            uint32_t* d_q_sem,
                                            int n_heads,
                                            int head_dim,
                                            cudaStream_t stream);

void matmul_fp8_postnorm_res_add256_m1(const void* W_fp8,
                                       const float* W_scales,
                                       const float* X,
                                       float* proj_scratch,
                                       const float* post_norm_w,
                                       const float* d_out_scale,
                                       float* hidden_inout,
                                       uint32_t* d_res_sem,
                                       float eps,
                                       int K,
                                       cudaStream_t stream);

void matmul_fp8_rowwise_concat2_batched(const void* W_fp8,
                                        const float* W_scales,
                                        const float* X0,
                                        const float* X1,
                                        float* Y,
                                        int B,
                                        int N,
                                        int K_half,
                                        cudaStream_t stream);

void matmul_fp8_rowwise_rmsnorm256_batched(const void* W_fp8,
                                           const float* W_scales,
                                           const float* X,
                                           const float* norm_w,
                                           float eps,
                                           float* Y,
                                           int B,
                                           int N,
                                           cudaStream_t stream);

void matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_batched(const void* W_gate_fp8,
                                                         const float* S_gate,
                                                         const void* W_up_fp8,
                                                         const float* S_up,
                                                         const float* X,
                                                         const float* norm_w,
                                                         float eps,
                                                         float* Y,
                                                         int B,
                                                         int N,
                                                         cudaStream_t stream);

void rms_norm_rope_inplace_step_offset(float* x,
                                       const float* norm_weight,
                                       const int32_t* d_base_positions,
                                       int step_offset,
                                       const float* rope_freqs,
                                       int n_tokens,
                                       int n_heads,
                                       int head_dim,
                                       int rope_dim,
                                       float eps,
                                       float freq_base,
                                       cudaStream_t stream);

void matmul_shortlist_lm_top1_batched(const void* W_data,
                                      const void* W_scales,
                                      const int32_t* d_shortlist_ids,
                                      int lm_mode,
                                      const float* X_in,
                                      const float* norm_w,
                                      float eps,
                                      int B,
                                      int N,
                                      void* d_scratch,
                                      int32_t* d_out_a,
                                      int32_t* d_out_b,
                                      cudaStream_t stream);

void mtp_flash_decoding_l2(const float* Q,
                           const PagedKVCache& kv,
                           int layer,
                           float* O,
                           float* split_scratch,
                           uint32_t* d_sem,
                           const int32_t* d_seq_len,
                           int B,
                           float attn_scale,
                           cudaStream_t stream);

void compact_kv_slots_gpu(PagedKVCache& kv,
                          const int32_t* dst_positions,
                          const int32_t* src_positions,
                          int n_slots,
                          cudaStream_t stream);

// Q8_G32 Hardware DP4A L2-Resident 4-Layer Assistant Kernels (M=1 spine & B<=8 batched branches)
void matmul_q8_g32_concat2_m1(const void* W_q8,
                              const void* W_scales_f16,
                              const float* X0,
                              const float* X1,
                              float* Y,
                              int N,
                              int K_half,
                              cudaStream_t stream);

void matmul_q8_g32_rmsnorm256_wq_qnorm_rope_m1(const void* W_q8,
                                               const void* W_scales_f16,
                                               const float* X,
                                               const float* attn_norm_w,
                                               const float* q_norm_w,
                                               const int32_t* d_base_pos,
                                               int step_offset,
                                               const float* rope_freqs,
                                               float eps,
                                               float freq_base,
                                               float* Q_out,
                                               uint32_t* d_q_sem,
                                               int n_heads,
                                               int head_dim,
                                               cudaStream_t stream);

void matmul_q8_g32_postnorm_res_add256_m1(const void* W_q8,
                                          const void* W_scales_f16,
                                          const float* X,
                                          float* proj_scratch,
                                          const float* post_norm_w,
                                          const float* d_out_scale,
                                          float* hidden_inout,
                                          uint32_t* d_res_sem,
                                          float eps,
                                          int K,
                                          cudaStream_t stream);

void matmul_q8_g32_rmsnorm256_gate_up_geglu_m1(const void* W_gate_q8,
                                               const void* S_gate_f16,
                                               const void* W_up_q8,
                                               const void* S_up_f16,
                                               const float* X,
                                               const float* norm_w,
                                               float eps,
                                               float* Y,
                                               int N,
                                               cudaStream_t stream);

void matmul_q8_g32_rmsnorm256_m1(const void* W_q8,
                                 const void* W_scales_f16,
                                 const float* X,
                                 const float* norm_w,
                                 float eps,
                                 float* Y,
                                 int N,
                                 cudaStream_t stream);

void matmul_q8_g32_concat2_batched(const void* W_q8,
                                   const void* W_scales_f16,
                                   const float* X0,
                                   const float* X1,
                                   void* q8_scratch,
                                   float* Y,
                                   int B,
                                   int N,
                                   int K_half,
                                   cudaStream_t stream);

void matmul_q8_g32_rmsnorm256_batched(const void* W_q8,
                                      const void* W_scales_f16,
                                      const float* X,
                                      const float* norm_w,
                                      float eps,
                                      float* Y,
                                      int B,
                                      int N,
                                      cudaStream_t stream);

void matmul_q8_g32_rmsnorm256_gate_up_geglu_batched(const void* W_gate_q8,
                                                    const void* S_gate_f16,
                                                    const void* W_up_q8,
                                                    const void* S_up_f16,
                                                    const float* X,
                                                    const float* norm_w,
                                                    float eps,
                                                    float* Y,
                                                    int B,
                                                    int N,
                                                    cudaStream_t stream);

void matmul_q8_g32_batched_anyk(const void* W_q8,
                                const void* W_scales_f16,
                                const float* X,
                                float* Y,
                                int B,
                                int N,
                                int K,
                                cudaStream_t stream);

// 1-Launch Persistent Co-Resident Step Megakernel for 4-Layer Q8_G32 MTP Assistant (24 -> 2 launches/step!)
struct MtpMegaLayerDesc {
    const float* attn_norm;
    const void*  wq_q8;
    const void*  wq_sc;
    const float* attn_q_norm;
    const void*  wo_q8;
    const void*  wo_sc;
    const float* post_attn_norm;
    const float* ffn_norm;
    const void*  gate_q8;
    const void*  gate_sc;
    const void*  up_q8;
    const void*  up_sc;
    const void*  down_q8;
    const void*  down_sc;
    const float* post_ffw_norm;
    const float* d_out_scale;
    const uint8_t* k_pool;
    const uint8_t* v_pool;
    const float*   k_scales;
    const float*   v_scales;
    const int32_t* page_table;
    size_t   page_bytes;
    int32_t  max_tokens;
    int32_t  head_dim;
    int32_t  swa_window;
    int32_t  is_swa;
    float    freq_base;
};

struct MtpMegaStepArgs {
    const float* d_x_target;
    const float* h_prev;
    const void*  w_pre_q8;
    const void*  w_pre_sc;
    MtpMegaLayerDesc layers[4];
    const float* w_output_norm;
    const float* rope_freqs;
    const void*  w_post_q8;
    const void*  w_post_sc;
    float*       h_dst;
    const void*  short_lm_data;
    const void*  short_lm_scales;
    const int32_t* d_shortlist_ids;
    int32_t      lm_mode; // 0 = Q4_G32, 1 = Q8_G32
    int32_t      v_short;
    int32_t      kv_dtype; // 0 = F16, 1 = FP8, 2 = Q8
    int32_t      page_tokens;
    int32_t      d_backbone;
    int32_t      n_ff;
    int32_t      step_offset;
    float        eps;
    float        softcap;
    const int32_t* d_base_pos;
    const int32_t* d_seq_len;
    void*        d_q8_scratch; // >= 160 * sizeof(BlockQ8_1)
    float*       d_hidden;     // [256] ping-pong A
    float*       d_norm;       // [256] ping-pong B
    float*       d_q;          // [2048]
    float*       d_split_kv;   // [4 * 48 * 514]
    float*       d_proj;       // [256]
    void*        d_top2_scratch;
    uint32_t*    d_bar_cnt;
    uint32_t*    d_bar_phase;
    int32_t*     d_tok_id;
    int32_t*     d_top1_out;
    int32_t*     d_top2_out;
    float*       d_logp1_out;
    float*       d_logp2_out;
};

void launch_mtp_step_megakernel(const MtpMegaStepArgs& args, cudaStream_t stream);

} // namespace sonic::kernels
