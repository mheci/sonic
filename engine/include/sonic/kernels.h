#pragma once

#include "sonic/kv_cache.h"
#include "sonic/types.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sonic::kernels {

// Workspace passed to GEMM/GEMV for prefill dequant + cuBLAS Tensor Core path
struct MatmulWorkspace {
    cublasHandle_t cublas = nullptr;
    void* f16_weight_scratch = nullptr; // e.g. 64 MiB F16 scratch for tiled dequant
    size_t f16_weight_scratch_bytes = 0;
    void* f16_input_scratch = nullptr;  // e.g. 16 MiB F16 scratch for input conversion
    size_t f16_input_scratch_bytes = 0;
};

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

// Standalone GeLU (tanh approximation) and SiLU
void gelu_tanh_f32(const float* x, float* out, int64_t n, cudaStream_t stream);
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
void flash_attention_prefill(const float* Q,        // [n_tokens, n_q_heads, head_dim]
                             const PagedKVCache& kv,
                             int layer,
                             float* O,              // [n_tokens, n_q_heads, head_dim]
                             int start_pos,
                             int n_tokens,
                             int n_q_heads,
                             float attn_scale,
                             cudaStream_t stream);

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

// GPU Sampling (Greedy argmax or Temperature + Top-K + Top-P + Min-P)
struct SampleParams {
    float temperature = 0.0f;
    int   top_k = 64;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    uint64_t seed = 42;
};

int32_t sample_token_gpu(const float* d_logits,
                         int vocab_size,
                         const SampleParams& params,
                         const std::vector<int32_t>& recent_tokens,
                         void* d_scratch,
                         size_t scratch_bytes,
                         cudaStream_t stream);

// MoE Top-K softmax router (for DeepSeek / Qwen MoE / Gemma 4 MoE)
void moe_topk_softmax(const float* router_logits, // [n_tokens, n_experts]
                      int32_t* topk_indices,      // [n_tokens, top_k]
                      float* topk_weights,        // [n_tokens, top_k]
                      int n_tokens,
                      int n_experts,
                      int top_k,
                      bool norm_weights,
                      cudaStream_t stream);

} // namespace sonic::kernels
