#pragma once

#include "sonic/kernels.h"
#include "sonic/sonic_format.h"
#include "sonic/types.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace sonic::kernels {

// ============================================================================
// Sonic Hypernova sm_89 Inline-PTX Kernels for Muse-Glimmer-1.5-30B + LoRA
//
// Custom formats:
//   - SONIC_Q2_LM64  (2.25 bpw):  WHT-64 + Lloyd-Max {-10,-3,+3,+10}, prmt.b32 + dp4a / INT8 TC
//   - SONIC_Q2_LM128 (2.125 bpw): WHT-64 + Lloyd-Max {-10,-3,+3,+10}, group-128 scale
//   - SONIC_TQ1_256  (1.75 bpw):  WHT-64 + Ternary {-1,0,+1} 5-trit/byte + 2x128 scales
//   - Neuron-Major (_NM) variants of ffn_down for exact-bandwidth dynamic SwiGLU FFN sparsity!
// ============================================================================

// Offline & GPU orthogonal Walsh-Hadamard Transform (block size 64, normalized by 1/8 = 1/sqrt(64))
void fwht64_inplace_cpu(float* data, int N, int K);
void fwht64_inplace_gpu(float* data, int N, int K, cudaStream_t stream);

// CPU & GPU packers / dequantizers for SONIC_Q2_LM64, SONIC_Q2_LM128, and SONIC_TQ1_256
// If apply_wht64 == true, rows are rotated by orthogonal WHT-64 before quantization.
void quantize_f32_to_sonic_q2_lm64_cpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64);
void quantize_f32_to_sonic_q2_lm128_cpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64);
void quantize_f32_to_sonic_tq1_256_cpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64);

void dequant_sonic_q2_lm64_to_f32_cpu(const void* src, float* dst_f32, int N, int K, bool inverse_wht64);
void dequant_sonic_q2_lm128_to_f32_cpu(const void* src, float* dst_f32, int N, int K, bool inverse_wht64);
void dequant_sonic_tq1_256_to_f32_cpu(const void* src, float* dst_f32, int N, int K, bool inverse_wht64);

void quantize_f32_to_sonic_q2_lm64_gpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64, cudaStream_t stream);
void quantize_f32_to_sonic_q2_lm128_gpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64, cudaStream_t stream);
void quantize_f32_to_sonic_tq1_256_gpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64, cudaStream_t stream);

void dequant_sonic_q2_lm64_to_f16_gpu(const void* src, void* dst_f16, int N, int K, cudaStream_t stream);
void dequant_sonic_q2_lm128_to_f16_gpu(const void* src, void* dst_f16, int N, int K, cudaStream_t stream);
void dequant_sonic_tq1_256_to_f16_gpu(const void* src, void* dst_f16, int N, int K, cudaStream_t stream);

// SONIC_VQ8_256 / SONIC_VQ8_128 (Per-tensor 256x8 int8 K-means 8D VQ, 2.036 / 2.066 bpw, 10.4-12.4 dB SQNR!)
void quantize_f32_to_sonic_vq8_cpu(const float* src_f32, void* dst, int N, int K, int group_size, bool apply_wht64);
void dequant_sonic_vq8_to_f32_cpu(const void* src, float* dst_f32, int N, int K, int group_size, bool inverse_wht64);
void train_sonic_vq8_codebook_gpu(const float* d_sample_f32, int n_sample_rows, int K, int group_size,
                                  bool apply_wht64, uint32_t* d_cb_lo, uint32_t* d_cb_hi, cudaStream_t stream);
void quantize_f32_slab_to_sonic_vq8_gpu(const float* d_src_f32,
                                        const uint32_t* d_cb_lo,
                                        const uint32_t* d_cb_hi,
                                        uint16_t* d_dst_codes,
                                        uint8_t* d_dst_qsc,
                                        float* d_dst_row_sc,
                                        int rc,
                                        int K,
                                        int group_size,
                                        bool apply_wht64,
                                        cudaStream_t stream);
void dequant_sonic_vq8_to_f16_gpu(const void* src, void* dst_f16, int N, int K, int group_size, cudaStream_t stream, int n_total_rows = -1);

// Fused RMSNorm + Optional Register WHT-64 -> BlockQ8_1 (and optional F32 output)
void rms_norm_wht64_to_q8_1(const float* x,
                            const float* weight, // nullptr for parameter-free RMSNorm
                            float* out_f32,
                            BlockQ8_1* out_q8,
                            int M,
                            int K,
                            float eps,
                            bool apply_wht64,
                            cudaStream_t stream);

// Fused Post-Norm (eps=1e-8) + Residual Add + Next Pre-Norm (eps=1e-5) + Optional WHT-64 -> BlockQ8_1
// Optionally adds Rank-1 LoRA delta in-register BEFORE Post-Norm:
//   x_eff[m, j] = x[m, j] + d_lora_scalar[m] * lora_b[j]
void muse_post_norm_res_next_norm_q8_1(const float* x,
                                       const float* post_norm_w,
                                       float* residual_inout,
                                       const float* next_norm_w, // nullptr => skip next norm
                                       float* out_next_f32,
                                       BlockQ8_1* out_next_q8,
                                       int M,
                                       int K,
                                       float post_eps,
                                       float next_eps,
                                       bool apply_wht64,
                                       cudaStream_t stream,
                                       const float* d_lora_scalar = nullptr,
                                       const float* lora_b = nullptr);

// Fused Attention Output Gate + Optional WHT-64 -> F32 and/or BlockQ8_1:
// out[i] = attn_out[i] * sigmoid(gate[i])
// Optionally computes Rank-1 LoRA scalar dot in-register: d_lora_scalar_out[m] = lora_scale * dot(out[m], lora_a)
void muse_attn_sigmoid_gate_to_q8_1(const float* attn_out,
                                    const float* gate,
                                    float* out_f32,
                                    BlockQ8_1* out_q8,
                                    int M,
                                    int K,
                                    bool apply_wht64,
                                    cudaStream_t stream,
                                    const float* lora_a = nullptr,
                                    float lora_scale = 0.0f,
                                    float* d_lora_scalar_out = nullptr);

// Fused SwiGLU + Optional WHT-64 -> F32 and/or BlockQ8_1:
// out[i] = silu(gate[i]) * up[i]
void muse_swiglu_wht64_to_q8_1(const float* gate,
                               const float* up,
                               float* out_f32,
                               BlockQ8_1* out_q8,
                               int M,
                               int K,
                               bool apply_wht64,
                               cudaStream_t stream);

// Ultra-fast Rank-1 LoRA Fused Add: Y[m, n] += (scale * dot(X[m, :], lora_a[:])) * lora_b[n]
// Supports arbitrary M >= 1; single warp-cooperative dot + vectorized float4 AXPY (~0.001 ms/call!).
void apply_lora_rank1_f32(const float* X,
                          const float* lora_a, // [K]
                          const float* lora_b, // [N]
                          float* Y_inout,      // [M, N]
                          float scale,
                          int M,
                          int N,
                          int K,
                          cudaStream_t stream);

// Sparse-active Rank-1 LoRA add for Neuron-Major ffn_down:
// Y_inout[n] += (scale * sum_{k < *d_active_count} d_active_vals[k] * lora_a[d_active_idx[k]]) * lora_b[n]
// Eliminates redundant W_up pass when dynamic SwiGLU sparsity + LoRA are both active!
void apply_lora_rank1_sparse_f32(const int32_t* d_active_idx,
                                 const float* d_active_vals,
                                 const int32_t* d_active_count,
                                 const float* lora_a,
                                 const float* lora_b,
                                 float* Y_inout,
                                 float scale,
                                 int N,
                                 cudaStream_t stream);

// Fused single-launch M=1 Q + Gate + K + V projection (reads X_q8 ONCE from smem, saves 156 launches/step!)
void matmul_muse_qkvg_m1(const void* Wq, SonicWeightFormat fmt_q, float* Yq, int Nq,
                         const void* Wg, SonicWeightFormat fmt_g, float* Yg, int Ng,
                         const void* Wk, SonicWeightFormat fmt_k, float* Yk, int Nk,
                         const void* Wv, SonicWeightFormat fmt_v, float* Yv, int Nv,
                         const BlockQ8_1* X_q8,
                         int K,
                         cudaStream_t stream);
// General Rank-R LoRA Add (supports any rank R >= 1; dispatches to apply_lora_rank1_f32 when R == 1)
void apply_lora_f32(const float* X,
                    const float* lora_a, // [R, K] (GGML [K, R])
                    const float* lora_b, // [N, R] (GGML [R, N])
                    float* Y_inout,      // [M, N]
                    float* d_tmp_mr,     // scratch [M, R]
                    float scale,
                    int M,
                    int N,
                    int K,
                    int R,
                    cudaStream_t stream);

// Hand-assembled inline-PTX sm_89 GEMV (M=1) & Single-Weight-Read / INT8 TC Verify (M=2..32)
// for SONIC_Q2_LM64, SONIC_Q2_LM128, and SONIC_TQ1_256!
void matmul_sonic_q2_lm64_q8_1(const void* W,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream);

void matmul_sonic_q2_lm128_q8_1(const void* W,
                                const BlockQ8_1* X_q8,
                                float* Y,
                                int M,
                                int N,
                                int K,
                                cudaStream_t stream);

void matmul_sonic_tq1_256_q8_1(const void* W,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream);

void matmul_sonic_vq8_q8_1(const void* W,
                           const BlockQ8_1* X_q8,
                           float* Y,
                           int M,
                           int N,
                           int K,
                           int group_size,
                           cudaStream_t stream);

// Wave-13 SONIC_VQ4_300 (3.036 bpw, 256x4 int8 1-KB codebook, planar 128B-aligned layout, 15.5-17.5 dB SQNR!):
// CPU reference dequantizer + hand-tuned sm_89 DP4A (M=1) & Zero-I2F INT8 TC (M=2..256) kernels.
void dequant_sonic_vq4_300_to_f32_cpu(const void* W_vq4,
                                      float* out_f32,
                                      int N,
                                      int K,
                                      bool inv_wht64 = false);

void matmul_sonic_vq4_300_q8_1(const void* W_vq4,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream);

void matmul_sonic_vq4_300_dual_q8_1(const void* W_a,
                                    const void* W_b,
                                    const BlockQ8_1* X_q8,
                                    float* Y_a,
                                    float* Y_b,
                                    int M,
                                    int N,
                                    int K,
                                    cudaStream_t stream);

void matmul_sonic_vq4_300_gate_up_swiglu(const void* W_gate,
                                         const void* W_up,
                                         const BlockQ8_1* X_q8,
                                         float* Y_f32,
                                         BlockQ8_1* Y_q8,
                                         int M,
                                         int N,
                                         int K,
                                         bool apply_wht64,
                                         cudaStream_t stream,
                                         const float* lora_a = nullptr,
                                         float lora_scale = 0.0f,
                                         float* d_lora_scalar_out = nullptr);

// Fused FFN Gate + Up + SwiGLU (+ optional WHT-64 -> BlockQ8_1) for SONIC_Q2_LM64 / LM128 / TQ1_256 / VQ8_*
// Optionally computes Rank-1 LoRA scalar dot in-register (eliminates 1.28 MB/layer Y_f32 write + apply_lora_f32!):
//   d_lora_scalar_out[m] = lora_scale * dot(swiglu_act[m], lora_a)
void matmul_sonic_q2_gate_up_swiglu(const void* W_gate,
                                    SonicWeightFormat fmt_gate,
                                    const void* W_up,
                                    SonicWeightFormat fmt_up,
                                    const BlockQ8_1* X_q8,
                                    float* Y_f32,
                                    BlockQ8_1* Y_q8,
                                    int M,
                                    int N,
                                    int K,
                                    bool apply_wht64,
                                    cudaStream_t stream,
                                    const float* lora_a = nullptr,
                                    float lora_scale = 0.0f,
                                    float* d_lora_scalar_out = nullptr);

// Dynamic SwiGLU Activation-Sparse FFN (TEAL / CATS):
// Step 1: Compute g = W_gate @ X_q8, select active neurons |silu(g_i)| >= threshold (or top-k fraction)
// Step 2: Compute ONLY active rows of W_up -> h_act = silu(g_act) * (W_up[act] @ X_q8)
// Step 3: Stream ONLY active neuron-vectors of Neuron-Major W_down[act, 0..N-1] -> Y[0..N-1]!
void muse_sparse_ffn_select_active(const float* gate_out,     // [N_ff]
                                   int32_t* d_active_idx,     // [N_ff] output compact indices
                                   float* d_active_silu,      // [N_ff] output silu(g[idx])
                                   int32_t* d_active_count,   // [1] output count
                                   int N_ff,
                                   float abs_threshold,       // e.g. calibrated per-layer threshold
                                   cudaStream_t stream);

void muse_sparse_ffn_up_and_down_m1(const void* W_up,
                                    SonicWeightFormat fmt_up,
                                    const void* W_down_nm,    // Neuron-major [N_ff, N_embd]
                                    SonicWeightFormat fmt_down_nm,
                                    const BlockQ8_1* X_q8,    // [K/32] (N_embd)
                                    const int32_t* d_active_idx,
                                    const float* d_active_silu,
                                    const int32_t* d_active_count,
                                    float* d_act_vals,        // scratch [N_ff]
                                    float* Y_out,             // [N_embd]
                                    int N_ff,
                                    int N_embd,
                                    cudaStream_t stream);

// Adaptive Two-Stage Hot-Vocab LM Head for Muse-Glimmer (supports Q2_LM64, Q2_LM128, TQ1_256, Q3_G64, VQ8_256, VQ8_128!)
// Optionally writes top-2 runner-up vocab ID into d_out_top2 (if non-null) for free SpecTrie sibling branching!
void matmul_sonic_q2_lm_argmax(const void* W_hot,
                               SonicWeightFormat fmt_hot,
                               const int32_t* d_hot_ids,
                               int n_hot,
                               const BlockQ8_1* X_q8,
                               int32_t* d_out_id,
                               float* d_out_margin,
                               void* d_scratch,
                               int M,
                               int K,
                               cudaStream_t stream,
                               int32_t* d_out_top2 = nullptr,
                               int n_total_rows = -1);

// Fast VRAM-resident Hot-Vocab LM Head logits [M, n_hot] with fused logit_scale + softcap (for GPU sampling & Leviathan!)
// Supports SONIC_VQ8_256, SONIC_VQ8_128, SONIC_Q3_G64, SONIC_Q2_LM128, SONIC_Q2_LM64, SONIC_TQ1_256.
// If n_total_rows > 0, plane offsets are computed from n_total_rows while only rows [0..n_hot) are evaluated.
void matmul_sonic_vq8_hot_logits(const void* W_hot,
                                 SonicWeightFormat fmt_hot,
                                 const BlockQ8_1* X_q8,
                                 float* d_out_logits, // [M, n_hot]
                                 int M,
                                 int n_hot,
                                 int K,
                                 float logit_scale,
                                 float softcap,
                                 cudaStream_t stream,
                                 int n_total_rows = -1);

// Muse-Glimmer fused logit_scale + softcap: y[i] = cap * tanhf((y[i] * scale) / cap)
void muse_scale_softcap_f32(float* logits, float logit_scale, float softcap, int64_t n, cudaStream_t stream);

// Wave-7 Fused Dual-Matrix SONIC_VQ8 (e.g. attn_q + attn_gate sharing X_q8 [M, K] in 1 launch!)
// Supports SONIC_VQ8_256 and SONIC_VQ8_128 across M = 1..64 with zero wave quantization tail.
void matmul_sonic_vq8_dual_q8_1(const void* W_a,
                                SonicWeightFormat fmt_a,
                                const void* W_b,
                                SonicWeightFormat fmt_b,
                                const BlockQ8_1* X_q8,
                                float* Y_a, // [M, N]
                                float* Y_b, // [M, N]
                                int M,
                                int N,
                                int K,
                                cudaStream_t stream);

// Wave-7 Fused Dual-Matrix SONIC_Q4_G32 (e.g. attn_k + attn_v sharing X_q8 [M, K] in 1 launch!)
void matmul_sonic_q4_g32_dual_q8_1(const void* W_a,
                                   const void* W_b,
                                   const BlockQ8_1* X_q8,
                                   float* Y_a, // [M, N]
                                   float* Y_b, // [M, N]
                                   int M,
                                   int N,
                                   int K,
                                   cudaStream_t stream);

// ============================================================================
// Wave-8 GRIFFIN Prompt-Flocking Sparse FFN Kernels (Static CUDA Graph Safe!)
// ============================================================================

// Accumulate per-neuron L2 flocking energy during prefill: d_scores[n] += sum_{m=0..M-1} d_act[m, n]^2
void muse_griffin_accum_scores_gpu(const float* d_act,
                                   float* d_scores,
                                   int M,
                                   int n_ff,
                                   bool reset,
                                   cudaStream_t stream);

// Dynamic CATS per-step SiLU magnitude score: d_scores[n] = max_{m=0..M-1} |silu(d_gate[m, n])|
void muse_cats_silu_scores_gpu(const float* d_gate,
                               float* d_scores,
                               int M,
                               int n_ff,
                               cudaStream_t stream);

// Select top `k_keep` neurons by flocking score into ascending-sorted d_out_idx[0..k_keep) (zero host sync!)
// Requires d_scratch >= 128 KiB.
void muse_griffin_select_top_k_gpu(const float* d_scores,
                                   int n_ff,
                                   int k_keep,
                                   int32_t* d_out_idx,
                                   void* d_scratch,
                                   cudaStream_t stream);

// Indexed Fused Gate+Up+SwiGLU for SONIC_VQ8_256/128: computes ONLY neurons d_active_idx[0..k_active)
// (or all N_ff_total if d_active_idx == nullptr) -> compact Y_act_f32 [M, k_active].
void matmul_sonic_vq8_gate_up_swiglu_indexed(const void* W_gate,
                                             SonicWeightFormat fmt_g,
                                             const void* W_up,
                                             SonicWeightFormat fmt_u,
                                             const BlockQ8_1* X_q8,
                                             const int32_t* d_active_idx,
                                             int k_active,
                                             float* Y_act_f32, // [M, k_active]
                                             int M,
                                             int N_ff_total,
                                             int K,
                                             cudaStream_t stream);

// Indexed single-matrix SONIC_VQ8_256/128 (e.g. ffn_up on layers where ffn_gate is RAW_IQ1)
void matmul_sonic_vq8_indexed_q8_1(const void* W,
                                   SonicWeightFormat fmt,
                                   const BlockQ8_1* X_q8,
                                   const int32_t* d_active_idx,
                                   int k_active,
                                   float* Y_out_f32, // [M, k_active]
                                   int M,
                                   int N_total,
                                   int K,
                                   cudaStream_t stream);

// Gather+SwiGLU for hybrid layers where gate is full [M, N_ff_total] and up is compact [M, k_active]
void muse_swiglu_indexed_gate_full_f32(const float* d_gate_full,
                                       const float* d_up_compact,
                                       const int32_t* d_active_idx,
                                       float* d_act_compact, // [M, k_active]
                                       int M,
                                       int N_ff_total,
                                       int k_active,
                                       cudaStream_t stream);

// Neuron-Major SONIC_VQ8_256/128 ffn_down [N_ff_total, D_out]: computes
// Y_out_f32[m, j] = sum_{k=0..k_active-1} X_act_f32[m, k] * W_down_nm[idx(k), j],
// with optional orthogonal fwht64_inplace_gpu(Y_out_f32, M, D_out) when W_down_nm has HADAMARD_64!
// If d_active_idx == nullptr, evaluates all k_active == N_ff_total neurons densely.
void matmul_sonic_vq8_nm_down_indexed(const void* W_down_nm,
                                      SonicWeightFormat fmt_d,
                                      const float* X_act_f32,     // [M, k_active]
                                      const int32_t* d_active_idx, // [k_active] or nullptr
                                      int k_active,
                                      float* Y_out_f32,           // [M, D_out]
                                      int M,
                                      int N_ff_total,
                                      int D_out,
                                      bool apply_out_wht64,
                                      cudaStream_t stream);

// Indexed Rank-1 LoRA over compact active FFN neurons [M, k_active]:
// Y_out[m, j] += scale * (sum_{k=0..k_active-1} X_act[m, k] * A[idx(k)]) * B[j]
void apply_lora_rank1_indexed_f32(const int32_t* d_active_idx, // [k_active] or nullptr
                                  const float* X_act_f32,      // [M, k_active]
                                  int k_active,
                                  const float* d_a,            // [N_ff_total]
                                  const float* d_b,            // [D_out]
                                  float* Y_out_f32,            // [M, D_out]
                                  float scale,
                                  int M,
                                  int D_out,
                                  cudaStream_t stream);

// Wave-9 Exact GPU Top-K (K <= 256) + Explicit Extra-Index Gather over [M, n_hot] FP32 logits.
// Zero scratch allocation! Slashes sampled SpecTrie D2H copy from M*57344*4B (3.67 MB) -> ~44 KB (~0.04 ms GPU)!
// Outputs per row m in [0..M-1]:
//   - d_out_vals[m * K + j], d_out_ids[m * K + j] for j in [0..K-1]: exact descending top-K (tie-broken by smaller id)
//   - d_out_extra_vals[m * n_extra + e] = d_logits[m * n_hot + d_extra_ids[e]] for e in [0..n_extra-1] (when n_extra > 0)
void muse_hot_logits_topk_gather_gpu(const float* d_logits,
                                     int M,
                                     int n_hot,
                                     int K,
                                     const int32_t* d_extra_ids,
                                     int n_extra,
                                     float* d_out_vals,
                                     int32_t* d_out_ids,
                                     float* d_out_extra_vals,
                                     cudaStream_t stream);

// Shared fixed-address deterministic Split-K reduction workspace (CUDA-Graph-safe, zero cudaMalloc).
// Used by Muse Hypernova and GGML IQ Split-K kernels to eliminate non-deterministic atomicAdd drift.
float* det_splitk_workspace(size_t& out_cap_floats);
void reduce_splitk_det_f32(const float* d_partial,
                           float* d_out,
                           int split_k,
                           size_t n_elems,
                           cudaStream_t stream);

// Zero-cuBLAS token-embedding LoRA accumulation: d_hidden[m, d] += sum_{r=0..rank-1} d_tmp[m, r] * d_b_T[r, d]
void muse_add_tok_lora_f32(const float* d_tmp,
                           const float* d_b_T,
                           float* d_hidden,
                           int M,
                           int n_embd,
                           int rank,
                           cudaStream_t stream);

} // namespace sonic::kernels
