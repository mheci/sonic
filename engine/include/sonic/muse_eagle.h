#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/model.h"
#include "sonic/types.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonic {

// ============================================================================
// SonicMuseEagle: L2-Cache-Resident Self-Distilled EAGLE-2 Tree Drafter
//
// Predicts Muse-Glimmer's next post-output-norm hidden state h_{t+1} from
// (h_t, token_embd(tok_{t+1})) via a compact 13.25M-param (7 MiB Q4 / 25 MiB FP16)
// context-aware bottleneck Transformer (d_model=6656 -> d_e=512, 8H:2KV hd=64,
// SwiGLU ff=1536 -> 6656) and projects through the target's EXISTING VRAM-resident
// Hot-LM head (using the top-16K prefix in ~0.12 ms for drafting -> ~1.6 ms/tree!).
// ============================================================================

inline constexpr uint32_t SONIC_EAGLE_MAGIC   = 0x45434E53u; // "SNCE"
inline constexpr uint32_t SONIC_EAGLE_VERSION = 3u;

struct MuseEagleConfig {
    int32_t d_model        = 6656;
    int32_t d_e            = 1024;
    int32_t n_heads        = 16;
    int32_t n_kv_heads     = 4;
    int32_t head_dim       = 64;
    int32_t n_ff           = 2560;
    int32_t draft_hot_k    = 16384; // Top rows of target Hot-LM used during drafting (~0.19 ms!)
    int32_t max_context    = 4096;
    float   rope_freq_base = 500000.0f;
    float   rms_eps        = 1e-5f;
    int32_t n_layers       = 1;     // Wide 1-layer EAGLE-3 decoder (fast L2-resident direct latent recurrence!)
    int32_t use_multi_layer = 1;    // 1 => fuse target (h_low=L2, h_mid=L25, h_high=L51) into g_0 + direct g recurrence!
};

struct MuseEagleFileHeader {
    uint32_t magic;
    uint32_t version;
    MuseEagleConfig cfg;
    uint32_t weight_format; // 0 = FP16, 1 = Q8_0
    uint32_t reserved[5];
};

struct MuseEagleTreeOut {
    int k_spine = 0;
    int n_branches = 0;
    int branch_depth = 0;
    std::vector<int32_t> top1;       // [k_spine]
    std::vector<int32_t> top2;       // [k_spine]
    std::vector<int32_t> top3;       // [k_spine] (3rd candidate for uncertain root / M=16 tree!)
    std::vector<int32_t> top4;       // [k_spine] (optional 4th candidate for uncertain root / M=16 tree!)
    std::vector<float>   margin;     // [k_spine] (calibrated logit_scale-scaled top1 - top2 margin)
    std::vector<float>   margin13;   // [k_spine] (calibrated logit_scale-scaled top1 - top3 margin)
    std::vector<float>   margin14;   // [k_spine] (calibrated logit_scale-scaled top1 - top4 margin)
    std::vector<float>   top1_prob;  // [k_spine] exact full-fused-vocab softmax P(top1[s]) via online LSE
    // Optional depth-1/2 continuations from the top `n_branches` most-uncertain siblings:
    // br_step[b] = spine step index s whose top2[s] (or top3[0] if br_rank[b]==3) spawned branch b
    // br_toks[sub * n_branches + b] = continuation token at depth sub (0..branch_depth-1)
    std::vector<int>     br_step;      // [n_branches]
    std::vector<int>     br_rank;      // [n_branches] (2 = top2[s], 3 = top3[s]; empty => all rank 2)
    std::vector<int32_t> br_toks;      // [branch_depth * n_branches]
    std::vector<float>   br_top1_prob; // [branch_depth * n_branches] exact full-fused-vocab P(br_toks) via online LSE
};

struct MuseEagleTrainOptions {
    MuseEagleConfig cfg;
    int   epochs          = 14;
    int   batch_seqs      = 16;
    int   seq_len         = 128;
    float lr              = 5e-4f;
    float weight_decay    = 2e-2f;
    float l1_loss_weight  = 0.15f;  // SmoothL1 anchor weight on 6656-d hidden state (low so KL dominates!)
    float cos_loss_weight = 0.15f;
    float ce_loss_weight  = 1.00f;  // Hot-LM soft-target KL divergence distillation weight (EAGLE-3!)
    float kl_temperature  = 1.00f;  // Distillation softmax temperature
    float step2_weight    = 0.80f;  // Step-2 direct latent rollout weight (EAGLE-3)
    float step3_weight    = 0.60f;  // Step-3 direct latent rollout weight (EAGLE-3)
    float input_noise_std = 0.05f;  // Gaussian noise on g_0 during training (prevents rollout drift!)
    float dropout_prob    = 0.10f;  // Inverted latent dropout on g_0 during training (prevents memorization!)
    int   rollout_steps   = 3;      // 1, 2, or 3 autoregressive training steps
    int   n_val_seqs      = -1;     // >0 => exact held-out tail count (source-disjoint split); <=0 => 10%
    bool  verbose         = true;
};

// Pure-CUDA cuBLAS FP16/FP32 EAGLE-3 Multi-Layer Direct-Latent Self-Distillation Trainer:
//   - h_low_f16 / h_mid_f16 / h_high_f16: [n_seqs * seq_len * d_model] target multi-layer hidden states (FP16)
//   - e_seq_f16:       [n_seqs * seq_len * d_model] target normed token embeddings (FP16)
//   - h_top1_hot_idx:  [n_seqs * seq_len] target greedy token index in [0..draft_hot_k) (or -1)
//   - h_loss_start_t:  optional [n_seqs] per-sequence loss start offset (masks prompt headers out of loss & val!)
//   - d_hot_lm_f16:    [draft_hot_k, d_model] FP16 frozen target LM rows on GPU (pre-scaled by logit_scale)
Status train_muse_eagle_gpu(const uint16_t* h_low_seq_f16,
                            const uint16_t* h_mid_seq_f16,
                            const uint16_t* h_high_seq_f16,
                            const uint16_t* e_seq_f16,
                            const int32_t*  h_top1_hot_idx,
                            const int32_t*  h_loss_start_t,
                            int n_seqs,
                            int seq_len,
                            const void* d_hot_lm_f16,
                            int draft_hot_k,
                            const MuseEagleTrainOptions& opts,
                            const std::string& out_path);

// Half-RAM Per-Row INT8 Hidden-State Trainer (26.6 KiB/tok -> 2x more tokens = 524K-655K in 16 GiB RAM!)
// Each row r in [0..n_seqs*seq_len) reconstructs as float(i8[r, d]) * sc[r] (~42 dB SQNR).
Status train_muse_eagle_gpu_i8(const int8_t*  h_low_seq_i8,
                               const float*   h_low_seq_sc,
                               const int8_t*  h_mid_seq_i8,
                               const float*   h_mid_seq_sc,
                               const int8_t*  h_high_seq_i8,
                               const float*   h_high_seq_sc,
                               const int8_t*  e_seq_i8,
                               const float*   e_seq_sc,
                               const int32_t* h_top1_hot_idx,
                               const int32_t* h_loss_start_t,
                               int n_seqs,
                               int seq_len,
                               const void* d_hot_lm_f16,
                               int draft_hot_k,
                               const MuseEagleTrainOptions& opts,
                               const std::string& out_path);

class SonicMuseEagle {
public:
    SonicMuseEagle();
    ~SonicMuseEagle();

    SonicMuseEagle(const SonicMuseEagle&) = delete;
    SonicMuseEagle& operator=(const SonicMuseEagle&) = delete;

    Status load(const std::string& path, int max_ctx = 4096);
    void unload();

    // Algebraically precompute L2-resident Q4_G32 fused draft head W_fused = (W_hot @ W_out) * logit_scale
    // AND pinned host E_proj_table = W_fc_e @ rms_norm(token_embd[hot]) for 3.5x faster draft_tree + 98%+ vocab!
    // Automatically invoked lazily on first draft_tree() if not pre-warmed at load time.
    Status prepare_for_target(InferenceModel& target, cudaStream_t stream);

    bool is_loaded() const;
    const MuseEagleConfig& config() const;
    int kv_len() const;

    // Wave-9 Zero-Latency (7 KiB L1 bitmask) Prompt-Token Logit Boost inside fused draft head (100% lossless!)
    // Boosts matching fused-vocab rows by +bias during draft_tree(); bias <= 0 or empty vocab_ids clears boost.
    Status set_prompt_boost(const std::vector<int32_t>& vocab_ids, float bias, cudaStream_t stream);
    void clear_prompt_boost();

    void reset_kv(cudaStream_t stream);
    void truncate_kv(int new_len, cudaStream_t stream);

    // Advance EAGLE-3 KV cache with target multi-layer hidden states (d_h_low, d_h_mid, d_h_high)
    // and corresponding NEXT tokens h_next_tokens[0..n_tokens-1].
    // If d_h_low or d_h_mid is null, gracefully substitutes d_h_high.
    Status advance_kv(InferenceModel& target,
                      const float* d_h_low_seq,
                      const float* d_h_mid_seq,
                      const float* d_h_high_seq,
                      const int32_t* h_next_tokens,
                      int n_tokens,
                      int start_pos,
                      cudaStream_t stream);

    // Advance EAGLE-3 KV cache directly from pre-normed GPU embeddings [n_tokens, d_model]
    // (enables 80+ tok/s EAGLE-3 speculation after multimodal vision/audio prefill!).
    Status advance_kv_f32_embd(const float* d_h_low_seq,
                               const float* d_h_mid_seq,
                               const float* d_h_high_seq,
                               const float* d_next_embd_f32,
                               int n_tokens,
                               int start_pos,
                               cudaStream_t stream);

    // Fast L2-cache-resident EAGLE-3 Direct-Latent Tree Drafting (~1.8-2.2 ms for full tree!):
    // Step 0 fuses (d_h_low_last, d_h_mid_last, d_h_high_last) -> g_0;
    // Steps s >= 1 recur directly on latent g_s (ZERO 6656-d re-projection!).
    Status draft_tree(InferenceModel& target,
                      const float* d_h_low_last,
                      const float* d_h_mid_last,
                      const float* d_h_high_last,
                      int32_t last_tok,
                      int kv_pos,
                      int k_spine,
                      int max_branches,
                      int branch_depth,
                      cudaStream_t stream,
                      MuseEagleTreeOut& out);

    // Simple linear K-token draft
    Status draft_linear(InferenceModel& target,
                        const float* d_h_low_last,
                        const float* d_h_mid_last,
                        const float* d_h_high_last,
                        int32_t last_tok,
                        int kv_pos,
                        int k_steps,
                        cudaStream_t stream,
                        std::vector<int32_t>& out_toks);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sonic
