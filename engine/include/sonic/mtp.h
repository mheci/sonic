#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/gguf.h"
#include "sonic/kv_cache.h"
#include "sonic/model.h"
#include "sonic/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace sonic {

// Gemma 4 Assistant Multi-Token Prediction (MTP) Speculative Drafter
// 4 tiny layers (d=256, ffn=2048, heads=4, [SWA, SWA, SWA, Global]) sharing target KV cache!
class Gemma4MtpDrafter {
public:
    Gemma4MtpDrafter() = default;
    ~Gemma4MtpDrafter() { unload(); }

    Status load(const std::string& mtp_gguf_path, const ModelConfig& target_cfg);
    void unload();

    bool is_loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_bytes_; }

    // Draft `n_draft` candidate tokens starting from `(seed_token, d_h_nextn_target)` at `pos`.
    // Reads shared KV from target's `kv_cache` (layer 22 for SWA, layer 23 for Global).
    Status draft_tokens(const ManagedTensor* target_tok_embd,
                        int32_t seed_token,
                        const float* d_h_nextn_target,
                        const PagedKVCache& target_kv,
                        int start_pos,
                        int n_draft,
                        cudaStream_t stream,
                        std::vector<int32_t>& out_draft_tokens);

    // Same single-graph draft pass, ALSO returning top-2 sibling token IDs & logit margins for Tree Speculation!
    Status draft_tokens_top2(const ManagedTensor* target_tok_embd,
                             int32_t seed_token,
                             const float* d_h_nextn_target,
                             const PagedKVCache& target_kv,
                             int start_pos,
                             int n_draft,
                             cudaStream_t stream,
                             std::vector<int32_t>& out_top1,
                             std::vector<int32_t>& out_top2,
                             std::vector<float>& out_margins);

    // Batched B-wide (B <= 8) multi-step continuation off saved spine hidden states for 2-level EAGLE-2 trees!
    // Reads the L2-pinned 10.9 MiB FP8 layers + 37.7 MiB Q4_G32 LM head ONCE per step for ALL B branches!
    // out_tokens has layout [step * B + b] for step in [0..n_steps-1], b in [0..B-1].
    Status draft_branches_batched(const ManagedTensor* target_tok_embd,
                                  const int32_t* branch_seed_toks,
                                  const int32_t* branch_spine_steps,
                                  const int32_t* branch_positions,
                                  int B,
                                  int n_steps,
                                  const PagedKVCache& target_kv,
                                  cudaStream_t stream,
                                  std::vector<int32_t>& out_tokens);

    // Telemetry
    void record_verification(int n_drafted, int n_accepted);
    void reset_stats();
    double acceptance_rate() const;
    double estimated_speedup() const;
    uint64_t total_drafted() const { return total_drafted_; }
    uint64_t total_accepted() const { return total_accepted_; }

private:
    struct Fp8Slice {
        void*  data = nullptr;   // Points into contiguous L2-pinned w_fp8_pool_!
        float* scales = nullptr; // Points into contiguous w_fp8_scales_pool_!
    };

    struct LayerWeights {
        CudaBuffer attn_norm;
        CudaBuffer wq;
        CudaBuffer wo;
        CudaBuffer attn_q_norm;
        CudaBuffer post_attn_norm;
        CudaBuffer ffn_norm;
        CudaBuffer ffn_gate;
        CudaBuffer ffn_up;
        CudaBuffer ffn_down;
        CudaBuffer post_ffw_norm;
        CudaBuffer out_scale;

        DType wq_dt = DType::BF16;
        DType wo_dt = DType::BF16;
        DType gate_dt = DType::BF16;
        DType up_dt = DType::BF16;
        DType down_dt = DType::BF16;

        Fp8Slice wq_fp8;
        Fp8Slice wo_fp8;
        Fp8Slice gate_fp8;
        Fp8Slice up_fp8;
        Fp8Slice down_fp8;
    };

    bool loaded_ = false;
    size_t vram_bytes_ = 0;

    int n_layers_ = 4;
    int d_assist_ = 256;
    int d_backbone_ = 2560;
    int n_ff_ = 2048;
    int n_heads_ = 4;
    int n_vocab_ = 262144;
    int head_dim_swa_ = 256;
    int head_dim_global_ = 512;
    float eps_ = 1e-6f;
    float freq_base_swa_ = 10000.0f;
    float freq_base_global_ = 1000000.0f;
    std::vector<bool> is_swa_;
    int target_swa_kv_layer_ = 22;
    int target_global_kv_layer_ = 23;

    // Contiguous ~11 MiB FP8 pool for ALL 4 assistant layers + pre/post projections (pinned in Ada 24 MB L2!)
    CudaBuffer w_fp8_pool_;
    CudaBuffer w_fp8_scales_pool_;
    bool use_fp8_layers_ = false;
    Fp8Slice w_pre_proj_fp8_;
    Fp8Slice w_post_proj_fp8_;

    CudaBuffer w_tok_embd_;
    DType w_tok_embd_dt_ = DType::BF16;
    CudaBuffer w_tok_q4_qs_;
    CudaBuffer w_tok_q4_scales_;
    bool use_q4_lm_head_ = false;
    CudaBuffer w_tok_embd_fp8_;
    CudaBuffer w_tok_embd_fp8_scales_;
    bool use_fp8_lm_head_ = false;
    CudaBuffer w_output_norm_;
    CudaBuffer w_rope_freqs_;
    CudaBuffer w_pre_proj_;
    DType w_pre_proj_dt_ = DType::BF16;
    CudaBuffer w_post_proj_;
    DType w_post_proj_dt_ = DType::BF16;
    std::vector<LayerWeights> layers_;

    // Scratch buffers for zero-sync CUDA Graph recurrent drafting
    CudaBuffer d_tok_id_;
    CudaBuffer d_pos_;
    CudaBuffer d_kv_pos_;
    CudaBuffer d_draft_pack_; // [48 * 4 B]: [0..15] top1, [16..31] top2, [32..47] margins (1 pinned D2H copy!)
    int32_t* h_draft_pinned_ = nullptr; // Pinned host staging [48 * 4 B] for zero-bounce-buffer D2H!
    cudaStream_t l2_pinned_stream_ = nullptr;
    CudaBuffer d_x_target_;   // [2560]
    CudaBuffer d_h_state_;    // [2560]
    CudaBuffer d_xh_;         // [5120]
    CudaBuffer d_hidden_;     // [256]
    CudaBuffer d_norm_;       // [256]
    CudaBuffer d_q_;          // [2048]
    CudaBuffer d_attn_out_;   // [2048]
    CudaBuffer d_proj_;       // [256]
    CudaBuffer d_ffn_gate_;   // [2048]
    CudaBuffer d_ffn_up_;     // [2048]
    CudaBuffer d_logits_;     // [262144] (only allocated if Q4 fused LM head unused)
    CudaBuffer d_split_kv_;   // [n_heads * 8 * (max_hd + 2)]
    CudaBuffer d_argmax_scratch_; // 32 KB (holds up to 8 x 240 (val, idx) pairs for batched LM head)

    // Saved spine hidden states + batched B-wide (B <= 8) branch expansion scratch (~500 KB)
    CudaBuffer d_h_spine_;      // [16, d_backbone] saved post_proj states from spine steps
    CudaBuffer d_br_tok_ids_;   // [8]
    CudaBuffer d_br_pos_;       // [8]
    CudaBuffer d_br_out_;       // [32] (up to 4 steps x 8 branches)
    CudaBuffer d_br_x_target_;  // [8, d_backbone]
    CudaBuffer d_br_h_state_;   // [8, d_backbone]
    CudaBuffer d_br_xh_;        // [8, 2 * d_backbone]
    CudaBuffer d_br_hidden_;    // [8, d_assist]
    CudaBuffer d_br_norm_;      // [8, d_assist]
    CudaBuffer d_br_q_;         // [8, max_q_dim]
    CudaBuffer d_br_attn_out_;  // [8, max_q_dim]
    CudaBuffer d_br_proj_;      // [8, d_assist]
    CudaBuffer d_br_ffn_gate_;  // [8, n_ff]

    void destroy_draft_graph();
    void run_draft_steps_body(const ManagedTensor* target_tok_embd,
                              const PagedKVCache& target_kv,
                              int n_draft,
                              cudaStream_t stream);
    void run_branch_steps_body(const ManagedTensor* target_tok_embd,
                               const PagedKVCache& target_kv,
                               int B,
                               int n_steps,
                               cudaStream_t stream);

    cudaGraph_t draft_graph_ = nullptr;
    cudaGraphExec_t draft_graph_exec_ = nullptr;
    cudaGraph_t branch_graph_ = nullptr;
    cudaGraphExec_t branch_graph_exec_ = nullptr;
    int graph_br_b_ = 0;
    int graph_br_steps_ = 0;
    const PagedKVCache* graph_kv_ptr_ = nullptr;
    const void* graph_target_embd_ptr_ = nullptr;
    int graph_n_draft_ = 0;

    uint64_t total_drafted_ = 0;
    uint64_t total_accepted_ = 0;
    uint64_t total_steps_ = 0;
};

} // namespace sonic
