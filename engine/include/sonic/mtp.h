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
    CudaBuffer d_draft_out_;  // [16] top-1 int32_t on GPU
    CudaBuffer d_top2_out_;   // [16] top-2 int32_t on GPU
    CudaBuffer d_margin_out_; // [16] top1-top2 margin float on GPU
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
    CudaBuffer d_argmax_scratch_; // 8 KB (holds 256 Top2Pair = 4 KB)

    void destroy_draft_graph();
    void run_draft_steps_body(const ManagedTensor* target_tok_embd,
                              const PagedKVCache& target_kv,
                              int n_draft,
                              cudaStream_t stream);

    cudaGraph_t draft_graph_ = nullptr;
    cudaGraphExec_t draft_graph_exec_ = nullptr;
    const PagedKVCache* graph_kv_ptr_ = nullptr;
    const void* graph_target_embd_ptr_ = nullptr;
    int graph_n_draft_ = 0;

    uint64_t total_drafted_ = 0;
    uint64_t total_accepted_ = 0;
    uint64_t total_steps_ = 0;
};

} // namespace sonic
