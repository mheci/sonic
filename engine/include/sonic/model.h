#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/gguf.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"
#include "sonic/safetensors.h"
#include "sonic/tiered_memory.h"
#include "sonic/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sonic {

struct ModelConfig {
    ModelArch arch = ModelArch::UNKNOWN;
    std::string arch_name;
    std::string model_name;

    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int n_vocab = 0;
    int head_dim = 0;
    int head_dim_swa = 0;
    int rope_dim = 0;
    int rope_dim_swa = 0;
    int max_context = 8192;

    float rms_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float attn_scale = 0.0f; // 1.0f for Gemma 4, 0.0f => 1/sqrt(head_dim)
    float final_logit_softcapping = 0.0f;

    // Gemma 4 specifics
    int swa_window = 0;
    int shared_kv_layers = 0;
    int n_embd_per_layer = 0;
    std::vector<bool> is_swa;
    std::vector<int>  kv_source;

    // MoE specifics (DeepSeek / Qwen MoE / Mixtral)
    int n_experts = 0;
    int n_experts_used = 0;
    int n_ff_exp = 0;

    bool use_geglu = false; // true for Gemma, false for SwiGLU (Llama/Qwen/Mistral/DeepSeek)
    bool neox_rope = true;
    bool tie_word_embeddings = false;
    bool scale_embeddings = false;
};

struct ForwardRequest {
    const int32_t* tokens = nullptr;        // [n_tokens] (if nullptr, use raw_embeddings)
    const float*   d_raw_embeddings = nullptr; // Optional GPU [n_tokens, n_embd] (multimodal)
    const uint8_t* is_raw_embd_mask = nullptr; // Optional host [n_tokens]: 1 if row is raw embedding
    const int32_t* tree_depths = nullptr;   // Optional host [n_tokens]: RoPE depth offsets for Tree Speculation
    const uint32_t* tree_masks = nullptr;   // Optional host [n_tokens]: ancestor bitmasks for Tree Speculation
    // Optional Continuous Batched Multi-Sequence Decode (B = n_tokens in [2..128]):
    bool is_batched_decode = false;
    const int32_t* batch_positions = nullptr; // [B] RoPE position per sequence
    const int32_t* batch_kv_starts = nullptr; // [B] base physical KV slot per sequence
    const int32_t* batch_kv_lens   = nullptr; // [B] total KV length (including current token) per sequence
    int n_tokens = 0;
    int start_pos = 0;
    bool return_all_logits = false;         // true for MTP verification batch
    bool greedy_argmax_only = false;        // true => skip logits write & compute fused GPU argmax directly into d_greedy_ids!
    bool return_embeddings = false;
    bool skip_logits = false;               // true for intermediate prefill chunks (skips shared-KV layers & LM head!)
};

struct ForwardResult {
    const float* d_logits = nullptr;      // [n_out, n_vocab] on GPU (null when greedy_argmax_only fused path ran)
    const int32_t* d_greedy_ids = nullptr; // [n_out] GPU greedy argmax token IDs when fused argmax ran
    const float* d_h_nextn = nullptr;     // [n_out, n_embd] post-output-norm hidden state on GPU
    int n_out = 0;
};

class InferenceModel {
public:
    virtual ~InferenceModel() = default;

    virtual const ModelConfig& config() const = 0;
    virtual KVCacheConfig build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const = 0;

    virtual Status load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) = 0;
    virtual Status load_safetensors(const SafetensorsModel& st, TieredMemoryManager& mem) = 0;
    virtual void unload() = 0;
    virtual void set_lm_head_q4(bool /*enable*/) {}

    virtual Status forward(const ForwardRequest& req,
                           PagedKVCache& kv,
                           cudaStream_t stream,
                           ForwardResult& out) = 0;

    // Target token embedding lookup helper (used by MTP assistant!)
    virtual ManagedTensor* token_embd_tensor() const = 0;
    virtual uint32_t cuda_graph_hits() const = 0;
};

// Parse ModelConfig from GGUF metadata or Safetensors config.json
ModelConfig parse_config_from_gguf(const GGUFFile& gguf);
ModelConfig parse_config_from_safetensors(const SafetensorsModel& st);

// Factory creating Gemma4Model or GenericTransformerModel
std::unique_ptr<InferenceModel> create_model_for_arch(ModelArch arch);

class Gemma4Model : public InferenceModel {
public:
    Gemma4Model() = default;
    ~Gemma4Model() override { unload(); }

    const ModelConfig& config() const override { return cfg_; }
    KVCacheConfig build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const override;

    Status load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) override;
    Status load_safetensors(const SafetensorsModel& st, TieredMemoryManager& mem) override;
    void unload() override;
    void set_lm_head_q4(bool enable) override { lm_head_q4_opt_ = enable; }

    Status forward(const ForwardRequest& req,
                   PagedKVCache& kv,
                   cudaStream_t stream,
                   ForwardResult& out) override;

    ManagedTensor* token_embd_tensor() const override { return w_tok_embd_; }
    uint32_t cuda_graph_hits() const override { return cuda_graph_hits_; }

private:
    struct LayerWeights {
        ManagedTensor* attn_norm = nullptr;
        ManagedTensor* wq = nullptr;
        ManagedTensor* wk = nullptr;
        ManagedTensor* wv = nullptr;
        ManagedTensor* wo = nullptr;
        ManagedTensor* attn_q_norm = nullptr;
        ManagedTensor* attn_k_norm = nullptr;
        ManagedTensor* post_attn_norm = nullptr;

        ManagedTensor* ffn_norm = nullptr;
        ManagedTensor* ffn_gate = nullptr;
        ManagedTensor* ffn_up = nullptr;
        ManagedTensor* ffn_down = nullptr;
        ManagedTensor* post_ffw_norm = nullptr;

        ManagedTensor* ple_inp_gate = nullptr;
        ManagedTensor* ple_proj = nullptr;
        ManagedTensor* ple_post_norm = nullptr;
        ManagedTensor* layer_out_scale = nullptr;
    };

    void ensure_scratch(int max_tokens, int max_out);
    void destroy_cuda_graph();
    void run_single_decode_body(PagedKVCache& kv, cudaStream_t stream, bool greedy_argmax = false, bool profile_phases = false);
    void run_verify_batch_body(PagedKVCache& kv, int M, cudaStream_t stream, bool is_batched_decode = false, bool greedy_argmax = false, bool profile_phases = false);
    void run_pruned_tail_body(PagedKVCache& kv, cudaStream_t stream);

    ModelConfig cfg_;
    TieredMemoryManager* mem_ = nullptr;
    CublasHandle cublas_;

    ManagedTensor* w_tok_embd_ = nullptr;
    ManagedTensor* w_output_ = nullptr;
    ManagedTensor* w_output_norm_ = nullptr;
    ManagedTensor* w_rope_freqs_ = nullptr;
    ManagedTensor* w_ple_tok_embd_ = nullptr;
    ManagedTensor* w_ple_model_proj_ = nullptr;
    ManagedTensor* w_ple_proj_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    bool all_compute_on_vram_ = false;
    bool lm_head_q4_opt_ = false;
    bool use_lm_head_q4_ = false;
    CudaBuffer w_lm_q4_qs_;
    CudaBuffer w_lm_q4_scales_;

    // Reusable activation scratch buffers
    int scratch_max_tok_ = 0;
    int scratch_max_out_ = 0;
    CudaBuffer d_tok_ids_;
    CudaBuffer d_positions_;
    CudaBuffer d_kv_base_pos_; // Single int32 base KV slot for Tree/Linear verify graph
    CudaBuffer d_tree_mask_;   // Up to 16 uint32 ancestor bitmasks for Tree Speculation
    CudaBuffer d_batch_kv_starts_; // [16] int32 KV base slots for batched multi-sequence decode
    CudaBuffer d_batch_kv_slots_;  // [16] int32 KV write slots for batched multi-sequence decode
    CudaBuffer d_batch_kv_lens_;   // [16] int32 KV lengths for batched multi-sequence decode
    CudaBuffer d_hidden_;      // [M, n_embd]
    CudaBuffer d_norm_;        // [M, n_embd]
    CudaBuffer d_q_;           // [M, max_q_dim]
    CudaBuffer d_k_;           // [M, max_kv_dim]
    CudaBuffer d_v_;           // [M, max_kv_dim]
    CudaBuffer d_attn_out_;    // [M, max_q_dim]
    CudaBuffer d_proj_out_;    // [M, n_embd]
    CudaBuffer d_ffn_gate_;    // [M, n_ff]
    CudaBuffer d_ffn_up_;      // [M, n_ff]
    CudaBuffer d_ple_raw_;     // raw gathered PLE rows [M, row_bytes]
    CudaBuffer d_ple_tok_;     // [M, n_layers * d_ple]
    CudaBuffer d_ple_proj_;    // [M, n_layers * d_ple]
    CudaBuffer d_ple_all_;     // [n_layers, M, d_ple]
    CudaBuffer d_ple_gate_;    // [M, d_ple]
    CudaBuffer d_h_nextn_;     // [max(M_out, 32), n_embd]
    CudaBuffer d_logits_;      // [M_out, n_vocab]
    CudaBuffer d_greedy_ids_;  // [128] GPU fused argmax token IDs
    CudaBuffer d_lm_argmax_scratch_; // [512 KiB] block top-1 scratch for fused zero-logits argmax LM head
    CudaBuffer d_split_kv_;    // Split-KV FlashDecoding scratch
    CudaBuffer d_attn_counters_; // [64] int32 zero-initialized counters for single-launch GQA Split-KV FlashDecoding
    CudaBuffer d_f16_w_scratch_;
    CudaBuffer d_f16_x_scratch_;
    CudaBuffer d_f16_y_scratch_;
    CudaBuffer d_q8_x_;        // DP4A / small-M INT8 TC Q8_1 activation scratch
    CudaBuffer d_q8k_x_;       // Prefill INT8 TC Q8_K super-block activation scratch
    CudaBuffer d_fp8_scales_;  // Device float pool: [0..1023] per-tensor W scales, [1024..1027] dynamic X scales

    // Single-token decode, multi-M (2..32) Tree/Linear verify, B (2..128) Batched Decode & Prefill pruned-tail CUDA Graphs
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
    cudaGraph_t decode_graph_greedy_ = nullptr;
    cudaGraphExec_t decode_graph_greedy_exec_ = nullptr;
    cudaGraph_t verify_graphs_[33]{};
    cudaGraphExec_t verify_graph_execs_[33]{};
    cudaGraph_t verify_graphs_greedy_[33]{};
    cudaGraphExec_t verify_graph_greedy_execs_[33]{};
    cudaGraph_t batch_graphs_[129]{};
    cudaGraphExec_t batch_graph_execs_[129]{};
    cudaGraph_t batch_graphs_greedy_[129]{};
    cudaGraphExec_t batch_graph_greedy_execs_[129]{};
    cudaGraph_t tail_graph_ = nullptr;
    cudaGraphExec_t tail_graph_exec_ = nullptr;
    const PagedKVCache* graph_kv_ptr_ = nullptr;
    uint32_t cuda_graph_hits_ = 0;
};

class GenericTransformerModel : public InferenceModel {
public:
    GenericTransformerModel() = default;
    ~GenericTransformerModel() override { unload(); }

    const ModelConfig& config() const override { return cfg_; }
    KVCacheConfig build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const override;

    Status load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) override;
    Status load_safetensors(const SafetensorsModel& st, TieredMemoryManager& mem) override;
    void unload() override;

    Status forward(const ForwardRequest& req,
                   PagedKVCache& kv,
                   cudaStream_t stream,
                   ForwardResult& out) override;

    ManagedTensor* token_embd_tensor() const override { return w_tok_embd_; }
    uint32_t cuda_graph_hits() const override { return 0; }

private:
    struct LayerWeights {
        ManagedTensor* attn_norm = nullptr;
        ManagedTensor* wq = nullptr;
        ManagedTensor* wk = nullptr;
        ManagedTensor* wv = nullptr;
        ManagedTensor* wo = nullptr;
        ManagedTensor* q_norm = nullptr;
        ManagedTensor* k_norm = nullptr;

        ManagedTensor* ffn_norm = nullptr;
        ManagedTensor* ffn_gate = nullptr;
        ManagedTensor* ffn_up = nullptr;
        ManagedTensor* ffn_down = nullptr;

        // Optional MoE weights (DeepSeek / Qwen MoE)
        ManagedTensor* moe_router = nullptr;
        std::vector<ManagedTensor*> exp_gate;
        std::vector<ManagedTensor*> exp_up;
        std::vector<ManagedTensor*> exp_down;
    };

    void ensure_scratch(int max_tokens, int max_out);

    ModelConfig cfg_;
    TieredMemoryManager* mem_ = nullptr;
    CublasHandle cublas_;

    ManagedTensor* w_tok_embd_ = nullptr;
    ManagedTensor* w_output_ = nullptr;
    ManagedTensor* w_output_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    int scratch_max_tok_ = 0;
    int scratch_max_out_ = 0;
    CudaBuffer d_tok_ids_;
    CudaBuffer d_positions_;
    CudaBuffer d_kv_base_pos_; // Single int32 base KV slot for Tree/Linear verify graph
    CudaBuffer d_tree_mask_;   // Up to 16 uint32 ancestor bitmasks for Tree Speculation
    CudaBuffer d_batch_kv_starts_; // [16] int32 KV base slots for batched multi-sequence decode
    CudaBuffer d_batch_kv_slots_;  // [16] int32 KV write slots for batched multi-sequence decode
    CudaBuffer d_batch_kv_lens_;   // [16] int32 KV lengths for batched multi-sequence decode
    CudaBuffer d_hidden_;
    CudaBuffer d_norm_;
    CudaBuffer d_q_;
    CudaBuffer d_k_;
    CudaBuffer d_v_;
    CudaBuffer d_attn_out_;
    CudaBuffer d_proj_out_;
    CudaBuffer d_ffn_gate_;
    CudaBuffer d_ffn_up_;
    CudaBuffer d_moe_logits_;
    CudaBuffer d_moe_idx_;
    CudaBuffer d_moe_w_;
    CudaBuffer d_moe_acc_;
    CudaBuffer d_h_nextn_;
    CudaBuffer d_logits_;
    CudaBuffer d_split_kv_;
    CudaBuffer d_f16_w_scratch_;
    CudaBuffer d_f16_x_scratch_;
};

} // namespace sonic
