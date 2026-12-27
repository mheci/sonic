#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/gguf.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"
#include "sonic/model.h"
#include "sonic/mtp.h"
#include "sonic/multimodal.h"
#include "sonic/safetensors.h"
#include "sonic/tiered_memory.h"
#include "sonic/tokenizer.h"
#include "sonic/types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sonic {

struct LoadOptions {
    std::string model_path;
    std::string mmproj_path; // Optional (auto-detected if empty and auto_discover_companions=true)
    std::string mtp_path;    // Optional
    bool auto_discover_companions = false;

    int max_context = 4096;
    MemoryTierMode tier_mode = MemoryTierMode::AUTO;
    KVCacheDType kv_dtype = KVCacheDType::F16;
    bool lm_head_q4 = false; // Optional: group-32 INT4 LM Head (31.5% smaller & ~1.6x faster M=1 LM Head!)
    size_t vram_budget_bytes = 0; // 0 = auto
    size_t ram_cache_bytes = 4ULL * 1024 * 1024 * 1024;
};

struct GenerateRequest {
    std::string prompt;
    std::vector<ChatMessage> messages; // If non-empty, formatted using tokenizer chat template
    std::string tools_json;
    std::vector<std::string> image_paths;
    std::vector<std::string> audio_paths;

    int max_tokens = 256;
    kernels::SampleParams sampling;
    bool use_mtp = false;
    bool use_spec_tree = false;   // 16-node Spine+Sibling Tree Verification (1 root + 8 spine + 7 top-2 siblings)
    bool use_spec_hybrid = false; // O(1) Suffix-Automaton / Prompt-Lookup + MTP fallback (100% lossless!)
    int mtp_draft_tokens = 4;
    bool enable_thinking = false;
    bool reset_kv = true;
    bool reuse_prefix_kv = true;
    std::vector<std::string> stop_strings;
};

struct TokenDelta {
    int32_t token_id = 0;
    std::string text;
    bool is_eos = false;
    double elapsed_ms = 0.0;
};

struct GenerateResult {
    std::string text;
    std::vector<int32_t> generated_tokens;
    int prompt_tokens = 0;
    int prefix_cached_tokens = 0;
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_sec = 0.0;
    double decode_tok_per_sec = 0.0;
    double vision_encode_ms = 0.0;
    double audio_encode_ms = 0.0;
    double mtp_acceptance_rate = 0.0;
    double mtp_speedup = 1.0;
    std::string finish_reason = "stop";
};

using TokenCallback = std::function<bool(const TokenDelta&)>; // return false to stop early

class SonicEngine {
public:
    SonicEngine() = default;
    ~SonicEngine() { unload(); }

    SonicEngine(const SonicEngine&) = delete;
    SonicEngine& operator=(const SonicEngine&) = delete;

    Status load(const LoadOptions& opts);
    void unload();

    bool is_loaded() const { return model_ != nullptr; }
    const ModelConfig& model_config() const;
    const Tokenizer& tokenizer() const { return tokenizer_; }
    const LoadOptions& load_options() const { return opts_; }
    TieredMemoryManager& memory_manager() { return mem_; }
    PagedKVCache& kv_cache() { return kv_; }
    Gemma4Multimodal& multimodal() { return mm_; }
    Gemma4MtpDrafter& mtp() { return mtp_; }

    Status generate(const GenerateRequest& req,
                    GenerateResult& out,
                    const TokenCallback& on_token = nullptr);

    // Extract normalized embedding vector for text (/v1/embeddings)
    Status embed(const std::string& text, std::vector<float>& out_embedding);

    // Direct synthetic benchmark helper (prefill + decode on exact token counts)
    Status benchmark_tokens(int n_prompt,
                            int n_gen,
                            bool use_mtp,
                            int mtp_k,
                            double& out_pp_tps,
                            double& out_tg_tps,
                            double& out_mtp_accept);

    // Continuous Batched Multi-Agent Decode benchmark (B = 1..16 independent KV sequences, verifying seq 0 exact parity!)
    Status benchmark_batched_decode(int batch_size,
                                    int n_steps,
                                    double& out_agg_tps,
                                    double& out_per_seq_tps,
                                    bool& out_seq0_exact);

    Status save_kv_prefix(const std::string& path);
    Status load_kv_prefix(const std::string& path);

    void cancel();
    TelemetrySnapshot telemetry() const;

private:
    Status prefill_prompt_with_multimodal(const std::vector<int32_t>& prompt_tokens,
                                          const std::vector<MultimodalEmbeddings>& images,
                                          const std::vector<MultimodalEmbeddings>& audios,
                                          bool reuse_prefix,
                                          int& out_cached,
                                          ForwardResult& out_fwd);

    LoadOptions opts_;
    GGUFFile gguf_;
    SafetensorsModel safetensors_;
    Tokenizer tokenizer_;
    TieredMemoryManager mem_;
    PagedKVCache kv_;
    std::unique_ptr<InferenceModel> model_;
    Gemma4Multimodal mm_;
    Gemma4MtpDrafter mtp_;

    CudaStream compute_stream_;
    CudaBuffer d_sample_scratch_;
    CudaBuffer d_mm_mixed_; // Mixed text + multimodal embeddings buffer

    std::vector<int32_t> last_prompt_tokens_;
    std::atomic<bool> cancel_{false};
    mutable std::mutex exec_mu_;

    // Last measured rates for telemetry
    std::atomic<double> last_pp_tps_{0.0};
    std::atomic<double> last_tg_tps_{0.0};
    std::atomic<uint32_t> active_seqs_{0};
};

} // namespace sonic
