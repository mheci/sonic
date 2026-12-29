#include "sonic/model.h"
#include "sonic/sonic_format.h"
#include "sonic/sparse_kv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace sonic::kernels {
void build_repacked_q6_k_hot_tiles(const void* full_w_repacked,
                                   const int32_t* d_hot_ids,
                                   void* dst_hot_repacked,
                                   int n_hot, int K,
                                   cudaStream_t stream);
void matmul_repacked_q6_k_m1_hot_adaptive_argmax_v3(const void* hot_w_repacked,
                                                    const int32_t* d_hot_ids,
                                                    int n_hot,
                                                    const void* full_w_repacked,
                                                    int N_full,
                                                    const BlockQ8_1* X_q8,
                                                    int32_t* d_out_id,
                                                    void* d_scratch,
                                                    float margin_thresh,
                                                    int K,
                                                    cudaStream_t stream);
void build_q4_g32_hot_rows(const void* full_qs,
                           const void* full_scales_f16,
                           const int32_t* d_hot_ids,
                           void* dst_hot_qs,
                           void* dst_hot_scales_f16,
                           int n_hot, int K,
                           cudaStream_t stream);
void matmul_q4_g32_q8_1_m1_hot_adaptive_argmax(const void* hot_qs,
                                               const void* hot_scales_f16,
                                               const int32_t* d_hot_ids,
                                               int n_hot,
                                               const void* full_qs,
                                               const void* full_scales_f16,
                                               int N_full,
                                               const BlockQ8_1* X_q8,
                                               int32_t* d_out_id,
                                               void* d_scratch,
                                               float margin_thresh,
                                               int K,
                                               cudaStream_t stream);
} // namespace sonic::kernels

namespace sonic {

namespace {

bool env_flag_set_m(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    const bool set = (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr && buf[0] != '\0' && buf[0] != '0');
    if (buf) free(buf);
    return set;
#else
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
#endif
}

float env_float_or_m(const char* name, float def_val) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    float out = def_val;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr && buf[0] != '\0') {
        out = static_cast<float>(std::atof(buf));
    }
    if (buf) free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? static_cast<float>(std::atof(v)) : def_val;
#endif
}

struct Gemma4ExtraState {
    cudaEvent_t ple_gather_ev = nullptr;
    bool ple_gather_pending = false;

    sparse_kv::SparseKVConfig sparse_cfg = sparse_kv::SparseKVConfig::from_env();
    sparse_kv::SonicSparseKVWorkspace sparse_ws;

    // Two-Stage Lossless Adaptive Hot-Vocab LM Head (Q6_K 69.5 MB OR Q4_G32 45 MB VRAM)
    CudaBuffer d_hot_lm_w;
    CudaBuffer d_hot_lm_q4_qs;
    CudaBuffer d_hot_lm_q4_sc;
    CudaBuffer d_hot_lm_ids;
    int n_hot_lm = 0;
    int n_hot_lm_q4 = 0;
    float hot_margin_thresh = 6.0f;

    // .sonic (SNCM v1) per-tensor format tracking & zero-copy SONIC_Q4_G32 LM Head pointers
    std::unordered_map<const ManagedTensor*, SonicWeightFormat> sonic_formats;
    const void* sonic_q4_lm_qs = nullptr;
    const void* sonic_q4_lm_scales = nullptr;
    bool is_sonic_loaded = false;

    Gemma4ExtraState() {
        SONIC_CUDA_CHECK(cudaEventCreateWithFlags(&ple_gather_ev, cudaEventDisableTiming));
        hot_margin_thresh = env_float_or_m("SONIC_HOT_LM_THRESH", 6.0f);
    }

    ~Gemma4ExtraState() {
        if (ple_gather_ev) {
            cudaEventDestroy(ple_gather_ev);
            ple_gather_ev = nullptr;
        }
    }

    SonicWeightFormat fmt_of(const ManagedTensor* t) const {
        if (!t || sonic_formats.empty()) return SonicWeightFormat::RAW_F32;
        auto it = sonic_formats.find(t);
        return (it != sonic_formats.end()) ? it->second : SonicWeightFormat::RAW_F32;
    }

    bool is_q3(const ManagedTensor* t) const {
        return fmt_of(t) == SonicWeightFormat::SONIC_Q3_G64;
    }

    bool is_q4_g32(const ManagedTensor* t) const {
        return fmt_of(t) == SonicWeightFormat::SONIC_Q4_G32;
    }

    // Zero-bubble synchronization of TieredMemoryManager's single pinned row_staging_ buffer:
    // waits ONLY for the previous chunk's H2D DMA (recorded before compute) before overwriting staging!
    Status safe_gather_ple(TieredMemoryManager* mem,
                           ManagedTensor* t,
                           const int32_t* host_row_ids,
                           int n_rows,
                           void* dst_gpu,
                           cudaStream_t stream) {
        if (ple_gather_pending && ple_gather_ev) {
            SONIC_CUDA_CHECK(cudaEventSynchronize(ple_gather_ev));
            ple_gather_pending = false;
        }
        Status gs = mem->gather_raw_rows_to_gpu(t, host_row_ids, n_rows, dst_gpu, stream);
        if (gs && ple_gather_ev) {
            SONIC_CUDA_CHECK(cudaEventRecord(ple_gather_ev, stream));
            ple_gather_pending = true;
        }
        return gs;
    }

    void ensure_sparse_ws(const PagedKVCache& kv, const ModelConfig& cfg) {
        if (!sparse_cfg.enabled()) return;
        int max_pages = 0;
        for (int il = 0; il < cfg.n_layers; ++il) {
            if (!cfg.is_swa[il] && kv.layer_has_sparse_index(il)) {
                max_pages = std::max(max_pages, kv.layer_max_pages(il));
            }
        }
        if (max_pages > 0) {
            sparse_ws.ensure_capacity(kv.n_kv_heads(), max_pages, sparse_cfg.max_selected_pages());
        }
    }

    void build_hot_lm_head(const ManagedTensor* w_output,
                           const std::vector<std::string>* vocab_tokens,
                           int n_vocab, int n_embd) {
        d_hot_lm_w.free();
        d_hot_lm_ids.free();
        n_hot_lm = 0;
        if (env_flag_set_m("SONIC_DISABLE_HOT_LM")) return;
        if (!w_output || !w_output->repacked || w_output->meta.dtype != DType::Q6_K || !w_output->gpu_ptr) return;
        if (n_vocab < 65536 || (n_embd & 255) != 0) return;

        constexpr int kHotN = 32768; // 69.5 MB VRAM, ~0.28 ms M=1 scan!
        std::vector<int32_t> hot_ids;
        hot_ids.reserve(kHotN);
        std::vector<uint8_t> seen(static_cast<size_t>(n_vocab), 0);
        auto add_id = [&](int32_t id) {
            if (id >= 0 && id < n_vocab && !seen[static_cast<size_t>(id)] &&
                static_cast<int>(hot_ids.size()) < kHotN) {
                seen[static_cast<size_t>(id)] = 1;
                hot_ids.push_back(id);
            }
        };

        // 1. Always include special/control tokens & lowest 256 byte/control IDs
        for (int32_t id = 0; id < std::min(512, n_vocab); ++id) add_id(id);
        if (vocab_tokens && static_cast<int>(vocab_tokens->size()) == n_vocab) {
            for (int32_t id = 0; id < n_vocab && static_cast<int>(hot_ids.size()) < kHotN; ++id) {
                const std::string& s = (*vocab_tokens)[static_cast<size_t>(id)];
                if (s.size() >= 3 && s.front() == '<' && s.back() == '>') add_id(id);
            }
            // 2. Include ASCII / code / digits / punctuation / English subwords in frequency (ID) order
            for (int32_t id = 0; id < n_vocab && static_cast<int>(hot_ids.size()) < kHotN; ++id) {
                const std::string& s = (*vocab_tokens)[static_cast<size_t>(id)];
                bool ascii_or_sp = !s.empty();
                for (size_t i = 0; i < s.size(); ++i) {
                    const unsigned char c = static_cast<unsigned char>(s[i]);
                    if (c < 128) continue;
                    // Allow SentencePiece leading space U+2581 (0xE2 0x96 0x81)
                    if (c == 0xE2 && i + 2 < s.size() &&
                        static_cast<unsigned char>(s[i + 1]) == 0x96 &&
                        static_cast<unsigned char>(s[i + 2]) == 0x81) {
                        i += 2;
                        continue;
                    }
                    ascii_or_sp = false;
                    break;
                }
                if (ascii_or_sp) add_id(id);
            }
        }
        // 3. Fill any remaining slots in ascending vocab-frequency ID order
        for (int32_t id = 0; id < n_vocab && static_cast<int>(hot_ids.size()) < kHotN; ++id) {
            add_id(id);
        }
        const int aligned_n = static_cast<int>(hot_ids.size()) & ~15;
        if (aligned_n <= 0) return;
        hot_ids.resize(static_cast<size_t>(aligned_n));

        d_hot_lm_ids.allocate(static_cast<size_t>(aligned_n) * sizeof(int32_t));
        d_hot_lm_w.allocate(kernels::repacked_q6_k_bytes(aligned_n, n_embd));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_lm_ids.data(), hot_ids.data(),
                                    static_cast<size_t>(aligned_n) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice));
        kernels::build_repacked_q6_k_hot_tiles(w_output->gpu_ptr, d_hot_lm_ids.as<int32_t>(),
                                               d_hot_lm_w.data(), aligned_n, n_embd, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        n_hot_lm = aligned_n;
    }

    void build_hot_q4_lm_head(const void* full_qs, const void* full_scales,
                              const std::vector<std::string>* vocab_tokens,
                              int n_vocab, int n_embd) {
        d_hot_lm_q4_qs.free();
        d_hot_lm_q4_sc.free();
        d_hot_lm_ids.free();
        n_hot_lm_q4 = 0;
        if (env_flag_set_m("SONIC_DISABLE_HOT_LM")) return;
        if (!full_qs || !full_scales || n_vocab < 65536 || (n_embd & 31) != 0) return;

        constexpr int kHotN = 32768; // 45 MiB VRAM -> ~0.18 ms M=1 scan!
        std::vector<int32_t> hot_ids;
        hot_ids.reserve(kHotN);
        std::vector<uint8_t> seen(static_cast<size_t>(n_vocab), 0);
        auto add_id = [&](int32_t id) {
            if (id >= 0 && id < n_vocab && !seen[static_cast<size_t>(id)] &&
                static_cast<int>(hot_ids.size()) < kHotN) {
                seen[static_cast<size_t>(id)] = 1;
                hot_ids.push_back(id);
            }
        };
        for (int32_t id = 0; id < std::min(512, n_vocab); ++id) add_id(id);
        if (vocab_tokens && static_cast<int>(vocab_tokens->size()) == n_vocab) {
            for (int32_t id = 0; id < n_vocab && static_cast<int>(hot_ids.size()) < kHotN; ++id) {
                const std::string& s = (*vocab_tokens)[static_cast<size_t>(id)];
                if (s.size() >= 3 && s.front() == '<' && s.back() == '>') add_id(id);
            }
        }
        for (int32_t id = 0; id < n_vocab && static_cast<int>(hot_ids.size()) < kHotN; ++id) {
            add_id(id);
        }
        const int aligned_n = static_cast<int>(hot_ids.size()) & ~15;
        if (aligned_n <= 0) return;
        hot_ids.resize(static_cast<size_t>(aligned_n));

        d_hot_lm_ids.allocate(static_cast<size_t>(aligned_n) * sizeof(int32_t));
        d_hot_lm_q4_qs.allocate(static_cast<size_t>(aligned_n) * (n_embd >> 5) * 16);
        d_hot_lm_q4_sc.allocate(static_cast<size_t>(aligned_n) * (n_embd >> 5) * sizeof(uint16_t));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_lm_ids.data(), hot_ids.data(),
                                    static_cast<size_t>(aligned_n) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice));
        kernels::build_q4_g32_hot_rows(full_qs, full_scales, d_hot_lm_ids.as<int32_t>(),
                                       d_hot_lm_q4_qs.data(), d_hot_lm_q4_sc.data(),
                                       aligned_n, n_embd, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        n_hot_lm_q4 = aligned_n;
    }
};

std::mutex g_extra_state_mu;
std::unordered_map<const Gemma4Model*, std::unique_ptr<Gemma4ExtraState>> g_extra_states;
std::unordered_map<const InferenceModel*, const SonicFormatFile*> g_pending_sonic_files;

Gemma4ExtraState& extra_state_for(const Gemma4Model* m) {
    std::lock_guard<std::mutex> lk(g_extra_state_mu);
    auto& ptr = g_extra_states[m];
    if (!ptr) ptr = std::make_unique<Gemma4ExtraState>();
    return *ptr;
}

void destroy_extra_state_for(const Gemma4Model* m) {
    std::lock_guard<std::mutex> lk(g_extra_state_mu);
    g_extra_states.erase(m);
}

const SonicFormatFile* take_pending_sonic_file(const InferenceModel* m) {
    std::lock_guard<std::mutex> lk(g_extra_state_mu);
    auto it = g_pending_sonic_files.find(m);
    if (it == g_pending_sonic_files.end()) return nullptr;
    const SonicFormatFile* sf = it->second;
    g_pending_sonic_files.erase(it);
    return sf;
}

struct PrefillGraphKey {
    const void* model;
    const void* kv;
    int M;
    int start_pos;
    bool prune_shared;
    bool skip_shared;
    bool operator==(const PrefillGraphKey& o) const {
        return model == o.model && kv == o.kv && M == o.M && start_pos == o.start_pos &&
               prune_shared == o.prune_shared && skip_shared == o.skip_shared;
    }
};

struct PrefillGraphKeyHash {
    size_t operator()(const PrefillGraphKey& k) const {
        size_t h = reinterpret_cast<uintptr_t>(k.model) ^ (reinterpret_cast<uintptr_t>(k.kv) << 1);
        h ^= static_cast<size_t>(k.M) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.start_pos) * 0xbf58476d1ce4e5b9ULL;
        h ^= (static_cast<size_t>(k.prune_shared) << 1) | static_cast<size_t>(k.skip_shared);
        return h;
    }
};

struct PrefillGraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    int seen_count = 0;
};

std::mutex g_prefill_graph_mu;
std::unordered_map<PrefillGraphKey, PrefillGraphEntry, PrefillGraphKeyHash> g_prefill_graphs;

void clear_prefill_graphs_for_model(const void* model) {
    std::lock_guard<std::mutex> lk(g_prefill_graph_mu);
    for (auto it = g_prefill_graphs.begin(); it != g_prefill_graphs.end(); ) {
        if (it->first.model == model) {
            if (it->second.exec) cudaGraphExecDestroy(it->second.exec);
            if (it->second.graph) cudaGraphDestroy(it->second.graph);
            it = g_prefill_graphs.erase(it);
        } else {
            ++it;
        }
    }
}

bool sonic_profile_enabled_m() {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    const bool set = (_dupenv_s(&buf, &len, "SONIC_PROFILE") == 0 && buf != nullptr && buf[0] != '\0');
    if (buf) free(buf);
    return set;
#else
    const char* v = std::getenv("SONIC_PROFILE");
    return v != nullptr && v[0] != '\0';
#endif
}

ModelArch parse_arch_name(const std::string& a) {
    if (a == "gemma4") return ModelArch::GEMMA4;
    if (a == "gemma4-assistant") return ModelArch::GEMMA4_ASSISTANT;
    if (a == "muse-glimmer" || a == "muse_glimmer" || a == "MuseGlimmerForCausalLM") {
        return ModelArch::MUSE_GLIMMER;
    }
    if (a == "llama" || a == "LlamaForCausalLM") return ModelArch::LLAMA;
    if (a == "qwen2" || a == "Qwen2ForCausalLM") return ModelArch::QWEN2;
    if (a == "qwen3" || a == "qwen3moe" || a == "Qwen3ForCausalLM") return ModelArch::QWEN3;
    if (a == "mistral" || a == "MistralForCausalLM") return ModelArch::MISTRAL;
    if (a == "deepseek2" || a == "deepseek" || a == "DeepseekV2ForCausalLM" || a == "DeepseekV3ForCausalLM") {
        return ModelArch::DEEPSEEK;
    }
    return ModelArch::LLAMA;
}

} // namespace

ModelConfig parse_config_from_gguf(const GGUFFile& gguf) {
    ModelConfig cfg;
    cfg.arch_name = gguf.get_str("general.architecture", "llama");
    cfg.model_name = gguf.get_str("general.name", cfg.arch_name);
    cfg.arch = parse_arch_name(cfg.arch_name);

    const std::string p = cfg.arch_name + ".";
    cfg.n_layers    = static_cast<int>(gguf.get_u32(p + "block_count", 32));
    cfg.n_embd      = static_cast<int>(gguf.get_u32(p + "embedding_length", 2560));
    cfg.n_ff        = static_cast<int>(gguf.get_u32(p + "feed_forward_length", 10240));
    cfg.n_heads     = static_cast<int>(gguf.get_u32(p + "attention.head_count", 8));
    cfg.n_kv_heads  = static_cast<int>(gguf.get_u32(p + "attention.head_count_kv", static_cast<uint32_t>(cfg.n_heads)));
    cfg.max_context = static_cast<int>(gguf.get_u32(p + "context_length", 8192));
    cfg.rms_eps     = gguf.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_freq_base     = gguf.get_f32(p + "rope.freq_base", 1000000.0f);
    cfg.rope_freq_base_swa = gguf.get_f32(p + "rope.freq_base_swa", 10000.0f);
    cfg.final_logit_softcapping = gguf.get_f32(p + "final_logit_softcapping", 0.0f);

    cfg.head_dim = static_cast<int>(gguf.get_u32(p + "attention.key_length",
                                                 static_cast<uint32_t>(cfg.n_embd / std::max(1, cfg.n_heads))));
    cfg.head_dim_swa = static_cast<int>(gguf.get_u32(p + "attention.key_length_swa",
                                                     static_cast<uint32_t>(cfg.head_dim)));
    cfg.rope_dim     = static_cast<int>(gguf.get_u32(p + "rope.dimension_count", static_cast<uint32_t>(cfg.head_dim)));
    cfg.rope_dim_swa = static_cast<int>(gguf.get_u32(p + "rope.dimension_count_swa", static_cast<uint32_t>(cfg.head_dim_swa)));

    cfg.swa_window       = static_cast<int>(gguf.get_u32(p + "attention.sliding_window", 0));
    cfg.shared_kv_layers = static_cast<int>(gguf.get_u32(p + "attention.shared_kv_layers", 0));
    cfg.n_embd_per_layer = static_cast<int>(gguf.get_u32(p + "embedding_length_per_layer_input", 0));
    cfg.n_experts        = static_cast<int>(gguf.get_u32(p + "expert_count", 0));
    cfg.n_experts_used   = static_cast<int>(gguf.get_u32(p + "expert_used_count", 0));
    cfg.n_ff_exp         = static_cast<int>(gguf.get_u32(p + "expert_feed_forward_length", static_cast<uint32_t>(cfg.n_ff)));

    if (const auto* tok = gguf.find_tensor("token_embd.weight")) {
        cfg.n_vocab = static_cast<int>(tok->dims[1]);
    } else if (const auto* kv = gguf.find_kv("tokenizer.ggml.tokens")) {
        cfg.n_vocab = static_cast<int>(kv->arr_str.size());
    }

    if (const auto* pat = gguf.find_kv(p + "attention.sliding_window_pattern")) {
        if (!pat->arr_bool.empty()) {
            cfg.is_swa = pat->arr_bool;
        } else if (!pat->arr_u32.empty()) {
            cfg.is_swa.resize(pat->arr_u32.size());
            for (size_t i = 0; i < pat->arr_u32.size(); ++i) cfg.is_swa[i] = (pat->arr_u32[i] != 0u);
        } else if (!pat->arr_i32.empty()) {
            cfg.is_swa.resize(pat->arr_i32.size());
            for (size_t i = 0; i < pat->arr_i32.size(); ++i) cfg.is_swa[i] = (pat->arr_i32[i] != 0);
        }
    }
    if (static_cast<int>(cfg.is_swa.size()) != cfg.n_layers) {
        if (cfg.arch == ModelArch::MUSE_GLIMMER) {
            const uint32_t n_pat = gguf.get_u32(p + "attention.sliding_window_pattern", 4u);
            cfg.is_swa.resize(cfg.n_layers);
            for (int il = 0; il < cfg.n_layers; ++il) {
                cfg.is_swa[il] = (n_pat == 0u) || (static_cast<uint32_t>(il) % n_pat < (n_pat - 1u));
            }
        } else {
            cfg.is_swa.assign(cfg.n_layers, false);
        }
    }

    cfg.kv_source.resize(cfg.n_layers);
    const int n_kv_from_start = cfg.n_layers - cfg.shared_kv_layers;
    for (int il = 0; il < cfg.n_layers; ++il) {
        if (il < n_kv_from_start || cfg.shared_kv_layers <= 0) {
            cfg.kv_source[il] = il;
        } else {
            // Gemma 4 shared KV rule: share last KV-owning layer of same SWA type
            cfg.kv_source[il] = n_kv_from_start - (cfg.is_swa[il] ? 2 : 1);
        }
    }

    if (cfg.arch == ModelArch::GEMMA4 || cfg.arch == ModelArch::GEMMA4_ASSISTANT) {
        cfg.attn_scale = 1.0f;
        cfg.use_geglu = true;
        cfg.neox_rope = true;
        cfg.scale_embeddings = true;
        cfg.tie_word_embeddings = true;
    } else if (cfg.arch == ModelArch::MUSE_GLIMMER) {
        cfg.post_norm_eps = 1e-8f;
        cfg.logit_scale = gguf.get_f32(p + "logit_scale", 1.0f);
        cfg.final_logit_softcapping = gguf.get_f32(p + "final_logit_softcapping", 20.0f);
        cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        cfg.use_geglu = false;
        cfg.neox_rope = false;
        cfg.scale_embeddings = false;
        cfg.norm_embeddings = true;
        cfg.has_attn_gate = true;
        cfg.tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);
        cfg.rope_freq_base_swa = gguf.get_f32(p + "rope.freq_base_swa", cfg.rope_freq_base);
        cfg.has_rope = cfg.is_swa;
    } else {
        cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        cfg.use_geglu = false;
        cfg.neox_rope = (cfg.arch == ModelArch::QWEN2 || cfg.arch == ModelArch::QWEN3);
        cfg.scale_embeddings = false;
        cfg.tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);
    }

    return cfg;
}

ModelConfig parse_config_from_safetensors(const SafetensorsModel& st) {
    ModelConfig cfg;
    const auto& j = st.config();
    std::string mtype = j.at("model_type").as_string("llama");
    if (j.at("architectures").is_array() && !j.at("architectures").as_array().empty()) {
        cfg.arch_name = j.at("architectures").as_array()[0].as_string(mtype);
    } else {
        cfg.arch_name = mtype;
    }
    cfg.model_name = cfg.arch_name;
    cfg.arch = parse_arch_name(mtype);

    cfg.n_layers    = static_cast<int>(j.at("num_hidden_layers").as_i64(32));
    cfg.n_embd      = static_cast<int>(j.at("hidden_size").as_i64(2560));
    cfg.n_ff        = static_cast<int>(j.at("intermediate_size").as_i64(10240));
    cfg.n_heads     = static_cast<int>(j.at("num_attention_heads").as_i64(8));
    cfg.n_kv_heads  = static_cast<int>(j.at("num_key_value_heads").as_i64(cfg.n_heads));
    cfg.n_vocab     = static_cast<int>(j.at("vocab_size").as_i64(32000));
    cfg.max_context = static_cast<int>(j.at("max_position_embeddings").as_i64(8192));
    cfg.rms_eps     = static_cast<float>(j.at("rms_norm_eps").as_double(1e-6));
    cfg.rope_freq_base = static_cast<float>(j.at("rope_theta").as_double(1000000.0));
    cfg.head_dim    = static_cast<int>(j.at("head_dim").as_i64(cfg.n_embd / std::max(1, cfg.n_heads)));
    cfg.head_dim_swa = cfg.head_dim;
    cfg.rope_dim = cfg.head_dim;
    cfg.rope_dim_swa = cfg.head_dim;
    cfg.tie_word_embeddings = j.at("tie_word_embeddings").as_bool(false);
    cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    cfg.is_swa.assign(cfg.n_layers, false);
    cfg.kv_source.resize(cfg.n_layers);
    for (int i = 0; i < cfg.n_layers; ++i) cfg.kv_source[i] = i;
    return cfg;
}

std::unique_ptr<InferenceModel> create_model_for_arch(ModelArch arch) {
    if (arch == ModelArch::GEMMA4) {
        return std::make_unique<Gemma4Model>();
    }
    if (arch == ModelArch::MUSE_GLIMMER) {
        return std::make_unique<MuseGlimmerModel>();
    }
    return std::make_unique<GenericTransformerModel>();
}

void bind_pending_sonic_file(const InferenceModel* model, const SonicFormatFile* sf) {
    std::lock_guard<std::mutex> lk(g_extra_state_mu);
    if (sf) g_pending_sonic_files[model] = sf;
    else g_pending_sonic_files.erase(model);
}

const SonicFormatFile* get_pending_sonic_file(const InferenceModel* model) {
    std::lock_guard<std::mutex> lk(g_extra_state_mu);
    auto it = g_pending_sonic_files.find(model);
    return (it != g_pending_sonic_files.end()) ? it->second : nullptr;
}

bool model_has_sonic_q4_tok_embd(const InferenceModel* model) {
    const auto* g4 = dynamic_cast<const Gemma4Model*>(model);
    if (!g4) return false;
    std::lock_guard<std::mutex> lk(g_extra_state_mu);
    auto it = g_extra_states.find(g4);
    if (it == g_extra_states.end() || !it->second) return false;
    return it->second->is_q4_g32(g4->token_embd_tensor());
}

// ============================================================================
// Gemma4Model Implementation
// ============================================================================

KVCacheConfig Gemma4Model::build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const {
    KVCacheConfig kv;
    kv.n_layers = cfg_.n_layers;
    kv.n_kv_heads = cfg_.n_kv_heads;
    kv.head_dim_global = cfg_.head_dim;
    kv.head_dim_swa = cfg_.head_dim_swa;
    kv.swa_window = cfg_.swa_window;
    kv.max_context = std::min(max_ctx, cfg_.max_context);
    kv.page_tokens = 16;
    kv.dtype = kv_dtype;
    kv.tier_mode = tier;
    kv.is_swa = cfg_.is_swa;
    kv.kv_source = cfg_.kv_source;
    return kv;
}

void Gemma4Model::destroy_cuda_graph() {
    auto kill_g = [](cudaGraphExec_t& ex, cudaGraph_t& gr) {
        if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        if (gr) { cudaGraphDestroy(gr); gr = nullptr; }
    };
    kill_g(decode_graph_exec_, decode_graph_);
    kill_g(decode_graph_greedy_exec_, decode_graph_greedy_);
    for (int m = 0; m <= 32; ++m) {
        kill_g(verify_graph_execs_[m], verify_graphs_[m]);
        kill_g(verify_graph_greedy_execs_[m], verify_graphs_greedy_[m]);
    }
    for (int m = 0; m <= 128; ++m) {
        kill_g(batch_graph_execs_[m], batch_graphs_[m]);
        kill_g(batch_graph_greedy_execs_[m], batch_graphs_greedy_[m]);
    }
    kill_g(tail_graph_exec_, tail_graph_);
    clear_prefill_graphs_for_model(this);
    graph_kv_ptr_ = nullptr;
}

void Gemma4Model::unload() {
    destroy_cuda_graph();
    cublas_.destroy();
    layers_.clear();
    w_tok_embd_ = nullptr;
    w_output_ = nullptr;
    w_output_norm_ = nullptr;
    w_rope_freqs_ = nullptr;
    w_ple_tok_embd_ = nullptr;
    w_ple_model_proj_ = nullptr;
    w_ple_proj_norm_ = nullptr;
    d_tok_ids_.free();
    d_positions_.free();
    d_kv_base_pos_.free();
    d_tree_mask_.free();
    d_batch_kv_starts_.free();
    d_batch_kv_slots_.free();
    d_batch_kv_lens_.free();
    d_hidden_.free();
    d_norm_.free();
    d_q_.free();
    d_k_.free();
    d_v_.free();
    d_attn_out_.free();
    d_proj_out_.free();
    d_ffn_gate_.free();
    d_ffn_up_.free();
    d_ple_raw_.free();
    d_ple_tok_.free();
    d_ple_proj_.free();
    d_ple_all_.free();
    d_ple_gate_.free();
    d_h_nextn_.free();
    d_logits_.free();
    d_greedy_ids_.free();
    d_lm_argmax_scratch_.free();
    d_split_kv_.free();
    d_attn_counters_.free();
    d_f16_w_scratch_.free();
    d_f16_x_scratch_.free();
    d_f16_y_scratch_.free();
    d_q8_x_.free();
    d_q8k_x_.free();
    d_fp8_scales_.free();
    w_lm_q4_qs_.free();
    w_lm_q4_scales_.free();
    use_lm_head_q4_ = false;
    scratch_max_tok_ = 0;
    scratch_max_out_ = 0;
    cuda_graph_hits_ = 0;
    mem_ = nullptr;
    destroy_extra_state_for(this);
}

Status Gemma4Model::load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) {
    const SonicFormatFile* pending_sf = take_pending_sonic_file(this);
    unload();
    auto& extra = extra_state_for(this);

    if (pending_sf != nullptr) {
        // Zero-Copy .sonic (SNCM v1) Fast Path: ZERO load-time repacking, precomputed FP8/INT8 scales!
        const SonicFormatFile& sf = *pending_sf;
        cfg_ = sf.model_config();
        if (cfg_.arch != ModelArch::GEMMA4) {
            return Status::Error(1, "Gemma4Model received non-gemma4 .sonic: " + cfg_.arch_name);
        }
        mem_ = &mem;
        cublas_.create();
        extra.is_sonic_loaded = true;

        uint32_t file_id = 0;
        Status st = mem.register_file(sf.path(), file_id);
        if (!st) return st;

        struct SonicScaleUpload {
            ManagedTensor* handle = nullptr;
            const SonicTensorDesc* desc = nullptr;
        };
        std::vector<SonicScaleUpload> scale_uploads;
        size_t total_row_scales = 0;

        auto load_s = [&](const std::string& name, bool required, bool force_sparse_offload) -> ManagedTensor* {
            const SonicTensorDesc* desc = sf.find_tensor(name);
            if (!desc) {
                if (required) throw std::runtime_error("Missing required Gemma 4 .sonic tensor: " + name);
                return nullptr;
            }
            TensorMeta meta = SonicFormatFile::to_tensor_meta(*desc);
            ManagedTensor* handle = nullptr;
            const bool sparse = force_sparse_offload || desc->is_sparse_offload();
            Status s = mem.register_tensor(meta, file_id, sf.tensor_data(*desc), sparse, &handle);
            if (!s) throw std::runtime_error(s.message);
            handle->repacked = desc->is_repacked();
            handle->sonic_weight_fmt = static_cast<uint8_t>(desc->weight_format());
            extra.sonic_formats[handle] = desc->weight_format();
            if (handle->tier == TensorTier::VRAM && handle->gpu_ptr &&
                (desc->has_fp8_scale() || desc->has_int8_row_scales())) {
                scale_uploads.push_back({handle, desc});
                if (desc->has_int8_row_scales()) {
                    total_row_scales += static_cast<size_t>(desc->dims[1]);
                }
            }
            return handle;
        };

        ManagedTensor* opt_q4_lm = nullptr;
        try {
            w_output_norm_ = load_s("output_norm.weight", true, false);
            w_rope_freqs_  = load_s("rope_freqs.weight", false, false);
            w_tok_embd_    = load_s("token_embd.weight", true, false);
            w_output_      = load_s("output.weight", false, false);
            if (!w_output_) w_output_ = w_tok_embd_;
            if (lm_head_q4_opt_ && !extra.is_q4_g32(w_output_)) {
                opt_q4_lm = load_s("output.q4_g32", false, false);
            }

            if (cfg_.n_embd_per_layer > 0) {
                w_ple_model_proj_ = load_s("per_layer_model_proj.weight", true, false);
                w_ple_proj_norm_  = load_s("per_layer_proj_norm.weight", true, false);
            }

            layers_.resize(cfg_.n_layers);
            for (int i = 0; i < cfg_.n_layers; ++i) {
                auto& lw = layers_[i];
                const std::string p = "blk." + std::to_string(i) + ".";
                const bool owns_kv = (cfg_.kv_source[i] == i);

                lw.attn_norm       = load_s(p + "attn_norm.weight", true, false);
                lw.wq              = load_s(p + "attn_q.weight", true, false);
                lw.wk              = load_s(p + "attn_k.weight", owns_kv, false);
                lw.wv              = load_s(p + "attn_v.weight", false, false);
                lw.wo              = load_s(p + "attn_output.weight", true, false);
                lw.attn_q_norm     = load_s(p + "attn_q_norm.weight", true, false);
                lw.attn_k_norm     = load_s(p + "attn_k_norm.weight", owns_kv, false);
                lw.post_attn_norm  = load_s(p + "post_attention_norm.weight", true, false);

                lw.ffn_norm        = load_s(p + "ffn_norm.weight", true, false);
                lw.ffn_gate        = load_s(p + "ffn_gate.weight", true, false);
                lw.ffn_up          = load_s(p + "ffn_up.weight", true, false);
                lw.ffn_down        = load_s(p + "ffn_down.weight", true, false);
                lw.post_ffw_norm   = load_s(p + "post_ffw_norm.weight", true, false);

                if (cfg_.n_embd_per_layer > 0) {
                    lw.ple_inp_gate  = load_s(p + "inp_gate.weight", true, false);
                    lw.ple_proj      = load_s(p + "proj.weight", true, false);
                    lw.ple_post_norm = load_s(p + "post_norm.weight", true, false);
                }
                lw.layer_out_scale = load_s(p + "layer_output_scale.weight", false, false);
            }

            if (cfg_.n_embd_per_layer > 0) {
                w_ple_tok_embd_ = load_s("per_layer_token_embd.weight", true, true);
            }
        } catch (const std::exception& e) {
            unload();
            return Status::Error(2, e.what());
        }

        all_compute_on_vram_ = (w_tok_embd_->tier == TensorTier::VRAM &&
                                w_output_->tier == TensorTier::VRAM &&
                                w_output_norm_->tier == TensorTier::VRAM &&
                                (!w_ple_model_proj_ || w_ple_model_proj_->tier == TensorTier::VRAM));
        for (const auto& lw : layers_) {
            if (lw.wq->tier != TensorTier::VRAM || lw.wo->tier != TensorTier::VRAM ||
                lw.ffn_gate->tier != TensorTier::VRAM || lw.ffn_up->tier != TensorTier::VRAM ||
                lw.ffn_down->tier != TensorTier::VRAM) {
                all_compute_on_vram_ = false;
                break;
            }
        }

        // Upload precomputed FP8 tensor scales + INT8 per-row scales in ONE single H2D copy!
        std::vector<float> h_scales(1024 + total_row_scales, 0.0f);
        int next_fp8_idx = 0;
        size_t next_row_off = 1024;
        d_fp8_scales_.allocate(h_scales.size() * sizeof(float));
        for (const auto& su : scale_uploads) {
            if (su.desc->has_fp8_scale() && next_fp8_idx < 1000) {
                h_scales[static_cast<size_t>(next_fp8_idx)] = su.desc->fp8_tensor_scale;
                su.handle->d_fp8_scale = d_fp8_scales_.as<float>() + next_fp8_idx;
                ++next_fp8_idx;
            }
            if (su.desc->has_int8_row_scales()) {
                const float* src_sc = sf.tensor_int8_row_scales(*su.desc);
                const size_t n_rows = static_cast<size_t>(su.desc->dims[1]);
                if (src_sc && next_row_off + n_rows <= h_scales.size()) {
                    std::memcpy(h_scales.data() + next_row_off, src_sc, n_rows * sizeof(float));
                    kernels::register_int8_row_scales(su.handle->gpu_ptr, d_fp8_scales_.as<float>() + next_row_off);
                    next_row_off += n_rows;
                }
            }
        }
        SONIC_CUDA_CHECK(cudaMemcpy(d_fp8_scales_.data(), h_scales.data(),
                                    h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Wire zero-copy SONIC_Q4_G32 LM Head if output is SONIC_Q4_G32 or optional output.q4_g32 was loaded
        ManagedTensor* q4_lm_t = extra.is_q4_g32(w_output_) ? w_output_ : opt_q4_lm;
        if (q4_lm_t && q4_lm_t->tier == TensorTier::VRAM && q4_lm_t->gpu_ptr) {
            size_t off_sc = 0, total_b = 0;
            sonic_q4_g32_layout(cfg_.n_vocab, cfg_.n_embd, off_sc, total_b);
            extra.sonic_q4_lm_qs = q4_lm_t->gpu_ptr;
            extra.sonic_q4_lm_scales = static_cast<const uint8_t*>(q4_lm_t->gpu_ptr) + off_sc;
            use_lm_head_q4_ = true;
            extra.build_hot_q4_lm_head(extra.sonic_q4_lm_qs, extra.sonic_q4_lm_scales, nullptr, cfg_.n_vocab, cfg_.n_embd);
        } else if (w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
            extra.build_hot_lm_head(w_output_, nullptr, cfg_.n_vocab, cfg_.n_embd);
        }

        // Reserve 12 MiB of Ada's 24 MiB L2 cache for persistent activations/KV/assistant weights
        {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
                const size_t pin_bytes = std::min<size_t>(12ULL * 1024 * 1024, prop.persistingL2CacheMaxSize);
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
            }
        }

        d_f16_w_scratch_.allocate(56ULL * 1024 * 1024);
        d_f16_x_scratch_.allocate(24ULL * 1024 * 1024);
        d_f16_y_scratch_.allocate(16ULL * 1024 * 1024);
        ensure_scratch(1024, 16);

        {
            const __half ha = __float2half(1.0f), hb = __float2half(0.0f);
            cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                         256, 512, 256, &ha,
                         d_f16_w_scratch_.data(), CUDA_R_16F, 256,
                         d_f16_x_scratch_.data(), CUDA_R_16F, 256,
                         &hb, d_f16_y_scratch_.data(), CUDA_R_16F, 256,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            const float fa = 1.0f, fb = 0.0f;
            cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                         256, 16, 256, &fa,
                         d_f16_w_scratch_.data(), CUDA_R_16F, 256,
                         d_f16_x_scratch_.data(), CUDA_R_16F, 256,
                         &fb, d_f16_y_scratch_.data(), CUDA_R_32F, 256,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                         256, 16, 256, &fa,
                         d_f16_w_scratch_.data(), CUDA_R_16BF, 256,
                         d_f16_x_scratch_.data(), CUDA_R_16BF, 256,
                         &fb, d_f16_y_scratch_.data(), CUDA_R_32F, 256,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cudaDeviceSynchronize();
        }
        return Status::Ok();
    }

    cfg_ = parse_config_from_gguf(gguf);
    if (cfg_.arch != ModelArch::GEMMA4) {
        return Status::Error(1, "Gemma4Model received non-gemma4 GGUF: " + cfg_.arch_name);
    }
    mem_ = &mem;
    cublas_.create();

    uint32_t file_id = 0;
    Status st = mem.register_file(gguf.path(), file_id);
    if (!st) return st;

    auto load_t = [&](const std::string& name, bool required, bool sparse_offload) -> ManagedTensor* {
        const TensorMeta* tm = gguf.find_tensor(name);
        if (!tm) {
            if (required) {
                throw std::runtime_error("Missing required Gemma 4 tensor: " + name);
            }
            return nullptr;
        }
        ManagedTensor* handle = nullptr;
        Status s = mem.register_tensor(*tm, file_id, gguf.tensor_data(*tm), sparse_offload, &handle);
        if (!s) {
            throw std::runtime_error(s.message);
        }
        return handle;
    };

    try {
        // Register tiny norms and compute weights FIRST so they always get VRAM priority!
        w_output_norm_ = load_t("output_norm.weight", true, false);
        w_rope_freqs_  = load_t("rope_freqs.weight", false, false);
        w_tok_embd_    = load_t("token_embd.weight", true, false);
        w_output_      = load_t("output.weight", false, false);
        if (!w_output_) w_output_ = w_tok_embd_;

        if (cfg_.n_embd_per_layer > 0) {
            w_ple_model_proj_ = load_t("per_layer_model_proj.weight", true, false);
            w_ple_proj_norm_  = load_t("per_layer_proj_norm.weight", true, false);
        }

        layers_.resize(cfg_.n_layers);
        for (int i = 0; i < cfg_.n_layers; ++i) {
            auto& lw = layers_[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            const bool owns_kv = (cfg_.kv_source[i] == i);

            lw.attn_norm       = load_t(p + "attn_norm.weight", true, false);
            lw.wq              = load_t(p + "attn_q.weight", true, false);
            lw.wk              = load_t(p + "attn_k.weight", owns_kv, false);
            lw.wv              = load_t(p + "attn_v.weight", false, false);
            lw.wo              = load_t(p + "attn_output.weight", true, false);
            lw.attn_q_norm     = load_t(p + "attn_q_norm.weight", true, false);
            lw.attn_k_norm     = load_t(p + "attn_k_norm.weight", owns_kv, false);
            lw.post_attn_norm  = load_t(p + "post_attention_norm.weight", true, false);

            lw.ffn_norm        = load_t(p + "ffn_norm.weight", true, false);
            lw.ffn_gate        = load_t(p + "ffn_gate.weight", true, false);
            lw.ffn_up          = load_t(p + "ffn_up.weight", true, false);
            lw.ffn_down        = load_t(p + "ffn_down.weight", true, false);
            lw.post_ffw_norm   = load_t(p + "post_ffw_norm.weight", true, false);

            if (cfg_.n_embd_per_layer > 0) {
                lw.ple_inp_gate  = load_t(p + "inp_gate.weight", true, false);
                lw.ple_proj      = load_t(p + "proj.weight", true, false);
                lw.ple_post_norm = load_t(p + "post_norm.weight", true, false);
            }
            lw.layer_out_scale = load_t(p + "layer_output_scale.weight", false, false);
        }

        // Register massive 2.3 GB PLE lookup table LAST with sparse_offload=true!
        // In AUTO/GPU_RAM it lands in pinned RAM; in GPU_NVME/GPU_RAM_NVME it streams directly from NVMe!
        if (cfg_.n_embd_per_layer > 0) {
            w_ple_tok_embd_ = load_t("per_layer_token_embd.weight", true, true);
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(2, e.what());
    }

    // Check if all compute weights (everything except PLE table) are resident in VRAM -> enables CUDA Graph decode!
    all_compute_on_vram_ = (w_tok_embd_->tier == TensorTier::VRAM &&
                            w_output_->tier == TensorTier::VRAM &&
                            w_output_norm_->tier == TensorTier::VRAM &&
                            (!w_ple_model_proj_ || w_ple_model_proj_->tier == TensorTier::VRAM));
    for (const auto& lw : layers_) {
        if (lw.wq->tier != TensorTier::VRAM || lw.wo->tier != TensorTier::VRAM ||
            lw.ffn_gate->tier != TensorTier::VRAM || lw.ffn_up->tier != TensorTier::VRAM ||
            lw.ffn_down->tier != TensorTier::VRAM) {
            all_compute_on_vram_ = false;
            break;
        }
    }

    // Repack all VRAM-resident Q4_K & Q6_K compute weights in-place into sm_89 SuperTileQ4K / SuperTileQ6K
    // using batched async repacking (eliminating 344 serial cudaDeviceSynchronize() stalls!)
    // AND compute exact per-tensor FP8 scales + per-row INT8 scales for 121 TOPS INT8 TC prefill!
    {
        size_t total_row_scales = 0;
        auto count_rows = [&](ManagedTensor* t, bool need_row_scales) {
            if (!t || !need_row_scales || t->tier != TensorTier::VRAM || t->repacked || !t->gpu_ptr) return;
            const int K = static_cast<int>(t->meta.dims[0]);
            const int N = static_cast<int>(t->meta.dims[1]);
            if ((K % 256) != 0 || (N % 16) != 0) return;
            if (t->meta.dtype == DType::Q4_K || t->meta.dtype == DType::Q6_K) {
                total_row_scales += static_cast<size_t>(N);
            }
        };
        for (auto& lw : layers_) {
            count_rows(lw.wq, true);
            count_rows(lw.wk, true);
            count_rows(lw.wv, true);
            count_rows(lw.wo, true);
            count_rows(lw.ffn_gate, true);
            count_rows(lw.ffn_up, true);
            count_rows(lw.ffn_down, true);
            count_rows(lw.ple_inp_gate, true);
            count_rows(lw.ple_proj, true);
        }

        d_fp8_scales_.allocate((1024 + total_row_scales) * sizeof(float));
        d_fp8_scales_.zero();
        int next_scale_idx = 0;
        size_t next_row_scale_off = 1024;

        struct PendingRepack {
            ManagedTensor* t;
            CudaBuffer dst;
            float* d_fp8_sc;
            float* d_row_sc;
        };
        std::vector<PendingRepack> pending;
        size_t pending_bytes = 0;
        constexpr size_t FLUSH_LIMIT_BYTES = 128ULL * 1024 * 1024;

        auto flush_pending = [&]() {
            if (pending.empty()) return;
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            for (auto& p : pending) {
                mem.replace_vram_buffer(p.t, std::move(p.dst), true);
                p.t->d_fp8_scale = p.d_fp8_sc;
                if (p.d_row_sc) {
                    kernels::register_int8_row_scales(p.t->gpu_ptr, p.d_row_sc);
                }
            }
            pending.clear();
            pending_bytes = 0;
        };

        auto repack_one = [&](ManagedTensor* t, bool need_row_scales) {
            if (!t || t->tier != TensorTier::VRAM || t->repacked || !t->gpu_ptr) return;
            const int K = static_cast<int>(t->meta.dims[0]);
            const int N = static_cast<int>(t->meta.dims[1]);
            if ((K % 256) != 0 || (N % 16) != 0) return;
            if (t->meta.dtype != DType::Q4_K && t->meta.dtype != DType::Q6_K) return;

            const size_t dst_bytes = (t->meta.dtype == DType::Q4_K)
                                         ? kernels::repacked_q4_k_bytes(N, K)
                                         : kernels::repacked_q6_k_bytes(N, K);
            if (!pending.empty() && pending_bytes + dst_bytes > FLUSH_LIMIT_BYTES) {
                flush_pending();
            }

            float* d_sc = (next_scale_idx < 1000) ? (d_fp8_scales_.as<float>() + next_scale_idx++) : nullptr;
            float* d_row_sc = nullptr;
            if (need_row_scales && next_row_scale_off + static_cast<size_t>(N) <= 1024 + total_row_scales) {
                d_row_sc = d_fp8_scales_.as<float>() + next_row_scale_off;
                next_row_scale_off += static_cast<size_t>(N);
            }

            CudaBuffer dst(dst_bytes);
            if (t->meta.dtype == DType::Q4_K) {
                kernels::repack_q4_k(t->gpu_ptr, dst.data(), N, K, nullptr, d_sc);
                if (d_row_sc) {
                    kernels::compute_repacked_q4_k_row_scales(dst.data(), d_row_sc, N, K, nullptr);
                }
            } else {
                kernels::repack_q6_k(t->gpu_ptr, dst.data(), N, K, nullptr, d_sc);
                if (d_row_sc) {
                    kernels::compute_repacked_q6_k_row_scales(dst.data(), d_row_sc, N, K, nullptr);
                }
            }
            pending_bytes += dst_bytes;
            pending.push_back({t, std::move(dst), d_sc, d_row_sc});
            if (pending_bytes >= FLUSH_LIMIT_BYTES) {
                flush_pending();
            }
        };

        repack_one(w_tok_embd_, false);
        repack_one(w_output_, false);
        for (auto& lw : layers_) {
            repack_one(lw.wq, true);
            repack_one(lw.wk, true);
            repack_one(lw.wv, true);
            repack_one(lw.wo, true);
            repack_one(lw.ffn_gate, true);
            repack_one(lw.ffn_up, true);
            repack_one(lw.ffn_down, true);
            repack_one(lw.ple_inp_gate, true);
            repack_one(lw.ple_proj, true);
        }
        flush_pending();

        // Optional --lm-head-q4: compact group-32 INT4 LM Head (377 MB vs 555 MB Q6_K, ~1.6x faster M=1 LM Head!)
        if (lm_head_q4_opt_ && w_output_ && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
            const int K = static_cast<int>(w_output_->meta.dims[0]);
            const int N = static_cast<int>(w_output_->meta.dims[1]);
            w_lm_q4_qs_.allocate(static_cast<size_t>(N) * (K >> 5) * 16);
            w_lm_q4_scales_.allocate(static_cast<size_t>(N) * (K >> 5) * sizeof(uint16_t));
            kernels::quantize_repacked_q6_k_to_q4_g32(w_output_->gpu_ptr, w_lm_q4_qs_.data(),
                                                     w_lm_q4_scales_.data(), N, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            use_lm_head_q4_ = true;
            const auto* tok_kv = gguf.find_kv("tokenizer.ggml.tokens");
            extra.build_hot_q4_lm_head(w_lm_q4_qs_.data(), w_lm_q4_scales_.data(),
                                       tok_kv ? &tok_kv->arr_str : nullptr, cfg_.n_vocab, cfg_.n_embd);
        } else if (w_output_ && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
            const auto* tok_kv = gguf.find_kv("tokenizer.ggml.tokens");
            extra.build_hot_lm_head(w_output_, tok_kv ? &tok_kv->arr_str : nullptr, cfg_.n_vocab, cfg_.n_embd);
        }
    }

    // Reserve 12 MiB of Ada's 24 MiB L2 cache for persistent activations/KV/assistant weights
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
            const size_t pin_bytes = std::min<size_t>(12ULL * 1024 * 1024, prop.persistingL2CacheMaxSize);
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
        }
    }

    // Pre-allocate 56 MiB F16 scratch for Q6_K ffn_down (52.4 MiB) & Tensor Core prefill attention,
    // and size activation scratch for CHUNK=1024, M_verify=16 upfront so CUDA Graphs never resize/recapture!
    d_f16_w_scratch_.allocate(56ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(24ULL * 1024 * 1024);
    d_f16_y_scratch_.allocate(16ULL * 1024 * 1024);
    ensure_scratch(1024, 16);

    // Warm up cuBLAS FP16 + BF16 Tensor Core paths once so first prefill/verify graph capture pays zero init latency
    {
        const __half ha = __float2half(1.0f), hb = __float2half(0.0f);
        cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     256, 512, 256, &ha,
                     d_f16_w_scratch_.data(), CUDA_R_16F, 256,
                     d_f16_x_scratch_.data(), CUDA_R_16F, 256,
                     &hb, d_f16_y_scratch_.data(), CUDA_R_16F, 256,
                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const float fa = 1.0f, fb = 0.0f;
        cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     256, 16, 256, &fa,
                     d_f16_w_scratch_.data(), CUDA_R_16F, 256,
                     d_f16_x_scratch_.data(), CUDA_R_16F, 256,
                     &fb, d_f16_y_scratch_.data(), CUDA_R_32F, 256,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     256, 16, 256, &fa,
                     d_f16_w_scratch_.data(), CUDA_R_16BF, 256,
                     d_f16_x_scratch_.data(), CUDA_R_16BF, 256,
                     &fb, d_f16_y_scratch_.data(), CUDA_R_32F, 256,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cudaDeviceSynchronize();
    }

    return Status::Ok();
}

Status Gemma4Model::load_safetensors(const SafetensorsModel& /*st*/, TieredMemoryManager& /*mem*/) {
    return Status::Error(1, "Gemma 4 safetensors loading is handled via GenericTransformerModel or GGUF");
}

void Gemma4Model::ensure_scratch(int max_tokens, int max_out) {
    const int padded_tok = (max_tokens + 15) & ~15;
    if (padded_tok <= scratch_max_tok_ && max_out <= scratch_max_out_) return;

    // Resizing device buffers invalidates any captured CUDA Graph pointers
    destroy_cuda_graph();

    scratch_max_tok_ = std::max(scratch_max_tok_, padded_tok);
    scratch_max_out_ = std::max(scratch_max_out_, max_out);

    const size_t M = static_cast<size_t>(scratch_max_tok_);
    const size_t Mout = static_cast<size_t>(scratch_max_out_);
    const int max_hd = std::max(cfg_.head_dim, cfg_.head_dim_swa);
    const size_t max_q_dim  = static_cast<size_t>(cfg_.n_heads) * max_hd;
    const size_t max_kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * max_hd;

    d_tok_ids_.allocate(M * sizeof(int32_t));
    d_positions_.allocate(M * sizeof(int32_t));
    d_kv_base_pos_.allocate(sizeof(int32_t));
    d_tree_mask_.allocate(32 * sizeof(uint32_t));
    d_batch_kv_starts_.allocate(128 * sizeof(int32_t));
    d_batch_kv_slots_.allocate(128 * sizeof(int32_t));
    d_batch_kv_lens_.allocate(128 * sizeof(int32_t));
    d_hidden_.allocate(M * cfg_.n_embd * sizeof(float));
    d_norm_.allocate(M * cfg_.n_embd * sizeof(float));
    d_q_.allocate(M * max_q_dim * sizeof(float));
    d_k_.allocate(M * max_kv_dim * sizeof(float));
    d_v_.allocate(M * max_kv_dim * sizeof(float));
    d_attn_out_.allocate(M * max_q_dim * sizeof(float));
    d_proj_out_.allocate(M * cfg_.n_embd * sizeof(float));
    d_ffn_gate_.allocate(M * cfg_.n_ff * sizeof(float));
    d_ffn_up_.allocate(M * cfg_.n_ff * sizeof(float));

    if (cfg_.n_embd_per_layer > 0) {
        const size_t ple_dim = static_cast<size_t>(cfg_.n_layers) * cfg_.n_embd_per_layer;
        const size_t row_bytes = w_ple_tok_embd_
                                     ? tensor_nbytes(w_ple_tok_embd_->meta.dtype, w_ple_tok_embd_->meta.dims[0])
                                     : ple_dim * 2;
        d_ple_raw_.allocate(M * row_bytes);
        d_ple_tok_.allocate(M * ple_dim * sizeof(float));
        d_ple_proj_.allocate(M * ple_dim * sizeof(float));
        d_ple_all_.allocate(M * ple_dim * sizeof(float));
        d_ple_gate_.allocate(M * cfg_.n_embd_per_layer * sizeof(float));
    }

    d_h_nextn_.allocate(std::max<size_t>(Mout, 128) * cfg_.n_embd * sizeof(float));
    d_logits_.allocate(Mout * cfg_.n_vocab * sizeof(float));
    d_greedy_ids_.allocate(128 * sizeof(int32_t));
    d_lm_argmax_scratch_.allocate(512ULL * 1024);
    d_split_kv_.allocate(static_cast<size_t>(cfg_.n_heads) * 32 * (max_hd + 2) * sizeof(float));
    d_attn_counters_.allocate(64 * sizeof(int32_t));
    d_attn_counters_.zero();
    const size_t max_k = static_cast<size_t>(std::max({cfg_.n_embd, cfg_.n_ff, static_cast<int>(max_q_dim)}));
    // Add +n_embd slack so fused Gate+Up+GeGLU->Q8_1 and PLE->Q8_1 can write after input q8[M, n_embd/32] with ZERO aliasing!
    d_q8_x_.allocate(M * ((max_k + static_cast<size_t>(cfg_.n_embd)) / 32) * sizeof(kernels::BlockQ8_1));
    d_q8k_x_.allocate(M * (max_k / 256) * sizeof(kernels::BlockQ8_K));
}

namespace {

inline void dispatch_get_rows(const ManagedTensor* t,
                              const void* gpu_ptr,
                              const int32_t* d_ids,
                              float* out,
                              int n_rows, int K, float scale,
                              cudaStream_t stream,
                              const Gemma4ExtraState* extra = nullptr) {
    if (extra && extra->is_q4_g32(t)) {
        kernels::get_rows_sonic_q4_g32(gpu_ptr, d_ids, out, n_rows,
                                       static_cast<int>(t->meta.dims[1]), K, scale, stream);
    } else if (t->repacked && t->meta.dtype == DType::Q6_K) {
        kernels::get_rows_repacked_q6_k(gpu_ptr, d_ids, out, n_rows,
                                        static_cast<int>(t->meta.dims[1]), K, scale, stream);
    } else {
        kernels::get_rows_f32(gpu_ptr, t->meta.dtype, d_ids, out, n_rows, K, scale, stream);
    }
}

// Fast dispatch for M=1..16 using Inline-PTX v3 (M=1), SONIC_Q3_G64, SONIC_Q4_G32, and RepackedQ4K/Q6K!
inline void dispatch_matmul_q8_or_f16(const ManagedTensor* t,
                                      const void* w_ptr,
                                      const kernels::BlockQ8_1* x_q8,
                                      const float* x_f32, // required only when M > 1 and t is repacked Q6_K or non-Q4/Q6
                                      void* f16_x_scratch,
                                      float* y_f32,
                                      int M, int N, int K,
                                      const kernels::MatmulWorkspace& ws,
                                      cudaStream_t stream,
                                      float softcap = 0.0f,
                                      const Gemma4ExtraState* extra = nullptr) {
    if (extra && extra->is_q3(t)) {
        kernels::matmul_sonic_q3_g64_q8_1_m1(w_ptr, x_q8, y_f32, M, N, K, stream);
        if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(M) * N, stream);
        return;
    }
    if (extra && extra->is_q4_g32(t)) {
        kernels::matmul_sonic_q4_g32_q8_1(w_ptr, x_q8, y_f32, M, N, K, softcap, stream);
        return;
    }
    if (t->repacked && t->meta.dtype == DType::Q4_K) {
        if (M == 1) {
            kernels::matmul_repacked_q4_k_m1_v3(w_ptr, x_q8, y_f32, N, K, stream);
        } else {
            kernels::matmul_repacked_q4_k_q8_1(w_ptr, x_q8, y_f32, false, M, N, K, stream);
        }
        if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(M) * N, stream);
        return;
    }
    if (t->repacked && t->meta.dtype == DType::Q6_K) {
        if (M == 1) {
            kernels::matmul_repacked_q6_k_m1_v3(w_ptr, x_q8, y_f32, N, K, softcap, stream);
        } else {
            kernels::cast_f32_to_f16(x_f32, f16_x_scratch, static_cast<int64_t>(M) * K, stream);
            kernels::matmul_repacked_q6_k_f16(w_ptr, f16_x_scratch, y_f32, false, M, N, K, softcap, stream);
        }
        return;
    }
    if (M <= 8 && (t->meta.dtype == DType::Q4_K || t->meta.dtype == DType::Q6_K) && x_q8) {
        kernels::matmul_q8_1(w_ptr, t->meta.dtype, x_q8, y_f32, M, N, K, stream);
    } else {
        kernels::matmul(w_ptr, t->meta.dtype, x_f32, y_f32, M, N, K, ws, stream);
    }
    if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(M) * N, stream);
}

inline void dispatch_matmul_f32_small(const ManagedTensor* t,
                                      const void* w_ptr,
                                      const float* x_f32,
                                      kernels::BlockQ8_1* q8_scratch,
                                      void* f16_x_scratch,
                                      float* y_f32,
                                      int M, int N, int K,
                                      const kernels::MatmulWorkspace& ws,
                                      cudaStream_t stream,
                                      float softcap = 0.0f,
                                      const Gemma4ExtraState* extra = nullptr) {
    if (extra && extra->is_q3(t)) {
        kernels::quantize_f32_to_q8_1(x_f32, q8_scratch, M, K, stream);
        kernels::matmul_sonic_q3_g64_q8_1_m1(w_ptr, q8_scratch, y_f32, M, N, K, stream);
        if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(M) * N, stream);
        return;
    }
    if (extra && extra->is_q4_g32(t)) {
        kernels::quantize_f32_to_q8_1(x_f32, q8_scratch, M, K, stream);
        kernels::matmul_sonic_q4_g32_q8_1(w_ptr, q8_scratch, y_f32, M, N, K, softcap, stream);
        return;
    }
    if (t->repacked && t->meta.dtype == DType::Q4_K) {
        kernels::quantize_f32_to_q8_1(x_f32, q8_scratch, M, K, stream);
        if (M == 1) {
            kernels::matmul_repacked_q4_k_m1_v3(w_ptr, q8_scratch, y_f32, N, K, stream);
        } else {
            kernels::matmul_repacked_q4_k_q8_1(w_ptr, q8_scratch, y_f32, false, M, N, K, stream);
        }
        if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(M) * N, stream);
        return;
    }
    if (t->repacked && t->meta.dtype == DType::Q6_K) {
        if (M == 1) {
            kernels::quantize_f32_to_q8_1(x_f32, q8_scratch, 1, K, stream);
            kernels::matmul_repacked_q6_k_m1_v3(w_ptr, q8_scratch, y_f32, N, K, softcap, stream);
        } else {
            kernels::cast_f32_to_f16(x_f32, f16_x_scratch, static_cast<int64_t>(M) * K, stream);
            kernels::matmul_repacked_q6_k_f16(w_ptr, f16_x_scratch, y_f32, false, M, N, K, softcap, stream);
        }
        return;
    }
    kernels::matmul(w_ptr, t->meta.dtype, x_f32, y_f32, M, N, K, ws, stream);
    if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(M) * N, stream);
}

// Prefill dispatch (M >= 32):
// - SONIC_Q3_G64 / SONIC_Q4_G32 -> coalesced F16 dequant + CUBLAS_COMPUTE_16F!
// - Repacked Q4_K / Q6_K -> fast SuperTile->F16 + CUBLAS_COMPUTE_16F!
inline void dispatch_matmul_prefill_q6k_or_raw(const ManagedTensor* t,
                                               const void* w_ptr,
                                               const void* x_f16,
                                               void* y_out,
                                               bool y_is_f16,
                                               int M, int N, int K,
                                               const kernels::MatmulWorkspace& ws,
                                               cudaStream_t stream,
                                               const Gemma4ExtraState* extra = nullptr) {
    if (extra && extra->is_q3(t)) {
        kernels::dequant_sonic_q3_g64_to_f16(w_ptr, ws.f16_weight_scratch, N, K, stream);
        kernels::matmul_f16_prefill(ws.f16_weight_scratch, DType::F16, x_f16, y_out, y_is_f16,
                                    M, N, K, ws, stream);
        return;
    }
    if (extra && extra->is_q4_g32(t)) {
        kernels::dequant_sonic_q4_g32_to_f16(w_ptr, ws.f16_weight_scratch, N, K, stream);
        kernels::matmul_f16_prefill(ws.f16_weight_scratch, DType::F16, x_f16, y_out, y_is_f16,
                                    M, N, K, ws, stream);
        return;
    }
    if (t->repacked && t->meta.dtype == DType::Q4_K) {
        kernels::dequant_repacked_q4_k_to_f16(w_ptr, ws.f16_weight_scratch, N, K, stream);
        kernels::matmul_f16_prefill(ws.f16_weight_scratch, DType::F16, x_f16, y_out, y_is_f16,
                                    M, N, K, ws, stream);
        return;
    }
    if (t->repacked && t->meta.dtype == DType::Q6_K) {
        kernels::dequant_repacked_q6_k_to_f16(w_ptr, ws.f16_weight_scratch, N, K, stream);
        kernels::matmul_f16_prefill(ws.f16_weight_scratch, DType::F16, x_f16, y_out, y_is_f16,
                                    M, N, K, ws, stream);
        return;
    }
    kernels::matmul_f16_prefill(w_ptr, t->meta.dtype, x_f16, y_out, y_is_f16, M, N, K, ws, stream);
}

} // namespace

void Gemma4Model::run_single_decode_body(PagedKVCache& kv, cudaStream_t stream, bool greedy_argmax, bool profile_phases) {
    auto& extra = extra_state_for(this);
    kernels::MatmulWorkspace ws{};
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);
    auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();

    const float embd_scale = std::sqrt(static_cast<float>(cfg_.n_embd));
    const int d_ple = cfg_.n_embd_per_layer;

    enum Phase { P_EMBD_PLE = 0, P_QKV, P_ATTN, P_WO, P_FFN_GU, P_FFN_DN, P_PLE_BLK, P_LM, P_COUNT };
    std::vector<cudaEvent_t> evs;
    std::vector<int> ev_phase;
    auto rec_ev = [&](int ph) {
        if (!profile_phases) return;
        cudaEvent_t e = nullptr;
        cudaEventCreate(&e);
        cudaEventRecord(e, stream);
        evs.push_back(e);
        ev_phase.push_back(ph);
    };
    rec_ev(-1);

    // 1. Token embedding lookup (from d_tok_ids_[0])
    dispatch_get_rows(w_tok_embd_, w_tok_embd_->gpu_ptr,
                      d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                      1, cfg_.n_embd, embd_scale, stream, &extra);

    // 2. Per-Layer Embeddings (PLE)
    if (d_ple > 0 && w_ple_tok_embd_) {
        const int ple_total = cfg_.n_layers * d_ple;
        const float tok_ple_scale = std::sqrt(static_cast<float>(d_ple)) / std::sqrt(2.0f);
        kernels::dequant_rows_f32(d_ple_raw_.data(), w_ple_tok_embd_->meta.dtype,
                                  d_ple_tok_.as<float>(), 1, ple_total, tok_ple_scale, stream);

        kernels::matmul(w_ple_model_proj_->gpu_ptr, w_ple_model_proj_->meta.dtype,
                        d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                        1, ple_total, cfg_.n_embd, ws, stream);

        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        const float proj_scale = 1.0f / std::sqrt(2.0f);
        kernels::ple_norm_combine_transpose(d_ple_proj_.as<float>(),
                                            static_cast<const float*>(w_ple_proj_norm_->gpu_ptr),
                                            d_ple_tok_.as<float>(),
                                            d_ple_all_.as<float>(),
                                            1, cfg_.n_layers, d_ple, proj_eps, proj_scale, stream);
    }
    rec_ev(P_EMBD_PLE);

    const float* rope_freqs_ptr = w_rope_freqs_ ? static_cast<const float*>(w_rope_freqs_->gpu_ptr) : nullptr;

    // 3. All 42 Transformer Layers (Mega-Fused Residual+Norm+Q8_1, 4x GQA Single-Launch Attn->Q8_1, Smem-Cached SuperTile GEMV!)
    //    Prime layer 0's attn_norm -> q8 once; layers 1..41 + final output_norm are fused into the preceding residual add!
    bool next_attn_norm_primed = false;
    if (!layers_.empty()) {
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(layers_[0].attn_norm->gpu_ptr),
                                  nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        next_attn_norm_primed = true;
    }

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        if (!next_attn_norm_primed) {
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                      nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        }
        next_attn_norm_primed = false;

        if (owns_kv && lw.wq->repacked && !extra.is_q3(lw.wq) && lw.wq->meta.dtype == DType::Q4_K &&
            lw.wk->repacked && !extra.is_q3(lw.wk) && lw.wk->meta.dtype == DType::Q4_K) {
            const bool fuse_v = (lw.wv && lw.wv->repacked && !extra.is_q3(lw.wv) && lw.wv->meta.dtype == DType::Q4_K);
            kernels::matmul_repacked_q4_k_qkv_m1_v3(
                lw.wq->gpu_ptr, q_dim, d_q_.as<float>(),
                lw.wk->gpu_ptr, kv_dim, d_k_.as<float>(),
                fuse_v ? lw.wv->gpu_ptr : nullptr, fuse_v ? kv_dim : 0, d_v_.as<float>(),
                q8, cfg_.n_embd, stream);
            if (!fuse_v && lw.wv) {
                dispatch_matmul_q8_or_f16(lw.wv, lw.wv->gpu_ptr, q8, nullptr, nullptr, d_v_.as<float>(),
                                          1, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
            }
            kernels::qkv_norm_rope_append_kv(
                d_q_.as<float>(), d_k_.as<float>(), lw.wv ? d_v_.as<float>() : d_k_.as<float>(),
                static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                kv, il, d_positions_.as<int32_t>(), nullptr,
                1, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            if (!is_swa && kv.layer_has_sparse_index(il)) {
                kv.update_sparse_bboxes_gpu(il, d_positions_.as<int32_t>(), 1, stream);
            }
        } else {
            if (lw.wq->repacked && !extra.is_q3(lw.wq) && lw.wq->meta.dtype == DType::Q4_K) {
                kernels::matmul_repacked_q4_k_m1_v3(lw.wq->gpu_ptr, q8, d_q_.as<float>(), q_dim, cfg_.n_embd, stream);
            } else {
                dispatch_matmul_q8_or_f16(lw.wq, lw.wq->gpu_ptr, q8, nullptr, nullptr, d_q_.as<float>(),
                                          1, q_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
            }
            if (owns_kv) {
                dispatch_matmul_q8_or_f16(lw.wk, lw.wk->gpu_ptr, q8, nullptr, nullptr, d_k_.as<float>(),
                                          1, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                if (lw.wv) {
                    dispatch_matmul_q8_or_f16(lw.wv, lw.wv->gpu_ptr, q8, nullptr, nullptr, d_v_.as<float>(),
                                              1, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                }
                kernels::qkv_norm_rope_append_kv(
                    d_q_.as<float>(), d_k_.as<float>(), lw.wv ? d_v_.as<float>() : d_k_.as<float>(),
                    static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                    static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                    d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                    kv, il, d_positions_.as<int32_t>(), nullptr,
                    1, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                if (!is_swa && kv.layer_has_sparse_index(il)) {
                    kv.update_sparse_bboxes_gpu(il, d_positions_.as<int32_t>(), 1, stream);
                }
            } else {
                kernels::rms_norm_rope_inplace(d_q_.as<float>(),
                                               static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                                               d_positions_.as<int32_t>(),
                                               is_swa ? nullptr : rope_freqs_ptr,
                                               1, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            }
        }

        rec_ev(P_QKV);
        const bool wo_direct_q8 = extra.is_q3(lw.wo) ||
            (lw.wo->repacked && (lw.wo->meta.dtype == DType::Q4_K || lw.wo->meta.dtype == DType::Q6_K));
        bool gqa_ok = false;
        if (!is_swa && kv.layer_has_sparse_index(il) && extra.sparse_cfg.enabled()) {
            gqa_ok = sparse_kv::flash_decode_gqa_m1_mflashkv(
                d_q_.as<float>(), kv, il, extra.sparse_cfg, extra.sparse_ws,
                wo_direct_q8 ? nullptr : d_attn_out_.as<float>(),
                wo_direct_q8 ? q8 : nullptr,
                d_split_kv_.as<float>(), d_attn_counters_.as<int32_t>(), kv.d_seq_len(),
                cfg_.n_heads, cfg_.attn_scale, stream);
        }
        if (!gqa_ok) {
            gqa_ok = kernels::flash_decoding_gqa_m1(
                d_q_.as<float>(), kv, il,
                wo_direct_q8 ? nullptr : d_attn_out_.as<float>(),
                wo_direct_q8 ? q8 : nullptr,
                d_split_kv_.as<float>(), d_attn_counters_.as<int32_t>(), kv.d_seq_len(),
                cfg_.n_heads, cfg_.attn_scale, stream);
        }
        if (!gqa_ok) {
            kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         d_split_kv_.as<float>(), kv.d_seq_len(),
                                         cfg_.n_heads, cfg_.attn_scale, stream);
        }
        rec_ev(P_ATTN);

        if (gqa_ok && wo_direct_q8) {
            dispatch_matmul_q8_or_f16(lw.wo, lw.wo->gpu_ptr, q8, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, q_dim, ws, stream, 0.0f, &extra);
        } else {
            dispatch_matmul_f32_small(lw.wo, lw.wo->gpu_ptr, d_attn_out_.as<float>(), q8, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, q_dim, ws, stream, 0.0f, &extra);
        }
        // Mega-fused post_attn_norm + residual_add -> d_hidden + ffn_norm -> q8 (eliminates 42 launches & 42 round-trips!)
        kernels::rms_norm_residual_add_to_q8_1(
            d_proj_out_.as<float>(),
            static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
            d_hidden_.as<float>(), nullptr,
            static_cast<const float*>(lw.ffn_norm->gpu_ptr),
            nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
        rec_ev(P_WO);

        // FFN: Inline-PTX SONIC_Q3_G64 OR Smem-Cached RepackedQ4K Gate+Up+GeGLU -> Direct Q8_1
        if (extra.is_q3(lw.ffn_gate) && extra.is_q3(lw.ffn_up) &&
            (extra.is_q3(lw.ffn_down) || lw.ffn_down->repacked)) {
            auto* q8_ffn = q8 + (cfg_.n_embd >> 5);
            kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, nullptr, q8_ffn, 1, cfg_.n_ff, cfg_.n_embd, stream);
            rec_ev(P_FFN_GU);
            dispatch_matmul_q8_or_f16(lw.ffn_down, lw.ffn_down->gpu_ptr, q8_ffn, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        } else if (lw.ffn_gate->repacked && lw.ffn_up->repacked &&
            !extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) &&
            lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K &&
            (extra.is_q3(lw.ffn_down) || lw.ffn_down->repacked)) {
            auto* q8_ffn = q8 + (cfg_.n_embd >> 5);
            kernels::matmul_repacked_q4_k_gate_up_geglu_m1_v3(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, nullptr, q8_ffn, cfg_.n_ff, cfg_.n_embd, stream);
            rec_ev(P_FFN_GU);
            dispatch_matmul_q8_or_f16(lw.ffn_down, lw.ffn_down->gpu_ptr, q8_ffn, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        } else {
            if (extra.is_q3(lw.ffn_gate) && extra.is_q3(lw.ffn_up)) {
                kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                    lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                    q8, d_ffn_gate_.as<float>(), nullptr, 1, cfg_.n_ff, cfg_.n_embd, stream);
            } else if (!extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) &&
                lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
                kernels::matmul_gate_up_geglu_q4_k_q8_1(
                    lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                    q8, d_ffn_gate_.as<float>(), 1, cfg_.n_ff, cfg_.n_embd, stream);
            } else {
                dispatch_matmul_q8_or_f16(lw.ffn_gate, lw.ffn_gate->gpu_ptr, q8, nullptr, nullptr, d_ffn_gate_.as<float>(),
                                          1, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                dispatch_matmul_q8_or_f16(lw.ffn_up, lw.ffn_up->gpu_ptr, q8, nullptr, nullptr, d_ffn_up_.as<float>(),
                                          1, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
            }
            rec_ev(P_FFN_GU);
            dispatch_matmul_f32_small(lw.ffn_down, lw.ffn_down->gpu_ptr, d_ffn_gate_.as<float>(), q8, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        }

        const bool has_ple = (d_ple > 0 && lw.ple_inp_gate != nullptr);
        const bool ple_fast = (has_ple && !extra.is_q3(lw.ple_inp_gate) &&
                               lw.ple_inp_gate->repacked && lw.ple_inp_gate->meta.dtype == DType::Q4_K &&
                               (extra.is_q3(lw.ple_proj) || lw.ple_proj->repacked) && (d_ple % 32) == 0);
        const float* next_norm_w = (il + 1 < cfg_.n_layers)
                                       ? static_cast<const float*>(layers_[il + 1].attn_norm->gpu_ptr)
                                       : static_cast<const float*>(w_output_norm_->gpu_ptr);
        float* next_out_f32 = (il + 1 < cfg_.n_layers) ? nullptr : d_h_nextn_.as<float>();

        if (ple_fast) {
            // Fuse post_ffw_norm + residual_add -> d_hidden + direct Q8_1 for ple_inp_gate!
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                d_hidden_.as<float>(), nullptr,
                nullptr, nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, false, stream);
            rec_ev(P_FFN_DN);

            const float* ple_il = d_ple_all_.as<float>() + static_cast<size_t>(il) * d_ple;
            auto* q8_ple = q8 + (cfg_.n_embd >> 5);
            kernels::ple_gate_gelu_mul_from_q8_1_m1_v3(lw.ple_inp_gate->gpu_ptr, q8, ple_il,
                                                       q8_ple, d_ple, cfg_.n_embd, stream);
            dispatch_matmul_q8_or_f16(lw.ple_proj, lw.ple_proj->gpu_ptr, q8_ple, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
            // Fuse ple_post_norm + residual_add * out_scale -> d_hidden + next layer attn_norm (or output_norm) -> q8!
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                d_hidden_.as<float>(),
                lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                next_norm_w, next_out_f32, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
            rec_ev(P_PLE_BLK);
        } else if (has_ple) {
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                                           d_hidden_.as<float>(), nullptr,
                                           1, cfg_.n_embd, cfg_.rms_eps, stream);
            rec_ev(P_FFN_DN);

            const float* ple_il = d_ple_all_.as<float>() + static_cast<size_t>(il) * d_ple;
            dispatch_matmul_f32_small(lw.ple_inp_gate, lw.ple_inp_gate->gpu_ptr, d_hidden_.as<float>(), q8, nullptr,
                                      d_ple_gate_.as<float>(), 1, d_ple, cfg_.n_embd, ws, stream, 0.0f, &extra);
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(), d_ple, stream);
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(), d_ple, stream);
            dispatch_matmul_f32_small(lw.ple_proj, lw.ple_proj->gpu_ptr, d_ple_gate_.as<float>(), q8, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                d_hidden_.as<float>(),
                lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                next_norm_w, next_out_f32, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
            rec_ev(P_PLE_BLK);
        } else {
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                d_hidden_.as<float>(),
                lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                next_norm_w, next_out_f32, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
            rec_ev(P_FFN_DN);
            rec_ev(P_PLE_BLK);
        }
    }

    // 4. Final output norm (already fused into layer 41's final residual add when next_attn_norm_primed!)
    if (!next_attn_norm_primed) {
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(w_output_norm_->gpu_ptr),
                                  d_h_nextn_.as<float>(), q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
    }

    // 5. Two-Stage Lossless Adaptive Hot-Vocab Q6_K LM Head OR SONIC_Q4_G32 LM Head!
    const void* lm_q4_qs = extra.sonic_q4_lm_qs ? extra.sonic_q4_lm_qs : w_lm_q4_qs_.data();
    const void* lm_q4_sc = extra.sonic_q4_lm_scales ? extra.sonic_q4_lm_scales : w_lm_q4_scales_.data();
    if (greedy_argmax && use_lm_head_q4_ && extra.n_hot_lm_q4 > 0) {
        kernels::matmul_q4_g32_q8_1_m1_hot_adaptive_argmax(
            extra.d_hot_lm_q4_qs.data(), extra.d_hot_lm_q4_sc.data(),
            extra.d_hot_lm_ids.as<int32_t>(), extra.n_hot_lm_q4,
            lm_q4_qs, lm_q4_sc, cfg_.n_vocab, q8,
            d_greedy_ids_.as<int32_t>(), d_lm_argmax_scratch_.data(),
            extra.hot_margin_thresh, cfg_.n_embd, stream);
    } else if (greedy_argmax && use_lm_head_q4_) {
        kernels::matmul_q4_g32_q8_1_m1_argmax(lm_q4_qs, lm_q4_sc,
                                              q8, d_greedy_ids_.as<int32_t>(),
                                              d_lm_argmax_scratch_.data(),
                                              cfg_.n_vocab, cfg_.n_embd, stream);
    } else if (greedy_argmax && extra.n_hot_lm > 0 && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
        kernels::matmul_repacked_q6_k_m1_hot_adaptive_argmax_v3(
            extra.d_hot_lm_w.data(), extra.d_hot_lm_ids.as<int32_t>(), extra.n_hot_lm,
            w_output_->gpu_ptr, cfg_.n_vocab, q8,
            d_greedy_ids_.as<int32_t>(), d_lm_argmax_scratch_.data(),
            extra.hot_margin_thresh, cfg_.n_embd, stream);
    } else if (greedy_argmax && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
        kernels::matmul_repacked_q6_k_q8_1_m1_argmax_v3(w_output_->gpu_ptr, q8,
                                                        d_greedy_ids_.as<int32_t>(),
                                                        d_lm_argmax_scratch_.data(),
                                                        cfg_.n_vocab, cfg_.n_embd, stream);
    } else if (use_lm_head_q4_) {
        kernels::matmul_q4_g32_q8_1_m1_softcap(lm_q4_qs, lm_q4_sc,
                                               q8, d_logits_.as<float>(),
                                               cfg_.n_vocab, cfg_.n_embd, cfg_.final_logit_softcapping, stream);
    } else {
        dispatch_matmul_q8_or_f16(w_output_, w_output_->gpu_ptr, q8, d_h_nextn_.as<float>(),
                                  d_f16_x_scratch_.data(), d_logits_.as<float>(),
                                  1, cfg_.n_vocab, cfg_.n_embd, ws, stream, cfg_.final_logit_softcapping, &extra);
    }
    rec_ev(P_LM);
    if (profile_phases && !evs.empty()) {
        SONIC_CUDA_CHECK(cudaEventSynchronize(evs.back()));
        double ph_ms[P_COUNT]{};
        for (size_t i = 1; i < evs.size(); ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, evs[i - 1], evs[i]);
            if (ev_phase[i] >= 0 && ev_phase[i] < P_COUNT) ph_ms[ev_phase[i]] += dt;
        }
        float total_ms = 0.0f;
        cudaEventElapsedTime(&total_ms, evs.front(), evs.back());
        std::printf("[PROFILE DECODE M=1] embd+ple=%.2f qkv=%.2f attn=%.2f wo=%.2f ffn_gu=%.2f ffn_dn=%.2f ple_blk=%.2f lm=%.2f | gpu_total=%.2fms\n",
                    ph_ms[P_EMBD_PLE], ph_ms[P_QKV], ph_ms[P_ATTN], ph_ms[P_WO],
                    ph_ms[P_FFN_GU], ph_ms[P_FFN_DN], ph_ms[P_PLE_BLK], ph_ms[P_LM], total_ms);
        for (auto e : evs) cudaEventDestroy(e);
    }
}

void Gemma4Model::run_verify_batch_body(PagedKVCache& kv, int M, cudaStream_t stream, bool is_batched_decode, bool greedy_argmax, bool profile_phases) {
    auto& extra = extra_state_for(this);
    kernels::MatmulWorkspace ws{};
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);
    auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();

    const float embd_scale = std::sqrt(static_cast<float>(cfg_.n_embd));
    const int d_ple = cfg_.n_embd_per_layer;

    // Non-blocking per-phase GPU event profiler (syncs ONCE at the end -> zero WDDM sync inflation!)
    enum Phase { P_EMBD_PLE = 0, P_QKV, P_ATTN, P_WO, P_FFN_GU, P_FFN_DN, P_PLE_BLK, P_LM, P_COUNT };
    std::vector<cudaEvent_t> evs;
    std::vector<int> ev_phase;
    auto rec_ev = [&](int ph) {
        if (!profile_phases) return;
        cudaEvent_t e = nullptr;
        cudaEventCreate(&e);
        cudaEventRecord(e, stream);
        evs.push_back(e);
        ev_phase.push_back(ph);
    };
    rec_ev(-1);

    // 1. Token embeddings for all M tokens
    dispatch_get_rows(w_tok_embd_, w_tok_embd_->gpu_ptr,
                      d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                      M, cfg_.n_embd, embd_scale, stream, &extra);

    // 2. Per-Layer Embeddings (PLE) for all M tokens (BF16 Tensor Core GEMM for M >= 16; exact F32xBF16 GEMV for M < 16!)
    if (d_ple > 0 && w_ple_tok_embd_) {
        const int ple_total = cfg_.n_layers * d_ple;
        const float tok_ple_scale = std::sqrt(static_cast<float>(d_ple)) / std::sqrt(2.0f);
        kernels::dequant_rows_f32(d_ple_raw_.data(), w_ple_tok_embd_->meta.dtype,
                                  d_ple_tok_.as<float>(), M, ple_total, tok_ple_scale, stream);

        if (is_batched_decode && M >= 32 && w_ple_model_proj_->meta.dtype == DType::BF16 && cublas_.get() != nullptr) {
            kernels::matmul_bf16_tc(cublas_.get(), w_ple_model_proj_->gpu_ptr,
                                    d_hidden_.as<float>(), d_f16_x_scratch_.data(),
                                    d_ple_proj_.as<float>(), M, ple_total, cfg_.n_embd, stream);
        } else {
            kernels::matmul(w_ple_model_proj_->gpu_ptr, w_ple_model_proj_->meta.dtype,
                            d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                            M, ple_total, cfg_.n_embd, ws, stream);
        }

        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        kernels::ple_norm_combine_transpose(d_ple_proj_.as<float>(),
                                            static_cast<const float*>(w_ple_proj_norm_->gpu_ptr),
                                            d_ple_tok_.as<float>(),
                                            d_ple_all_.as<float>(),
                                            M, cfg_.n_layers, d_ple, proj_eps, 1.0f / std::sqrt(2.0f), stream);
    }
    rec_ev(P_EMBD_PLE);

    const float* rope_freqs_ptr = w_rope_freqs_ ? static_cast<const float*>(w_rope_freqs_->gpu_ptr) : nullptr;

    // 3. All 42 layers in a SINGLE CUDA Graph:
    //    - M = 2..31: Zero-Spill 4-Way Split-K BlockQ8_1 INT8/FP16 TC + Smem8 Fused Gate+Up+GeGLU
    //    - M = 32..128 (Verify SpecTrie & Batched): Zero-Spill L2-Swizzled BlockQ8_K 123+ TOPS INT8 TC + 121 TFLOP/s Direct Q6_K TC!
    const bool use_q8k_high_b = (M >= 32);
    auto* q8k = d_q8k_x_.as<kernels::BlockQ8_K>();

    auto layer_needs_norm_f32 = [&](int l) -> bool {
        if (l >= cfg_.n_layers) return true; // Final output_norm always writes d_h_nextn_!
        if (use_q8k_high_b) return true;
        return (cfg_.kv_source[l] == l && layers_[l].wv && layers_[l].wv->repacked &&
                layers_[l].wv->meta.dtype == DType::Q6_K);
    };
    bool next_attn_norm_primed = false;
    if (!layers_.empty()) {
        if (use_q8k_high_b) {
            kernels::rms_norm(d_hidden_.as<float>(),
                              static_cast<const float*>(layers_[0].attn_norm->gpu_ptr),
                              d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        } else {
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(layers_[0].attn_norm->gpu_ptr),
                                      layer_needs_norm_f32(0) ? d_norm_.as<float>() : nullptr,
                                      q8, M, cfg_.n_embd, cfg_.rms_eps, stream);
        }
        next_attn_norm_primed = true;
    }

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        if (!next_attn_norm_primed) {
            if (use_q8k_high_b) {
                kernels::rms_norm(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                  d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            } else {
                kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                          static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                          layer_needs_norm_f32(il) ? d_norm_.as<float>() : nullptr,
                                          q8, M, cfg_.n_embd, cfg_.rms_eps, stream);
            }
        }
        next_attn_norm_primed = false;

        if (use_q8k_high_b && !extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K) {
            kernels::quantize_f32_to_q8_k(d_norm_.as<float>(), q8k, M, cfg_.n_embd, stream);
            if (owns_kv && !extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K) {
                const bool fuse_v = (lw.wv && !extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K);
                kernels::matmul_repacked_q4_k_qkv_q8k_v3(
                    lw.wq->gpu_ptr, q_dim, d_q_.as<float>(),
                    lw.wk->gpu_ptr, kv_dim, d_k_.as<float>(),
                    fuse_v ? lw.wv->gpu_ptr : nullptr, fuse_v ? kv_dim : 0, d_v_.as<float>(),
                    q8k, M, cfg_.n_embd, stream);
                if (!fuse_v && lw.wv) {
                    if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K) {
                        kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                                 static_cast<int64_t>(M) * cfg_.n_embd, stream);
                        kernels::matmul_repacked_q6_k_tc_v3(lw.wv->gpu_ptr, d_f16_x_scratch_.data(),
                                                            d_v_.as<float>(), M, kv_dim, cfg_.n_embd, 0.0f, stream);
                    } else {
                        dispatch_matmul_f32_small(lw.wv, lw.wv->gpu_ptr, d_norm_.as<float>(), q8, d_f16_x_scratch_.data(),
                                                  d_v_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                    }
                }
                kernels::qkv_norm_rope_append_kv(
                    d_q_.as<float>(), d_k_.as<float>(), lw.wv ? d_v_.as<float>() : d_k_.as<float>(),
                    static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                    static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                    d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                    kv, il,
                    is_batched_decode ? nullptr : d_kv_base_pos_.as<int32_t>(),
                    is_batched_decode ? d_batch_kv_slots_.as<int32_t>() : nullptr,
                    M, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                if (!is_swa && kv.layer_has_sparse_index(il)) {
                    if (is_batched_decode) {
                        kv.update_sparse_bboxes_batched_gpu(il, d_batch_kv_slots_.as<int32_t>(), M, stream);
                    } else {
                        kv.update_sparse_bboxes_gpu(il, d_kv_base_pos_.as<int32_t>(), M, stream);
                    }
                }
            } else if (owns_kv) {
                kernels::matmul_repacked_q4_k_q8k_v3(lw.wq->gpu_ptr, q8k, d_q_.data(), false, M, q_dim, cfg_.n_embd, stream);
                dispatch_matmul_f32_small(lw.wk, lw.wk->gpu_ptr, d_norm_.as<float>(), q8, d_f16_x_scratch_.data(),
                                          d_k_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                if (lw.wv) {
                    if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K) {
                        kernels::matmul_repacked_q4_k_q8k_v3(lw.wv->gpu_ptr, q8k, d_v_.data(), false, M, kv_dim, cfg_.n_embd, stream);
                    } else if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K) {
                        kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                                 static_cast<int64_t>(M) * cfg_.n_embd, stream);
                        kernels::matmul_repacked_q6_k_tc_v3(lw.wv->gpu_ptr, d_f16_x_scratch_.data(),
                                                            d_v_.as<float>(), M, kv_dim, cfg_.n_embd, 0.0f, stream);
                    } else {
                        dispatch_matmul_f32_small(lw.wv, lw.wv->gpu_ptr, d_norm_.as<float>(), q8, d_f16_x_scratch_.data(),
                                                  d_v_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                    }
                }
                kernels::qkv_norm_rope_append_kv(
                    d_q_.as<float>(), d_k_.as<float>(), lw.wv ? d_v_.as<float>() : d_k_.as<float>(),
                    static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                    static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                    d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                    kv, il,
                    is_batched_decode ? nullptr : d_kv_base_pos_.as<int32_t>(),
                    is_batched_decode ? d_batch_kv_slots_.as<int32_t>() : nullptr,
                    M, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                if (!is_swa && kv.layer_has_sparse_index(il)) {
                    if (is_batched_decode) {
                        kv.update_sparse_bboxes_batched_gpu(il, d_batch_kv_slots_.as<int32_t>(), M, stream);
                    } else {
                        kv.update_sparse_bboxes_gpu(il, d_kv_base_pos_.as<int32_t>(), M, stream);
                    }
                }
            } else {
                kernels::matmul_repacked_q4_k_q8k_v3(lw.wq->gpu_ptr, q8k, d_q_.data(), false, M, q_dim, cfg_.n_embd, stream);
                kernels::rms_norm_rope_inplace(d_q_.as<float>(),
                                               static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                                               d_positions_.as<int32_t>(),
                                               is_swa ? nullptr : rope_freqs_ptr,
                                               M, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            }
        } else if (owns_kv && !extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K &&
            !extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K) {
            if (use_q8k_high_b) kernels::quantize_f32_to_q8_1(d_norm_.as<float>(), q8, M, cfg_.n_embd, stream);
            const bool fuse_v = (lw.wv && !extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K);
            kernels::matmul_repacked_q4_k_qkv_tc_v3(
                lw.wq->gpu_ptr, q_dim, d_q_.as<float>(),
                lw.wk->gpu_ptr, kv_dim, d_k_.as<float>(),
                fuse_v ? lw.wv->gpu_ptr : nullptr, fuse_v ? kv_dim : 0, d_v_.as<float>(),
                q8, M, cfg_.n_embd, stream);
            if (!fuse_v && lw.wv) {
                if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K) {
                    kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                             static_cast<int64_t>(M) * cfg_.n_embd, stream);
                    kernels::matmul_repacked_q6_k_tc_v3(lw.wv->gpu_ptr, d_f16_x_scratch_.data(),
                                                        d_v_.as<float>(), M, kv_dim, cfg_.n_embd, 0.0f, stream);
                } else {
                    dispatch_matmul_q8_or_f16(lw.wv, lw.wv->gpu_ptr, q8, d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                              d_v_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                }
            }
            kernels::qkv_norm_rope_append_kv(
                d_q_.as<float>(), d_k_.as<float>(), lw.wv ? d_v_.as<float>() : d_k_.as<float>(),
                static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                kv, il,
                is_batched_decode ? nullptr : d_kv_base_pos_.as<int32_t>(),
                is_batched_decode ? d_batch_kv_slots_.as<int32_t>() : nullptr,
                M, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            if (!is_swa && kv.layer_has_sparse_index(il)) {
                if (is_batched_decode) {
                    kv.update_sparse_bboxes_batched_gpu(il, d_batch_kv_slots_.as<int32_t>(), M, stream);
                } else {
                    kv.update_sparse_bboxes_gpu(il, d_kv_base_pos_.as<int32_t>(), M, stream);
                }
            }
        } else {
            if (use_q8k_high_b) kernels::quantize_f32_to_q8_1(d_norm_.as<float>(), q8, M, cfg_.n_embd, stream);
            if (!extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K) {
                kernels::matmul_repacked_q4_k_tc_v3(lw.wq->gpu_ptr, q8, d_q_.as<float>(), M, q_dim, cfg_.n_embd, stream);
            } else {
                dispatch_matmul_q8_or_f16(lw.wq, lw.wq->gpu_ptr, q8, d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                          d_q_.as<float>(), M, q_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
            }
            if (owns_kv) {
                if (!extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K) {
                    kernels::matmul_repacked_q4_k_tc_v3(lw.wk->gpu_ptr, q8, d_k_.as<float>(), M, kv_dim, cfg_.n_embd, stream);
                } else {
                    dispatch_matmul_q8_or_f16(lw.wk, lw.wk->gpu_ptr, q8, d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                              d_k_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                }
                if (lw.wv) {
                    if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K) {
                        kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                                 static_cast<int64_t>(M) * cfg_.n_embd, stream);
                        kernels::matmul_repacked_q6_k_tc_v3(lw.wv->gpu_ptr, d_f16_x_scratch_.data(),
                                                            d_v_.as<float>(), M, kv_dim, cfg_.n_embd, 0.0f, stream);
                    } else {
                        dispatch_matmul_q8_or_f16(lw.wv, lw.wv->gpu_ptr, q8, d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                                  d_v_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                    }
                }
                kernels::qkv_norm_rope_append_kv(
                    d_q_.as<float>(), d_k_.as<float>(), lw.wv ? d_v_.as<float>() : d_k_.as<float>(),
                    static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                    static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                    d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                    kv, il,
                    is_batched_decode ? nullptr : d_kv_base_pos_.as<int32_t>(),
                    is_batched_decode ? d_batch_kv_slots_.as<int32_t>() : nullptr,
                    M, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                if (!is_swa && kv.layer_has_sparse_index(il)) {
                    if (is_batched_decode) {
                        kv.update_sparse_bboxes_batched_gpu(il, d_batch_kv_slots_.as<int32_t>(), M, stream);
                    } else {
                        kv.update_sparse_bboxes_gpu(il, d_kv_base_pos_.as<int32_t>(), M, stream);
                    }
                }
            } else {
                kernels::rms_norm_rope_inplace(d_q_.as<float>(),
                                               static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                                               d_positions_.as<int32_t>(),
                                               is_swa ? nullptr : rope_freqs_ptr,
                                               M, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            }
        }
        rec_ev(P_QKV);

        const bool wo_q4 = (!extra.is_q3(lw.wo) && lw.wo->repacked && lw.wo->meta.dtype == DType::Q4_K);
        const bool wo_q6 = (!extra.is_q3(lw.wo) && lw.wo->repacked && lw.wo->meta.dtype == DType::Q6_K);
        const bool wo_f16_direct = wo_q6 || (use_q8k_high_b && wo_q4);
        bool attn_fused_out = false;
        if (is_batched_decode) {
            attn_fused_out = kernels::flash_decoding_gqa_batched(
                d_q_.as<float>(), kv, il,
                (wo_q4 || wo_q6) ? nullptr : d_attn_out_.as<float>(),
                (wo_q4 && !use_q8k_high_b) ? q8 : nullptr,
                wo_f16_direct ? d_f16_x_scratch_.data() : nullptr,
                d_batch_kv_starts_.as<int32_t>(), d_batch_kv_lens_.as<int32_t>(),
                M, cfg_.n_heads, cfg_.attn_scale, stream);
            if (!attn_fused_out) {
                kernels::flash_decoding_batched(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                                d_batch_kv_starts_.as<int32_t>(),
                                                d_batch_kv_lens_.as<int32_t>(),
                                                M, cfg_.n_heads, cfg_.attn_scale, stream);
            }
        } else {
            float* verify_split = (M <= 32 && d_f16_y_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_heads * 24 * (hd + 2) * sizeof(float))
                                      ? d_f16_y_scratch_.as<float>() : nullptr;
            if (!is_swa && kv.layer_has_sparse_index(il) && extra.sparse_cfg.enabled() && verify_split != nullptr) {
                attn_fused_out = sparse_kv::flash_verify_shared_kv_mflashkv(
                    d_q_.as<float>(), kv, il, extra.sparse_cfg, extra.sparse_ws,
                    (wo_q4 || wo_q6) ? nullptr : d_attn_out_.as<float>(),
                    (wo_q4 && !use_q8k_high_b) ? q8 : nullptr,
                    wo_f16_direct ? d_f16_x_scratch_.data() : nullptr,
                    verify_split, d_attn_counters_.as<int32_t>(),
                    d_kv_base_pos_.as<int32_t>(), d_tree_mask_.as<uint32_t>(),
                    M, cfg_.n_heads, cfg_.attn_scale, stream);
            }
            if (!attn_fused_out) {
                attn_fused_out = kernels::flash_attention_verify_gqa(
                    d_q_.as<float>(), kv, il,
                    (wo_q4 || wo_q6) ? nullptr : d_attn_out_.as<float>(),
                    (wo_q4 && !use_q8k_high_b) ? q8 : nullptr,
                    wo_f16_direct ? d_f16_x_scratch_.data() : nullptr,
                    d_kv_base_pos_.as<int32_t>(), d_tree_mask_.as<uint32_t>(),
                    M, cfg_.n_heads, cfg_.attn_scale, stream,
                    verify_split, d_attn_counters_.as<int32_t>());
            }
            if (!attn_fused_out) {
                kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                                 0, M, cfg_.n_heads, cfg_.attn_scale, stream,
                                                 nullptr, d_kv_base_pos_.as<int32_t>(), d_tree_mask_.as<uint32_t>());
            }
        }
        rec_ev(P_ATTN);

        if (attn_fused_out && use_q8k_high_b && wo_q4) {
            kernels::quantize_f16_to_q8_k(d_f16_x_scratch_.data(), q8k, M, q_dim, stream);
            kernels::matmul_repacked_q4_k_q8k_v3(lw.wo->gpu_ptr, q8k, d_proj_out_.data(), false, M, cfg_.n_embd, q_dim, stream);
        } else if (attn_fused_out && wo_q4) {
            kernels::matmul_repacked_q4_k_tc_v3(lw.wo->gpu_ptr, q8, d_proj_out_.as<float>(), M, cfg_.n_embd, q_dim, stream);
        } else if (attn_fused_out && wo_q6) {
            kernels::matmul_repacked_q6_k_tc_v3(lw.wo->gpu_ptr, d_f16_x_scratch_.data(),
                                                d_proj_out_.as<float>(), M, cfg_.n_embd, q_dim, 0.0f, stream);
        } else if (wo_q4) {
            if (use_q8k_high_b) {
                kernels::quantize_f32_to_q8_k(d_attn_out_.as<float>(), q8k, M, q_dim, stream);
                kernels::matmul_repacked_q4_k_q8k_v3(lw.wo->gpu_ptr, q8k, d_proj_out_.data(), false, M, cfg_.n_embd, q_dim, stream);
            } else {
                kernels::quantize_f32_to_q8_1(d_attn_out_.as<float>(), q8, M, q_dim, stream);
                kernels::matmul_repacked_q4_k_tc_v3(lw.wo->gpu_ptr, q8, d_proj_out_.as<float>(), M, cfg_.n_embd, q_dim, stream);
            }
        } else if (wo_q6) {
            kernels::cast_f32_to_f16(d_attn_out_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(M) * q_dim, stream);
            kernels::matmul_repacked_q6_k_tc_v3(lw.wo->gpu_ptr, d_f16_x_scratch_.data(),
                                                d_proj_out_.as<float>(), M, cfg_.n_embd, q_dim, 0.0f, stream);
        } else {
            dispatch_matmul_f32_small(lw.wo, lw.wo->gpu_ptr, d_attn_out_.as<float>(), q8, d_f16_x_scratch_.data(),
                                      d_proj_out_.as<float>(), M, cfg_.n_embd, q_dim, ws, stream, 0.0f, &extra);
        }

        // Mega-fused post_attn_norm + residual_add + ffn_norm -> q8 (or d_norm_ for zero-spill Q8_K at M >= 32!)
        kernels::rms_norm_residual_add_to_q8_1(
            d_proj_out_.as<float>(),
            static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
            d_hidden_.as<float>(), nullptr,
            static_cast<const float*>(lw.ffn_norm->gpu_ptr),
            use_q8k_high_b ? d_norm_.as<float>() : nullptr,
            use_q8k_high_b ? nullptr : q8, M, cfg_.n_embd, cfg_.rms_eps, true, stream);
        rec_ev(P_WO);

        // FFN: SONIC_Q3_G64 OR Zero-Spill Fused Gate+Up+GeGLU Q8_K / Smem8 BlockQ8_1!
        const bool ffn_is_q3 = extra.is_q3(lw.ffn_gate) || extra.is_q3(lw.ffn_up) || extra.is_q3(lw.ffn_down);
        if (ffn_is_q3) {
            if (use_q8k_high_b) {
                kernels::quantize_f32_to_q8_1(d_norm_.as<float>(), q8, M, cfg_.n_embd, stream);
            }
            if (extra.is_q3(lw.ffn_gate) && extra.is_q3(lw.ffn_up)) {
                if (extra.is_q3(lw.ffn_down) || (lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q4_K)) {
                    auto* q8_ffn = q8 + static_cast<size_t>(M) * (cfg_.n_embd >> 5);
                    kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                        lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                        q8, nullptr, q8_ffn, M, cfg_.n_ff, cfg_.n_embd, stream);
                    rec_ev(P_FFN_GU);
                    dispatch_matmul_q8_or_f16(lw.ffn_down, lw.ffn_down->gpu_ptr, q8_ffn, nullptr, nullptr,
                                              d_proj_out_.as<float>(), M, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
                } else {
                    kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                        lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                        q8, d_ffn_gate_.as<float>(), nullptr, M, cfg_.n_ff, cfg_.n_embd, stream);
                    rec_ev(P_FFN_GU);
                    dispatch_matmul_f32_small(lw.ffn_down, lw.ffn_down->gpu_ptr, d_ffn_gate_.as<float>(), q8, d_f16_x_scratch_.data(),
                                              d_proj_out_.as<float>(), M, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
                }
            } else {
                dispatch_matmul_q8_or_f16(lw.ffn_gate, lw.ffn_gate->gpu_ptr, q8, d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                          d_ffn_gate_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                dispatch_matmul_q8_or_f16(lw.ffn_up, lw.ffn_up->gpu_ptr, q8, d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                          d_ffn_up_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
                rec_ev(P_FFN_GU);
                dispatch_matmul_f32_small(lw.ffn_down, lw.ffn_down->gpu_ptr, d_ffn_gate_.as<float>(), q8, d_f16_x_scratch_.data(),
                                          d_proj_out_.as<float>(), M, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
            }
        } else if (use_q8k_high_b && lw.ffn_gate->repacked && lw.ffn_up->repacked &&
            lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K &&
            lw.ffn_down->repacked && (lw.ffn_down->meta.dtype == DType::Q6_K || lw.ffn_down->meta.dtype == DType::Q4_K)) {
            kernels::quantize_f32_to_q8_k(d_norm_.as<float>(), q8k, M, cfg_.n_embd, stream);
            kernels::matmul_repacked_q4_k_gate_up_geglu_q8k_v3(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8k, d_f16_x_scratch_.data(), M, cfg_.n_ff, cfg_.n_embd, stream);
            rec_ev(P_FFN_GU);
            if (lw.ffn_down->meta.dtype == DType::Q6_K) {
                kernels::matmul_repacked_q6_k_tc_v3(
                    lw.ffn_down->gpu_ptr, d_f16_x_scratch_.data(), d_proj_out_.as<float>(),
                    M, cfg_.n_embd, cfg_.n_ff, 0.0f, stream);
            } else {
                kernels::quantize_f16_to_q8_k(d_f16_x_scratch_.data(), q8k, M, cfg_.n_ff, stream);
                kernels::matmul_repacked_q4_k_q8k_v3(
                    lw.ffn_down->gpu_ptr, q8k, d_proj_out_.data(),
                    false, M, cfg_.n_embd, cfg_.n_ff, stream);
            }
        } else if (lw.ffn_gate->repacked && lw.ffn_up->repacked &&
            lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K &&
            lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q6_K) {
            kernels::matmul_repacked_q4_k_gate_up_geglu_direct_v3(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, nullptr, d_f16_x_scratch_.data(), nullptr, M, cfg_.n_ff, cfg_.n_embd, stream);
            rec_ev(P_FFN_GU);
            kernels::matmul_repacked_q6_k_tc_v3(
                lw.ffn_down->gpu_ptr, d_f16_x_scratch_.data(), d_proj_out_.as<float>(),
                M, cfg_.n_embd, cfg_.n_ff, 0.0f, stream);
        } else if (lw.ffn_gate->repacked && lw.ffn_up->repacked &&
                   lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K &&
                   lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q4_K) {
            auto* q8_ffn = q8 + static_cast<size_t>(M) * (cfg_.n_embd >> 5);
            kernels::matmul_repacked_q4_k_gate_up_geglu_direct_v3(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, nullptr, nullptr, q8_ffn, M, cfg_.n_ff, cfg_.n_embd, stream);
            rec_ev(P_FFN_GU);
            kernels::matmul_repacked_q4_k_tc_v3(
                lw.ffn_down->gpu_ptr, q8_ffn, d_proj_out_.as<float>(),
                M, cfg_.n_embd, cfg_.n_ff, stream);
        } else {
            if (lw.ffn_gate->repacked && lw.ffn_up->repacked &&
                lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
                kernels::matmul_repacked_q4_k_gate_up_geglu_direct_v3(
                    lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                    q8, d_ffn_gate_.as<float>(), nullptr, nullptr, M, cfg_.n_ff, cfg_.n_embd, stream);
            } else if (lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
                kernels::matmul_gate_up_geglu_q4_k_q8_1(
                    lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                    q8, d_ffn_gate_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, stream);
            } else {
                kernels::matmul_q8_1(lw.ffn_gate->gpu_ptr, lw.ffn_gate->meta.dtype, q8, d_ffn_gate_.as<float>(),
                                     M, cfg_.n_ff, cfg_.n_embd, stream);
                kernels::matmul_q8_1(lw.ffn_up->gpu_ptr, lw.ffn_up->meta.dtype, q8, d_ffn_up_.as<float>(),
                                     M, cfg_.n_ff, cfg_.n_embd, stream);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
            }
            rec_ev(P_FFN_GU);
            dispatch_matmul_f32_small(lw.ffn_down, lw.ffn_down->gpu_ptr, d_ffn_gate_.as<float>(), q8, d_f16_x_scratch_.data(),
                                      d_proj_out_.as<float>(), M, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        }

        const bool has_ple = (d_ple > 0 && lw.ple_inp_gate != nullptr);
        const bool ple_fast = (has_ple && !extra.is_q3(lw.ple_inp_gate) && !extra.is_q3(lw.ple_proj) &&
                               lw.ple_inp_gate->repacked && lw.ple_inp_gate->meta.dtype == DType::Q4_K &&
                               lw.ple_proj->repacked && (d_ple % 32) == 0);
        const float* out_scale_ptr = lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr;
        const float* next_norm_w = (il + 1 < cfg_.n_layers)
                                       ? static_cast<const float*>(layers_[il + 1].attn_norm->gpu_ptr)
                                       : static_cast<const float*>(w_output_norm_->gpu_ptr);
        float* next_out_f32 = (il + 1 < cfg_.n_layers)
                                  ? (layer_needs_norm_f32(il + 1) ? d_norm_.as<float>() : nullptr)
                                  : d_h_nextn_.as<float>();
        kernels::BlockQ8_1* next_q8 = (il + 1 < cfg_.n_layers && !use_q8k_high_b) ? q8 : nullptr;

        if (ple_fast) {
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                d_hidden_.as<float>(), nullptr,
                nullptr, nullptr, q8, M, cfg_.n_embd, cfg_.rms_eps, false, stream);
            rec_ev(P_FFN_DN);

            const float* ple_il = d_ple_all_.as<float>() + static_cast<size_t>(il) * M * d_ple;
            if (lw.ple_proj->meta.dtype == DType::Q6_K) {
                kernels::ple_gate_gelu_mul_small_m_v3(lw.ple_inp_gate->gpu_ptr, q8, ple_il,
                                                      d_f16_x_scratch_.data(), nullptr, M, d_ple, cfg_.n_embd, stream);
                kernels::matmul_repacked_q6_k_tc_v3(lw.ple_proj->gpu_ptr, d_f16_x_scratch_.data(),
                                                    d_proj_out_.as<float>(), M, cfg_.n_embd, d_ple, 0.0f, stream);
            } else {
                auto* q8_ple = q8 + static_cast<size_t>(M) * (cfg_.n_embd >> 5);
                kernels::ple_gate_gelu_mul_small_m_v3(lw.ple_inp_gate->gpu_ptr, q8, ple_il,
                                                      nullptr, q8_ple, M, d_ple, cfg_.n_embd, stream);
                kernels::matmul_repacked_q4_k_tc_v3(lw.ple_proj->gpu_ptr, q8_ple,
                                                    d_proj_out_.as<float>(), M, cfg_.n_embd, d_ple, stream);
            }
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                d_hidden_.as<float>(),
                out_scale_ptr,
                next_norm_w, next_out_f32, next_q8, M, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
            rec_ev(P_PLE_BLK);
        } else if (has_ple) {
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                                           d_hidden_.as<float>(), nullptr,
                                           M, cfg_.n_embd, cfg_.rms_eps, stream);
            rec_ev(P_FFN_DN);

            const float* ple_il = d_ple_all_.as<float>() + static_cast<size_t>(il) * M * d_ple;
            dispatch_matmul_f32_small(lw.ple_inp_gate, lw.ple_inp_gate->gpu_ptr, d_hidden_.as<float>(), q8, d_f16_x_scratch_.data(),
                                      d_ple_gate_.as<float>(), M, d_ple, cfg_.n_embd, ws, stream, 0.0f, &extra);
            kernels::gelu_mul_f32(d_ple_gate_.as<float>(), ple_il,
                                  static_cast<int64_t>(M) * d_ple, stream);
            dispatch_matmul_f32_small(lw.ple_proj, lw.ple_proj->gpu_ptr, d_ple_gate_.as<float>(), q8, d_f16_x_scratch_.data(),
                                      d_proj_out_.as<float>(), M, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                d_hidden_.as<float>(),
                out_scale_ptr,
                next_norm_w, next_out_f32, next_q8, M, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
            rec_ev(P_PLE_BLK);
        } else {
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                d_hidden_.as<float>(),
                out_scale_ptr,
                next_norm_w, next_out_f32, next_q8, M, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
            rec_ev(P_FFN_DN);
            rec_ev(P_PLE_BLK);
        }
    }

    // 4. Final Norm (already fused into layer 41 when next_attn_norm_primed!)
    if (!next_attn_norm_primed) {
        kernels::rms_norm(d_hidden_.as<float>(),
                          static_cast<const float*>(w_output_norm_->gpu_ptr),
                          d_h_nextn_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
    }

    // 5. Batched LM Head: SONIC_Q4_G32 OR 121 TFLOP/s Direct Zero-Spill RepackedQ6K FP16 TC Zero-Logits Argmax!
    if (extra.is_q4_g32(w_output_)) {
        kernels::quantize_f32_to_q8_1(d_h_nextn_.as<float>(), q8, M, cfg_.n_embd, stream);
        kernels::matmul_sonic_q4_g32_q8_1(w_output_->gpu_ptr, q8, d_logits_.as<float>(),
                                          M, cfg_.n_vocab, cfg_.n_embd, cfg_.final_logit_softcapping, stream);
    } else if (greedy_argmax && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
        kernels::cast_f32_to_f16(d_h_nextn_.as<float>(), d_f16_x_scratch_.data(),
                                 static_cast<int64_t>(M) * cfg_.n_embd, stream);
        kernels::matmul_repacked_q6_k_f16_argmax_v3(w_output_->gpu_ptr, d_f16_x_scratch_.data(),
                                                    d_greedy_ids_.as<int32_t>(),
                                                    d_lm_argmax_scratch_.data(),
                                                    M, cfg_.n_vocab, cfg_.n_embd, stream);
    } else if (w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
        kernels::cast_f32_to_f16(d_h_nextn_.as<float>(), d_f16_x_scratch_.data(),
                                 static_cast<int64_t>(M) * cfg_.n_embd, stream);
        kernels::matmul_repacked_q6_k_tc_v3(w_output_->gpu_ptr, d_f16_x_scratch_.data(),
                                            d_logits_.as<float>(), M, cfg_.n_vocab, cfg_.n_embd,
                                            cfg_.final_logit_softcapping, stream);
    } else {
        dispatch_matmul_q8_or_f16(w_output_, w_output_->gpu_ptr, q8, d_h_nextn_.as<float>(),
                                  d_f16_x_scratch_.data(), d_logits_.as<float>(),
                                  M, cfg_.n_vocab, cfg_.n_embd, ws, stream, cfg_.final_logit_softcapping, &extra);
    }
    rec_ev(P_LM);

    if (profile_phases && !evs.empty()) {
        SONIC_CUDA_CHECK(cudaEventSynchronize(evs.back()));
        double ph_ms[P_COUNT]{};
        for (size_t i = 1; i < evs.size(); ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, evs[i - 1], evs[i]);
            if (ev_phase[i] >= 0 && ev_phase[i] < P_COUNT) ph_ms[ev_phase[i]] += dt;
        }
        float total_ms = 0.0f;
        cudaEventElapsedTime(&total_ms, evs.front(), evs.back());
        std::printf("[PROFILE VERIFY M=%d] embd+ple=%.2f qkv=%.2f attn=%.2f wo=%.2f ffn_gu=%.2f ffn_dn=%.2f ple_blk=%.2f lm=%.2f | gpu_total=%.2fms\n",
                    M, ph_ms[P_EMBD_PLE], ph_ms[P_QKV], ph_ms[P_ATTN], ph_ms[P_WO],
                    ph_ms[P_FFN_GU], ph_ms[P_FFN_DN], ph_ms[P_PLE_BLK], ph_ms[P_LM], total_ms);
        for (auto e : evs) cudaEventDestroy(e);
    }
}

// CUDA Graph body for pruned shared-KV tail layers (24..41) + output_norm + 262k LM Head at end of prefill!
// Uses Mega-Fused decode_v3 kernels (4x GQA FlashDecoding -> Q8_1, fused residual+norm->Q8_1, smem-cached GEMV)!
void Gemma4Model::run_pruned_tail_body(PagedKVCache& kv, cudaStream_t stream) {
    auto& extra = extra_state_for(this);
    kernels::MatmulWorkspace ws{};
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);
    auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();

    const int n_kv_from_start = cfg_.n_layers - cfg_.shared_kv_layers;
    const int d_ple = cfg_.n_embd_per_layer;
    const float* rope_freqs_ptr = w_rope_freqs_ ? static_cast<const float*>(w_rope_freqs_->gpu_ptr) : nullptr;

    bool next_attn_norm_primed = false;
    if (n_kv_from_start < cfg_.n_layers) {
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(layers_[n_kv_from_start].attn_norm->gpu_ptr),
                                  nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        next_attn_norm_primed = true;
    }

    for (int il = n_kv_from_start; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;

        if (!next_attn_norm_primed) {
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                      nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        }
        next_attn_norm_primed = false;

        if (!extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K) {
            kernels::matmul_repacked_q4_k_m1_v3(lw.wq->gpu_ptr, q8, d_q_.as<float>(), q_dim, cfg_.n_embd, stream);
        } else {
            dispatch_matmul_q8_or_f16(lw.wq, lw.wq->gpu_ptr, q8, nullptr, nullptr, d_q_.as<float>(),
                                      1, q_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
        }
        kernels::rms_norm_rope_inplace(d_q_.as<float>(),
                                       static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                                       d_positions_.as<int32_t>(),
                                       is_swa ? nullptr : rope_freqs_ptr,
                                       1, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);

        const bool wo_direct_q8 = extra.is_q3(lw.wo) ||
            (lw.wo->repacked && (lw.wo->meta.dtype == DType::Q4_K || lw.wo->meta.dtype == DType::Q6_K));
        bool gqa_ok = false;
        if (!is_swa && kv.layer_has_sparse_index(il) && extra.sparse_cfg.enabled()) {
            gqa_ok = sparse_kv::flash_decode_gqa_m1_mflashkv(
                d_q_.as<float>(), kv, il, extra.sparse_cfg, extra.sparse_ws,
                wo_direct_q8 ? nullptr : d_attn_out_.as<float>(),
                wo_direct_q8 ? q8 : nullptr,
                d_split_kv_.as<float>(), d_attn_counters_.as<int32_t>(), kv.d_seq_len(),
                cfg_.n_heads, cfg_.attn_scale, stream);
        }
        if (!gqa_ok) {
            gqa_ok = kernels::flash_decoding_gqa_m1(
                d_q_.as<float>(), kv, il,
                wo_direct_q8 ? nullptr : d_attn_out_.as<float>(),
                wo_direct_q8 ? q8 : nullptr,
                d_split_kv_.as<float>(), d_attn_counters_.as<int32_t>(), kv.d_seq_len(),
                cfg_.n_heads, cfg_.attn_scale, stream);
        }
        if (!gqa_ok) {
            kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         d_split_kv_.as<float>(), kv.d_seq_len(),
                                         cfg_.n_heads, cfg_.attn_scale, stream);
        }

        if (gqa_ok && wo_direct_q8) {
            dispatch_matmul_q8_or_f16(lw.wo, lw.wo->gpu_ptr, q8, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, q_dim, ws, stream, 0.0f, &extra);
        } else {
            dispatch_matmul_f32_small(lw.wo, lw.wo->gpu_ptr, d_attn_out_.as<float>(), q8, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, q_dim, ws, stream, 0.0f, &extra);
        }
        kernels::rms_norm_residual_add_to_q8_1(
            d_proj_out_.as<float>(),
            static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
            d_hidden_.as<float>(), nullptr,
            static_cast<const float*>(lw.ffn_norm->gpu_ptr),
            nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);

        if (extra.is_q3(lw.ffn_gate) && extra.is_q3(lw.ffn_up) &&
            (extra.is_q3(lw.ffn_down) || lw.ffn_down->repacked)) {
            auto* q8_ffn = q8 + (cfg_.n_embd >> 5);
            kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, nullptr, q8_ffn, 1, cfg_.n_ff, cfg_.n_embd, stream);
            dispatch_matmul_q8_or_f16(lw.ffn_down, lw.ffn_down->gpu_ptr, q8_ffn, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        } else if (lw.ffn_gate->repacked && lw.ffn_up->repacked &&
            !extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) &&
            lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K &&
            (extra.is_q3(lw.ffn_down) || lw.ffn_down->repacked)) {
            auto* q8_ffn = q8 + (cfg_.n_embd >> 5);
            kernels::matmul_repacked_q4_k_gate_up_geglu_m1_v3(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, nullptr, q8_ffn, cfg_.n_ff, cfg_.n_embd, stream);
            dispatch_matmul_q8_or_f16(lw.ffn_down, lw.ffn_down->gpu_ptr, q8_ffn, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        } else {
            if (extra.is_q3(lw.ffn_gate) && extra.is_q3(lw.ffn_up)) {
                kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                    lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                    q8, d_ffn_gate_.as<float>(), nullptr, 1, cfg_.n_ff, cfg_.n_embd, stream);
            } else if (!extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) &&
                lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
                kernels::matmul_gate_up_geglu_q4_k_q8_1(
                    lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                    q8, d_ffn_gate_.as<float>(), 1, cfg_.n_ff, cfg_.n_embd, stream);
            } else {
                dispatch_matmul_q8_or_f16(lw.ffn_gate, lw.ffn_gate->gpu_ptr, q8, nullptr, nullptr, d_ffn_gate_.as<float>(),
                                          1, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                dispatch_matmul_q8_or_f16(lw.ffn_up, lw.ffn_up->gpu_ptr, q8, nullptr, nullptr, d_ffn_up_.as<float>(),
                                          1, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
            }
            dispatch_matmul_f32_small(lw.ffn_down, lw.ffn_down->gpu_ptr, d_ffn_gate_.as<float>(), q8, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        }

        const bool has_ple = (d_ple > 0 && lw.ple_inp_gate != nullptr);
        const bool ple_fast = (has_ple && !extra.is_q3(lw.ple_inp_gate) &&
                               lw.ple_inp_gate->repacked && lw.ple_inp_gate->meta.dtype == DType::Q4_K &&
                               (extra.is_q3(lw.ple_proj) || lw.ple_proj->repacked) && (d_ple % 32) == 0);
        const float* next_norm_w = (il + 1 < cfg_.n_layers)
                                       ? static_cast<const float*>(layers_[il + 1].attn_norm->gpu_ptr)
                                       : static_cast<const float*>(w_output_norm_->gpu_ptr);
        float* next_out_f32 = (il + 1 < cfg_.n_layers) ? nullptr : d_h_nextn_.as<float>();

        if (ple_fast) {
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                d_hidden_.as<float>(), nullptr,
                nullptr, nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, false, stream);
            const float* ple_il = d_ple_tok_.as<float>() + static_cast<size_t>(il - n_kv_from_start) * d_ple;
            auto* q8_ple = q8 + (cfg_.n_embd >> 5);
            kernels::ple_gate_gelu_mul_from_q8_1_m1_v3(lw.ple_inp_gate->gpu_ptr, q8, ple_il,
                                                       q8_ple, d_ple, cfg_.n_embd, stream);
            dispatch_matmul_q8_or_f16(lw.ple_proj, lw.ple_proj->gpu_ptr, q8_ple, nullptr, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                d_hidden_.as<float>(),
                lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                next_norm_w, next_out_f32, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
        } else if (has_ple) {
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                                           d_hidden_.as<float>(), nullptr,
                                           1, cfg_.n_embd, cfg_.rms_eps, stream);
            const float* ple_il = d_ple_tok_.as<float>() + static_cast<size_t>(il - n_kv_from_start) * d_ple;
            dispatch_matmul_f32_small(lw.ple_inp_gate, lw.ple_inp_gate->gpu_ptr, d_hidden_.as<float>(), q8, nullptr,
                                      d_ple_gate_.as<float>(), 1, d_ple, cfg_.n_embd, ws, stream, 0.0f, &extra);
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(), d_ple, stream);
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(), d_ple, stream);
            dispatch_matmul_f32_small(lw.ple_proj, lw.ple_proj->gpu_ptr, d_ple_gate_.as<float>(), q8, nullptr,
                                      d_proj_out_.as<float>(), 1, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                d_hidden_.as<float>(),
                lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                next_norm_w, next_out_f32, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
        } else {
            kernels::rms_norm_residual_add_to_q8_1(
                d_proj_out_.as<float>(),
                static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                d_hidden_.as<float>(),
                lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                next_norm_w, next_out_f32, q8, 1, cfg_.n_embd, cfg_.rms_eps, true, stream);
            next_attn_norm_primed = true;
        }
    }

    if (!next_attn_norm_primed) {
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(w_output_norm_->gpu_ptr),
                                  d_h_nextn_.as<float>(), q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
    }
    const void* lm_q4_qs = extra.sonic_q4_lm_qs ? extra.sonic_q4_lm_qs : w_lm_q4_qs_.data();
    const void* lm_q4_sc = extra.sonic_q4_lm_scales ? extra.sonic_q4_lm_scales : w_lm_q4_scales_.data();
    if (use_lm_head_q4_) {
        kernels::matmul_q4_g32_q8_1_m1_softcap(lm_q4_qs, lm_q4_sc,
                                               q8, d_logits_.as<float>(),
                                               cfg_.n_vocab, cfg_.n_embd, cfg_.final_logit_softcapping, stream);
    } else if (w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
        kernels::matmul_repacked_q6_k_m1_v3(w_output_->gpu_ptr, q8, d_logits_.as<float>(),
                                            cfg_.n_vocab, cfg_.n_embd, cfg_.final_logit_softcapping, stream);
    } else {
        dispatch_matmul_q8_or_f16(w_output_, w_output_->gpu_ptr, q8, d_h_nextn_.as<float>(),
                                  d_f16_x_scratch_.data(), d_logits_.as<float>(),
                                  1, cfg_.n_vocab, cfg_.n_embd, ws, stream, cfg_.final_logit_softcapping, &extra);
    }
}

Status Gemma4Model::forward(const ForwardRequest& req,
                            PagedKVCache& kv,
                            cudaStream_t stream,
                            ForwardResult& out) {
    if (req.n_tokens <= 0) return Status::Error(1, "forward called with n_tokens <= 0");
    Status st = kv.ensure_positions(req.start_pos, req.n_tokens, stream);
    if (!st) return st;

    auto& extra = extra_state_for(this);
    extra.ensure_sparse_ws(kv, cfg_);

    const int M = req.n_tokens;
    const bool use_fused_argmax = req.greedy_argmax_only &&
                                  (use_lm_head_q4_ || (!extra.is_q4_g32(w_output_) && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K));
    const int n_out = (req.return_all_logits && !use_fused_argmax) ? M : 1;
    ensure_scratch(M, n_out);

    // Fast path: single-token decode with CUDA Graph capture/replay!
    static const bool profile_e2e = sonic_profile_enabled_m();
    const bool can_use_graph = (M == 1 && req.tokens != nullptr && req.d_raw_embeddings == nullptr &&
                                all_compute_on_vram_ && !req.return_embeddings);

    if (can_use_graph) {
        const int32_t tok = req.tokens[0];
        const int32_t pos = req.start_pos;
        kv.set_seq_len(pos + 1, stream);

        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (cfg_.n_embd_per_layer > 0 && w_ple_tok_embd_) {
            Status gs = extra.safe_gather_ple(mem_, w_ple_tok_embd_, &tok, 1, d_ple_raw_.data(), stream);
            if (!gs) return gs;
        }

        if (profile_e2e) {
            static int dprof_cnt = 0;
            if (dprof_cnt++ < 3) {
                run_single_decode_body(kv, stream, use_fused_argmax, true);
                out.d_logits = use_fused_argmax ? nullptr : d_logits_.as<float>();
                out.d_greedy_ids = use_fused_argmax ? d_greedy_ids_.as<int32_t>() : nullptr;
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = 1;
                return Status::Ok();
            }
        }

        if (graph_kv_ptr_ != &kv) {
            destroy_cuda_graph();
        }

        cudaGraph_t& g_ref = use_fused_argmax ? decode_graph_greedy_ : decode_graph_;
        cudaGraphExec_t& ex_ref = use_fused_argmax ? decode_graph_greedy_exec_ : decode_graph_exec_;
        if (!ex_ref) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_single_decode_body(kv, stream, use_fused_argmax, false);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ref));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ex_ref, g_ref, nullptr, nullptr, 0));
            graph_kv_ptr_ = &kv;
        }

        SONIC_CUDA_CHECK(cudaGraphLaunch(ex_ref, stream));
        ++cuda_graph_hits_;

        out.d_logits = use_fused_argmax ? nullptr : d_logits_.as<float>();
        out.d_greedy_ids = use_fused_argmax ? d_greedy_ids_.as<int32_t>() : nullptr;
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = 1;
        return Status::Ok();
    }

    // Fast path 2: Continuous Batched Multi-Sequence Decode (B = 2..128 independent sequences) via CUDA Graph!
    if (req.is_batched_decode && M >= 2 && M <= 128 && req.tokens &&
        req.batch_positions && req.batch_kv_starts && req.batch_kv_lens && all_compute_on_vram_) {
        const bool batch_fused_argmax = req.greedy_argmax_only && !extra.is_q4_g32(w_output_) && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K;
        int32_t h_slots[128];
        for (int b = 0; b < M; ++b) {
            h_slots[b] = req.batch_kv_starts[b] + req.batch_positions[b];
        }
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), req.tokens,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), req.batch_positions,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_starts_.data(), req.batch_kv_starts,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_slots_.data(), h_slots,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_batch_kv_lens_.data(), req.batch_kv_lens,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (cfg_.n_embd_per_layer > 0 && w_ple_tok_embd_) {
            Status gs = extra.safe_gather_ple(mem_, w_ple_tok_embd_, req.tokens, M, d_ple_raw_.data(), stream);
            if (!gs) return gs;
        }
        if (graph_kv_ptr_ != &kv) destroy_cuda_graph();
        if (profile_e2e) {
            static bool bprof_done[129]{};
            if (!bprof_done[M]) {
                bprof_done[M] = true;
                run_verify_batch_body(kv, M, stream, true, batch_fused_argmax, true);
                out.d_logits = batch_fused_argmax ? nullptr : d_logits_.as<float>();
                out.d_greedy_ids = batch_fused_argmax ? d_greedy_ids_.as<int32_t>() : nullptr;
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = M;
                return Status::Ok();
            }
        }
        cudaGraph_t& g_ref = batch_fused_argmax ? batch_graphs_greedy_[M] : batch_graphs_[M];
        cudaGraphExec_t& ex_ref = batch_fused_argmax ? batch_graph_greedy_execs_[M] : batch_graph_execs_[M];
        if (!ex_ref) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_verify_batch_body(kv, M, stream, true, batch_fused_argmax, false);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ref));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ex_ref, g_ref, nullptr, nullptr, 0));
            graph_kv_ptr_ = &kv;
        }
        SONIC_CUDA_CHECK(cudaGraphLaunch(ex_ref, stream));
        ++cuda_graph_hits_;
        out.d_logits = batch_fused_argmax ? nullptr : d_logits_.as<float>();
        out.d_greedy_ids = batch_fused_argmax ? d_greedy_ids_.as<int32_t>() : nullptr;
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = M;
        return Status::Ok();
    }

    // Fast path 3: Multi-token Linear & Tree Speculation Verification (M = 2..32) via Cached CUDA Graphs!
    const bool can_use_verify_graph = (M >= 2 && M <= 32 && req.return_all_logits &&
                                       req.tokens != nullptr && req.d_raw_embeddings == nullptr &&
                                       all_compute_on_vram_ && !req.return_embeddings);
    if (can_use_verify_graph) {
        const bool verify_fused_argmax = req.greedy_argmax_only && !extra.is_q4_g32(w_output_) && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K;
        int32_t h_pos[32];
        uint32_t h_mask[32];
        const int32_t base_pos = req.start_pos;
        for (int i = 0; i < M; ++i) {
            h_pos[i]  = req.tree_depths ? (base_pos + req.tree_depths[i]) : (base_pos + i);
            h_mask[i] = req.tree_masks  ? req.tree_masks[i] : ((i == 31) ? 0xFFFFFFFFu : ((1u << (i + 1)) - 1u));
        }
        kv.set_seq_len(req.start_pos + M, stream);

        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), req.tokens,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), h_pos,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_kv_base_pos_.data(), &base_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tree_mask_.data(), h_mask,
                                         static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        if (cfg_.n_embd_per_layer > 0 && w_ple_tok_embd_) {
            Status gs = extra.safe_gather_ple(mem_, w_ple_tok_embd_, req.tokens, M, d_ple_raw_.data(), stream);
            if (!gs) return gs;
        }

        if (graph_kv_ptr_ != &kv) {
            destroy_cuda_graph();
        }

        if (profile_e2e) {
            static int vprof_cnt = 0;
            if (vprof_cnt++ < 3) {
                run_verify_batch_body(kv, M, stream, false, verify_fused_argmax, true);
                out.d_logits = verify_fused_argmax ? nullptr : d_logits_.as<float>();
                out.d_greedy_ids = verify_fused_argmax ? d_greedy_ids_.as<int32_t>() : nullptr;
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = M;
                return Status::Ok();
            }
        }
        cudaGraph_t& g_ref = verify_fused_argmax ? verify_graphs_greedy_[M] : verify_graphs_[M];
        cudaGraphExec_t& ex_ref = verify_fused_argmax ? verify_graph_greedy_execs_[M] : verify_graph_execs_[M];
        if (!ex_ref) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_verify_batch_body(kv, M, stream, false, verify_fused_argmax, false);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ref));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ex_ref, g_ref, nullptr, nullptr, 0));
            graph_kv_ptr_ = &kv;
        }

        SONIC_CUDA_CHECK(cudaGraphLaunch(ex_ref, stream));
        ++cuda_graph_hits_;

        out.d_logits = verify_fused_argmax ? nullptr : d_logits_.as<float>();
        out.d_greedy_ids = verify_fused_argmax ? d_greedy_ids_.as<int32_t>() : nullptr;
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = M;
        return Status::Ok();
    }

    // General path: Prefill / Multimodal / Batched MTP Verification / Offloaded Layers
    std::vector<int32_t> h_pos(M);
    for (int i = 0; i < M; ++i) h_pos[i] = req.start_pos + i;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), h_pos.data(),
                                     static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    kv.set_seq_len(req.start_pos + M, stream);

    const float embd_scale = std::sqrt(static_cast<float>(cfg_.n_embd));
    if (req.d_raw_embeddings && !req.tokens) {
        // Pure multimodal embedding batch (NO sqrt(2560) scaling!)
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_hidden_.data(), req.d_raw_embeddings,
                                         static_cast<size_t>(M) * cfg_.n_embd * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream));
    } else if (req.tokens) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), req.tokens,
                                         static_cast<size_t>(M) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        void* tok_ptr = mem_->get_gpu_ptr(w_tok_embd_, stream);
        dispatch_get_rows(w_tok_embd_, tok_ptr,
                          d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                          M, cfg_.n_embd, embd_scale, stream, &extra);
        // Overlay any multimodal embedding rows if mixed batch
        if (req.d_raw_embeddings && req.is_raw_embd_mask) {
            for (int i = 0; i < M; ++i) {
                if (req.is_raw_embd_mask[i]) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(
                        d_hidden_.as<float>() + static_cast<size_t>(i) * cfg_.n_embd,
                        req.d_raw_embeddings + static_cast<size_t>(i) * cfg_.n_embd,
                        static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    kernels::MatmulWorkspace ws;
    ws.cublas = cublas_.get();
    ws.f16_weight_scratch = d_f16_w_scratch_.data();
    ws.f16_weight_scratch_bytes = d_f16_w_scratch_.size();
    ws.f16_input_scratch = d_f16_x_scratch_.data();
    ws.f16_input_scratch_bytes = d_f16_x_scratch_.size();
    ws.f16_output_scratch = d_f16_y_scratch_.data();
    ws.f16_output_scratch_bytes = d_f16_y_scratch_.size();
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);

    // sm_89 Per-Row INT8 (121 TOPS full-rate!) & FP8 E4M3 Tensor Core Prefill scratch partitions (ZERO extra VRAM!)
    void* fp8_w_buf   = d_f16_w_scratch_.data();                                              // 28 MiB: W_i8 / W_fp8
    void* fp8_lt_ws   = static_cast<uint8_t*>(d_f16_w_scratch_.data()) + 28ULL * 1024 * 1024; // 28 MiB: cublasLt ws
    const size_t fp8_lt_ws_bytes = (d_f16_w_scratch_.size() > 28ULL * 1024 * 1024)
                                       ? (d_f16_w_scratch_.size() - 28ULL * 1024 * 1024)
                                       : 0;
    void* fp8_x_buf   = d_f16_x_scratch_.data();                                              // 12 MiB: X_i8 / X_fp8
    void* fp8_f16_tmp = static_cast<uint8_t*>(d_f16_x_scratch_.data()) + 12ULL * 1024 * 1024; // 12 MiB: F16 tmp / row scales
    float* d_x_i8_sc_a = reinterpret_cast<float*>(fp8_f16_tmp);                               // [0..4095] row scales A
    float* d_x_i8_sc_b = d_x_i8_sc_a + 4096;                                                  // [4096..8191] row scales B
    float* d_bf_i8_sc  = d_x_i8_sc_b + 4096;                                                  // [8192..] BF16 W row scales
    float* d_x_fp8_scale  = d_fp8_scales_.as<float>() + 1020;
    float* d_bf_fp8_scale = d_fp8_scales_.as<float>() + 1021;

    auto pad_fp8_x_rows = [&](int m_actual, int m_pad, int K) {
        if (m_pad > m_actual) {
            cudaMemsetAsync(static_cast<uint8_t*>(fp8_x_buf) + static_cast<size_t>(m_actual) * K,
                            0, static_cast<size_t>(m_pad - m_actual) * K, stream);
        }
    };
    auto run_fp8_repacked = [&](const ManagedTensor* t, const void* w_ptr, void* y_out, bool y_is_f16,
                                int m_pad, int N, int K) {
        if (t->meta.dtype == DType::Q4_K) {
            kernels::dequant_repacked_q4_k_to_fp8_coalesced(w_ptr, fp8_w_buf, t->d_fp8_scale, N, K, stream);
        } else {
            kernels::dequant_repacked_q6_k_to_fp8_coalesced(w_ptr, fp8_w_buf, t->d_fp8_scale, N, K, stream);
        }
        kernels::matmul_fp8_cublaslt_tuned(fp8_w_buf, t->d_fp8_scale, fp8_x_buf, d_x_fp8_scale,
                                           y_out, y_is_f16, m_pad, N, K, fp8_lt_ws, fp8_lt_ws_bytes, stream);
    };
    auto run_int8_repacked = [&](const ManagedTensor* t, const void* w_ptr, const float* w_row_sc,
                                 int32_t* y_i32_out, int m_pad, int N, int K) {
        if (extra.is_q3(t)) {
            kernels::dequant_sonic_q3_g64_to_int8_rowwise(w_ptr, fp8_w_buf, w_row_sc, N, K, stream);
        } else if (t->meta.dtype == DType::Q4_K) {
            kernels::dequant_repacked_q4_k_to_int8_rowwise(w_ptr, fp8_w_buf, w_row_sc, N, K, stream);
        } else {
            kernels::dequant_repacked_q6_k_to_int8_rowwise(w_ptr, fp8_w_buf, w_row_sc, N, K, stream);
        }
        kernels::matmul_int8_cublaslt(fp8_w_buf, fp8_x_buf, y_i32_out,
                                      m_pad, N, K, fp8_lt_ws, fp8_lt_ws_bytes, stream);
    };

    // Prefill Row Pruning: layers 24..41 never write to KV cache, so prune non-output prompt rows!
    const int n_kv_from_start = cfg_.n_layers - cfg_.shared_kv_layers;
    const bool prune_shared = (M > 1 && !req.return_all_logits && !req.return_embeddings &&
                               cfg_.shared_kv_layers > 0 && n_kv_from_start > 0 && n_kv_from_start < cfg_.n_layers);
    const bool skip_shared_layers = (req.skip_logits && !req.return_all_logits && !req.return_embeddings &&
                                     cfg_.shared_kv_layers > 0 && n_kv_from_start > 0 && n_kv_from_start < cfg_.n_layers);
    const int active_layers = skip_shared_layers ? n_kv_from_start : cfg_.n_layers;

    const int d_ple = cfg_.n_embd_per_layer;
    if (d_ple > 0 && w_ple_tok_embd_) {
        std::vector<int32_t> ple_ids(M, 0); // Multimodal rows use padding token ID 0
        if (req.tokens) {
            for (int i = 0; i < M; ++i) {
                ple_ids[i] = (req.is_raw_embd_mask && req.is_raw_embd_mask[i]) ? 0 : req.tokens[i];
            }
        }
        Status gs = extra.safe_gather_ple(mem_, w_ple_tok_embd_, ple_ids.data(), M, d_ple_raw_.data(), stream);
        if (!gs) return gs;
    }

    const bool ple_pruned_layout = (d_ple > 0 && w_ple_tok_embd_ && (skip_shared_layers || prune_shared) &&
                                    M >= 24 && d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * 2);

    const float* rope_freqs_ptr = w_rope_freqs_
                                      ? static_cast<const float*>(mem_->get_gpu_ptr(w_rope_freqs_, stream))
                                      : nullptr;

    // Optional SONIC_PROFILE=1 phase breakdown (zero overhead when unset!)
    double t_qkv = 0, t_attn = 0, t_wo = 0, t_ffn = 0, t_ple = 0, t_lm = 0, t_tail = 0;
    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
    if (profile_e2e) { cudaEventCreate(&pe0); cudaEventCreate(&pe1); }
    auto mark0 = [&]() { if (profile_e2e) cudaEventRecord(pe0, stream); };
    auto mark1 = [&](double& acc_ms) {
        if (!profile_e2e) return;
        cudaEventRecord(pe1, stream);
        cudaEventSynchronize(pe1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, pe0, pe1);
        acc_ms += ms;
    };

    // Safe sliced F32 matmul that handles BOTH repacked (SuperTileQ4K/SuperTileQ6K)
    // and raw weights for arbitrary M (never misinterprets repacked bytes as raw Q4_K/Q6_K!).
    auto dispatch_matmul_f32_safe = [&](const ManagedTensor* t, const void* w_ptr,
                                        const float* x_f32, float* y_f32,
                                        int m_rows, int N, int K, float softcap = 0.0f) {
        if (extra.is_q3(t)) {
            auto* q8_buf = d_q8_x_.as<kernels::BlockQ8_1>();
            for (int off = 0; off < m_rows; off += 16) {
                const int bs = std::min(16, m_rows - off);
                kernels::quantize_f32_to_q8_1(x_f32 + static_cast<size_t>(off) * K, q8_buf, bs, K, stream);
                kernels::matmul_sonic_q3_g64_q8_1_m1(w_ptr, q8_buf, y_f32 + static_cast<size_t>(off) * N, bs, N, K, stream);
            }
            if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(m_rows) * N, stream);
            return;
        }
        if (extra.is_q4_g32(t)) {
            auto* q8_buf = d_q8_x_.as<kernels::BlockQ8_1>();
            for (int off = 0; off < m_rows; off += 16) {
                const int bs = std::min(16, m_rows - off);
                kernels::quantize_f32_to_q8_1(x_f32 + static_cast<size_t>(off) * K, q8_buf, bs, K, stream);
                kernels::matmul_sonic_q4_g32_q8_1(w_ptr, q8_buf, y_f32 + static_cast<size_t>(off) * N, bs, N, K, softcap, stream);
            }
            return;
        }
        if (t->repacked && t->meta.dtype == DType::Q4_K) {
            auto* q8_buf = d_q8_x_.as<kernels::BlockQ8_1>();
            for (int off = 0; off < m_rows; off += 64) {
                const int bs = std::min(64, m_rows - off);
                kernels::quantize_f32_to_q8_1(x_f32 + static_cast<size_t>(off) * K, q8_buf, bs, K, stream);
                kernels::matmul_repacked_q4_k_q8_1(w_ptr, q8_buf,
                                                   y_f32 + static_cast<size_t>(off) * N,
                                                   false, bs, N, K, stream);
            }
            if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(m_rows) * N, stream);
            return;
        }
        if (t->repacked && t->meta.dtype == DType::Q6_K) {
            const int max_bs = std::max(1, static_cast<int>(d_f16_x_scratch_.size() / (static_cast<size_t>(K) * 2)));
            const int step = std::min(64, max_bs);
            for (int off = 0; off < m_rows; off += step) {
                const int bs = std::min(step, m_rows - off);
                kernels::cast_f32_to_f16(x_f32 + static_cast<size_t>(off) * K,
                                         d_f16_x_scratch_.data(), static_cast<int64_t>(bs) * K, stream);
                kernels::matmul_repacked_q6_k_f16(w_ptr, d_f16_x_scratch_.data(),
                                                  y_f32 + static_cast<size_t>(off) * N,
                                                  false, bs, N, K, softcap, stream);
            }
            return;
        }
        kernels::matmul(w_ptr, t->meta.dtype, x_f32, y_f32, m_rows, N, K, ws, stream);
        if (softcap > 0.0f) kernels::softcap_f32(y_f32, softcap, static_cast<int64_t>(m_rows) * N, stream);
    };

    // Prefill CUDA Graph Capture for M=32..1024 (eliminates ~300-450 Windows WDDM kernel launch bubbles!)
    // Captures on 2nd call to a given (model, kv, M, start_pos, prune, skip) after call #1 tunes cublasLt plans.
    const bool can_prefill_graph = (all_compute_on_vram_ && !profile_e2e &&
                                    req.d_raw_embeddings == nullptr &&
                                    M >= 32 && M <= 1024 &&
                                    (prune_shared || skip_shared_layers) &&
                                    (d_ple == 0 || !w_ple_tok_embd_ || ple_pruned_layout));
    if (can_prefill_graph) {
        if (graph_kv_ptr_ != &kv) {
            destroy_cuda_graph();
            graph_kv_ptr_ = &kv;
        }
        PrefillGraphKey gkey{this, &kv, M, req.start_pos, prune_shared, skip_shared_layers};
        cudaGraphExec_t cached_exec = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_prefill_graph_mu);
            auto it = g_prefill_graphs.find(gkey);
            if (it != g_prefill_graphs.end() && it->second.exec) {
                cached_exec = it->second.exec;
            }
        }
        if (cached_exec) {
            SONIC_CUDA_CHECK(cudaGraphLaunch(cached_exec, stream));
            ++cuda_graph_hits_;
            if (skip_shared_layers) {
                out.d_logits = nullptr;
                out.d_h_nextn = nullptr;
                out.n_out = 0;
            } else {
                out.d_logits = d_logits_.as<float>();
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = 1;
            }
            return Status::Ok();
        }
    }

    auto run_prefill_gpu_body = [&](bool capturing_graph) -> bool {
    if (d_ple > 0 && w_ple_tok_embd_) {
        const int ple_total = cfg_.n_layers * d_ple;
        const float tok_ple_scale = std::sqrt(static_cast<float>(d_ple)) / std::sqrt(2.0f);
        kernels::dequant_rows_f32(d_ple_raw_.data(), w_ple_tok_embd_->meta.dtype,
                                  d_ple_tok_.as<float>(), M, ple_total, tok_ple_scale, stream);

        void* proj_w = mem_->get_gpu_ptr(w_ple_model_proj_, stream);
        void* pnorm_w = mem_->get_gpu_ptr(w_ple_proj_norm_, stream);
        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        const float proj_scale = 1.0f / std::sqrt(2.0f);

        if ((skip_shared_layers || prune_shared) && M >= 24 &&
            d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * 2) {
            // Compute per_layer_model_proj ONLY for layers 0..23 across all M tokens (43% FLOP cut!)
            const int kv_ple_dim = n_kv_from_start * d_ple;
            const int M_pad = (M + 15) & ~15;
            const bool ple_int8_path = (M >= 128 && M_pad <= 1024 &&
                                        (w_ple_model_proj_->meta.dtype == DType::BF16 || w_ple_model_proj_->meta.dtype == DType::F16) &&
                                        fp8_lt_ws_bytes >= 8ULL * 1024 * 1024);
            if (ple_int8_path) {
                kernels::quantize_f32_to_int8_rowwise(d_hidden_.as<float>(), fp8_x_buf, d_x_i8_sc_a,
                                                      M, M_pad, cfg_.n_embd, stream);
                if (w_ple_model_proj_->meta.dtype == DType::BF16) {
                    kernels::quantize_bf16_to_int8_rowwise(proj_w, fp8_w_buf, d_bf_i8_sc,
                                                           kv_ple_dim, cfg_.n_embd, stream);
                } else {
                    kernels::quantize_f16_to_int8_rowwise(proj_w, fp8_w_buf, d_bf_i8_sc,
                                                          kv_ple_dim, cfg_.n_embd, stream);
                }
                kernels::matmul_int8_cublaslt(fp8_w_buf, fp8_x_buf, d_ple_proj_.as<int32_t>(),
                                              M_pad, kv_ple_dim, cfg_.n_embd,
                                              fp8_lt_ws, fp8_lt_ws_bytes, stream);
                kernels::dequant_i32_to_f32_rowcol(d_ple_proj_.as<int32_t>(), d_x_i8_sc_a, d_bf_i8_sc,
                                                   d_ple_proj_.as<float>(), M, kv_ple_dim, stream);
            } else {
                kernels::cast_f32_to_f16(d_hidden_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(M) * cfg_.n_embd, stream);
                kernels::matmul_f16_prefill(proj_w, w_ple_model_proj_->meta.dtype,
                                            d_f16_x_scratch_.data(), d_ple_proj_.data(), false,
                                            M, kv_ple_dim, cfg_.n_embd, ws, stream);
            }
            if (ple_int8_path) {
                kernels::rms_norm(d_ple_proj_.as<float>(), static_cast<const float*>(pnorm_w),
                                  d_ple_proj_.as<float>(), M * n_kv_from_start, d_ple,
                                  proj_eps, proj_scale, stream);
            }
            // Extract layers 0..23 of d_ple_tok_ [M, 42*d_ple] -> compact [M, 24*d_ple] in d_ple_all_
            SONIC_CUDA_CHECK(cudaMemcpy2DAsync(
                d_ple_all_.data(), static_cast<size_t>(kv_ple_dim) * sizeof(float),
                d_ple_tok_.data(), static_cast<size_t>(ple_total) * sizeof(float),
                static_cast<size_t>(kv_ple_dim) * sizeof(float), static_cast<size_t>(M),
                cudaMemcpyDeviceToDevice, stream));
            // Reuse d_ple_tok_ for final token's layers 24..41 BEFORE overwriting d_ple_all_!
            if (!skip_shared_layers) {
                const int rem_layers = cfg_.n_layers - n_kv_from_start;
                const int rem_dim = rem_layers * d_ple;
                const size_t w_row_bytes = tensor_nbytes(w_ple_model_proj_->meta.dtype, static_cast<uint64_t>(cfg_.n_embd));
                const void* proj_w_rem = static_cast<const uint8_t*>(proj_w) + static_cast<size_t>(kv_ple_dim) * w_row_bytes;
                float* last_proj_dst = d_ple_proj_.as<float>() + static_cast<size_t>(M) * kv_ple_dim;
                kernels::matmul(proj_w_rem, w_ple_model_proj_->meta.dtype,
                                d_hidden_.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd,
                                last_proj_dst, 1, rem_dim, cfg_.n_embd, ws, stream);
                const float* last_tok_rem = d_ple_tok_.as<float>() + static_cast<size_t>(M - 1) * ple_total + kv_ple_dim;
                if (ple_int8_path) {
                    kernels::rms_norm(last_proj_dst, static_cast<const float*>(pnorm_w),
                                      last_proj_dst, rem_layers, d_ple, proj_eps, proj_scale, stream);
                    kernels::add_f32(last_proj_dst, last_tok_rem, d_ple_tok_.as<float>(), rem_dim, stream);
                } else {
                    kernels::ple_norm_combine_transpose(last_proj_dst, static_cast<const float*>(pnorm_w),
                                                        last_tok_rem, d_ple_tok_.as<float>(),
                                                        1, rem_layers, d_ple, proj_eps, proj_scale, stream);
                }
            }
            if (ple_int8_path) {
                kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_all_.as<float>(),
                                                   d_ffn_up_.as<float>(), M, n_kv_from_start, d_ple, stream);
            } else {
                kernels::ple_norm_combine_transpose(d_ple_proj_.as<float>(), static_cast<const float*>(pnorm_w),
                                                    d_ple_all_.as<float>(), d_ffn_up_.as<float>(),
                                                    M, n_kv_from_start, d_ple, proj_eps, proj_scale, stream);
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ple_all_.data(), d_ffn_up_.data(),
                                             static_cast<size_t>(M) * kv_ple_dim * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream));
        } else {
            if (M >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * 2) {
                kernels::cast_f32_to_f16(d_hidden_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(M) * cfg_.n_embd, stream);
                kernels::matmul_f16_prefill(proj_w, w_ple_model_proj_->meta.dtype,
                                            d_f16_x_scratch_.data(), d_ple_proj_.data(), false,
                                            M, ple_total, cfg_.n_embd, ws, stream);
            } else {
                kernels::matmul(proj_w, w_ple_model_proj_->meta.dtype,
                                d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                                M, ple_total, cfg_.n_embd, ws, stream);
            }
            kernels::rms_norm(d_ple_proj_.as<float>(), static_cast<const float*>(pnorm_w),
                              d_ple_proj_.as<float>(), M * cfg_.n_layers, d_ple,
                              proj_eps, proj_scale, stream);
            kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_tok_.as<float>(),
                                               d_ple_all_.as<float>(), M, cfg_.n_layers, d_ple, stream);
        }
    }

    int cur_rows = M;
    int cur_start_pos = req.start_pos;
    int ple_tok_offset = 0;

    for (int il = 0; il < active_layers; ++il) {
        // Lookahead prefetch for next layer if offloaded
        if (il + 1 < cfg_.n_layers && layers_[il + 1].wq->tier != TensorTier::VRAM) {
            mem_->prefetch_async(layers_[il + 1].wq);
        }

        if (prune_shared && il == n_kv_from_start) {
            // Keep only the final token row (index M - 1) for layers 24..41 (~40% prefill FLOP reduction!)
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                d_hidden_.data(),
                d_hidden_.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd,
                static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
            const int32_t last_pos = req.start_pos + M - 1;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                d_positions_.data(),
                d_positions_.as<int32_t>() + (M - 1),
                sizeof(int32_t),
                cudaMemcpyDeviceToDevice, stream));

            // Fast CUDA Graph path for pruned tail layers 24..41 + output_norm + 262k LM Head!
            if (all_compute_on_vram_ && ple_pruned_layout) {
                if (capturing_graph) {
                    run_pruned_tail_body(kv, stream);
                    return true;
                }
                if (graph_kv_ptr_ != &kv) {
                    destroy_cuda_graph();
                }
                if (!tail_graph_exec_) {
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                    run_pruned_tail_body(kv, stream);
                    SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &tail_graph_));
                    SONIC_CUDA_CHECK(cudaGraphInstantiate(&tail_graph_exec_, tail_graph_, nullptr, nullptr, 0));
                    graph_kv_ptr_ = &kv;
                }
                mark0();
                SONIC_CUDA_CHECK(cudaGraphLaunch(tail_graph_exec_, stream));
                mark1(t_tail);
                if (profile_e2e) {
                    std::printf("[PROFILE M=%d] qkv=%.2fms attn=%.2fms wo=%.2fms ffn=%.2fms ple=%.2fms tail=%.2fms | sum=%.2fms\n",
                                M, t_qkv, t_attn, t_wo, t_ffn, t_ple, t_tail,
                                t_qkv + t_attn + t_wo + t_ffn + t_ple + t_tail);
                    cudaEventDestroy(pe0); cudaEventDestroy(pe1);
                }
                ++cuda_graph_hits_;
                out.d_logits = d_logits_.as<float>();
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = 1;
                return true;
            }

            cur_rows = 1;
            cur_start_pos = last_pos;
            ple_tok_offset = M - 1;
        }

        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();
        auto* q8k = d_q8k_x_.as<kernels::BlockQ8_K>();
        const int cur_pad = (cur_rows + 15) & ~15;
        const float* wq_row_sc = (lw.wq->repacked && lw.wq->tier == TensorTier::VRAM && lw.wq->gpu_ptr)
                                     ? kernels::lookup_int8_row_scales(lw.wq->gpu_ptr)
                                     : nullptr;
        const bool use_int8_prefill = (cur_rows >= 128 && cur_pad <= 1024 && fp8_lt_ws_bytes >= 8ULL * 1024 * 1024 &&
                                       lw.wq->repacked && wq_row_sc != nullptr);
        const bool use_small_m_sliced = (!use_int8_prefill && cur_rows >= 17 && cur_rows < 32 &&
                                         !extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K);
        const bool use_fp8_prefill = (!use_int8_prefill && !use_small_m_sliced && cur_rows >= 128 && cur_pad <= 1024 &&
                                      fp8_lt_ws_bytes >= 8ULL * 1024 * 1024 &&
                                      !extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->d_fp8_scale != nullptr);
        // M = 32..127 uses zero-dequant BlockQ8_K INT8 TC + SuperTileQ6K TC (decode_v3: ~3x faster short chat TTFT, 14/14 exact!)
        const bool use_repacked_prefill = (!use_int8_prefill && !use_small_m_sliced && !use_fp8_prefill &&
                                           cur_rows >= 32 && cur_rows < 128 &&
                                           !extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K);

        mark0();
        if (cur_rows <= 16) {
            const bool need_norm_f32 = (owns_kv && lw.wv && !extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K && cur_rows > 1) ||
                                       !lw.wq->repacked;
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                      need_norm_f32 ? d_norm_.as<float>() : nullptr,
                                      q8, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            dispatch_matmul_q8_or_f16(lw.wq, mem_->get_gpu_ptr(lw.wq, stream), q8, d_norm_.as<float>(),
                                      d_f16_x_scratch_.data(), d_q_.as<float>(), cur_rows, q_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                dispatch_matmul_q8_or_f16(lw.wk, mem_->get_gpu_ptr(lw.wk, stream), q8, d_norm_.as<float>(),
                                          d_f16_x_scratch_.data(), d_k_.as<float>(), cur_rows, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                if (lw.wv) {
                    dispatch_matmul_q8_or_f16(lw.wv, mem_->get_gpu_ptr(lw.wv, stream), q8, d_norm_.as<float>(),
                                              d_f16_x_scratch_.data(), d_v_.as<float>(), cur_rows, kv_dim, cfg_.n_embd, ws, stream, 0.0f, &extra);
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else if (use_small_m_sliced) {
            // 100% Lossless Fused Small-M Tensor Core Prefill (M = 17..127, zero global weight dequant, zero cold-start tuning!)
            const void* wq_ptr = mem_->get_gpu_ptr(lw.wq, stream);
            const bool fuse_k = (owns_kv && !extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K);
            const bool fuse_v = (fuse_k && lw.wv && !extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K);
            const bool need_norm_f32 = (owns_kv && (!fuse_k || (lw.wv && !fuse_v)));
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                      need_norm_f32 ? d_norm_.as<float>() : nullptr,
                                      q8, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            const void* wk_ptr = fuse_k ? mem_->get_gpu_ptr(lw.wk, stream) : nullptr;
            const void* wv_ptr = fuse_v ? mem_->get_gpu_ptr(lw.wv, stream) : nullptr;
            const int q8_row_stride = cfg_.n_embd >> 5;
            for (int off = 0; off < cur_rows; off += 64) {
                const int bs = std::min(64, cur_rows - off);
                if (fuse_k) {
                    kernels::matmul_repacked_q4_k_qkv_mid_m(
                        wq_ptr, q_dim, d_q_.as<float>() + static_cast<size_t>(off) * q_dim,
                        wk_ptr, kv_dim, d_k_.as<float>() + static_cast<size_t>(off) * kv_dim,
                        wv_ptr, fuse_v ? kv_dim : 0, d_v_.as<float>() + static_cast<size_t>(off) * kv_dim,
                        q8 + static_cast<size_t>(off) * q8_row_stride, bs, cfg_.n_embd, stream);
                } else {
                    kernels::matmul_repacked_q4_k_q8_1_mid_m(
                        wq_ptr, q8 + static_cast<size_t>(off) * q8_row_stride,
                        d_q_.as<float>() + static_cast<size_t>(off) * q_dim, bs, q_dim, cfg_.n_embd, stream);
                }
            }
            kernels::rms_norm_rope_inplace(d_q_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                                           d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                                           cur_rows, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            if (owns_kv) {
                if (!fuse_k) {
                    kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                             static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);
                    dispatch_matmul_prefill_q6k_or_raw(lw.wk, mem_->get_gpu_ptr(lw.wk, stream),
                                                       d_f16_x_scratch_.data(), d_k_.data(), false,
                                                       cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                }
                if (!fuse_v) {
                    if (lw.wv) {
                        kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                                 static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);
                        if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K) {
                            kernels::matmul_repacked_q6_k_f16(mem_->get_gpu_ptr(lw.wv, stream), d_f16_x_scratch_.data(),
                                                              d_v_.data(), false, cur_rows, kv_dim, cfg_.n_embd, 0.0f, stream);
                        } else {
                            dispatch_matmul_prefill_q6k_or_raw(lw.wv, mem_->get_gpu_ptr(lw.wv, stream),
                                                               d_f16_x_scratch_.data(), d_v_.data(), false,
                                                               cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                        }
                    } else {
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                         static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                         cudaMemcpyDeviceToDevice, stream));
                    }
                }
                kernels::rms_norm_rope_inplace(d_k_.as<float>(),
                                               static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                               d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                                               cur_rows, cfg_.n_kv_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else if (use_int8_prefill) {
            // Full-Rate 121 TOPS sm_89 Per-Row INT8 TC Prefill + Fused Single-GEMM QKV + Fused Norm+RoPE!
            kernels::rms_norm_to_int8_rowwise(d_hidden_.as<float>(),
                                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                              fp8_x_buf, d_x_i8_sc_a, cur_rows, cur_pad, cfg_.n_embd, cfg_.rms_eps, stream);
            const void* wq_ptr = mem_->get_gpu_ptr(lw.wq, stream);
            const void* wk_ptr = owns_kv ? mem_->get_gpu_ptr(lw.wk, stream) : nullptr;
            const float* wk_row_sc = (owns_kv && lw.wk->repacked) ? kernels::lookup_int8_row_scales(wk_ptr) : nullptr;
            const void* wv_ptr = (owns_kv && lw.wv) ? mem_->get_gpu_ptr(lw.wv, stream) : nullptr;
            const float* wv_row_sc = (owns_kv && lw.wv && lw.wv->repacked) ? kernels::lookup_int8_row_scales(wv_ptr) : nullptr;
            const bool can_fuse_qkv = owns_kv && wk_row_sc != nullptr && (!lw.wv || wv_row_sc != nullptr);

            if (can_fuse_qkv) {
                const bool has_v = (lw.wv != nullptr);
                const int qkv_n = q_dim + kv_dim + (has_v ? kv_dim : 0);
                uint8_t* w_dst = static_cast<uint8_t*>(fp8_w_buf);
                auto dq_to = [&](const ManagedTensor* t, const void* wp, const float* rsc, uint8_t* dst, int rows) {
                    if (extra.is_q3(t)) {
                        kernels::dequant_sonic_q3_g64_to_int8_rowwise(wp, dst, rsc, rows, cfg_.n_embd, stream);
                    } else if (t->meta.dtype == DType::Q4_K) {
                        kernels::dequant_repacked_q4_k_to_int8_rowwise(wp, dst, rsc, rows, cfg_.n_embd, stream);
                    } else {
                        kernels::dequant_repacked_q6_k_to_int8_rowwise(wp, dst, rsc, rows, cfg_.n_embd, stream);
                    }
                };
                dq_to(lw.wq, wq_ptr, wq_row_sc, w_dst, q_dim);
                dq_to(lw.wk, wk_ptr, wk_row_sc, w_dst + static_cast<size_t>(q_dim) * cfg_.n_embd, kv_dim);
                if (has_v) {
                    dq_to(lw.wv, wv_ptr, wv_row_sc, w_dst + static_cast<size_t>(q_dim + kv_dim) * cfg_.n_embd, kv_dim);
                }
                // Reuse d_ffn_gate_ (capacity cur_pad * 10240 int32s >= cur_pad * 5120) for packed QKV INT32 output!
                kernels::matmul_int8_cublaslt(fp8_w_buf, fp8_x_buf, d_ffn_gate_.as<int32_t>(),
                                              cur_pad, qkv_n, cfg_.n_embd, fp8_lt_ws, fp8_lt_ws_bytes, stream);
                kernels::dequant_i32_qkv_split_norm_rope(
                    d_ffn_gate_.as<int32_t>(), qkv_n, d_x_i8_sc_a,
                    wq_row_sc, wk_row_sc, has_v ? wv_row_sc : nullptr,
                    static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                    static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                    d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                    d_q_.as<float>(), d_k_.as<float>(), d_v_.as<float>(),
                    cur_rows, cfg_.n_heads, cfg_.n_kv_heads, hd, rdim, cfg_.rms_eps, fbase, has_v, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            } else {
                run_int8_repacked(lw.wq, wq_ptr, wq_row_sc, d_q_.as<int32_t>(), cur_pad, q_dim, cfg_.n_embd);
                kernels::dequant_i32_rms_norm_rope(
                    d_q_.as<int32_t>(), d_x_i8_sc_a, wq_row_sc,
                    static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                    d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                    d_q_.as<float>(), cur_rows, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, true, stream);
                if (owns_kv) {
                    run_int8_repacked(lw.wk, wk_ptr, wk_row_sc, d_k_.as<int32_t>(), cur_pad, kv_dim, cfg_.n_embd);
                    if (lw.wv) {
                        kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                                 static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                                 d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
                        dispatch_matmul_prefill_q6k_or_raw(lw.wv, wv_ptr, d_f16_x_scratch_.data(), d_v_.data(), false,
                                                           cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                        kernels::rms_norm(d_v_.as<float>(), nullptr,
                                          d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                        kernels::dequant_i32_rms_norm_rope(
                            d_k_.as<int32_t>(), d_x_i8_sc_a, wk_row_sc,
                            static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                            d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                            d_k_.as<float>(), cur_rows, cfg_.n_kv_heads, hd, rdim, cfg_.rms_eps, fbase, true, stream);
                    } else {
                        kernels::dequant_i32_k_rope_and_v_norm(
                            d_k_.as<int32_t>(), d_x_i8_sc_a, wk_row_sc,
                            static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                            d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                            d_k_.as<float>(), d_v_.as<float>(),
                            cur_rows, cfg_.n_kv_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                    }
                    kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
                }
            }
        } else if (use_fp8_prefill) {
            // Native sm_89 123 TFLOPS FP8 E4M3 Tensor Core Prefill (quantize X ONCE for Q, K, V!)
            kernels::rms_norm_to_fp8_tensor(d_hidden_.as<float>(),
                                            static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                            fp8_x_buf, d_x_fp8_scale, fp8_f16_tmp,
                                            cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            pad_fp8_x_rows(cur_rows, cur_pad, cfg_.n_embd);
            run_fp8_repacked(lw.wq, mem_->get_gpu_ptr(lw.wq, stream), d_q_.data(), false,
                             cur_pad, q_dim, cfg_.n_embd);
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                run_fp8_repacked(lw.wk, mem_->get_gpu_ptr(lw.wk, stream), d_k_.data(), false,
                                 cur_pad, kv_dim, cfg_.n_embd);
                if (lw.wv) {
                    if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->d_fp8_scale) {
                        run_fp8_repacked(lw.wv, mem_->get_gpu_ptr(lw.wv, stream), d_v_.data(), false,
                                         cur_pad, kv_dim, cfg_.n_embd);
                    } else {
                        dispatch_matmul_prefill_q6k_or_raw(lw.wv, mem_->get_gpu_ptr(lw.wv, stream),
                                                           fp8_f16_tmp, d_v_.data(), false,
                                                           cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                    }
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else if (use_repacked_prefill) {
            // Zero-Dequant BlockQ8_K INT8 TC QKV (single-launch wave-saturating QKV from kernels_decode_v3.cu!)
            kernels::rms_norm_to_q8_k(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                      q8k, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            const bool fuse_k = (owns_kv && !extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K);
            const bool fuse_v = (fuse_k && lw.wv && !extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K);
            if (fuse_k) {
                kernels::matmul_repacked_q4_k_qkv_q8k_v3(
                    mem_->get_gpu_ptr(lw.wq, stream), q_dim, d_q_.as<float>(),
                    mem_->get_gpu_ptr(lw.wk, stream), kv_dim, d_k_.as<float>(),
                    fuse_v ? mem_->get_gpu_ptr(lw.wv, stream) : nullptr, fuse_v ? kv_dim : 0, d_v_.as<float>(),
                    q8k, cur_rows, cfg_.n_embd, stream);
            } else {
                kernels::matmul_repacked_q4_k_q8k_v3(mem_->get_gpu_ptr(lw.wq, stream), q8k, d_q_.data(), false,
                                                     cur_rows, q_dim, cfg_.n_embd, stream);
            }
            kernels::rms_norm_rope_inplace(d_q_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                                           d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                                           cur_rows, cfg_.n_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
            if (owns_kv) {
                if (!fuse_k) {
                    kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                             static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                             d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
                    if (!extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q6_K) {
                        kernels::matmul_repacked_q6_k_tc_v3(mem_->get_gpu_ptr(lw.wk, stream), d_f16_x_scratch_.data(),
                                                            d_k_.as<float>(), cur_rows, kv_dim, cfg_.n_embd, 0.0f, stream);
                    } else {
                        dispatch_matmul_prefill_q6k_or_raw(lw.wk, mem_->get_gpu_ptr(lw.wk, stream),
                                                           d_f16_x_scratch_.data(), d_k_.data(), false,
                                                           cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                    }
                }
                if (!fuse_v) {
                    if (lw.wv) {
                        kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                                 static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                                 d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
                        if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K) {
                            kernels::matmul_repacked_q6_k_tc_v3(mem_->get_gpu_ptr(lw.wv, stream), d_f16_x_scratch_.data(),
                                                                d_v_.as<float>(), cur_rows, kv_dim, cfg_.n_embd, 0.0f, stream);
                        } else {
                            dispatch_matmul_prefill_q6k_or_raw(lw.wv, mem_->get_gpu_ptr(lw.wv, stream),
                                                               d_f16_x_scratch_.data(), d_v_.data(), false,
                                                               cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                        }
                    } else {
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                         static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                         cudaMemcpyDeviceToDevice, stream));
                    }
                }
                kernels::rms_norm_rope_inplace(d_k_.as<float>(),
                                               static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                               d_positions_.as<int32_t>(), is_swa ? nullptr : rope_freqs_ptr,
                                               cur_rows, cfg_.n_kv_heads, hd, rdim, cfg_.rms_eps, fbase, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * cfg_.n_embd * 2) {
            kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                     static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                     d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            dispatch_matmul_prefill_q6k_or_raw(lw.wq, mem_->get_gpu_ptr(lw.wq, stream),
                                               d_f16_x_scratch_.data(), d_q_.data(), false,
                                               cur_rows, q_dim, cfg_.n_embd, ws, stream, &extra);
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                dispatch_matmul_prefill_q6k_or_raw(lw.wk, mem_->get_gpu_ptr(lw.wk, stream),
                                                   d_f16_x_scratch_.data(), d_k_.data(), false,
                                                   cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                if (lw.wv) {
                    dispatch_matmul_prefill_q6k_or_raw(lw.wv, mem_->get_gpu_ptr(lw.wv, stream),
                                                       d_f16_x_scratch_.data(), d_v_.data(), false,
                                                       cur_rows, kv_dim, cfg_.n_embd, ws, stream, &extra);
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else {
            // M = 17..31 fallback using RepackedQ4K Q8_K or raw matmul
            kernels::rms_norm_to_q8_k(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                      q8k, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            kernels::rms_norm(d_hidden_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                              d_norm_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            if (!extra.is_q3(lw.wq) && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K) {
                kernels::matmul_repacked_q4_k_q8_k(mem_->get_gpu_ptr(lw.wq, stream), q8k, d_q_.data(), false,
                                                   cur_rows, q_dim, cfg_.n_embd, stream);
            } else {
                dispatch_matmul_f32_safe(lw.wq, mem_->get_gpu_ptr(lw.wq, stream),
                                         d_norm_.as<float>(), d_q_.as<float>(), cur_rows, q_dim, cfg_.n_embd);
            }
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                if (!extra.is_q3(lw.wk) && lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K) {
                    kernels::matmul_repacked_q4_k_q8_k(mem_->get_gpu_ptr(lw.wk, stream), q8k, d_k_.data(), false,
                                                       cur_rows, kv_dim, cfg_.n_embd, stream);
                } else {
                    dispatch_matmul_f32_safe(lw.wk, mem_->get_gpu_ptr(lw.wk, stream),
                                             d_norm_.as<float>(), d_k_.as<float>(), cur_rows, kv_dim, cfg_.n_embd);
                }
                if (lw.wv) {
                    if (!extra.is_q3(lw.wv) && lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K) {
                        kernels::matmul_repacked_q4_k_q8_k(mem_->get_gpu_ptr(lw.wv, stream), q8k, d_v_.data(), false,
                                                           cur_rows, kv_dim, cfg_.n_embd, stream);
                    } else {
                        dispatch_matmul_f32_safe(lw.wv, mem_->get_gpu_ptr(lw.wv, stream),
                                                 d_norm_.as<float>(), d_v_.as<float>(), cur_rows, kv_dim, cfg_.n_embd);
                    }
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        }

        mark1(t_qkv);
        mark0();
        kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         cur_start_pos, cur_rows, cfg_.n_heads, cfg_.attn_scale, stream, &ws);
        mark1(t_attn);

        mark0();
        bool wo_wrote_f16 = false;
        const float* wo_row_sc = (use_int8_prefill && lw.wo->repacked && lw.wo->tier == TensorTier::VRAM && lw.wo->gpu_ptr)
                                     ? kernels::lookup_int8_row_scales(lw.wo->gpu_ptr)
                                     : nullptr;
        if (cur_rows <= 16) {
            dispatch_matmul_f32_small(lw.wo, mem_->get_gpu_ptr(lw.wo, stream), d_attn_out_.as<float>(),
                                      q8, d_f16_x_scratch_.data(), d_proj_out_.as<float>(),
                                      cur_rows, cfg_.n_embd, q_dim, ws, stream, 0.0f, &extra);
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                           d_hidden_.as<float>(), nullptr,
                                           cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        } else if (use_small_m_sliced && !extra.is_q3(lw.wo) && lw.wo->repacked) {
            if (lw.wo->meta.dtype == DType::Q4_K) {
                kernels::quantize_f32_to_q8_1(d_attn_out_.as<float>(), q8, cur_rows, q_dim, stream);
                const void* wo_ptr = mem_->get_gpu_ptr(lw.wo, stream);
                const int q8_s = q_dim >> 5;
                for (int off = 0; off < cur_rows; off += 64) {
                    const int bs = std::min(64, cur_rows - off);
                    kernels::matmul_repacked_q4_k_q8_1_mid_m(wo_ptr, q8 + static_cast<size_t>(off) * q8_s,
                                                             d_proj_out_.as<float>() + static_cast<size_t>(off) * cfg_.n_embd,
                                                             bs, cfg_.n_embd, q_dim, stream);
                }
            } else {
                kernels::cast_f32_to_f16(d_attn_out_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(cur_rows) * q_dim, stream);
                const void* wo_ptr = mem_->get_gpu_ptr(lw.wo, stream);
                uint8_t* x16 = static_cast<uint8_t*>(d_f16_x_scratch_.data());
                for (int off = 0; off < cur_rows; off += 64) {
                    const int bs = std::min(64, cur_rows - off);
                    kernels::matmul_repacked_q6_k_f16_mid_m(wo_ptr, x16 + static_cast<size_t>(off) * q_dim * 2,
                                                            d_proj_out_.as<float>() + static_cast<size_t>(off) * cfg_.n_embd,
                                                            bs, cfg_.n_embd, q_dim, stream);
                }
            }
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                           d_hidden_.as<float>(), nullptr,
                                           cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        } else if (use_int8_prefill && wo_row_sc) {
            kernels::quantize_f32_to_int8_rowwise(d_attn_out_.as<float>(), fp8_x_buf, d_x_i8_sc_a,
                                                  cur_rows, cur_pad, q_dim, stream);
            run_int8_repacked(lw.wo, mem_->get_gpu_ptr(lw.wo, stream), wo_row_sc,
                              d_proj_out_.as<int32_t>(), cur_pad, cfg_.n_embd, q_dim);
            kernels::rms_norm_residual_add_i32_in(
                d_proj_out_.as<int32_t>(), d_x_i8_sc_a, wo_row_sc,
                static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                d_hidden_.as<float>(), nullptr, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        } else if (use_fp8_prefill && !extra.is_q3(lw.wo) && lw.wo->repacked && lw.wo->d_fp8_scale) {
            kernels::quantize_f32_to_fp8_tensor(d_attn_out_.as<float>(), fp8_x_buf, d_x_fp8_scale,
                                                static_cast<int64_t>(cur_rows) * q_dim, stream);
            pad_fp8_x_rows(cur_rows, cur_pad, q_dim);
            run_fp8_repacked(lw.wo, mem_->get_gpu_ptr(lw.wo, stream), d_proj_out_.data(), true,
                             cur_pad, cfg_.n_embd, q_dim);
            wo_wrote_f16 = true;
            kernels::rms_norm_residual_add_f16_in(d_proj_out_.data(),
                                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                                  d_hidden_.as<float>(), nullptr,
                                                  cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        } else if (use_repacked_prefill && !extra.is_q3(lw.wo) && lw.wo->repacked) {
            if (lw.wo->meta.dtype == DType::Q4_K) {
                kernels::quantize_f32_to_q8_k(d_attn_out_.as<float>(), q8k, cur_rows, q_dim, stream);
                kernels::matmul_repacked_q4_k_q8k_v3(mem_->get_gpu_ptr(lw.wo, stream), q8k, d_proj_out_.data(), false,
                                                     cur_rows, cfg_.n_embd, q_dim, stream);
            } else {
                kernels::cast_f32_to_f16(d_attn_out_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(cur_rows) * q_dim, stream);
                kernels::matmul_repacked_q6_k_tc_v3(mem_->get_gpu_ptr(lw.wo, stream), d_f16_x_scratch_.data(),
                                                    d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, q_dim, 0.0f, stream);
            }
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                           d_hidden_.as<float>(), nullptr,
                                           cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        } else if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * q_dim * 2) {
            kernels::cast_f32_to_f16(d_attn_out_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(cur_rows) * q_dim, stream);
            dispatch_matmul_prefill_q6k_or_raw(lw.wo, mem_->get_gpu_ptr(lw.wo, stream),
                                               d_f16_x_scratch_.data(), d_proj_out_.data(), false,
                                               cur_rows, cfg_.n_embd, q_dim, ws, stream, &extra);
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                           d_hidden_.as<float>(), nullptr,
                                           cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        } else {
            dispatch_matmul_f32_safe(lw.wo, mem_->get_gpu_ptr(lw.wo, stream),
                                     d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                                     cur_rows, cfg_.n_embd, q_dim);
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                           d_hidden_.as<float>(), nullptr,
                                           cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        }
        (void)wo_wrote_f16;
        mark1(t_wo);

        // FFN: Full-Rate 121 TOPS Per-Row INT8 TC (M>=24) / FP8 TC / RepackedQ4K Q8_K / Repacked TC/DP4A (M<=16)!
        mark0();
        bool ffn_wrote_f16 = false;
        bool ffn_norm_done = false;
        const float* post_ffw_scale = (d_ple > 0 && lw.ple_inp_gate) ? nullptr :
            (lw.layer_out_scale ? static_cast<const float*>(mem_->get_gpu_ptr(lw.layer_out_scale, stream)) : nullptr);
        const float* ffn_g_sc = (use_int8_prefill && lw.ffn_gate->repacked && lw.ffn_gate->tier == TensorTier::VRAM && lw.ffn_gate->gpu_ptr)
                                    ? kernels::lookup_int8_row_scales(lw.ffn_gate->gpu_ptr) : nullptr;
        const float* ffn_u_sc = (use_int8_prefill && lw.ffn_up->repacked && lw.ffn_up->tier == TensorTier::VRAM && lw.ffn_up->gpu_ptr)
                                    ? kernels::lookup_int8_row_scales(lw.ffn_up->gpu_ptr) : nullptr;
        const float* ffn_d_sc = (use_int8_prefill && lw.ffn_down->repacked && lw.ffn_down->tier == TensorTier::VRAM && lw.ffn_down->gpu_ptr)
                                    ? kernels::lookup_int8_row_scales(lw.ffn_down->gpu_ptr) : nullptr;
        if (cur_rows <= 16) {
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                      nullptr, q8, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            if (extra.is_q3(lw.ffn_gate) && extra.is_q3(lw.ffn_up)) {
                kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
                    mem_->get_gpu_ptr(lw.ffn_gate, stream),
                    mem_->get_gpu_ptr(lw.ffn_up, stream),
                    q8, d_ffn_gate_.as<float>(), nullptr, cur_rows, cfg_.n_ff, cfg_.n_embd, stream);
            } else if (!extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) &&
                lw.ffn_gate->repacked && lw.ffn_up->repacked &&
                lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
                kernels::matmul_repacked_q4_k_gate_up_geglu_q8_1(
                    mem_->get_gpu_ptr(lw.ffn_gate, stream),
                    mem_->get_gpu_ptr(lw.ffn_up, stream),
                    q8, d_ffn_gate_.as<float>(), nullptr, cur_rows, cfg_.n_ff, cfg_.n_embd, stream);
            } else {
                dispatch_matmul_q8_or_f16(lw.ffn_gate, mem_->get_gpu_ptr(lw.ffn_gate, stream), q8, d_norm_.as<float>(),
                                          d_f16_x_scratch_.data(), d_ffn_gate_.as<float>(), cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                dispatch_matmul_q8_or_f16(lw.ffn_up, mem_->get_gpu_ptr(lw.ffn_up, stream), q8, d_norm_.as<float>(),
                                          d_f16_x_scratch_.data(), d_ffn_up_.as<float>(), cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream, 0.0f, &extra);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
            }
            dispatch_matmul_f32_small(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream), d_ffn_gate_.as<float>(),
                                      q8, d_f16_x_scratch_.data(), d_proj_out_.as<float>(),
                                      cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream, 0.0f, &extra);
        } else if (use_small_m_sliced && lw.ffn_gate->repacked && lw.ffn_up->repacked &&
                   !extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) && !extra.is_q3(lw.ffn_down) &&
                   lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K &&
                   lw.ffn_down->repacked) {
            // 100% Lossless Fused Small-M FFN (Gate+Up+GeGLU direct -> Q8_1 or F16, ZERO global gate/up writes!)
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                      nullptr, q8, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            const void* fg_ptr = mem_->get_gpu_ptr(lw.ffn_gate, stream);
            const void* fu_ptr = mem_->get_gpu_ptr(lw.ffn_up, stream);
            const void* fd_ptr = mem_->get_gpu_ptr(lw.ffn_down, stream);
            const int q8_embd_s = cfg_.n_embd >> 5;
            if (lw.ffn_down->meta.dtype == DType::Q6_K) {
                uint8_t* f16_mid = static_cast<uint8_t*>(d_f16_x_scratch_.data());
                for (int off = 0; off < cur_rows; off += 64) {
                    const int bs = std::min(64, cur_rows - off);
                    kernels::matmul_repacked_q4_k_gate_up_geglu_mid_m_f16(
                        fg_ptr, fu_ptr, q8 + static_cast<size_t>(off) * q8_embd_s,
                        f16_mid + static_cast<size_t>(off) * cfg_.n_ff * 2,
                        bs, cfg_.n_ff, cfg_.n_embd, stream);
                    kernels::matmul_repacked_q6_k_f16_mid_m(
                        fd_ptr, f16_mid + static_cast<size_t>(off) * cfg_.n_ff * 2,
                        d_proj_out_.as<float>() + static_cast<size_t>(off) * cfg_.n_embd,
                        bs, cfg_.n_embd, cfg_.n_ff, stream);
                }
            } else {
                auto* q8_ffn = q8 + static_cast<size_t>(cur_rows) * q8_embd_s;
                const int q8_ff_s = cfg_.n_ff >> 5;
                for (int off = 0; off < cur_rows; off += 32) {
                    const int bs = std::min(32, cur_rows - off);
                    kernels::matmul_repacked_q4_k_gate_up_geglu_direct_small_m(
                        fg_ptr, fu_ptr, q8 + static_cast<size_t>(off) * q8_embd_s,
                        nullptr, q8_ffn + static_cast<size_t>(off) * q8_ff_s,
                        bs, cfg_.n_ff, cfg_.n_embd, stream);
                    kernels::matmul_repacked_q4_k_q8_1(
                        fd_ptr, q8_ffn + static_cast<size_t>(off) * q8_ff_s,
                        d_proj_out_.as<float>() + static_cast<size_t>(off) * cfg_.n_embd,
                        false, bs, cfg_.n_embd, cfg_.n_ff, stream);
                }
            }
        } else if (use_int8_prefill && ffn_g_sc && ffn_u_sc && ffn_d_sc) {
            // 121 TOPS Per-Row INT8 TC FFN + Single-Pass Fused GeGLU->INT8 + Fused Post-FFW RMSNorm+Residual!
            kernels::rms_norm_to_int8_rowwise(d_hidden_.as<float>(),
                                              static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                              fp8_x_buf, d_x_i8_sc_a, cur_rows, cur_pad, cfg_.n_embd, cfg_.rms_eps, stream);
            run_int8_repacked(lw.ffn_gate, mem_->get_gpu_ptr(lw.ffn_gate, stream), ffn_g_sc,
                              d_ffn_gate_.as<int32_t>(), cur_pad, cfg_.n_ff, cfg_.n_embd);
            run_int8_repacked(lw.ffn_up, mem_->get_gpu_ptr(lw.ffn_up, stream), ffn_u_sc,
                              d_ffn_up_.as<int32_t>(), cur_pad, cfg_.n_ff, cfg_.n_embd);
            kernels::geglu_i32_to_int8_rowwise(d_ffn_gate_.as<int32_t>(), d_ffn_up_.as<int32_t>(),
                                               d_x_i8_sc_a, ffn_g_sc, ffn_u_sc,
                                               fp8_x_buf, d_x_i8_sc_b, cur_rows, cur_pad, cfg_.n_ff, stream);
            run_int8_repacked(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream), ffn_d_sc,
                              d_proj_out_.as<int32_t>(), cur_pad, cfg_.n_embd, cfg_.n_ff);
            kernels::rms_norm_residual_add_i32_in(
                d_proj_out_.as<int32_t>(), d_x_i8_sc_b, ffn_d_sc,
                static_cast<const float*>(mem_->get_gpu_ptr(lw.post_ffw_norm, stream)),
                d_hidden_.as<float>(), post_ffw_scale, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            ffn_norm_done = true;
        } else if (use_fp8_prefill && lw.ffn_gate->repacked && lw.ffn_up->repacked &&
                   !extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) && !extra.is_q3(lw.ffn_down) &&
                   lw.ffn_gate->d_fp8_scale && lw.ffn_up->d_fp8_scale) {
            // Native sm_89 123 TFLOPS FP8 E4M3 Tensor Core FFN + Fused GeGLU->FP8 + F16 Down output!
            kernels::rms_norm_to_fp8_tensor(d_hidden_.as<float>(),
                                            static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                            fp8_x_buf, d_x_fp8_scale, fp8_f16_tmp,
                                            cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            pad_fp8_x_rows(cur_rows, cur_pad, cfg_.n_embd);
            run_fp8_repacked(lw.ffn_gate, mem_->get_gpu_ptr(lw.ffn_gate, stream), d_ffn_gate_.data(), true,
                             cur_pad, cfg_.n_ff, cfg_.n_embd);
            run_fp8_repacked(lw.ffn_up, mem_->get_gpu_ptr(lw.ffn_up, stream), d_ffn_up_.data(), true,
                             cur_pad, cfg_.n_ff, cfg_.n_embd);
            if (lw.ffn_down->repacked && lw.ffn_down->d_fp8_scale) {
                kernels::geglu_f16_to_fp8_tensor(d_ffn_gate_.data(), d_ffn_up_.data(),
                                                 fp8_x_buf, d_x_fp8_scale,
                                                 static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
                pad_fp8_x_rows(cur_rows, cur_pad, cfg_.n_ff);
                run_fp8_repacked(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream), d_proj_out_.data(), true,
                                 cur_pad, cfg_.n_embd, cfg_.n_ff);
                ffn_wrote_f16 = true;
            } else {
                kernels::geglu_f16(d_ffn_gate_.data(), d_ffn_up_.data(), d_ffn_gate_.data(),
                                   static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
                dispatch_matmul_prefill_q6k_or_raw(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream),
                                                   d_ffn_gate_.data(), d_proj_out_.data(), false,
                                                   cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream, &extra);
            }
        } else if (use_repacked_prefill && lw.ffn_gate->repacked && lw.ffn_up->repacked &&
                   !extra.is_q3(lw.ffn_gate) && !extra.is_q3(lw.ffn_up) && !extra.is_q3(lw.ffn_down) &&
                   lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
            // Zero-Dequant BlockQ8_K INT8 TC Fused Gate+Up+GeGLU -> F16 + Direct SuperTileQ6K TC (3x faster short chat!)
            kernels::rms_norm_to_q8_k(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                      q8k, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            kernels::matmul_repacked_q4_k_gate_up_geglu_q8k_v3(
                mem_->get_gpu_ptr(lw.ffn_gate, stream),
                mem_->get_gpu_ptr(lw.ffn_up, stream),
                q8k, d_f16_x_scratch_.data(), cur_rows, cfg_.n_ff, cfg_.n_embd, stream);
            if (lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q6_K) {
                kernels::matmul_repacked_q6_k_tc_v3(mem_->get_gpu_ptr(lw.ffn_down, stream), d_f16_x_scratch_.data(),
                                                    d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, cfg_.n_ff, 0.0f, stream);
            } else if (lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q4_K) {
                kernels::quantize_f16_to_q8_k(d_f16_x_scratch_.data(), q8k, cur_rows, cfg_.n_ff, stream);
                kernels::matmul_repacked_q4_k_q8k_v3(mem_->get_gpu_ptr(lw.ffn_down, stream), q8k, d_proj_out_.data(), false,
                                                     cur_rows, cfg_.n_embd, cfg_.n_ff, stream);
            } else {
                dispatch_matmul_prefill_q6k_or_raw(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream),
                                                   d_f16_x_scratch_.data(), d_proj_out_.data(), false,
                                                   cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream, &extra);
            }
        } else if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * cfg_.n_embd * 2) {
            kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                     static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                     d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            dispatch_matmul_prefill_q6k_or_raw(lw.ffn_gate, mem_->get_gpu_ptr(lw.ffn_gate, stream),
                                               d_f16_x_scratch_.data(), d_ffn_gate_.data(), true,
                                               cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream, &extra);
            dispatch_matmul_prefill_q6k_or_raw(lw.ffn_up, mem_->get_gpu_ptr(lw.ffn_up, stream),
                                               d_f16_x_scratch_.data(), d_ffn_up_.data(), true,
                                               cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream, &extra);
            kernels::geglu_f16(d_ffn_gate_.data(), d_ffn_up_.data(), d_ffn_gate_.data(),
                               static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
            dispatch_matmul_prefill_q6k_or_raw(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream),
                                               d_ffn_gate_.data(), d_proj_out_.data(), false,
                                               cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream, &extra);
        } else {
            kernels::rms_norm(d_hidden_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                              d_norm_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            dispatch_matmul_f32_safe(lw.ffn_gate, mem_->get_gpu_ptr(lw.ffn_gate, stream),
                                     d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                                     cur_rows, cfg_.n_ff, cfg_.n_embd);
            dispatch_matmul_f32_safe(lw.ffn_up, mem_->get_gpu_ptr(lw.ffn_up, stream),
                                     d_norm_.as<float>(), d_ffn_up_.as<float>(),
                                     cur_rows, cfg_.n_ff, cfg_.n_embd);
            kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                               d_ffn_gate_.as<float>(), static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
            dispatch_matmul_f32_safe(lw.ffn_down, mem_->get_gpu_ptr(lw.ffn_down, stream),
                                     d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                                     cur_rows, cfg_.n_embd, cfg_.n_ff);
        }
        if (!ffn_norm_done) {
            if (ffn_wrote_f16) {
                kernels::rms_norm_residual_add_f16_in(d_proj_out_.data(),
                                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.post_ffw_norm, stream)),
                                                      d_hidden_.as<float>(), post_ffw_scale,
                                                      cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            } else {
                kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                               static_cast<const float*>(mem_->get_gpu_ptr(lw.post_ffw_norm, stream)),
                                               d_hidden_.as<float>(), post_ffw_scale,
                                               cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            }
        }
        mark1(t_ffn);

        // PLE + fused ple_post_norm + residual + layer_output_scale
        mark0();
        if (d_ple > 0 && lw.ple_inp_gate) {
            const float* ple_il = (ple_pruned_layout && il >= n_kv_from_start)
                                      ? (d_ple_tok_.as<float>() + static_cast<size_t>(il - n_kv_from_start) * d_ple)
                                      : (d_ple_all_.as<float>() + (static_cast<size_t>(il) * M + ple_tok_offset) * d_ple);
            const float* out_sc = lw.layer_out_scale ? static_cast<const float*>(mem_->get_gpu_ptr(lw.layer_out_scale, stream)) : nullptr;
            const float* ple_g_sc = (use_int8_prefill && lw.ple_inp_gate->repacked && lw.ple_inp_gate->tier == TensorTier::VRAM && lw.ple_inp_gate->gpu_ptr)
                                        ? kernels::lookup_int8_row_scales(lw.ple_inp_gate->gpu_ptr) : nullptr;
            const float* ple_p_sc = (use_int8_prefill && lw.ple_proj->repacked && lw.ple_proj->tier == TensorTier::VRAM && lw.ple_proj->gpu_ptr)
                                        ? kernels::lookup_int8_row_scales(lw.ple_proj->gpu_ptr) : nullptr;
            bool ple_wrote_f16 = false;
            bool ple_norm_done = false;
            if (cur_rows == 1 && !extra.is_q3(lw.ple_inp_gate) && !extra.is_q3(lw.ple_proj) &&
                lw.ple_inp_gate->repacked && lw.ple_inp_gate->meta.dtype == DType::Q4_K &&
                lw.ple_proj->repacked && (d_ple % 32) == 0) {
                kernels::ple_gate_gelu_mul_to_q8_1_m1(mem_->get_gpu_ptr(lw.ple_inp_gate, stream),
                                                      d_hidden_.as<float>(), ple_il, q8, d_ple, cfg_.n_embd, stream);
                dispatch_matmul_q8_or_f16(lw.ple_proj, mem_->get_gpu_ptr(lw.ple_proj, stream),
                                          q8, nullptr, nullptr, d_proj_out_.as<float>(),
                                          1, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
            } else if (use_small_m_sliced && !extra.is_q3(lw.ple_inp_gate) && !extra.is_q3(lw.ple_proj) &&
                       lw.ple_inp_gate->repacked && lw.ple_inp_gate->meta.dtype == DType::Q4_K &&
                       lw.ple_proj->repacked && (d_ple % 32) == 0) {
                // Keep exact 4-way split-K Q4_K + F32 gelu_mul_f32 (matches run_verify_batch_body for 14/14 greedy parity!)
                kernels::quantize_f32_to_q8_1(d_hidden_.as<float>(), q8, cur_rows, cfg_.n_embd, stream);
                const void* pg_ptr = mem_->get_gpu_ptr(lw.ple_inp_gate, stream);
                const void* pp_ptr = mem_->get_gpu_ptr(lw.ple_proj, stream);
                const int q8_embd_s = cfg_.n_embd >> 5;
                for (int off = 0; off < cur_rows; off += 64) {
                    const int bs = std::min(64, cur_rows - off);
                    kernels::matmul_repacked_q4_k_q8_1_mid_m(
                        pg_ptr, q8 + static_cast<size_t>(off) * q8_embd_s,
                        d_ple_gate_.as<float>() + static_cast<size_t>(off) * d_ple,
                        bs, d_ple, cfg_.n_embd, stream);
                }
                kernels::gelu_mul_f32(d_ple_gate_.as<float>(), ple_il,
                                      static_cast<int64_t>(cur_rows) * d_ple, stream);
                if (lw.ple_proj->meta.dtype == DType::Q6_K) {
                    kernels::cast_f32_to_f16(d_ple_gate_.as<float>(), d_f16_x_scratch_.data(),
                                             static_cast<int64_t>(cur_rows) * d_ple, stream);
                    uint8_t* f16_mid = static_cast<uint8_t*>(d_f16_x_scratch_.data());
                    for (int off = 0; off < cur_rows; off += 64) {
                        const int bs = std::min(64, cur_rows - off);
                        kernels::matmul_repacked_q6_k_f16_mid_m(
                            pp_ptr, f16_mid + static_cast<size_t>(off) * d_ple * 2,
                            d_proj_out_.as<float>() + static_cast<size_t>(off) * cfg_.n_embd,
                            bs, cfg_.n_embd, d_ple, stream);
                    }
                } else {
                    kernels::quantize_f32_to_q8_1(d_ple_gate_.as<float>(), q8, cur_rows, d_ple, stream);
                    const int q8_ple_s = d_ple >> 5;
                    for (int off = 0; off < cur_rows; off += 64) {
                        const int bs = std::min(64, cur_rows - off);
                        kernels::matmul_repacked_q4_k_q8_1_mid_m(
                            pp_ptr, q8 + static_cast<size_t>(off) * q8_ple_s,
                            d_proj_out_.as<float>() + static_cast<size_t>(off) * cfg_.n_embd,
                            bs, cfg_.n_embd, d_ple, stream);
                    }
                }
            } else if (use_int8_prefill && ple_g_sc && ple_p_sc) {
                kernels::quantize_f32_to_int8_rowwise(d_hidden_.as<float>(), fp8_x_buf, d_x_i8_sc_a,
                                                      cur_rows, cur_pad, cfg_.n_embd, stream);
                run_int8_repacked(lw.ple_inp_gate, mem_->get_gpu_ptr(lw.ple_inp_gate, stream), ple_g_sc,
                                  d_ple_gate_.as<int32_t>(), cur_pad, d_ple, cfg_.n_embd);
                kernels::gelu_mul_i32_to_int8_rowwise(d_ple_gate_.as<int32_t>(), d_x_i8_sc_a, ple_g_sc, ple_il,
                                                      fp8_x_buf, d_x_i8_sc_b, cur_rows, cur_pad, d_ple, stream);
                run_int8_repacked(lw.ple_proj, mem_->get_gpu_ptr(lw.ple_proj, stream), ple_p_sc,
                                  d_proj_out_.as<int32_t>(), cur_pad, cfg_.n_embd, d_ple);
                kernels::rms_norm_residual_add_i32_in(
                    d_proj_out_.as<int32_t>(), d_x_i8_sc_b, ple_p_sc,
                    static_cast<const float*>(mem_->get_gpu_ptr(lw.ple_post_norm, stream)),
                    d_hidden_.as<float>(), out_sc, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
                ple_norm_done = true;
            } else if (use_fp8_prefill && !extra.is_q3(lw.ple_inp_gate) && !extra.is_q3(lw.ple_proj) &&
                       lw.ple_inp_gate->repacked && lw.ple_inp_gate->d_fp8_scale &&
                       lw.ple_proj->repacked && lw.ple_proj->d_fp8_scale) {
                kernels::quantize_f32_to_fp8_tensor(d_hidden_.as<float>(), fp8_x_buf, d_x_fp8_scale,
                                                    static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);
                pad_fp8_x_rows(cur_rows, cur_pad, cfg_.n_embd);
                run_fp8_repacked(lw.ple_inp_gate, mem_->get_gpu_ptr(lw.ple_inp_gate, stream),
                                 d_ple_gate_.data(), false, cur_pad, d_ple, cfg_.n_embd);
                kernels::gelu_mul_f32_to_fp8_tensor(d_ple_gate_.as<float>(), ple_il,
                                                    fp8_x_buf, d_x_fp8_scale,
                                                    static_cast<int64_t>(cur_rows) * d_ple, stream);
                pad_fp8_x_rows(cur_rows, cur_pad, d_ple);
                run_fp8_repacked(lw.ple_proj, mem_->get_gpu_ptr(lw.ple_proj, stream),
                                 d_proj_out_.data(), true, cur_pad, cfg_.n_embd, d_ple);
                ple_wrote_f16 = true;
            } else {
                if (cur_rows <= 16) {
                    dispatch_matmul_f32_small(lw.ple_inp_gate, mem_->get_gpu_ptr(lw.ple_inp_gate, stream),
                                              d_hidden_.as<float>(), q8, d_f16_x_scratch_.data(),
                                              d_ple_gate_.as<float>(), cur_rows, d_ple, cfg_.n_embd, ws, stream, 0.0f, &extra);
                } else if (!extra.is_q3(lw.ple_inp_gate) && lw.ple_inp_gate->repacked && lw.ple_inp_gate->meta.dtype == DType::Q4_K) {
                    kernels::quantize_f32_to_q8_k(d_hidden_.as<float>(), q8k, cur_rows, cfg_.n_embd, stream);
                    kernels::matmul_repacked_q4_k_q8k_v3(mem_->get_gpu_ptr(lw.ple_inp_gate, stream), q8k,
                                                         d_ple_gate_.data(), false, cur_rows, d_ple, cfg_.n_embd, stream);
                } else {
                    dispatch_matmul_f32_safe(lw.ple_inp_gate, mem_->get_gpu_ptr(lw.ple_inp_gate, stream),
                                             d_hidden_.as<float>(), d_ple_gate_.as<float>(),
                                             cur_rows, d_ple, cfg_.n_embd);
                }
                kernels::gelu_mul_f32(d_ple_gate_.as<float>(), ple_il,
                                      static_cast<int64_t>(cur_rows) * d_ple, stream);
                if (cur_rows <= 16) {
                    dispatch_matmul_f32_small(lw.ple_proj, mem_->get_gpu_ptr(lw.ple_proj, stream),
                                              d_ple_gate_.as<float>(), q8, d_f16_x_scratch_.data(),
                                              d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, d_ple, ws, stream, 0.0f, &extra);
                } else if (!extra.is_q3(lw.ple_proj) && lw.ple_proj->repacked && lw.ple_proj->meta.dtype == DType::Q4_K) {
                    kernels::quantize_f32_to_q8_k(d_ple_gate_.as<float>(), q8k, cur_rows, d_ple, stream);
                    kernels::matmul_repacked_q4_k_q8k_v3(mem_->get_gpu_ptr(lw.ple_proj, stream), q8k,
                                                         d_proj_out_.data(), false, cur_rows, cfg_.n_embd, d_ple, stream);
                } else if (!extra.is_q3(lw.ple_proj) && lw.ple_proj->repacked && lw.ple_proj->meta.dtype == DType::Q6_K &&
                           d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * d_ple * 2) {
                    kernels::cast_f32_to_f16(d_ple_gate_.as<float>(), d_f16_x_scratch_.data(),
                                             static_cast<int64_t>(cur_rows) * d_ple, stream);
                    kernels::matmul_repacked_q6_k_tc_v3(mem_->get_gpu_ptr(lw.ple_proj, stream), d_f16_x_scratch_.data(),
                                                        d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, d_ple, 0.0f, stream);
                } else {
                    dispatch_matmul_f32_safe(lw.ple_proj, mem_->get_gpu_ptr(lw.ple_proj, stream),
                                             d_ple_gate_.as<float>(), d_proj_out_.as<float>(),
                                             cur_rows, cfg_.n_embd, d_ple);
                }
            }
            if (!ple_norm_done) {
                if (ple_wrote_f16) {
                    kernels::rms_norm_residual_add_f16_in(d_proj_out_.data(),
                                                          static_cast<const float*>(mem_->get_gpu_ptr(lw.ple_post_norm, stream)),
                                                          d_hidden_.as<float>(), out_sc,
                                                          cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
                } else {
                    kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                                   static_cast<const float*>(mem_->get_gpu_ptr(lw.ple_post_norm, stream)),
                                                   d_hidden_.as<float>(), out_sc,
                                                   cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
                }
            }
        }
        mark1(t_ple);
    }

    if (capturing_graph) {
        return true;
    }

    if (skip_shared_layers) {
        if (profile_e2e) {
            std::printf("[PROFILE M=%d skip_tail] qkv=%.2fms attn=%.2fms wo=%.2fms ffn=%.2fms ple=%.2fms | sum=%.2fms\n",
                        M, t_qkv, t_attn, t_wo, t_ffn, t_ple, t_qkv + t_attn + t_wo + t_ffn + t_ple);
            cudaEventDestroy(pe0); cudaEventDestroy(pe1);
        }
        out.d_logits = nullptr;
        out.d_h_nextn = nullptr;
        out.n_out = 0;
        return true;
    }

    const float* final_in = d_hidden_.as<float>();
    int out_rows = cur_rows;
    if (!req.return_all_logits && !req.return_embeddings && cur_rows > 1) {
        final_in = d_hidden_.as<float>() + static_cast<size_t>(cur_rows - 1) * cfg_.n_embd;
        out_rows = 1;
    }

    kernels::rms_norm(final_in,
                      static_cast<const float*>(mem_->get_gpu_ptr(w_output_norm_, stream)),
                      d_h_nextn_.as<float>(), out_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

    if (!req.return_embeddings) {
        mark0();
        auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();
        if (out_rows <= 16) {
            dispatch_matmul_f32_small(w_output_, mem_->get_gpu_ptr(w_output_, stream),
                                      d_h_nextn_.as<float>(), q8, d_f16_x_scratch_.data(),
                                      d_logits_.as<float>(), out_rows, cfg_.n_vocab, cfg_.n_embd,
                                      ws, stream, cfg_.final_logit_softcapping, &extra);
        } else if (!extra.is_q4_g32(w_output_) && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K &&
                   d_f16_x_scratch_.size() >= static_cast<size_t>(out_rows) * cfg_.n_embd * 2) {
            kernels::cast_f32_to_f16(d_h_nextn_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(out_rows) * cfg_.n_embd, stream);
            kernels::matmul_repacked_q6_k_f16(mem_->get_gpu_ptr(w_output_, stream), d_f16_x_scratch_.data(),
                                              d_logits_.data(), false, out_rows, cfg_.n_vocab, cfg_.n_embd,
                                              cfg_.final_logit_softcapping, stream);
        } else {
            dispatch_matmul_f32_safe(w_output_, mem_->get_gpu_ptr(w_output_, stream),
                                     d_h_nextn_.as<float>(), d_logits_.as<float>(),
                                     out_rows, cfg_.n_vocab, cfg_.n_embd, cfg_.final_logit_softcapping);
        }
        mark1(t_lm);
    }

    if (profile_e2e) {
        static int prof_m1_count = 0;
        if (M > 1 || prof_m1_count++ < 3) {
            std::printf("[PROFILE M=%d] qkv=%.2fms attn=%.2fms wo=%.2fms ffn=%.2fms ple=%.2fms lm=%.2fms | sum=%.2fms\n",
                        M, t_qkv, t_attn, t_wo, t_ffn, t_ple, t_lm,
                        t_qkv + t_attn + t_wo + t_ffn + t_ple + t_lm);
        }
        cudaEventDestroy(pe0); cudaEventDestroy(pe1);
    }

    out.d_logits = d_logits_.as<float>();
    out.d_h_nextn = d_h_nextn_.as<float>();
    out.n_out = out_rows;
    return true;
    };

    if (can_prefill_graph) {
        PrefillGraphKey gkey{this, &kv, M, req.start_pos, prune_shared, skip_shared_layers};
        bool should_capture = false;
        {
            std::lock_guard<std::mutex> lk(g_prefill_graph_mu);
            auto& entry = g_prefill_graphs[gkey];
            if (entry.seen_count >= 1) {
                should_capture = true;
            } else {
                entry.seen_count += 1;
            }
        }
        if (should_capture) {
            cudaGraph_t pgraph = nullptr;
            cudaGraphExec_t pexec = nullptr;
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_prefill_gpu_body(true);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &pgraph));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&pexec, pgraph, nullptr, nullptr, 0));
            {
                std::lock_guard<std::mutex> lk(g_prefill_graph_mu);
                auto& entry = g_prefill_graphs[gkey];
                if (entry.exec) cudaGraphExecDestroy(entry.exec);
                if (entry.graph) cudaGraphDestroy(entry.graph);
                entry.graph = pgraph;
                entry.exec = pexec;
            }
            SONIC_CUDA_CHECK(cudaGraphLaunch(pexec, stream));
            ++cuda_graph_hits_;
            if (skip_shared_layers) {
                out.d_logits = nullptr;
                out.d_h_nextn = nullptr;
                out.n_out = 0;
            } else {
                out.d_logits = d_logits_.as<float>();
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = 1;
            }
            return Status::Ok();
        }
    }

    run_prefill_gpu_body(false);
    return Status::Ok();
}

} // namespace sonic
