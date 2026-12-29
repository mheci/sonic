#include "sonic/engine.h"
#include "sonic/muse_kernels.h"
#include "sonic/sonic_format.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string_view>
#include <unordered_map>

namespace sonic::kernels {
bool verify_stochastic_spec_gpu(const float* d_logits,
                                int K,
                                int vocab_size,
                                const int32_t* h_draft_toks,
                                const SamplingParams& params,
                                const std::vector<int32_t>& recent_tokens,
                                uint64_t& rng_state,
                                int& out_n_accepted,
                                int32_t& out_bonus_tok,
                                cudaStream_t stream);
} // namespace sonic::kernels

namespace sonic {

void bind_pending_sonic_file(const InferenceModel* model, const SonicFormatFile* sf);
bool model_has_sonic_q4_tok_embd(const InferenceModel* model);

namespace {

std::mutex g_engine_sonic_mu;
std::unordered_map<const SonicEngine*, std::unique_ptr<SonicFormatFile>> g_engine_sonic_files;

struct EngineAuxState {
    // Cached vocab_id -> hot_idx reverse lookup for Fast Hot-80K GPU sampling & Tree verification
    const int32_t* h_hot_ids_ptr = nullptr;
    int n_hot = 0;
    int vocab_size = 0;
    std::vector<int32_t> vocab_to_hot;

    // SonicMuseEagle multi-layer (h_low=L2, h_mid=L25, h_high=L51) prefill & decode hidden-state sync buffers
    // Packed into ONE contiguous 256B-aligned VRAM slab to eliminate 6 tiny WDDM cudaMalloc allocations!
    struct EagleGpuSlice {
        void*  ptr_   = nullptr;
        size_t bytes_ = 0;
        void*  data() const { return ptr_; }
        size_t size() const { return bytes_; }
        explicit operator bool() const { return ptr_ != nullptr; }
        template <typename T>
        T* as() const { return static_cast<T*>(ptr_); }
        void bind(void* p, size_t n) { ptr_ = p; bytes_ = n; }
    };
    bool want_eagle_prefill = false;
    bool want_greedy_prefill = false;
    bool eagle_prefill_ready = false;
    std::vector<int32_t> eagle_synced_tokens;
    CudaBuffer d_eagle_arena;
    EagleGpuSlice d_eagle_h_low_last;
    EagleGpuSlice d_eagle_h_mid_last;
    EagleGpuSlice d_eagle_h_high_last;
    EagleGpuSlice d_eagle_stage_low;
    EagleGpuSlice d_eagle_stage_mid;
    EagleGpuSlice d_eagle_stage_high;
    CudaBuffer d_eagle_mm_next_embd;

    // Reusable pinned host buffer & scratch vectors for zero-alloc Multi-Branch Stochastic Tree Verification
    float* h_pinned_tree_logits = nullptr;
    size_t h_pinned_tree_floats = 0;
    std::vector<std::pair<float, int32_t>> tree_cand_items;
    std::vector<double> tree_cand_probs;

    // Wave-9 Fast GPU Top-256 + (recent U trie) Gather buffers (~44 KB D2H vs 3.67 MB full hot logits)
    static constexpr int kTreeTopK = 256;
    static constexpr int kTreeMaxM = 32;
    static constexpr int kTreeMaxExtra = 128;
    static constexpr size_t kTopkValsOff = 0;
    static constexpr size_t kTopkIdsOff =
        static_cast<size_t>(kTreeMaxM * kTreeTopK) * sizeof(float);
    static constexpr size_t kExtraValsOff =
        kTopkIdsOff + static_cast<size_t>(kTreeMaxM * kTreeTopK) * sizeof(int32_t);
    static constexpr size_t kExtraIdsOff =
        kExtraValsOff + static_cast<size_t>(kTreeMaxM * kTreeMaxExtra) * sizeof(float);
    static constexpr size_t kTopkTotalBytes =
        kExtraIdsOff + static_cast<size_t>(kTreeMaxExtra) * sizeof(int32_t);

    CudaBuffer d_tree_topk_buf;
    uint8_t* h_pinned_topk_buf = nullptr;

    ~EngineAuxState() {
        if (h_pinned_tree_logits != nullptr) {
            cudaFreeHost(h_pinned_tree_logits);
            h_pinned_tree_logits = nullptr;
            h_pinned_tree_floats = 0;
        }
        if (h_pinned_topk_buf != nullptr) {
            cudaFreeHost(h_pinned_topk_buf);
            h_pinned_topk_buf = nullptr;
        }
    }

    void ensure_tree_topk_buffers() {
        if (d_tree_topk_buf.size() < kTopkTotalBytes) {
            d_tree_topk_buf.allocate(kTopkTotalBytes);
        }
        if (h_pinned_topk_buf == nullptr) {
            void* raw = nullptr;
            SONIC_CUDA_CHECK(cudaHostAlloc(&raw, kTopkTotalBytes, cudaHostAllocDefault));
            h_pinned_topk_buf = static_cast<uint8_t*>(raw);
        }
    }

    float* d_topk_vals() {
        return reinterpret_cast<float*>(static_cast<uint8_t*>(d_tree_topk_buf.data()) + kTopkValsOff);
    }
    int32_t* d_topk_ids() {
        return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(d_tree_topk_buf.data()) + kTopkIdsOff);
    }
    float* d_topk_extra_vals() {
        return reinterpret_cast<float*>(static_cast<uint8_t*>(d_tree_topk_buf.data()) + kExtraValsOff);
    }
    int32_t* d_topk_extra_ids() {
        return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(d_tree_topk_buf.data()) + kExtraIdsOff);
    }
    float* h_topk_vals() {
        return reinterpret_cast<float*>(h_pinned_topk_buf + kTopkValsOff);
    }
    int32_t* h_topk_ids() {
        return reinterpret_cast<int32_t*>(h_pinned_topk_buf + kTopkIdsOff);
    }
    float* h_topk_extra_vals() {
        return reinterpret_cast<float*>(h_pinned_topk_buf + kExtraValsOff);
    }
    int32_t* h_topk_extra_ids() {
        return reinterpret_cast<int32_t*>(h_pinned_topk_buf + kExtraIdsOff);
    }

    void ensure_hot_map(const int32_t* h_ids, int nh, int n_vocab) {
        if (h_hot_ids_ptr == h_ids && n_hot == nh && vocab_size == n_vocab &&
            static_cast<int>(vocab_to_hot.size()) == n_vocab) {
            return;
        }
        h_hot_ids_ptr = h_ids;
        n_hot = nh;
        vocab_size = n_vocab;
        vocab_to_hot.assign(static_cast<size_t>(std::max(0, n_vocab)), -1);
        if (h_ids != nullptr && nh > 0) {
            for (int hi = 0; hi < nh; ++hi) {
                const int32_t vid = h_ids[hi];
                if (vid >= 0 && vid < n_vocab) {
                    vocab_to_hot[static_cast<size_t>(vid)] = hi;
                }
            }
        }
    }

    void map_recent_to_hot(const std::vector<int32_t>& recent_vocab,
                           std::vector<int32_t>& out_recent_hot) const {
        out_recent_hot.clear();
        if (recent_vocab.empty() || vocab_to_hot.empty()) return;
        out_recent_hot.reserve(recent_vocab.size());
        for (int32_t vid : recent_vocab) {
            if (vid >= 0 && vid < static_cast<int>(vocab_to_hot.size())) {
                const int32_t hi = vocab_to_hot[static_cast<size_t>(vid)];
                if (hi >= 0) out_recent_hot.push_back(hi);
            }
        }
    }

    void ensure_eagle_buffers(int d_model) {
        const size_t row_bytes = static_cast<size_t>(std::max(1, d_model)) * sizeof(float);
        const size_t stage_bytes = 33 * row_bytes;
        if (d_eagle_h_low_last.size() >= row_bytes && d_eagle_stage_low.size() >= stage_bytes) {
            return;
        }
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        const size_t total = 3u * align256(row_bytes) + 3u * align256(stage_bytes);
        d_eagle_arena.allocate(total);
        uint8_t* p = d_eagle_arena.as<uint8_t>();
        auto carve = [&](EagleGpuSlice& s, size_t n) {
            s.bind(p, n);
            p += align256(n);
        };
        carve(d_eagle_h_low_last, row_bytes);
        carve(d_eagle_h_mid_last, row_bytes);
        carve(d_eagle_h_high_last, row_bytes);
        carve(d_eagle_stage_low, stage_bytes);
        carve(d_eagle_stage_mid, stage_bytes);
        carve(d_eagle_stage_high, stage_bytes);
    }

    void ensure_eagle_mm_buffer(int d_model, int max_rows = 64) {
        const size_t need_bytes =
            static_cast<size_t>(std::max(1, max_rows)) *
            static_cast<size_t>(std::max(1, d_model)) * sizeof(float);
        if (d_eagle_mm_next_embd.size() < need_bytes) {
            d_eagle_mm_next_embd.allocate(need_bytes);
        }
    }

    void ensure_pinned_tree_logits(size_t needed_floats) {
        if (h_pinned_tree_floats >= needed_floats && h_pinned_tree_logits != nullptr) return;
        if (h_pinned_tree_logits != nullptr) {
            cudaFreeHost(h_pinned_tree_logits);
            h_pinned_tree_logits = nullptr;
            h_pinned_tree_floats = 0;
        }
        const size_t cap = std::max(needed_floats, static_cast<size_t>(16) * 65536u);
        SONIC_CUDA_CHECK(cudaHostAlloc(&h_pinned_tree_logits, cap * sizeof(float), cudaHostAllocDefault));
        h_pinned_tree_floats = cap;
    }

    void save_eagle_last_row(const float* d_h_low,
                             const float* d_h_mid,
                             const float* d_h_high,
                             int row,
                             int d_model,
                             cudaStream_t stream) {
        if (d_h_high == nullptr) return;
        ensure_eagle_buffers(d_model);
        const size_t row_bytes = static_cast<size_t>(d_model) * sizeof(float);
        const size_t off = static_cast<size_t>(std::max(0, row)) * static_cast<size_t>(d_model);
        const float* src_high = d_h_high + off;
        const float* src_low  = (d_h_low != nullptr) ? (d_h_low + off) : src_high;
        const float* src_mid  = (d_h_mid != nullptr) ? (d_h_mid + off) : src_high;
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_eagle_h_low_last.data(), src_low, row_bytes,
                                         cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_eagle_h_mid_last.data(), src_mid, row_bytes,
                                         cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_eagle_h_high_last.data(), src_high, row_bytes,
                                         cudaMemcpyDeviceToDevice, stream));
    }
};

std::mutex g_engine_aux_mu;
std::unordered_map<const SonicEngine*, std::unique_ptr<EngineAuxState>> g_engine_aux;

EngineAuxState& get_engine_aux(const SonicEngine* eng) {
    std::lock_guard<std::mutex> lk(g_engine_aux_mu);
    auto& ptr = g_engine_aux[eng];
    if (!ptr) ptr = std::make_unique<EngineAuxState>();
    return *ptr;
}

void erase_engine_aux(const SonicEngine* eng) {
    std::lock_guard<std::mutex> lk(g_engine_aux_mu);
    g_engine_aux.erase(eng);
}

double next_u01_cpu(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// Exact CPU fallback for Leviathan rejection sampling (invoked only if GPU cand buffer > 4096 overflows)
void verify_stochastic_spec_cpu(const float* d_logits,
                                int K,
                                int vocab_size,
                                const int32_t* draft_toks,
                                const SamplingParams& params,
                                const std::vector<int32_t>& recent_tokens,
                                uint64_t& rng_state,
                                int& out_n_accepted,
                                int32_t& out_bonus_tok,
                                cudaStream_t stream) {
    const int M = K + 1;
    std::vector<float> h_logits(static_cast<size_t>(M) * vocab_size);
    SONIC_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits,
                                     h_logits.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::unordered_map<int32_t, int> counts;
    if (params.has_penalties()) {
        for (int32_t t : recent_tokens) ++counts[t];
    }

    const double inv_temp = 1.0 / static_cast<double>(std::max(params.temperature, 1e-5f));
    std::vector<std::pair<float, int32_t>> items(static_cast<size_t>(vocab_size));
    std::vector<double> probs;

    out_n_accepted = 0;
    out_bonus_tok = 0;
    for (int r = 0; r <= K; ++r) {
        const float* row = h_logits.data() + static_cast<size_t>(r) * vocab_size;
        for (int i = 0; i < vocab_size; ++i) {
            float v = row[i];
            if (params.has_penalties()) {
                auto it = counts.find(i);
                if (it != counts.end() && it->second > 0) {
                    if (params.repeat_penalty > 1.0f) {
                        v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
                    }
                    if (params.frequency_penalty != 0.0f) v -= params.frequency_penalty * static_cast<float>(it->second);
                    if (params.presence_penalty != 0.0f) v -= params.presence_penalty;
                }
            }
            items[static_cast<size_t>(i)] = {v, i};
        }

        int n_keep = vocab_size;
        if (params.top_k > 0 && params.top_k < n_keep) {
            std::nth_element(items.begin(), items.begin() + params.top_k, items.end(),
                             [](const auto& a, const auto& b) {
                                 return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                             });
            n_keep = params.top_k;
        }
        std::sort(items.begin(), items.begin() + n_keep,
                  [](const auto& a, const auto& b) {
                      return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                  });

        probs.resize(static_cast<size_t>(n_keep));
        const double max_v = static_cast<double>(items[0].first);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const double e = std::exp((static_cast<double>(items[static_cast<size_t>(i)].first) - max_v) * inv_temp);
            probs[static_cast<size_t>(i)] = e;
            sum += e;
        }
        if (params.min_p > 0.0f && params.min_p < 1.0f && n_keep > 1) {
            const double thresh = static_cast<double>(params.min_p) * probs[0];
            int nk = 1;
            while (nk < n_keep && probs[static_cast<size_t>(nk)] >= thresh) ++nk;
            if (nk < n_keep) {
                n_keep = nk;
                sum = 0.0;
                for (int i = 0; i < n_keep; ++i) sum += probs[static_cast<size_t>(i)];
            }
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f && n_keep > 1 && sum > 0.0) {
            double cum = 0.0;
            int nk = n_keep;
            for (int i = 0; i < n_keep; ++i) {
                cum += probs[static_cast<size_t>(i)] / sum;
                if (cum >= static_cast<double>(params.top_p)) { nk = i + 1; break; }
            }
            if (nk < n_keep) {
                n_keep = nk;
                sum = 0.0;
                for (int i = 0; i < n_keep; ++i) sum += probs[static_cast<size_t>(i)];
            }
        }

        if (r < K) {
            const int32_t dtok = draft_toks[r];
            int d_pos = -1;
            for (int i = 0; i < n_keep; ++i) {
                if (items[static_cast<size_t>(i)].second == dtok) { d_pos = i; break; }
            }
            const double p_draft = (d_pos >= 0 && sum > 0.0) ? (probs[static_cast<size_t>(d_pos)] / sum) : 0.0;
            const double u_acc = next_u01_cpu(rng_state);
            if (u_acc < p_draft) {
                ++out_n_accepted;
                if (params.has_penalties()) ++counts[dtok];
                continue;
            }
            if (d_pos >= 0) {
                sum -= probs[static_cast<size_t>(d_pos)];
                probs[static_cast<size_t>(d_pos)] = 0.0;
            }
            int32_t bonus = items[0].second;
            if (sum > 0.0) {
                const double target = next_u01_cpu(rng_state) * sum;
                double acc = 0.0;
                bonus = items[static_cast<size_t>(n_keep - 1)].second;
                for (int i = 0; i < n_keep; ++i) {
                    if (probs[static_cast<size_t>(i)] <= 0.0) continue;
                    acc += probs[static_cast<size_t>(i)];
                    if (acc >= target) { bonus = items[static_cast<size_t>(i)].second; break; }
                }
            } else if (n_keep > 1 && d_pos == 0) {
                bonus = items[1].second;
            }
            out_bonus_tok = bonus;
            return;
        } else {
            int32_t bonus = items[0].second;
            if (sum > 0.0) {
                const double target = next_u01_cpu(rng_state) * sum;
                double acc = 0.0;
                bonus = items[static_cast<size_t>(n_keep - 1)].second;
                for (int i = 0; i < n_keep; ++i) {
                    acc += probs[static_cast<size_t>(i)];
                    if (acc >= target) { bonus = items[static_cast<size_t>(i)].second; break; }
                }
            }
            out_bonus_tok = bonus;
            return;
        }
    }
}

uint64_t now_us() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

// Streaming-safe multi-stop-string matcher:
// - Finds the earliest match across ALL stop strings (mid-token, cross-token, or token-end).
// - Computes exact minimum suffix holdback (longest suffix of `text` that is a proper prefix of
//   any stop string) so streaming `on_token` NEVER leaks partial stop strings while adding zero
//   latency on non-prefix tokens, and never splits multi-byte UTF-8 codepoints.
struct StopStringStreamGuard {
    std::vector<std::string> stops;
    size_t max_stop_len = 0;
    size_t streamed_len = 0;

    explicit StopStringStreamGuard(const std::vector<std::string>& raw_stops) {
        stops.reserve(raw_stops.size());
        for (const auto& s : raw_stops) {
            if (!s.empty()) {
                stops.push_back(s);
                if (s.size() > max_stop_len) max_stop_len = s.size();
            }
        }
    }

    bool active() const { return !stops.empty(); }

    size_t find_earliest_stop(const std::string& text, size_t prev_len) const {
        size_t best_pos = std::string::npos;
        for (const auto& s : stops) {
            const size_t slen = s.size();
            const size_t scan_from = (prev_len + 1 > slen) ? (prev_len + 1 - slen) : 0;
            const size_t pos = text.find(s, scan_from);
            if (pos != std::string::npos && pos < best_pos) {
                best_pos = pos;
            }
        }
        return best_pos;
    }

    size_t compute_holdback(const std::string& text) const {
        size_t hold = 0;
        const size_t n = text.size();
        for (const auto& s : stops) {
            const size_t max_k = std::min(n, s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (text.compare(n - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        return hold;
    }

    size_t safe_stream_end(const std::string& text) const {
        const size_t hold = compute_holdback(text);
        size_t safe_end = (text.size() > hold) ? (text.size() - hold) : 0;
        if (safe_end > streamed_len && safe_end < text.size()) {
            // Do not split a multi-byte UTF-8 sequence (continuation bytes: 10xxxxxx = 0x80..0xBF)
            while (safe_end > streamed_len &&
                   (static_cast<uint8_t>(text[safe_end]) & 0xC0u) == 0x80u) {
                --safe_end;
            }
        }
        return (safe_end > streamed_len) ? safe_end : streamed_len;
    }
};

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string to_upper_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

std::string trim_leading_ws_lower(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == '\n' || s[e - 1] == '\r')) {
        --e;
    }
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        out.push_back((ch < 128u) ? static_cast<char>(std::tolower(ch)) : static_cast<char>(ch));
    }
    return out;
}

std::string strip_punct_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char raw : s) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        if (ch >= 128u) {
            out.push_back(raw);
        } else if (std::isalnum(ch) != 0) {
            out.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return out;
}

bool is_common_prompt_stopword(std::string_view low) {
    switch (low.size()) {
        case 3:
            return low == "the" || low == "and" || low == "for" || low == "are" ||
                   low == "was" || low == "not" || low == "but" || low == "you" ||
                   low == "all" || low == "any" || low == "can" || low == "had" ||
                   low == "her" || low == "his" || low == "him" || low == "how" ||
                   low == "its" || low == "may" || low == "now" || low == "our" ||
                   low == "out" || low == "see" || low == "she" || low == "too" ||
                   low == "two" || low == "use" || low == "way" || low == "who" ||
                   low == "why" || low == "has" || low == "did" || low == "got" ||
                   low == "say" || low == "one";
        case 4:
            return low == "that" || low == "with" || low == "this" || low == "from" ||
                   low == "were" || low == "have" || low == "what" || low == "when" ||
                   low == "will" || low == "your" || low == "they" || low == "them" ||
                   low == "then" || low == "than" || low == "into" || low == "onto" ||
                   low == "upon" || low == "over" || low == "only" || low == "also" ||
                   low == "just" || low == "very" || low == "more" || low == "most" ||
                   low == "some" || low == "each" || low == "both" || low == "such" ||
                   low == "same" || low == "like" || low == "make" || low == "made" ||
                   low == "give" || low == "show" || low == "tell" || low == "used" ||
                   low == "does" || low == "done" || low == "been" || low == "here" ||
                   low == "good" || low == "well" || low == "need" || low == "take" ||
                   low == "know" || low == "must";
        case 5:
            return low == "where" || low == "which" || low == "while" || low == "would" ||
                   low == "could" || low == "shall" || low == "might" || low == "about" ||
                   low == "above" || low == "below" || low == "under" || low == "after" ||
                   low == "using" || low == "write" || low == "their" || low == "there" ||
                   low == "these" || low == "those" || low == "every" || low == "other" ||
                   low == "being" || low == "given" || low == "think";
        case 6:
            return low == "should" || low == "before" || low == "within" || low == "please" ||
                   low == "create" || low == "theirs" || low == "having";
        case 7:
            return low == "between" || low == "through" || low == "without" || low == "explain" ||
                   low == "another" || low == "provide";
        case 8:
            return low == "describe";
        case 9:
            return low == "implement" || low == "following";
        default:
            return false;
    }
}

uint64_t fnv1a64_non_zero(std::string_view s) {
    if (s.empty()) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    for (char c : s) {
        h = (h ^ static_cast<uint64_t>(static_cast<unsigned char>(c))) * 1099511628211ULL;
    }
    return (h != 0ULL) ? h : 1ULL;
}

std::string extract_user_turn_text(const GenerateRequest& req) {
    if (!req.messages.empty()) {
        std::string joined;
        for (const auto& msg : req.messages) {
            if (to_lower_ascii(msg.role) == "user" && !msg.content.empty()) {
                if (!joined.empty()) joined.push_back('\n');
                joined.append(msg.content);
            }
        }
        if (!joined.empty()) return joined;
        return req.messages.back().content;
    }

    const std::string& p = req.prompt;
    struct TurnDelim {
        const char* open_tag;
        const char* close_tag;
    };
    static constexpr TurnDelim kDelims[3] = {
        {"<|start|>user<|message|>", "<|eot|>"},
        {"<|turn>user\n",            "<turn|>"},
        {"<|im_start|>user\n",       "<|im_end|>"},
    };
    for (const auto& d : kDelims) {
        const size_t open_len = std::strlen(d.open_tag);
        const size_t close_len = std::strlen(d.close_tag);
        size_t pos = p.find(d.open_tag);
        if (pos == std::string::npos) continue;
        std::string extracted;
        while (pos != std::string::npos) {
            const size_t body_start = pos + open_len;
            const size_t end_pos = p.find(d.close_tag, body_start);
            const size_t body_len = (end_pos != std::string::npos)
                                        ? (end_pos - body_start)
                                        : (p.size() - body_start);
            if (body_len > 0) {
                if (!extracted.empty()) extracted.push_back('\n');
                extracted.append(p, body_start, body_len);
            }
            if (end_pos == std::string::npos) break;
            pos = p.find(d.open_tag, end_pos + close_len);
        }
        if (!extracted.empty()) return extracted;
    }
    return p;
}

void build_user_prompt_boost_ids(const std::string& user_text,
                                 const std::vector<int32_t>& user_tokens,
                                 const Tokenizer& tokenizer,
                                 int vocab_size,
                                 std::vector<int32_t>& out_ids) {
    out_ids.clear();
    if (vocab_size <= 0 || (user_text.empty() && user_tokens.empty())) return;

    std::vector<std::string> words;
    words.reserve(128);
    std::unordered_map<std::string, bool> seen_words;
    auto consider_word = [&](std::string_view sv) {
        if (sv.size() < 3 || words.size() >= 256) return;
        std::string w(sv);
        std::string low = strip_punct_lower(sv);
        if (low.size() < 3 || is_common_prompt_stopword(low)) return;
        if (seen_words.emplace(w, true).second) {
            words.push_back(std::move(w));
        }
    };

    size_t idx = 0;
    while (idx < user_text.size() && words.size() < 256) {
        while (idx < user_text.size()) {
            const unsigned char ch = static_cast<unsigned char>(user_text[idx]);
            if (std::isalnum(ch) != 0 || ch == '_') break;
            ++idx;
        }
        const size_t start = idx;
        bool has_underscore = false;
        while (idx < user_text.size()) {
            const unsigned char ch = static_cast<unsigned char>(user_text[idx]);
            if (std::isalnum(ch) == 0 && ch != '_') break;
            if (ch == '_') has_underscore = true;
            ++idx;
        }
        if (idx > start) {
            const std::string_view span(user_text.data() + start, idx - start);
            consider_word(span);
            if (has_underscore) {
                size_t sub_s = 0;
                while (sub_s < span.size()) {
                    while (sub_s < span.size() && span[sub_s] == '_') ++sub_s;
                    size_t sub_e = sub_s;
                    while (sub_e < span.size() && span[sub_e] != '_') ++sub_e;
                    if (sub_e > sub_s) {
                        consider_word(span.substr(sub_s, sub_e - sub_s));
                    }
                    sub_s = sub_e;
                }
            }
        }
    }

    std::vector<int32_t> raw_cands;
    raw_cands.reserve(user_tokens.size() + words.size() * 7);
    raw_cands.insert(raw_cands.end(), user_tokens.begin(), user_tokens.end());

    std::string variants[7];
    for (const std::string& w : words) {
        const std::string low = to_lower_ascii(w);
        std::string title = low;
        title[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(title[0])));

        variants[0] = w;
        variants[1] = " " + w;
        variants[2] = low;
        variants[3] = " " + low;
        variants[4] = title;
        variants[5] = " " + title;
        variants[6] = "_" + low;

        for (int vi = 0; vi < 7; ++vi) {
            bool dup_var = false;
            for (int pj = 0; pj < vi; ++pj) {
                if (variants[pj] == variants[vi]) { dup_var = true; break; }
            }
            if (dup_var) continue;
            std::vector<int32_t> enc = tokenizer.encode(variants[vi], false, false);
            raw_cands.insert(raw_cands.end(), enc.begin(), enc.end());
        }
    }

    if (raw_cands.empty()) return;
    std::sort(raw_cands.begin(), raw_cands.end());
    raw_cands.erase(std::unique(raw_cands.begin(), raw_cands.end()), raw_cands.end());

    const int32_t bos = tokenizer.bos_id();
    const int32_t pad = tokenizer.pad_id();
    out_ids.reserve(raw_cands.size());
    for (int32_t tid : raw_cands) {
        if (tid < 0 || tid >= vocab_size) continue;
        if (tid == bos || tid == pad || tokenizer.is_eos(tid)) continue;
        const std::string piece = tokenizer.decode_token(tid, true);
        if (piece.empty()) continue;
        const std::string norm = strip_punct_lower(piece);
        if (norm.size() < 3 || is_common_prompt_stopword(norm)) continue;
        out_ids.push_back(tid);
    }
}

float query_eagle_prompt_bias() {
    static const float bias = []() {
        float b = 1.25f;
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_EAGLE_PROMPT_BIAS") == 0 && v) {
            b = static_cast<float>(std::atof(v));
            std::free(v);
        }
#else
        if (const char* e = std::getenv("SONIC_EAGLE_PROMPT_BIAS")) {
            b = static_cast<float>(std::atof(e));
        }
#endif
        return b;
    }();
    return bias;
}

bool query_muse_auto_m24() {
    static const bool on = []() {
        bool flag = false;
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_MUSE_AUTO_M24") == 0 && v) {
            flag = (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
            std::free(v);
        }
#else
        if (const char* e = std::getenv("SONIC_MUSE_AUTO_M24")) {
            flag = (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y');
        }
#endif
        return flag;
    }();
    return on;
}

size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

size_t estimate_muse_kv_bytes(const ModelConfig& cfg, int max_ctx, KVCacheDType dt) {
    constexpr size_t kPageTokens = 16;
    constexpr size_t kPageAlign = 4096;
    const size_t ctx = static_cast<size_t>(std::max(16, (cfg.max_context > 0) ? std::min(max_ctx, cfg.max_context) : max_ctx));
    const int n_layers = std::max(1, cfg.n_layers);
    const size_t n_kv_heads = static_cast<size_t>(std::max(1, cfg.n_kv_heads));
    size_t total = 0;

    for (int il = 0; il < n_layers; ++il) {
        const bool is_swa = (il < static_cast<int>(cfg.is_swa.size())) && cfg.is_swa[static_cast<size_t>(il)];
        const int raw_hd = (is_swa && cfg.head_dim_swa > 0) ? cfg.head_dim_swa : cfg.head_dim;
        const size_t head_dim = static_cast<size_t>(std::max(64, raw_hd));

        size_t max_tok = align_up_sz(ctx, kPageTokens);
        if (is_swa && cfg.swa_window > 0 && static_cast<size_t>(cfg.swa_window) < ctx) {
            const size_t swa_extra = (ctx >= 32768u) ? 1536u : 3584u;
            const size_t ring = align_up_sz(static_cast<size_t>(cfg.swa_window) + swa_extra, kPageTokens);
            max_tok = std::min(ctx, ring);
        }
        const size_t max_pages = (max_tok + kPageTokens - 1) / kPageTokens;
        const size_t head_row_bytes =
            (dt == KVCacheDType::Q4_0)
                ? (head_dim / 2)
                : ((dt == KVCacheDType::FP8_E4M3 || dt == KVCacheDType::Q8_0) ? head_dim : head_dim * 2);
        const size_t page_bytes = align_up_sz(kPageTokens * n_kv_heads * head_row_bytes, kPageAlign);
        total += max_pages * page_bytes * 2;
        if (dt == KVCacheDType::FP8_E4M3 || dt == KVCacheDType::Q8_0 || dt == KVCacheDType::Q4_0) {
            const size_t sc_elems = kPageTokens * n_kv_heads * std::max<size_t>(1, head_dim / 32);
            total += max_pages * sc_elems * sizeof(float) * 2;
        }
    }
    return total;
}

// Multi-Order Ring-Indexed Suffix-Automaton & Prompt-Cursor Speculative Drafter (0.003 ms CPU, 100% lossless!)
struct SuffixBranch {
    int match_len = 0;
    int match_end = -1;
    bool from_prompt = false;
    std::vector<int32_t> tokens;
};

class SuffixLookupDrafter {
public:
    void reset(const std::vector<int32_t>& prompt) {
        hist_.clear();
        idx8_.clear();
        idx6_.clear();
        idx4_.clear();
        idx3_.clear();
        idx2_.clear();
        la3_.assign(kLa3Sets * 2, LookaheadEntry{});
        la2_.assign(kLa2Sets * 2, LookaheadEntry{});
        la1_.assign(kLa1Sets * 2, LookaheadEntry{});
        ci_tok_ = nullptr;
        ci_user_toks_.clear();
        ci_user_keys_.clear();
        ci_user_content_.clear();
        ci_idx2_.clear();
        ci_idx1_.clear();
        prompt_len_ = static_cast<int>(prompt.size());
        prompt_cursor_ = 0;
        hist_.reserve(prompt.size() + 1024);
        for (int32_t t : prompt) push(t);
    }

    // Wave-9 Case-Insensitive Trimmed-Whitespace 1-Gram & 2-Gram User-Prompt Copy Index
    void set_user_prompt_ci(const std::vector<int32_t>& user_tokens, const Tokenizer& tokenizer) {
        ci_tok_ = &tokenizer;
        ci_user_toks_ = user_tokens;
        const size_t n_u = user_tokens.size();
        ci_user_keys_.assign(n_u, 0ULL);
        ci_user_content_.assign(n_u, 0u);
        ci_idx2_.clear();
        ci_idx1_.clear();
        if (n_u < 2) return;

        for (size_t p = 0; p < n_u; ++p) {
            const std::string piece = tokenizer.decode_token(user_tokens[p], true);
            const std::string trimmed_low = trim_leading_ws_lower(piece);
            const std::string alnum_low = strip_punct_lower(piece);
            ci_user_keys_[p] = fnv1a64_non_zero(trimmed_low);
            ci_user_content_[p] =
                (alnum_low.size() >= 3 && !is_common_prompt_stopword(alnum_low)) ? 1u : 0u;
        }
        for (size_t p = 0; p + 1 < n_u; ++p) {
            const uint64_t k_cur = ci_user_keys_[p];
            if (k_cur == 0ULL) continue;
            if (ci_user_content_[p] != 0u) {
                auto& vec1 = ci_idx1_[k_cur];
                if (vec1.size() < 8) vec1.push_back(static_cast<int>(p));
            }
            if (p >= 1 && ci_user_keys_[p - 1] != 0ULL &&
                (ci_user_content_[p] != 0u || ci_user_content_[p - 1] != 0u)) {
                const uint64_t k2 = ci_pair_key(ci_user_keys_[p - 1], k_cur);
                auto& vec2 = ci_idx2_[k2];
                if (vec2.size() < 8) vec2.push_back(static_cast<int>(p));
            }
        }
    }

    void collect_prompt_ci_branches(int max_k,
                                    int max_branches,
                                    const Tokenizer& tokenizer,
                                    std::vector<SuffixBranch>& out) const {
        out.clear();
        const int h_n = static_cast<int>(hist_.size());
        const int u_n = static_cast<int>(ci_user_toks_.size());
        if (h_n < 1 || u_n < 2 || max_k <= 0 || max_branches <= 0) return;

        const int cap_k = std::min(max_k, 6);
        const int32_t t_cur = hist_[static_cast<size_t>(h_n - 1)];
        const std::string piece_cur = tokenizer.decode_token(t_cur, true);
        const uint64_t k_cur = fnv1a64_non_zero(trim_leading_ws_lower(piece_cur));
        if (k_cur == 0ULL) return;
        const std::string alnum_cur = strip_punct_lower(piece_cur);
        const bool cnt_cur = (alnum_cur.size() >= 3 && !is_common_prompt_stopword(alnum_cur));

        uint64_t k_prev = 0ULL;
        bool cnt_prev = false;
        if (h_n >= 2) {
            const int32_t t_prev = hist_[static_cast<size_t>(h_n - 2)];
            const std::string piece_prev = tokenizer.decode_token(t_prev, true);
            k_prev = fnv1a64_non_zero(trim_leading_ws_lower(piece_prev));
            const std::string alnum_prev = strip_punct_lower(piece_prev);
            cnt_prev = (alnum_prev.size() >= 3 && !is_common_prompt_stopword(alnum_prev));
        }

        struct CiHit {
            float score = 0.0f;
            int order = 0;
            int pos = -1;
        };
        std::vector<CiHit> hits;
        hits.reserve(16);

        if (k_prev != 0ULL && (cnt_cur || cnt_prev)) {
            auto it2 = ci_idx2_.find(ci_pair_key(k_prev, k_cur));
            if (it2 != ci_idx2_.end()) {
                for (int p : it2->second) {
                    if (p < 1 || p + 1 >= u_n) continue;
                    if (ci_user_keys_[static_cast<size_t>(p - 1)] != k_prev ||
                        ci_user_keys_[static_cast<size_t>(p)] != k_cur) {
                        continue;
                    }
                    const int avail = std::min(cap_k, u_n - (p + 1));
                    const float sc = 200.0f + 0.5f * static_cast<float>(avail) -
                                     0.01f * static_cast<float>(p);
                    hits.push_back({sc, 2, p});
                }
            }
        }
        if (cnt_cur) {
            auto it1 = ci_idx1_.find(k_cur);
            if (it1 != ci_idx1_.end()) {
                for (int p : it1->second) {
                    if (p < 0 || p + 1 >= u_n) continue;
                    if (ci_user_keys_[static_cast<size_t>(p)] != k_cur) continue;
                    bool already = false;
                    for (const auto& h : hits) {
                        if (h.pos == p) { already = true; break; }
                    }
                    if (already) continue;
                    const int avail = std::min(cap_k, u_n - (p + 1));
                    const float sc = 100.0f + 0.5f * static_cast<float>(avail) -
                                     0.01f * static_cast<float>(p);
                    hits.push_back({sc, 1, p});
                }
            }
        }

        if (hits.empty()) return;
        std::sort(hits.begin(), hits.end(),
                  [](const CiHit& a, const CiHit& b) { return a.score > b.score; });

        for (const auto& h : hits) {
            if (static_cast<int>(out.size()) >= max_branches) break;
            const int avail = std::min(cap_k, u_n - (h.pos + 1));
            if (avail <= 0) continue;

            bool dup = false;
            for (const auto& existing : out) {
                const int cmp_len = std::min(static_cast<int>(existing.tokens.size()), avail);
                if (cmp_len == avail) {
                    bool same = true;
                    for (int j = 0; j < cmp_len; ++j) {
                        if (existing.tokens[static_cast<size_t>(j)] !=
                            ci_user_toks_[static_cast<size_t>(h.pos + 1 + j)]) {
                            same = false;
                            break;
                        }
                    }
                    if (same) { dup = true; break; }
                }
            }
            if (dup) continue;

            SuffixBranch br;
            br.match_len = h.order;
            br.match_end = -1;
            br.from_prompt = true;
            br.tokens.reserve(static_cast<size_t>(avail));
            for (int j = 0; j < avail; ++j) {
                br.tokens.push_back(ci_user_toks_[static_cast<size_t>(h.pos + 1 + j)]);
            }
            out.push_back(std::move(br));
        }
    }

    void collect_prompt_ci_branches(int max_k, int max_branches, std::vector<SuffixBranch>& out) const {
        if (ci_tok_ == nullptr) {
            out.clear();
            return;
        }
        collect_prompt_ci_branches(max_k, max_branches, *ci_tok_, out);
    }

    void push(int32_t tok) {
        // Index the previous tip before appending `tok` so every indexed position has >= 1 continuation token
        const int prev = static_cast<int>(hist_.size()) - 1;
        const bool in_prompt = (prev < prompt_len_);
        if (prev >= 1) idx2_[hash_span(prev - 1, 2)].add(prev, in_prompt);
        if (prev >= 2) idx3_[hash_span(prev - 2, 3)].add(prev, in_prompt);
        if (prev >= 3) idx4_[hash_span(prev - 3, 4)].add(prev, in_prompt);
        if (prev >= 5) idx6_[hash_span(prev - 5, 6)].add(prev, in_prompt);
        if (prev >= 7) idx8_[hash_span(prev - 7, 8)].add(prev, in_prompt);
        hist_.push_back(tok);
    }

    void notify_accepted_match(int match_end, int n_accepted) {
        if (match_end >= 0 && match_end < prompt_len_ && n_accepted >= 2) {
            prompt_cursor_ = std::min(prompt_len_, match_end + n_accepted);
        }
    }

    // Collect up to `max_branches` distinct continuation branches across 8/6/4/3/2-gram matches
    void collect_branches(int max_k, int max_branches, std::vector<SuffixBranch>& out) const {
        out.clear();
        const int n = static_cast<int>(hist_.size());
        if (n < 2 || max_k <= 0 || max_branches <= 0) return;

        struct RawHit {
            float score = 0.0f;
            int order = 0;
            int pos = -1;
        };
        std::vector<RawHit> hits;
        hits.reserve(32);

        auto probe_order = [&](int order, const std::unordered_map<uint64_t, PosRing>& map) {
            if (n < order) return;
            auto it = map.find(hash_span(n - order, order));
            if (it == map.end()) return;
            const PosRing& ring = it->second;
            int cands[PosRing::kMaxTotal];
            const int nc = ring.gather(cands);
            for (int ci = 0; ci < nc; ++ci) {
                const int p = cands[ci];
                if (p - order + 1 < 0 || p + 1 >= n) continue;
                bool eq = true;
                for (int k = 0; k < order; ++k) {
                    if (hist_[static_cast<size_t>(p - order + 1 + k)] !=
                        hist_[static_cast<size_t>(n - order + k)]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq) continue;

                // Score by match order first, then favor:
                // (a) recent generated-stream schema repetitions, and
                // (b) forward prompt cursor progression (unconsumed prompt entities/code blocks)!
                float sc = static_cast<float>(order) * 100.0f;
                if (p >= prompt_len_) {
                    // Recent generated stream match (captures JSON/code structure templates)
                    sc += 35.0f - 0.02f * static_cast<float>(n - p);
                } else {
                    const int delta = p - prompt_cursor_;
                    if (delta >= -4 && delta <= 96) {
                        sc += 42.0f - 0.15f * static_cast<float>(std::max(0, delta));
                    } else if (delta > 96) {
                        sc += 22.0f - 0.01f * static_cast<float>(delta);
                    } else {
                        sc += 10.0f;
                    }
                }
                // Bonus for longer available continuation
                const int avail = std::min(max_k, n - (p + 1));
                sc += 0.25f * static_cast<float>(std::min(avail, 16));
                hits.push_back({sc, order, p});
            }
        };

        probe_order(8, idx8_);
        probe_order(6, idx6_);
        probe_order(4, idx4_);
        probe_order(3, idx3_);
        probe_order(2, idx2_);

        if (hits.empty()) return;
        std::sort(hits.begin(), hits.end(),
                  [](const RawHit& a, const RawHit& b) { return a.score > b.score; });

        for (const auto& h : hits) {
            if (static_cast<int>(out.size()) >= max_branches) break;
            const int avail = std::min(max_k, n - (h.pos + 1));
            if (avail <= 0) continue;

            // Deduplicate only when up to 20 continuation tokens are identical (SpecTrie shares common prefixes for free!)
            const int cmp_len = std::min(avail, 20);
            bool dup = false;
            for (const auto& existing : out) {
                const int ecmp = std::min(static_cast<int>(existing.tokens.size()), cmp_len);
                if (ecmp == cmp_len) {
                    bool same = true;
                    for (int k = 0; k < cmp_len; ++k) {
                        if (existing.tokens[static_cast<size_t>(k)] !=
                            hist_[static_cast<size_t>(h.pos + 1 + k)]) {
                            same = false;
                            break;
                        }
                    }
                    if (same) { dup = true; break; }
                }
            }
            if (dup) continue;

            SuffixBranch br;
            br.match_len = h.order;
            br.match_end = h.pos;
            br.from_prompt = (h.pos < prompt_len_);
            br.tokens.reserve(static_cast<size_t>(avail));
            for (int i = 0; i < avail; ++i) {
                br.tokens.push_back(hist_[static_cast<size_t>(h.pos + 1 + i)]);
            }
            out.push_back(std::move(br));
        }
    }

    // Legacy single-chain helper (for non-greedy fallback)
    int draft(int max_k, std::vector<int32_t>& out) const {
        out.clear();
        std::vector<SuffixBranch> brs;
        collect_branches(max_k, 1, brs);
        if (brs.empty() || brs[0].match_len < 3) return 0;
        out = std::move(brs[0].tokens);
        return static_cast<int>(out.size());
    }

    // Online 2D Jacobi / Lookahead N-Gram Pool (0.002 ms CPU):
    // Records target-verified (context -> target_preds[u]) chains across ALL verified & rejected SpecTrie nodes
    // BEFORE accepted tokens are appended to `hist_` (so `hist_.back() == toks[0]`).
    void record_verified_trie(const int32_t* toks,
                              const int32_t* parent,
                              const int32_t* preds,
                              int active_nodes) {
        if (active_nodes <= 0 || la2_.empty()) return;
        const int h_n = static_cast<int>(hist_.size());
        const int lim = std::min(active_nodes, 32);

        for (int u = 0; u < lim; ++u) {
            int32_t chain[5]{};
            int clen = 0;
            int cur_u = u;
            while (clen < 5) {
                const int32_t p = preds[cur_u];
                if (p < 0) break;
                chain[clen++] = p;
                int next_u = -1;
                for (int c = cur_u + 1; c < lim; ++c) {
                    if (parent[c] == cur_u && toks[c] == p) {
                        next_u = c;
                        break;
                    }
                }
                if (next_u < 0) break;
                cur_u = next_u;
            }
            if (clen <= 0) continue;

            const int32_t t0 = toks[u];
            int32_t prev1 = -1;
            int32_t prev2 = -1;
            if (u == 0) {
                if (h_n >= 2) prev1 = hist_[static_cast<size_t>(h_n - 2)];
                if (h_n >= 3) prev2 = hist_[static_cast<size_t>(h_n - 3)];
            } else {
                const int p1 = parent[u];
                if (p1 >= 0 && p1 < u) {
                    prev1 = toks[p1];
                    if (p1 == 0) {
                        if (h_n >= 2) prev2 = hist_[static_cast<size_t>(h_n - 2)];
                    } else if (parent[p1] >= 0 && parent[p1] < p1) {
                        prev2 = toks[parent[p1]];
                    }
                }
            }

            insert_la(la1_, kLa1Sets, la_key1(t0), 1, chain, clen);
            if (prev1 >= 0) {
                insert_la(la2_, kLa2Sets, la_key2(prev1, t0), 2, chain, clen);
            }
            if (prev2 >= 0 && prev1 >= 0) {
                insert_la(la3_, kLa3Sets, la_key3(prev2, prev1, t0), 3, chain, clen);
            }
        }
    }

    // Collect chained Online Lookahead N-Gram continuations from the current history tip
    void collect_lookahead_branches(int max_k, int max_branches, std::vector<SuffixBranch>& out) const {
        out.clear();
        const int n = static_cast<int>(hist_.size());
        if (n < 1 || max_k <= 0 || max_branches <= 0 || la2_.empty()) return;

        const int cap_k = std::min(max_k, 8);
        const int32_t t0 = hist_[static_cast<size_t>(n - 1)];
        const int32_t prev1 = (n >= 2) ? hist_[static_cast<size_t>(n - 2)] : -1;
        const int32_t prev2 = (n >= 3) ? hist_[static_cast<size_t>(n - 3)] : -1;

        auto try_seed_entry = [&](const LookaheadEntry& e) {
            if (e.key == 0 || e.len == 0 || static_cast<int>(out.size()) >= max_branches) return;
            std::vector<int32_t> seq;
            seq.reserve(static_cast<size_t>(cap_k));
            for (int i = 0; i < static_cast<int>(e.len) && static_cast<int>(seq.size()) < cap_k; ++i) {
                seq.push_back(e.toks[i]);
            }

            int32_t c_p2 = prev1;
            int32_t c_p1 = t0;
            for (size_t i = 0; i < seq.size(); ++i) {
                if (i + 1 < seq.size()) {
                    c_p2 = c_p1;
                    c_p1 = seq[i];
                }
            }
            int32_t c_cur = seq.back();

            // Greedily chain multi-node Jacobi predictions up to `cap_k` tokens with cycle guard
            while (static_cast<int>(seq.size()) < cap_k) {
                const LookaheadEntry* next_e = nullptr;
                if (c_p2 >= 0 && c_p1 >= 0) {
                    next_e = find_best_la(la3_, kLa3Sets, la_key3(c_p2, c_p1, c_cur));
                }
                if (!next_e && c_p1 >= 0) {
                    next_e = find_best_la(la2_, kLa2Sets, la_key2(c_p1, c_cur));
                }
                if (!next_e) {
                    const LookaheadEntry* u_e = find_best_la(la1_, kLa1Sets, la_key1(c_cur));
                    if (u_e && (u_e->len >= 2 || u_e->hits >= 2)) next_e = u_e;
                }
                if (!next_e || next_e->len == 0) break;

                const int32_t cand = next_e->toks[0];
                if (cand == c_cur) break;
                if (seq.size() >= 3 &&
                    seq[seq.size() - 2] == cand &&
                    seq[seq.size() - 3] == c_cur) {
                    break;
                }
                for (int i = 0; i < static_cast<int>(next_e->len) && static_cast<int>(seq.size()) < cap_k; ++i) {
                    c_p2 = c_p1;
                    c_p1 = c_cur;
                    c_cur = next_e->toks[i];
                    seq.push_back(c_cur);
                }
            }

            for (const auto& existing : out) {
                const size_t cmp = std::min(existing.tokens.size(), seq.size());
                bool same = (cmp == seq.size());
                for (size_t k = 0; same && k < cmp; ++k) {
                    if (existing.tokens[k] != seq[k]) same = false;
                }
                if (same) return;
            }

            SuffixBranch br;
            br.match_len = static_cast<int>(e.order);
            br.match_end = -2;
            br.from_prompt = false;
            br.tokens = std::move(seq);
            out.push_back(std::move(br));
        };

        if (prev2 >= 0 && prev1 >= 0) {
            const uint64_t k3 = la_key3(prev2, prev1, t0);
            const size_t base = (static_cast<size_t>(k3) & (kLa3Sets - 1)) * 2;
            if (la3_[base].key == k3) try_seed_entry(la3_[base]);
            if (la3_[base + 1].key == k3) try_seed_entry(la3_[base + 1]);
        }
        if (prev1 >= 0 && static_cast<int>(out.size()) < max_branches) {
            const uint64_t k2 = la_key2(prev1, t0);
            const size_t base = (static_cast<size_t>(k2) & (kLa2Sets - 1)) * 2;
            if (la2_[base].key == k2) try_seed_entry(la2_[base]);
            if (la2_[base + 1].key == k2) try_seed_entry(la2_[base + 1]);
        }
        if (static_cast<int>(out.size()) < max_branches) {
            const uint64_t k1 = la_key1(t0);
            const size_t base = (static_cast<size_t>(k1) & (kLa1Sets - 1)) * 2;
            if (la1_[base].key == k1 && (la1_[base].len >= 2 || la1_[base].hits >= 2)) {
                try_seed_entry(la1_[base]);
            }
            if (la1_[base + 1].key == k1 && (la1_[base + 1].len >= 2 || la1_[base + 1].hits >= 2)) {
                try_seed_entry(la1_[base + 1]);
            }
        }
    }

    // Fast O(1) 1..3 token continuation lookup for extending spine/sibling tips in SpecTrie
    int extend_token_lookahead(int32_t prev1, int32_t cur, int max_extra, int32_t* out_toks) const {
        if (max_extra <= 0 || la2_.empty()) return 0;
        const int lim = std::min(max_extra, 3);
        int cnt = 0;
        int32_t p1 = prev1;
        int32_t c0 = cur;
        while (cnt < lim) {
            const LookaheadEntry* e = (p1 >= 0) ? find_best_la(la2_, kLa2Sets, la_key2(p1, c0)) : nullptr;
            if (!e) {
                const LookaheadEntry* u = find_best_la(la1_, kLa1Sets, la_key1(c0));
                if (u && (u->len >= 2 || u->hits >= 2)) e = u;
            }
            if (!e || e->len == 0 || e->toks[0] == c0) break;
            for (int i = 0; i < static_cast<int>(e->len) && cnt < lim; ++i) {
                out_toks[cnt++] = e->toks[i];
                p1 = c0;
                c0 = e->toks[i];
            }
        }
        return cnt;
    }

private:
    struct PosRing {
        static constexpr int kMaxPrompt = 6;
        static constexpr int kMaxRecent = 6;
        static constexpr int kMaxTotal  = kMaxPrompt + kMaxRecent;

        int prompt_pos[kMaxPrompt]{-1, -1, -1, -1, -1, -1};
        int recent_pos[kMaxRecent]{-1, -1, -1, -1, -1, -1};
        uint8_t n_prompt = 0;
        uint8_t n_recent = 0;
        uint8_t recent_wr = 0;
        uint16_t total_seen = 0;

        void add(int pos, bool in_prompt) {
            if (total_seen < 65000) ++total_seen;
            if (in_prompt && n_prompt < kMaxPrompt) {
                prompt_pos[n_prompt++] = pos;
            }
            recent_pos[recent_wr] = pos;
            recent_wr = static_cast<uint8_t>((recent_wr + 1) % kMaxRecent);
            if (n_recent < kMaxRecent) ++n_recent;
        }

        int gather(int out_pos[kMaxTotal]) const {
            int cnt = 0;
            for (int i = 0; i < n_recent; ++i) {
                const int p = recent_pos[i];
                if (p >= 0) out_pos[cnt++] = p;
            }
            for (int i = 0; i < n_prompt; ++i) {
                const int p = prompt_pos[i];
                bool seen = false;
                for (int j = 0; j < cnt; ++j) {
                    if (out_pos[j] == p) { seen = true; break; }
                }
                if (!seen && p >= 0) out_pos[cnt++] = p;
            }
            return cnt;
        }
    };

    uint64_t hash_span(int start, int len) const {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < len; ++i) {
            h = (h ^ static_cast<uint32_t>(hist_[static_cast<size_t>(start + i)])) * 1099511628211ULL;
        }
        return h;
    }

    struct LookaheadEntry {
        uint64_t key = 0;
        int32_t  toks[5]{};
        uint8_t  len = 0;
        uint8_t  order = 0;
        uint16_t hits = 0;
    };

    static constexpr size_t kLa3Sets = 512;
    static constexpr size_t kLa2Sets = 512;
    static constexpr size_t kLa1Sets = 256;

    static uint64_t la_key1(int32_t a) {
        uint64_t h = (14695981039346656037ULL ^ static_cast<uint32_t>(a)) * 1099511628211ULL;
        return h ? h : 1ULL;
    }

    static uint64_t la_key2(int32_t a, int32_t b) {
        uint64_t h = (14695981039346656037ULL ^ static_cast<uint32_t>(a)) * 1099511628211ULL;
        h = (h ^ static_cast<uint32_t>(b)) * 1099511628211ULL;
        return h ? h : 1ULL;
    }

    static uint64_t la_key3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = (14695981039346656037ULL ^ static_cast<uint32_t>(a)) * 1099511628211ULL;
        h = (h ^ static_cast<uint32_t>(b)) * 1099511628211ULL;
        h = (h ^ static_cast<uint32_t>(c)) * 1099511628211ULL;
        return h ? h : 1ULL;
    }

    static void insert_la(std::vector<LookaheadEntry>& table,
                          size_t n_sets,
                          uint64_t key,
                          uint8_t order,
                          const int32_t* chain,
                          int clen) {
        const size_t base = (static_cast<size_t>(key) & (n_sets - 1)) * 2;
        const uint8_t ulen = static_cast<uint8_t>(std::min(clen, 5));
        for (size_t w = 0; w < 2; ++w) {
            LookaheadEntry& e = table[base + w];
            if (e.key == key) {
                if (e.hits < 65000) ++e.hits;
                if (e.toks[0] == chain[0]) {
                    if (ulen >= e.len) {
                        for (uint8_t i = 0; i < ulen; ++i) e.toks[i] = chain[i];
                        e.len = ulen;
                    }
                } else {
                    for (uint8_t i = 0; i < ulen; ++i) e.toks[i] = chain[i];
                    e.len = ulen;
                }
                e.order = order;
                return;
            }
        }
        size_t dst = base;
        if (table[base].key != 0) {
            if (table[base + 1].key == 0 ||
                table[base + 1].len < table[base].len ||
                (table[base + 1].len == table[base].len && table[base + 1].hits <= table[base].hits)) {
                dst = base + 1;
            }
        }
        LookaheadEntry& target = table[dst];
        target.key = key;
        target.len = ulen;
        target.order = order;
        target.hits = 1;
        for (uint8_t i = 0; i < ulen; ++i) target.toks[i] = chain[i];
    }

    static const LookaheadEntry* find_best_la(const std::vector<LookaheadEntry>& table,
                                              size_t n_sets,
                                              uint64_t key) {
        const size_t base = (static_cast<size_t>(key) & (n_sets - 1)) * 2;
        const LookaheadEntry* e0 = (table[base].key == key) ? &table[base] : nullptr;
        const LookaheadEntry* e1 = (table[base + 1].key == key) ? &table[base + 1] : nullptr;
        if (e0 && e1) {
            return (e1->len > e0->len || (e1->len == e0->len && e1->hits > e0->hits)) ? e1 : e0;
        }
        return e0 ? e0 : e1;
    }

    static uint64_t ci_pair_key(uint64_t a, uint64_t b) {
        uint64_t h = (a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2)));
        return (h != 0ULL) ? h : 1ULL;
    }

    std::vector<int32_t> hist_;
    int prompt_len_ = 0;
    int prompt_cursor_ = 0;
    std::unordered_map<uint64_t, PosRing> idx8_;
    std::unordered_map<uint64_t, PosRing> idx6_;
    std::unordered_map<uint64_t, PosRing> idx4_;
    std::unordered_map<uint64_t, PosRing> idx3_;
    std::unordered_map<uint64_t, PosRing> idx2_;
    std::vector<LookaheadEntry> la3_;
    std::vector<LookaheadEntry> la2_;
    std::vector<LookaheadEntry> la1_;
    const Tokenizer* ci_tok_ = nullptr;
    std::vector<int32_t> ci_user_toks_;
    std::vector<uint64_t> ci_user_keys_;
    std::vector<uint8_t> ci_user_content_;
    std::unordered_map<uint64_t, std::vector<int>> ci_idx2_;
    std::unordered_map<uint64_t, std::vector<int>> ci_idx1_;
};

// Prefix-merging speculative token trie (max 32 nodes, guaranteed topological par < child!)
struct SpecTrie {
    int32_t  toks[32]{};
    int32_t  parent[32]{};
    int32_t  depths[32]{};
    uint32_t masks[32]{};
    int32_t  branch_tag[32]{}; // >= 0: suffix branch index, -1: MTP node
    int      size = 0;
    int      max_depth = 0;

    void init(int32_t root_tok) {
        toks[0] = root_tok;
        parent[0] = -1;
        depths[0] = 0;
        masks[0] = 1u;
        branch_tag[0] = -1;
        size = 1;
        max_depth = 0;
    }

    int add_child(int par, int32_t tok, int limit, int tag = -1) {
        for (int i = par + 1; i < size; ++i) {
            if (parent[i] == par && toks[i] == tok) return i;
        }
        if (size >= limit || size >= 32) return -1;
        const int idx = size++;
        toks[idx] = tok;
        parent[idx] = par;
        depths[idx] = depths[par] + 1;
        masks[idx] = masks[par] | (1u << idx);
        branch_tag[idx] = tag;
        if (depths[idx] > max_depth) max_depth = depths[idx];
        return idx;
    }

    int add_chain(int start_par, const int32_t* chain, int len, int max_new_nodes, int limit, int tag = -1) {
        int par = start_par;
        int added = 0;
        for (int i = 0; i < len; ++i) {
            const int before = size;
            if (added >= max_new_nodes) {
                // Still walk existing shared prefix if already present without consuming new slots
                int existing = -1;
                for (int c = par + 1; c < size; ++c) {
                    if (parent[c] == par && toks[c] == chain[i]) { existing = c; break; }
                }
                if (existing < 0) break;
                par = existing;
                continue;
            }
            const int next = add_child(par, chain[i], limit, tag);
            if (next < 0) break;
            if (size > before) ++added;
            par = next;
        }
        return added;
    }

    void pad_to(int target_m, int32_t fallback_tok) {
        int attach = size - 1;
        int32_t filler = fallback_tok;
        while (size < target_m && size < 32) {
            int idx = add_child(attach, filler, target_m, -1);
            if (idx < 0 || idx < size - 1) {
                filler = (filler + 1) & 0x7FFF;
                continue;
            }
            attach = idx;
        }
    }
};

int query_muse_env_tree_m() {
    static const int env_tm = []() {
        int tm = 0;
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_MUSE_TREE_M") == 0 && v) {
            tm = std::atoi(v);
            std::free(v);
        }
#else
        if (const char* e = std::getenv("SONIC_MUSE_TREE_M")) tm = std::atoi(e);
#endif
        return (tm == 8 || tm == 12 || tm == 16 || tm == 24 || tm == 32) ? tm : 0;
    }();
    return env_tm;
}

int query_eagle_env_draft_k() {
    static const int env_dk = []() {
        int dk = 0; // 0 = unset (use adaptive EAGLE-3 SpecTrie spine depth)
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_EAGLE_DRAFT_K") == 0 && v) {
            const int parsed = std::atoi(v);
            if (parsed >= 1 && parsed <= 15) dk = parsed;
            std::free(v);
        }
#else
        if (const char* e = std::getenv("SONIC_EAGLE_DRAFT_K")) {
            const int parsed = std::atoi(e);
            if (parsed >= 1 && parsed <= 15) dk = parsed;
        }
#endif
        return dk;
    }();
    return env_dk;
}

// Measured RTX 4060 Muse-Glimmer target-verify step latencies (ms) for expected-tok/s adaptive M selection:
// Maximize E[tau(M)] / verify_ms(M), where E[tau(M)] = 1.0 + sum_{u=1..real_size(M)-1} P(u) (EAGLE-2 Theorem 1).
double muse_verify_cost_ms(int target_m) {
    switch (target_m) {
        case 8:  return 34.5;
        case 12: return 38.0;
        case 16: return 39.2;
        case 24: return 43.5;
        case 32: return 48.0;
        default: return 34.5 + 0.5875 * static_cast<double>(std::max(0, target_m - 8));
    }
}

// Wave-11 Optimal Probability-Guided Dynamic EAGLE-2/3 SpecTrie Builder (Pure-CPU Core):
// 1. Computes exact full-vocab conditional probabilities (p1, p2, p3, p4) at each spine step using
//    MuseEagleTreeOut::top1_prob (exact online LSE) + exp(-margin) ratios, with a calibrated
//    Boltzmann + tail-prior fallback when top1_prob is absent.
// 2. Scores every EAGLE spine node, top2/top3/top4 sibling, depth-1/depth-2 continuation (via exact
//    br_top1_prob or calibrated continuation prior), and hybrid 4-gram/prompt-CI/lookahead copy chain
//    by a valid convex-mixture cumulative path probability P(u) satisfying:
//      0 <= P(child) <= P(parent)  and  sum_{c in children(par)} P(c) <= P(par).
// 3. Evaluates E[tau(M)] / verify_ms(M) across lean candidate M in {8, 16} (or {8, 16, 24} when
//    SONIC_MUSE_AUTO_M24=1, or fixed env_tm when SONIC_MUSE_TREE_M > 0) to pick the optimal M.
// 4. Materializes the exact top-(M-1) highest-P(u) connected subtree into SpecTrie with:
//    - Contiguous selected EAGLE spine at slots 1..sel_spine_len (0-copy KV on spine hits!),
//    - Strict topological parent < child order, and
//    - Strict descending-probability child order at every node (top1 -> top2 -> top3 -> top4 -> copy)
//      for lossless multi-branch stochastic rejection sampling and greedy walks!
void build_eagle_spec_trie_from_draft(int32_t root_tok,
                                      const MuseEagleTreeOut& tree_out,
                                      const std::vector<SuffixBranch>& suf_branches,
                                      const std::vector<SuffixBranch>& prompt_ci_branches,
                                      const std::vector<SuffixBranch>& la_branches,
                                      int env_tm,
                                      int env_dk,
                                      bool auto_m24,
                                      SpecTrie& trie,
                                      int& out_target_m,
                                      int& out_real_size) {
    trie.init(root_tok);
    out_target_m = 0;
    out_real_size = 1;
    if (tree_out.top1.empty()) return;

    struct CandNode {
        int32_t tok = 0;
        int     parent = -1;
        int     depth = 0;
        double  prob = 1.0;
        int     branch_tag = -1; // >= 0 suffix branch index, -1 EAGLE, -2 lookahead, -3 prompt_ci
        bool    is_spine = false;
        int     spine_step = -1;
        int     rank = 99;       // 1=top1, 2=top2, 3=top3, 4=top4, 10=br_cont, 20=suffix, 30=prompt_ci, 40=la
    };

    static constexpr int kMaxCands = 112;
    CandNode cands[kMaxCands]{};
    int n_cands = 1;
    cands[0] = {root_tok, -1, 0, 1.0, -1, true, -1, 0};

    auto find_child = [&](int par, int32_t tok) -> int {
        for (int i = par + 1; i < n_cands; ++i) {
            if (cands[i].parent == par && cands[i].tok == tok) return i;
        }
        return -1;
    };

    auto add_eagle_node = [&](int par, int32_t tok, double path_prob,
                              bool is_spine, int spine_step, int rank) -> int {
        if (par < 0 || par >= n_cands || tok < 0) return -1;
        const double clamped_p = std::clamp(path_prob, 0.0, cands[par].prob);
        const int ex = find_child(par, tok);
        if (ex >= 0) {
            if (clamped_p > cands[ex].prob) cands[ex].prob = clamped_p;
            if (is_spine) {
                cands[ex].is_spine = true;
                if (cands[ex].spine_step < 0 || spine_step < cands[ex].spine_step) {
                    cands[ex].spine_step = spine_step;
                }
            }
            if (rank < cands[ex].rank) cands[ex].rank = rank;
            return ex;
        }
        if (n_cands >= kMaxCands) return -1;
        const int idx = n_cands++;
        cands[idx] = {tok, par, cands[par].depth + 1, clamped_p, -1, is_spine, spine_step, rank};
        return idx;
    };

    int k_spine = static_cast<int>(tree_out.top1.size());
    if (env_dk > 0) {
        k_spine = std::min(k_spine, env_dk);
    }
    k_spine = std::clamp(k_spine, 1, 15);

    int spine_cand[17];
    int sib2_cand[16];
    int sib3_cand[16];
    int sib4_cand[16];
    std::fill(std::begin(spine_cand), std::end(spine_cand), -1);
    std::fill(std::begin(sib2_cand), std::end(sib2_cand), -1);
    std::fill(std::begin(sib3_cand), std::end(sib3_cand), -1);
    std::fill(std::begin(sib4_cand), std::end(sib4_cand), -1);
    spine_cand[0] = 0;

    // 1. Populate EAGLE spine & top2/top3/top4 siblings with exact full-vocab probabilities
    for (int s = 0; s < k_spine; ++s) {
        const int par = spine_cand[s];
        if (par < 0) break;
        const double p_par = cands[par].prob;

        const int32_t t1 = tree_out.top1[static_cast<size_t>(s)];
        const int32_t raw_t2 = (s < static_cast<int>(tree_out.top2.size()))
                                   ? tree_out.top2[static_cast<size_t>(s)]
                                   : -1;
        const int32_t raw_t3 = (s < static_cast<int>(tree_out.top3.size()))
                                   ? tree_out.top3[static_cast<size_t>(s)]
                                   : -1;
        const int32_t raw_t4 = (s < static_cast<int>(tree_out.top4.size()))
                                   ? tree_out.top4[static_cast<size_t>(s)]
                                   : -1;
        const int32_t t2 = (raw_t2 >= 0 && raw_t2 != t1) ? raw_t2 : -1;
        const int32_t t3 = (raw_t3 >= 0 && raw_t3 != t1 && raw_t3 != t2) ? raw_t3 : -1;
        const int32_t t4 = (raw_t4 >= 0 && raw_t4 != t1 && raw_t4 != t2 && raw_t4 != t3) ? raw_t4 : -1;

        const double m12 = (s < static_cast<int>(tree_out.margin.size()) &&
                            std::isfinite(tree_out.margin[static_cast<size_t>(s)]))
                               ? std::max(0.0, static_cast<double>(tree_out.margin[static_cast<size_t>(s)]))
                               : 1e9;
        const double m13 = (s < static_cast<int>(tree_out.margin13.size()) &&
                            std::isfinite(tree_out.margin13[static_cast<size_t>(s)]))
                               ? std::max(m12, static_cast<double>(tree_out.margin13[static_cast<size_t>(s)]))
                               : 1e9;
        const double m14 = (s < static_cast<int>(tree_out.margin14.size()) &&
                            std::isfinite(tree_out.margin14[static_cast<size_t>(s)]))
                               ? std::max(m13, static_cast<double>(tree_out.margin14[static_cast<size_t>(s)]))
                               : 1e9;

        const double r1 = 1.0;
        const double r2 = (t2 >= 0 && m12 < 40.0) ? std::exp(-m12) : 0.0;
        const double r3 = (t3 >= 0 && m13 < 40.0) ? std::exp(-m13) : 0.0;
        const double r4 = (t4 >= 0 && m14 < 40.0) ? std::exp(-m14) : 0.0;

        double p1 = 0.0, p2 = 0.0, p3 = 0.0, p4 = 0.0;
        const bool has_exact_p1 = (s < static_cast<int>(tree_out.top1_prob.size()) &&
                                   std::isfinite(tree_out.top1_prob[static_cast<size_t>(s)]) &&
                                   tree_out.top1_prob[static_cast<size_t>(s)] > 1e-6f &&
                                   tree_out.top1_prob[static_cast<size_t>(s)] <= 1.0005f);
        if (has_exact_p1) {
            p1 = std::clamp(static_cast<double>(tree_out.top1_prob[static_cast<size_t>(s)]), 1e-6, 1.0);
            p2 = p1 * r2;
            p3 = p1 * r3;
            p4 = p1 * r4;
            const double psum = p1 + p2 + p3 + p4;
            if (psum > 1.0) {
                const double inv = 1.0 / psum;
                p1 *= inv;
                p2 *= inv;
                p3 *= inv;
                p4 *= inv;
            }
        } else {
            // Calibrated top-4 Boltzmann + geometric tail-mass fallback when top1_prob is not populated
            const double r_tail = (r4 > 0.0) ? (1.5 * r4)
                                             : ((r3 > 0.0) ? (1.5 * r3)
                                                           : ((r2 > 0.0) ? (1.0 * r2) : 0.05));
            const double z = r1 + r2 + r3 + r4 + r_tail;
            p1 = r1 / z;
            p2 = r2 / z;
            p3 = r3 / z;
            p4 = r4 / z;
        }

        spine_cand[s + 1] = add_eagle_node(par, t1, p_par * p1, true, s, 1);
        if (t2 >= 0 && p2 > 1e-5) {
            sib2_cand[s] = add_eagle_node(par, t2, p_par * p2, false, -1, 2);
        }
        if (t3 >= 0 && p3 > 1e-5) {
            sib3_cand[s] = add_eagle_node(par, t3, p_par * p3, false, -1, 3);
        }
        if (t4 >= 0 && p4 > 1e-5) {
            sib4_cand[s] = add_eagle_node(par, t4, p_par * p4, false, -1, 4);
        }
    }

    // 2. Populate EAGLE depth-1/depth-2 branch continuations using exact br_top1_prob (or calibrated fallback)
    const int nb_raw = std::min(tree_out.n_branches, 16);
    if (nb_raw > 0 && tree_out.branch_depth > 0 && !tree_out.br_toks.empty()) {
        for (int b = 0; b < nb_raw; ++b) {
            const int stp = (b < static_cast<int>(tree_out.br_step.size()))
                                ? tree_out.br_step[static_cast<size_t>(b)]
                                : -1;
            const int rnk = (b < static_cast<int>(tree_out.br_rank.size()))
                                ? tree_out.br_rank[static_cast<size_t>(b)]
                                : 2;
            if (stp < 0 || stp >= k_spine) continue;
            int par = (rnk == 4) ? sib4_cand[stp]
                                 : ((rnk == 3) ? sib3_cand[stp] : sib2_cand[stp]);
            if (par < 0) continue;

            for (int sub = 0; sub < tree_out.branch_depth; ++sub) {
                const size_t idx = static_cast<size_t>(sub * tree_out.n_branches + b);
                if (idx >= tree_out.br_toks.size()) break;
                const int32_t ctok = tree_out.br_toks[idx];
                if (ctok < 0) break;

                double p_cond = (sub == 0) ? 0.55 : 0.45;
                if (idx < tree_out.br_top1_prob.size() &&
                    std::isfinite(tree_out.br_top1_prob[idx]) &&
                    tree_out.br_top1_prob[idx] > 1e-6f &&
                    tree_out.br_top1_prob[idx] <= 1.0005f) {
                    p_cond = std::clamp(static_cast<double>(tree_out.br_top1_prob[idx]), 1e-6, 1.0);
                }
                par = add_eagle_node(par, ctok, cands[par].prob * p_cond, false, -1, 10 + sub);
                if (par < 0) break;
            }
        }
    }

    // 3. Convex mixture blending of hybrid copy sources (4-gram/3-gram suffix, CI prompt-copy, 2D lookahead):
    //    P_mix = (1 - alpha_total) * P_eagle + alpha_suf * P_suf + alpha_ci * P_ci + alpha_la * P_la.
    //    Convexity preserves exact simplex validity sum_{children} P(c) <= P(par) and P(child) <= P(par)!
    double alpha_suf = 0.0;
    if (!suf_branches.empty() && !suf_branches[0].tokens.empty()) {
        const auto& b0 = suf_branches[0];
        if (b0.match_len >= 4 && b0.tokens.size() >= 3) {
            alpha_suf = b0.from_prompt ? 0.35 : 0.45;
        } else if (b0.match_len == 3 && b0.tokens.size() >= 3) {
            alpha_suf = b0.from_prompt ? 0.16 : 0.25;
        } else if (b0.match_len == 2 && b0.tokens.size() >= 2) {
            alpha_suf = 0.08;
        }
    }
    double alpha_ci = 0.0;
    if (!prompt_ci_branches.empty() && !prompt_ci_branches[0].tokens.empty()) {
        alpha_ci = (prompt_ci_branches[0].match_len >= 2) ? 0.22 : 0.14;
    }
    double alpha_la = 0.0;
    if (!la_branches.empty() && !la_branches[0].tokens.empty()) {
        alpha_la = (la_branches[0].match_len >= 3) ? 0.10 : 0.06;
    }

    double alpha_total = alpha_suf + alpha_ci + alpha_la;
    if (alpha_total > 0.50) {
        const double sc = 0.50 / alpha_total;
        alpha_suf *= sc;
        alpha_ci  *= sc;
        alpha_la  *= sc;
        alpha_total = 0.50;
    }

    if (alpha_total > 0.0) {
        const double eagle_w = 1.0 - alpha_total;
        for (int i = 1; i < n_cands; ++i) {
            cands[i].prob *= eagle_w;
        }

        auto add_copy_chain = [&](const SuffixBranch& br,
                                  double root_weight,
                                  double p0,
                                  double p_step,
                                  int max_depth_add,
                                  int tag,
                                  int rank) {
            if (root_weight <= 1e-6 || br.tokens.empty()) return;
            int par = 0;
            double mass = root_weight * p0;
            const int lim = std::min<int>(static_cast<int>(br.tokens.size()), max_depth_add);
            for (int k = 0; k < lim; ++k) {
                const int32_t tok = br.tokens[static_cast<size_t>(k)];
                if (tok < 0) break;
                int u = find_child(par, tok);
                if (u >= 0) {
                    cands[u].prob = std::min(cands[par].prob, cands[u].prob + mass);
                    if (cands[u].branch_tag < 0 && tag >= 0) {
                        cands[u].branch_tag = tag;
                    }
                } else {
                    if (n_cands >= kMaxCands) break;
                    u = n_cands++;
                    cands[u] = {tok, par, cands[par].depth + 1,
                                std::min(cands[par].prob, mass), tag, false, -1, rank};
                }
                par = u;
                mass *= p_step;
                if (mass < 1e-4) break;
            }
        };

        auto blend_branch_list = [&](const std::vector<SuffixBranch>& list,
                                     double alpha_src,
                                     bool is_suffix,
                                     int base_tag,
                                     int rank,
                                     int max_depth_add) {
            if (alpha_src <= 0.0 || list.empty()) return;
            static constexpr double kRelW[4] = {0.72, 0.16, 0.08, 0.04};
            const int nb = std::min<int>(static_cast<int>(list.size()), 4);
            double wsum = 0.0;
            for (int bi = 0; bi < nb; ++bi) wsum += kRelW[bi];
            for (int bi = 0; bi < nb; ++bi) {
                const auto& br = list[static_cast<size_t>(bi)];
                const double rw = alpha_src * (kRelW[bi] / wsum);
                double p0 = 0.65;
                double ps = 0.60;
                if (is_suffix) {
                    if (br.match_len >= 4)      { p0 = 0.85; ps = 0.86; }
                    else if (br.match_len == 3) { p0 = 0.72; ps = 0.72; }
                    else                        { p0 = 0.55; ps = 0.55; }
                } else if (base_tag == -3) {
                    if (br.match_len >= 2) { p0 = 0.78; ps = 0.68; }
                    else                   { p0 = 0.65; ps = 0.55; }
                } else {
                    p0 = (br.match_len >= 3) ? 0.65 : 0.50;
                    ps = 0.50;
                }
                add_copy_chain(br, rw, p0, ps, max_depth_add, is_suffix ? bi : base_tag, rank);
            }
        };

        blend_branch_list(suf_branches,       alpha_suf, true,   0, 20, 12);
        blend_branch_list(prompt_ci_branches, alpha_ci,  false, -3, 30, 6);
        blend_branch_list(la_branches,        alpha_la,  false, -2, 40, 6);
    }

    // Defensive parent-monotonicity pass: guarantee P(u) <= P(parent(u)) strictly (handles FP rounding)
    for (int i = 1; i < n_cands; ++i) {
        const int par = cands[i].parent;
        if (par >= 0 && cands[i].prob > cands[par].prob) {
            cands[i].prob = cands[par].prob;
        }
    }

    // 4. Sort non-root candidates globally by descending P(u) (tie-break: ascending depth -> rank -> idx).
    //    Because P(child) <= P(parent) on every edge and ascending depth breaks ties, any prefix [0..K-1]
    //    is PROVABLY a connected rooted subtree maximizing E[tau] = 1 + sum P(u) (EAGLE-2 Theorem 1)!
    int order[kMaxCands];
    int n_ord = 0;
    for (int i = 1; i < n_cands; ++i) {
        order[n_ord++] = i;
    }
    std::sort(order, order + n_ord, [&](int a, int b) {
        if (cands[a].prob != cands[b].prob) return cands[a].prob > cands[b].prob;
        if (cands[a].depth != cands[b].depth) return cands[a].depth < cands[b].depth;
        if (cands[a].rank != cands[b].rank) return cands[a].rank < cands[b].rank;
        return a < b;
    });

    // 5. Expected-tok/s Adaptive M Selection: pick M maximizing E[tau(M)] / verify_ms(M)
    int cand_ms[3]{};
    int n_cand_ms = 0;
    if (env_tm > 0) {
        cand_ms[n_cand_ms++] = env_tm;
    } else {
        cand_ms[n_cand_ms++] = 8;
        cand_ms[n_cand_ms++] = 16;
        if (auto_m24) cand_ms[n_cand_ms++] = 24;
    }

    int target_m = cand_ms[0];
    double best_tps = -1.0;
    for (int mi = 0; mi < n_cand_ms; ++mi) {
        const int m = cand_ms[mi];
        const int take = std::min(m - 1, n_ord);
        double e_tau = 1.0;
        for (int k = 0; k < take; ++k) {
            e_tau += cands[order[k]].prob;
        }
        const double tps = e_tau / muse_verify_cost_ms(m);
        if (tps > best_tps) {
            best_tps = tps;
            target_m = m;
        }
    }

    // 6. Mark winning top-(target_m - 1) nodes (guaranteed connected rooted subtree!)
    bool selected[kMaxCands]{};
    selected[0] = true;
    const int n_take = std::min(target_m - 1, n_ord);
    for (int k = 0; k < n_take; ++k) {
        selected[order[k]] = true;
    }
    for (int i = n_cands - 1; i >= 1; --i) {
        if (selected[i] && cands[i].parent >= 0 && !selected[cands[i].parent]) {
            selected[i] = false;
        }
    }

    // 7. Materialize into SpecTrie:
    //    (a) Add contiguous selected EAGLE spine nodes FIRST at slots 1..sel_spine_len (0-copy KV on spine hits!),
    //    (b) Add all remaining selected nodes sorted by (depth ASC, prob DESC, rank ASC) so:
    //        - parent < child holds strictly everywhere, AND
    //        - every parent's children appear in descending probability order (top1 -> top2 -> top3 -> top4 -> copy)!
    int cand_to_trie[kMaxCands];
    std::fill(std::begin(cand_to_trie), std::end(cand_to_trie), -1);
    cand_to_trie[0] = 0;

    bool placed[kMaxCands]{};
    placed[0] = true;
    int sel_spine_len = 0;
    for (int s = 0; s < k_spine; ++s) {
        const int ci = spine_cand[s + 1];
        if (ci < 0 || !selected[ci]) break;
        const int par_t = cand_to_trie[cands[ci].parent];
        if (par_t < 0 || trie.size >= target_m) break;
        const int ti = trie.add_child(par_t, cands[ci].tok, target_m, cands[ci].branch_tag);
        if (ti < 0) break;
        cand_to_trie[ci] = ti;
        placed[ci] = true;
        sel_spine_len = s + 1;
    }

    int rem_sel[kMaxCands];
    int n_rem_sel = 0;
    for (int i = 1; i < n_cands; ++i) {
        if (selected[i] && !placed[i]) {
            rem_sel[n_rem_sel++] = i;
        }
    }
    std::sort(rem_sel, rem_sel + n_rem_sel, [&](int a, int b) {
        if (cands[a].depth != cands[b].depth) return cands[a].depth < cands[b].depth;
        if (cands[a].prob != cands[b].prob) return cands[a].prob > cands[b].prob;
        if (cands[a].rank != cands[b].rank) return cands[a].rank < cands[b].rank;
        return a < b;
    });

    for (int r = 0; r < n_rem_sel && trie.size < target_m; ++r) {
        const int ci = rem_sel[r];
        const int par_t = cand_to_trie[cands[ci].parent];
        if (par_t < 0) continue;
        const int ti = trie.add_child(par_t, cands[ci].tok, target_m, cands[ci].branch_tag);
        if (ti >= 0) {
            cand_to_trie[ci] = ti;
            placed[ci] = true;
        }
    }

    out_real_size = trie.size;
    const int32_t fallback_tok =
        (sel_spine_len > 0) ? tree_out.top1[static_cast<size_t>(sel_spine_len - 1)] : tree_out.top1[0];
    trie.pad_to(target_m, fallback_tok);
    out_target_m = target_m;
}

// Wave-11 Optimal Probability-Guided Dynamic EAGLE-2/3 SpecTrie Builder
void build_eagle_spec_trie(SonicMuseEagle& eagle,
                           InferenceModel& target,
                           const float* d_h_low_last,
                           const float* d_h_mid_last,
                           const float* d_h_high_last,
                           int32_t root_tok,
                           int eagle_kv_pos,
                           cudaStream_t stream,
                           const SuffixLookupDrafter& suffix,
                           bool use_hybrid,
                           int last_suffix_streak,
                           SpecTrie& trie,
                           std::vector<SuffixBranch>& suf_branches,
                           int& out_target_m,
                           int& out_real_size) {
    trie.init(root_tok);
    suf_branches.clear();
    out_target_m = 0;
    out_real_size = 1;

    const int env_tm = query_muse_env_tree_m();
    const int env_dk = query_eagle_env_draft_k();
    const bool auto_m24 = query_muse_auto_m24();
    const int max_cand_m = (env_tm > 0) ? env_tm : (auto_m24 ? 24 : 16);

    std::vector<SuffixBranch> prompt_ci_branches;
    std::vector<SuffixBranch> la_branches;
    if (use_hybrid) {
        suffix.collect_branches(max_cand_m - 1, 4, suf_branches);
        suffix.collect_prompt_ci_branches(6, 2, prompt_ci_branches);
        suffix.collect_lookahead_branches(10, 3, la_branches);
    }

    const bool has_4gram_suffix = !suf_branches.empty() &&
                                  suf_branches[0].match_len >= 4 &&
                                  suf_branches[0].tokens.size() >= 3;
    const bool has_verbatim_suffix = has_4gram_suffix &&
                                     (suf_branches[0].match_len >= 6 || last_suffix_streak >= 4) &&
                                     suf_branches[0].tokens.size() >= 10;

    if (has_verbatim_suffix) {
        const int target_m = max_cand_m;
        const auto& b0 = suf_branches[0];
        trie.add_chain(0, b0.tokens.data(), static_cast<int>(b0.tokens.size()),
                       std::max(4, target_m - 5), target_m, 0);
        for (size_t bi = 1; bi < suf_branches.size() && trie.size < target_m - 3; ++bi) {
            const auto& sb = suf_branches[bi];
            trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                           2, target_m, static_cast<int>(bi));
        }
        if (trie.size < target_m && d_h_high_last != nullptr && eagle_kv_pos >= 0) {
            MuseEagleTreeOut tree_out;
            const int tail_k = std::clamp(target_m - trie.size, 1, 5);
            if (eagle.draft_tree(target, d_h_low_last, d_h_mid_last, d_h_high_last,
                                 root_tok, eagle_kv_pos, tail_k, 2, 1, stream, tree_out) &&
                !tree_out.top1.empty()) {
                trie.add_chain(0, tree_out.top1.data(), static_cast<int>(tree_out.top1.size()),
                               target_m - trie.size, target_m, -1);
            }
        }
        out_real_size = trie.size;
        trie.pad_to(target_m, b0.tokens.back());
        out_target_m = target_m;
        return;
    }

    if (d_h_high_last == nullptr || eagle_kv_pos < 0) return;

    // Draft schedule sized to supply full probability frontier for M=8 / M=16 (or M=24):
    //   M=8: (7, 2, 1) | M=12: (7, 3, 1) | M=16/auto: (7, 4, 2) | M>=24 or auto_m24: (8, 6, 2)
    int req_spine = 7;
    int req_br    = 4;
    int req_depth = 2;
    if (env_tm == 8) {
        req_spine = 7;
        req_br    = 2;
        req_depth = 1;
    } else if (env_tm == 12) {
        req_spine = 7;
        req_br    = 3;
        req_depth = 1;
    } else if (env_tm >= 24 || (env_tm == 0 && auto_m24)) {
        req_spine = 8;
        req_br    = 6;
        req_depth = 2;
    }
    if (env_dk > 0) {
        req_spine = std::clamp(env_dk, 1, max_cand_m - 1);
    }

    MuseEagleTreeOut tree_out;
    Status dst = eagle.draft_tree(target, d_h_low_last, d_h_mid_last, d_h_high_last,
                                  root_tok, eagle_kv_pos,
                                  req_spine, req_br, req_depth, stream, tree_out);
    if (!dst || tree_out.top1.empty()) return;

    build_eagle_spec_trie_from_draft(root_tok, tree_out,
                                     suf_branches, prompt_ci_branches, la_branches,
                                     env_tm, env_dk, auto_m24,
                                     trie, out_target_m, out_real_size);
}

// Stage and commit (n_accepted + 1) multi-layer target hidden-state triples (h_low, h_mid, h_high) into SonicMuseEagle KV cache
Status commit_eagle_verify_step(SonicMuseEagle& eagle,
                                InferenceModel& target,
                                EngineAuxState& aux,
                                int d_model,
                                int old_cur_pos,
                                int32_t old_root_tok,
                                const float* d_verify_h_low,
                                const float* d_verify_h_mid,
                                const float* d_verify_h_high,
                                const int* accepted_nodes,
                                const int32_t* accepted_toks,
                                int n_accepted,
                                cudaStream_t stream) {
    if (!eagle.is_loaded() || d_verify_h_high == nullptr || old_cur_pos < 1) {
        return Status::Ok();
    }
    aux.ensure_eagle_buffers(d_model);
    const float* eff_low = (d_verify_h_low != nullptr) ? d_verify_h_low : d_verify_h_high;
    const float* eff_mid = (d_verify_h_mid != nullptr) ? d_verify_h_mid : d_verify_h_high;

    // Fast 0-accept path: commit directly from d_eagle_h_*_last before refreshing row 0 (eliminates 3x 26 KiB D2D stage copies!)
    if (n_accepted <= 0) {
        Status st = eagle.advance_kv(target,
                                     aux.d_eagle_h_low_last.as<float>(),
                                     aux.d_eagle_h_mid_last.as<float>(),
                                     aux.d_eagle_h_high_last.as<float>(),
                                     &old_root_tok, 1, old_cur_pos - 1, stream);
        if (!st) return st;
        aux.save_eagle_last_row(eff_low, eff_mid, d_verify_h_high, 0, d_model, stream);
        return Status::Ok();
    }

    const size_t row_bytes = static_cast<size_t>(d_model) * sizeof(float);
    float* d_stage_low  = aux.d_eagle_stage_low.as<float>();
    float* d_stage_mid  = aux.d_eagle_stage_mid.as<float>();
    float* d_stage_high = aux.d_eagle_stage_high.as<float>();

    int32_t commit_toks[33]{};
    commit_toks[0] = old_root_tok;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage_low, aux.d_eagle_h_low_last.data(), row_bytes,
                                     cudaMemcpyDeviceToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage_mid, aux.d_eagle_h_mid_last.data(), row_bytes,
                                     cudaMemcpyDeviceToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage_high, aux.d_eagle_h_high_last.data(), row_bytes,
                                     cudaMemcpyDeviceToDevice, stream));

    for (int i = 0; i < n_accepted; ++i) {
        const int src_node = (i == 0) ? 0 : accepted_nodes[i - 1];
        const size_t dst_off = static_cast<size_t>(i + 1) * static_cast<size_t>(d_model);
        const size_t src_off = static_cast<size_t>(src_node) * static_cast<size_t>(d_model);
        commit_toks[i + 1] = accepted_toks[i];
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage_low + dst_off, eff_low + src_off,
                                         row_bytes, cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage_mid + dst_off, eff_mid + src_off,
                                         row_bytes, cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage_high + dst_off, d_verify_h_high + src_off,
                                         row_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    const int last_node = (n_accepted > 0) ? accepted_nodes[n_accepted - 1] : 0;
    aux.save_eagle_last_row(eff_low, eff_mid, d_verify_h_high, last_node, d_model, stream);

    return eagle.advance_kv(target, d_stage_low, d_stage_mid, d_stage_high,
                            commit_toks, n_accepted + 1, old_cur_pos - 1, stream);
}

// Lossless Multi-Branch Stochastic EAGLE-2/3 SpecTrie Verifier (100% exact target distribution p_u):
// Walks `trie` from root u = 0, applying repeat/frequency/presence penalties, top_k, temperature,
// min_p, and top_p identically to `sample_token`, then executes sequential deterministic-proposal
// SpecInfer / EAGLE-2 multi-child rejection sampling across u's children (spine-first, then top-2 sibling).
template <typename EmitFn>
void verify_stochastic_tree_cpu(float* h_tree_logits,
                                int target_m,
                                int trie_real_size,
                                int V_verify,
                                const SpecTrie& trie,
                                const SamplingParams& params,
                                bool use_hot_verify,
                                const int32_t* h_hot_ids,
                                int n_hot,
                                int vocab_size,
                                EngineAuxState& aux,
                                const std::vector<int32_t>& recent,
                                uint64_t& rng_state,
                                EmitFn&& emit_tok_fn,
                                int* out_accepted_nodes,
                                int32_t* out_accepted_toks,
                                int& out_n_accepted,
                                int& out_last_node,
                                int& out_matched_suf_branch,
                                int& out_n_suf_accepted,
                                int32_t& out_bonus_tok,
                                bool& inout_keep_going,
                                int start_u = 0) {
    if (start_u <= 0) {
        out_n_accepted = 0;
        out_last_node = 0;
        out_matched_suf_branch = -1;
        out_n_suf_accepted = 0;
    }
    out_bonus_tok = 0;
    if (target_m <= 0 || V_verify <= 0 || start_u >= target_m) return;

    auto map_vocab_to_row = [&](int32_t vid) -> int32_t {
        if (use_hot_verify) {
            return (vid >= 0 && vid < vocab_size && vid < static_cast<int>(aux.vocab_to_hot.size()))
                       ? aux.vocab_to_hot[static_cast<size_t>(vid)]
                       : -1;
        }
        return (vid >= 0 && vid < V_verify) ? vid : -1;
    };
    auto map_row_to_vocab = [&](int32_t r_idx) -> int32_t {
        if (use_hot_verify) {
            return (r_idx >= 0 && r_idx < n_hot && h_hot_ids != nullptr) ? h_hot_ids[r_idx] : 0;
        }
        return (r_idx >= 0 && r_idx < vocab_size) ? r_idx : 0;
    };
    auto better_item = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
    };

    const bool has_pen = params.has_penalties();
    const bool has_temp = (params.temperature > 1e-5f);
    const double temp_d = static_cast<double>(std::max(params.temperature, 1e-5f));
    const double inv_temp = 1.0 / temp_d;
    const int child_lim = std::min(std::max(1, trie_real_size), target_m);

    int u = std::max(0, start_u);
    while (true) {
        float* row = h_tree_logits + static_cast<size_t>(u) * static_cast<size_t>(V_verify);

        // 1. Apply penalties from live 64-token `recent` window in O(|recent|) (<= 64 touches, zero hash lookups!)
        if (has_pen && !recent.empty()) {
            int32_t pen_ids[64];
            int32_t pen_cnts[64];
            int n_pen = 0;
            for (int32_t vid : recent) {
                const int32_t r_idx = map_vocab_to_row(vid);
                if (r_idx < 0 || r_idx >= V_verify) continue;
                bool found = false;
                for (int k = 0; k < n_pen; ++k) {
                    if (pen_ids[k] == r_idx) {
                        ++pen_cnts[k];
                        found = true;
                        break;
                    }
                }
                if (!found && n_pen < 64) {
                    pen_ids[n_pen] = r_idx;
                    pen_cnts[n_pen] = 1;
                    ++n_pen;
                }
            }
            for (int k = 0; k < n_pen; ++k) {
                float v = row[pen_ids[k]];
                if (params.repeat_penalty > 1.0f) {
                    v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
                }
                if (params.frequency_penalty != 0.0f) {
                    v -= params.frequency_penalty * static_cast<float>(pen_cnts[k]);
                }
                if (params.presence_penalty != 0.0f) {
                    v -= params.presence_penalty;
                }
                row[pen_ids[k]] = v;
            }
        }

        // Collect drafted children of u in topological SpecTrie order (spine-first, then top-2 sibling)
        int children[32]{};
        int n_children = 0;
        for (int c = u + 1; c < child_lim; ++c) {
            if (trie.parent[c] == u) {
                children[n_children++] = c;
            }
        }

        // 2. Deterministic penalized greedy sub-case (temperature == 0 with penalties)
        if (!has_temp) {
            float best_v = row[0];
            int32_t best_i = 0;
            const int v_vec = V_verify & ~3;
            for (int i = 0; i < v_vec; i += 4) {
                const float v0 = row[i];
                const float v1 = row[i + 1];
                const float v2 = row[i + 2];
                const float v3 = row[i + 3];
                const float m01 = (v0 > v1) ? v0 : v1;
                const float m23 = (v2 > v3) ? v2 : v3;
                const float m4  = (m01 > m23) ? m01 : m23;
                if (m4 <= best_v) continue;
                if (v0 > best_v) { best_v = v0; best_i = i; }
                if (v1 > best_v) { best_v = v1; best_i = i + 1; }
                if (v2 > best_v) { best_v = v2; best_i = i + 2; }
                if (v3 > best_v) { best_v = v3; best_i = i + 3; }
            }
            for (int i = v_vec; i < V_verify; ++i) {
                if (row[i] > best_v) {
                    best_v = row[i];
                    best_i = i;
                }
            }
            const int32_t pred_vid = map_row_to_vocab(best_i);
            int matched_child = -1;
            for (int ci = 0; ci < n_children; ++ci) {
                if (trie.toks[children[ci]] == pred_vid) {
                    matched_child = children[ci];
                    break;
                }
            }
            if (matched_child < 0) {
                out_bonus_tok = pred_vid;
                return;
            }
            out_accepted_nodes[out_n_accepted] = matched_child;
            out_accepted_toks[out_n_accepted] = pred_vid;
            ++out_n_accepted;
            if (trie.branch_tag[matched_child] >= 0) {
                out_matched_suf_branch = trie.branch_tag[matched_child];
                ++out_n_suf_accepted;
            }
            out_last_node = matched_child;
            u = matched_child;
            inout_keep_going = emit_tok_fn(pred_vid);
            if (!inout_keep_going) return;
            continue;
        }

        // 3. Stochastic target distribution p_u (exact top_k -> temperature -> min_p -> top_p parity with sample_token)
        auto& cands = aux.tree_cand_items;
        auto& probs = aux.tree_cand_probs;
        cands.clear();

        int n_keep = 0;
        const int v_vec = V_verify & ~3;
        if (params.min_p > 0.0f && params.min_p < 1.0f && std::isfinite(row[0])) {
            // Single-pass 4-wide SIMD-friendly running_cut filter:
            // Since running_max <= global_max_v, running_cut <= true_min_p_cut at every step (0 false negatives!).
            const float min_p_delta = static_cast<float>(
                temp_d * std::log(static_cast<double>(params.min_p)) - 1e-4);
            float running_max = row[0];
            float running_cut = running_max + min_p_delta;
            for (int i = 0; i < v_vec; i += 4) {
                const float v0 = row[i];
                const float v1 = row[i + 1];
                const float v2 = row[i + 2];
                const float v3 = row[i + 3];
                const float m01 = (v0 > v1) ? v0 : v1;
                const float m23 = (v2 > v3) ? v2 : v3;
                const float m4  = (m01 > m23) ? m01 : m23;
                if (m4 < running_cut) continue;
                if (m4 > running_max) {
                    running_max = m4;
                    running_cut = running_max + min_p_delta;
                }
                if (v0 >= running_cut) cands.push_back({v0, i});
                if (v1 >= running_cut) cands.push_back({v1, i + 1});
                if (v2 >= running_cut) cands.push_back({v2, i + 2});
                if (v3 >= running_cut) cands.push_back({v3, i + 3});
            }
            for (int i = v_vec; i < V_verify; ++i) {
                const float v = row[i];
                if (v > running_max) {
                    running_max = v;
                    running_cut = running_max + min_p_delta;
                }
                if (v >= running_cut) cands.push_back({v, i});
            }
            if (!std::isfinite(running_max)) {
                cands.resize(static_cast<size_t>(V_verify));
                for (int i = 0; i < V_verify; ++i) cands[static_cast<size_t>(i)] = {row[i], i};
            } else if (cands.empty()) {
                cands.push_back({row[0], 0});
            }
            n_keep = static_cast<int>(cands.size());
            if (params.top_k > 0 && params.top_k < n_keep) {
                std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(), better_item);
                n_keep = params.top_k;
            }
            std::sort(cands.begin(), cands.begin() + n_keep, better_item);
        } else if (params.top_k > 0 && params.top_k < V_verify && params.top_k <= 256) {
            const int K = params.top_k;
            cands.reserve(static_cast<size_t>(K));
            for (int i = 0; i < K; ++i) {
                cands.push_back({row[i], i});
            }
            std::make_heap(cands.begin(), cands.end(), better_item);
            int i = K;
            for (; i + 3 < V_verify; i += 4) {
                const float v0 = row[i];
                const float v1 = row[i + 1];
                const float v2 = row[i + 2];
                const float v3 = row[i + 3];
                const float m01 = (v0 > v1) ? v0 : v1;
                const float m23 = (v2 > v3) ? v2 : v3;
                const float m4  = (m01 > m23) ? m01 : m23;
                if (m4 <= cands[0].first) continue;
                const float vals[4] = {v0, v1, v2, v3};
                for (int q = 0; q < 4; ++q) {
                    if (vals[q] > cands[0].first) {
                        std::pop_heap(cands.begin(), cands.end(), better_item);
                        cands.back() = {vals[q], i + q};
                        std::push_heap(cands.begin(), cands.end(), better_item);
                    }
                }
            }
            for (; i < V_verify; ++i) {
                const float v = row[i];
                if (v > cands[0].first) {
                    std::pop_heap(cands.begin(), cands.end(), better_item);
                    cands.back() = {v, i};
                    std::push_heap(cands.begin(), cands.end(), better_item);
                }
            }
            std::sort_heap(cands.begin(), cands.end(), better_item);
            n_keep = K;
        } else {
            cands.resize(static_cast<size_t>(V_verify));
            for (int i = 0; i < V_verify; ++i) {
                cands[static_cast<size_t>(i)] = {row[i], i};
            }
            n_keep = V_verify;
            if (params.top_k > 0 && params.top_k < n_keep) {
                std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(), better_item);
                n_keep = params.top_k;
            }
            std::sort(cands.begin(), cands.begin() + n_keep, better_item);
        }

        probs.resize(static_cast<size_t>(n_keep));
        const double top_v = static_cast<double>(cands[0].first);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const double e = std::exp((static_cast<double>(cands[static_cast<size_t>(i)].first) - top_v) * inv_temp);
            probs[static_cast<size_t>(i)] = e;
            sum += e;
        }
        if (params.min_p > 0.0f && params.min_p < 1.0f && n_keep > 1) {
            const double thresh = static_cast<double>(params.min_p) * probs[0];
            int nk = 1;
            while (nk < n_keep && probs[static_cast<size_t>(nk)] >= thresh) ++nk;
            if (nk < n_keep) {
                n_keep = nk;
                sum = 0.0;
                for (int i = 0; i < n_keep; ++i) sum += probs[static_cast<size_t>(i)];
            }
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f && n_keep > 1 && sum > 0.0) {
            double cum = 0.0;
            int nk = n_keep;
            for (int i = 0; i < n_keep; ++i) {
                cum += probs[static_cast<size_t>(i)] / sum;
                if (cum >= static_cast<double>(params.top_p)) { nk = i + 1; break; }
            }
            if (nk < n_keep) {
                n_keep = nk;
                sum = 0.0;
                for (int i = 0; i < n_keep; ++i) sum += probs[static_cast<size_t>(i)];
            }
        }

        // 4. Multi-child SpecInfer / EAGLE-2 sequential deterministic-proposal rejection walk
        int accepted_child = -1;
        for (int ci = 0; ci < n_children; ++ci) {
            const int c = children[ci];
            const int32_t c_row_idx = map_vocab_to_row(trie.toks[c]);
            if (c_row_idx < 0) continue;
            int c_pos = -1;
            for (int i = 0; i < n_keep; ++i) {
                if (cands[static_cast<size_t>(i)].second == c_row_idx) {
                    c_pos = i;
                    break;
                }
            }
            if (c_pos < 0) continue;
            const double w_c = probs[static_cast<size_t>(c_pos)];
            if (w_c <= 0.0 || sum <= 0.0) continue;

            const double p_c = w_c / sum;
            const bool accept = (p_c >= 1.0) || (next_u01_cpu(rng_state) < p_c);
            if (accept) {
                accepted_child = c;
                break;
            }
            // Reject child c: residual p_res'(x) = max(0, p_res(x) - delta_c(x)) / (1 - p_res(c))
            sum -= w_c;
            probs[static_cast<size_t>(c_pos)] = 0.0;
            if (sum < 0.0) sum = 0.0;
        }

        if (accepted_child >= 0) {
            const int32_t acc_vid = trie.toks[accepted_child];
            out_accepted_nodes[out_n_accepted] = accepted_child;
            out_accepted_toks[out_n_accepted] = acc_vid;
            ++out_n_accepted;
            if (trie.branch_tag[accepted_child] >= 0) {
                out_matched_suf_branch = trie.branch_tag[accepted_child];
                ++out_n_suf_accepted;
            }
            out_last_node = accepted_child;
            u = accepted_child;
            inout_keep_going = emit_tok_fn(acc_vid);
            if (!inout_keep_going) return;
            continue;
        }

        // All children of u rejected (or u is a leaf) -> sample exact bonus_tok from residual p_res!
        int32_t bonus_row_idx = cands[0].second;
        if (sum > 0.0) {
            const double target = next_u01_cpu(rng_state) * sum;
            double acc = 0.0;
            bonus_row_idx = cands[static_cast<size_t>(n_keep - 1)].second;
            for (int i = 0; i < n_keep; ++i) {
                const double w = probs[static_cast<size_t>(i)];
                if (w <= 0.0) continue;
                acc += w;
                if (acc >= target) {
                    bonus_row_idx = cands[static_cast<size_t>(i)].second;
                    break;
                }
            }
        } else {
            for (int i = 0; i < n_keep; ++i) {
                const int32_t cand_ri = cands[static_cast<size_t>(i)].second;
                bool was_rejected_child = false;
                for (int ci = 0; ci < n_children; ++ci) {
                    if (map_vocab_to_row(trie.toks[children[ci]]) == cand_ri) {
                        was_rejected_child = true;
                        break;
                    }
                }
                if (!was_rejected_child) {
                    bonus_row_idx = cand_ri;
                    break;
                }
            }
        }
        out_bonus_tok = map_row_to_vocab(bonus_row_idx);
        return;
    }
}

// Wave-9 100%-Bit-Exact Fast Top-256 + (recent U trie) Gather Sampled SpecTrie Verifier:
// Runs over <= 352 deduplicated candidates per node (~3 us CPU + ~40 KB D2H vs 3.67 MB D2H!).
// Exact mathematical safety invariant:
//   Because |recent| <= 64 and 100% of hot tokens in (initial_recent U trie) are gathered in h_extra_ids,
//   at least K - 64 = 192 unpenalized tokens inside h_topk_ids[u, 0..255] remain >= v_min_unpen = h_topk_vals[u, 255],
//   and every omitted token outside (topk U extra) is unpenalized, non-drafted, and <= v_min_unpen.
//   Whenever (top_k <= 0 || top_k > K - 64) AND !(0 < min_p < 1 && exp((v_min_unpen - v_top)/T) < min_p),
//   sets out_need_full_fallback = true and out_fallback_u = u BEFORE consuming any RNG draw at node u!
template <typename EmitFn>
void verify_stochastic_tree_topk_cpu(const float* h_topk_vals,
                                     const int32_t* h_topk_ids,
                                     int topk_k,
                                     const int32_t* h_extra_ids,
                                     const float* h_extra_vals,
                                     int n_extra,
                                     int target_m,
                                     int trie_real_size,
                                     int V_verify,
                                     const SpecTrie& trie,
                                     const SamplingParams& params,
                                     const int32_t* h_hot_ids,
                                     int n_hot,
                                     int vocab_size,
                                     EngineAuxState& aux,
                                     const std::vector<int32_t>& recent,
                                     uint64_t& rng_state,
                                     EmitFn&& emit_tok_fn,
                                     int* out_accepted_nodes,
                                     int32_t* out_accepted_toks,
                                     int& out_n_accepted,
                                     int& out_last_node,
                                     int& out_matched_suf_branch,
                                     int& out_n_suf_accepted,
                                     int32_t& out_bonus_tok,
                                     bool& inout_keep_going,
                                     bool& out_need_full_fallback,
                                     int& out_fallback_u) {
    out_n_accepted = 0;
    out_last_node = 0;
    out_matched_suf_branch = -1;
    out_n_suf_accepted = 0;
    out_bonus_tok = 0;
    out_need_full_fallback = false;
    out_fallback_u = 0;
    if (target_m <= 0 || V_verify <= 0 || topk_k <= 64) {
        out_need_full_fallback = true;
        return;
    }

    auto map_vocab_to_hot = [&](int32_t vid) -> int32_t {
        return (vid >= 0 && vid < vocab_size && vid < static_cast<int>(aux.vocab_to_hot.size()))
                   ? aux.vocab_to_hot[static_cast<size_t>(vid)]
                   : -1;
    };
    auto map_hot_to_vocab = [&](int32_t r_idx) -> int32_t {
        return (r_idx >= 0 && r_idx < n_hot && h_hot_ids != nullptr) ? h_hot_ids[r_idx] : 0;
    };
    auto better_item = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
    };

    const bool has_pen = params.has_penalties();
    const bool has_temp = (params.temperature > 1e-5f);
    const double temp_d = static_cast<double>(std::max(params.temperature, 1e-5f));
    const double inv_temp = 1.0 / temp_d;
    const int child_lim = std::min(std::max(1, trie_real_size), target_m);
    const int guaranteed_k = topk_k - 64;

    int u = 0;
    while (true) {
        const float* row_vals = h_topk_vals + static_cast<size_t>(u) * static_cast<size_t>(topk_k);
        const int32_t* row_ids = h_topk_ids + static_cast<size_t>(u) * static_cast<size_t>(topk_k);
        const float* row_ext = (n_extra > 0 && h_extra_vals != nullptr)
                                   ? (h_extra_vals + static_cast<size_t>(u) * static_cast<size_t>(n_extra))
                                   : nullptr;
        const float v_min_unpen = row_vals[topk_k - 1];

        // 1. Live 64-token `recent` penalty counts
        int32_t pen_ids[64];
        int32_t pen_cnts[64];
        int n_pen = 0;
        if (has_pen && !recent.empty()) {
            for (int32_t vid : recent) {
                const int32_t r_idx = map_vocab_to_hot(vid);
                if (r_idx < 0 || r_idx >= V_verify) continue;
                bool found = false;
                for (int k = 0; k < n_pen; ++k) {
                    if (pen_ids[k] == r_idx) {
                        ++pen_cnts[k];
                        found = true;
                        break;
                    }
                }
                if (!found && n_pen < 64) {
                    pen_ids[n_pen] = r_idx;
                    pen_cnts[n_pen] = 1;
                    ++n_pen;
                }
            }
        }

        auto apply_pen = [&](float v, int32_t r_idx) -> float {
            if (n_pen == 0) return v;
            for (int k = 0; k < n_pen; ++k) {
                if (pen_ids[k] == r_idx) {
                    if (params.repeat_penalty > 1.0f) {
                        v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
                    }
                    if (params.frequency_penalty != 0.0f) {
                        v -= params.frequency_penalty * static_cast<float>(pen_cnts[k]);
                    }
                    if (params.presence_penalty != 0.0f) {
                        v -= params.presence_penalty;
                    }
                    break;
                }
            }
            return v;
        };

        // 2. Build deduplicated (topk U extra) candidates and sort descending
        auto& cands = aux.tree_cand_items;
        auto& probs = aux.tree_cand_probs;
        cands.clear();
        cands.reserve(static_cast<size_t>(topk_k + n_extra));

        uint64_t topk_bloom[4]{0ULL, 0ULL, 0ULL, 0ULL};
        for (int j = 0; j < topk_k; ++j) {
            const int32_t r_idx = row_ids[j];
            if (r_idx < 0 || r_idx >= V_verify) continue;
            const uint32_t bucket = static_cast<uint32_t>(r_idx) & 255u;
            topk_bloom[bucket >> 6] |= (1ULL << (bucket & 63u));
            cands.push_back({apply_pen(row_vals[j], r_idx), r_idx});
        }
        if (row_ext != nullptr && h_extra_ids != nullptr) {
            for (int e = 0; e < n_extra; ++e) {
                const int32_t eid = h_extra_ids[e];
                if (eid < 0 || eid >= V_verify) continue;
                const uint32_t bucket = static_cast<uint32_t>(eid) & 255u;
                bool in_topk = false;
                if ((topk_bloom[bucket >> 6] & (1ULL << (bucket & 63u))) != 0ULL) {
                    for (int j = 0; j < topk_k; ++j) {
                        if (row_ids[j] == eid) { in_topk = true; break; }
                    }
                }
                if (!in_topk) {
                    cands.push_back({apply_pen(row_ext[e], eid), eid});
                }
            }
        }
        if (cands.empty()) {
            out_need_full_fallback = true;
            out_fallback_u = u;
            return;
        }
        std::sort(cands.begin(), cands.end(), better_item);

        // Collect drafted children of u in topological SpecTrie order
        int children[32]{};
        int n_children = 0;
        for (int c = u + 1; c < child_lim; ++c) {
            if (trie.parent[c] == u) {
                children[n_children++] = c;
            }
        }

        // 3. Deterministic penalized greedy sub-case (temperature == 0 with penalties)
        if (!has_temp) {
            if (!std::isfinite(cands[0].first)) {
                out_need_full_fallback = true;
                out_fallback_u = u;
                return;
            }
            const int32_t pred_vid = map_hot_to_vocab(cands[0].second);
            int matched_child = -1;
            for (int ci = 0; ci < n_children; ++ci) {
                if (trie.toks[children[ci]] == pred_vid) {
                    matched_child = children[ci];
                    break;
                }
            }
            if (matched_child < 0) {
                out_bonus_tok = pred_vid;
                return;
            }
            out_accepted_nodes[out_n_accepted] = matched_child;
            out_accepted_toks[out_n_accepted] = pred_vid;
            ++out_n_accepted;
            if (trie.branch_tag[matched_child] >= 0) {
                out_matched_suf_branch = trie.branch_tag[matched_child];
                ++out_n_suf_accepted;
            }
            out_last_node = matched_child;
            u = matched_child;
            inout_keep_going = emit_tok_fn(pred_vid);
            if (!inout_keep_going) return;
            continue;
        }

        // 4. Exactness safety check BEFORE touching rng_state at node u!
        const bool topk_guaranteed =
            (params.top_k > 0 && params.top_k <= guaranteed_k &&
             std::isfinite(cands[0].first));
        const bool minp_guaranteed =
            (params.min_p > 0.0f && params.min_p < 1.0f &&
             (params.top_k <= 0 || params.top_k > guaranteed_k) &&
             std::isfinite(v_min_unpen) && std::isfinite(cands[0].first) &&
             std::exp((static_cast<double>(v_min_unpen) - static_cast<double>(cands[0].first)) * inv_temp) <
                 static_cast<double>(params.min_p) * 0.999999);
        if (!topk_guaranteed && !minp_guaranteed) {
            out_need_full_fallback = true;
            out_fallback_u = u;
            return;
        }

        int n_keep = static_cast<int>(cands.size());
        if (params.top_k > 0 && params.top_k < n_keep) {
            n_keep = params.top_k;
        }

        probs.resize(static_cast<size_t>(n_keep));
        const double top_v = static_cast<double>(cands[0].first);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            const double e = std::exp((static_cast<double>(cands[static_cast<size_t>(i)].first) - top_v) * inv_temp);
            probs[static_cast<size_t>(i)] = e;
            sum += e;
        }
        if (params.min_p > 0.0f && params.min_p < 1.0f && n_keep > 1) {
            const double thresh = static_cast<double>(params.min_p) * probs[0];
            int nk = 1;
            while (nk < n_keep && probs[static_cast<size_t>(nk)] >= thresh) ++nk;
            if (nk < n_keep) {
                n_keep = nk;
                sum = 0.0;
                for (int i = 0; i < n_keep; ++i) sum += probs[static_cast<size_t>(i)];
            }
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f && n_keep > 1 && sum > 0.0) {
            double cum = 0.0;
            int nk = n_keep;
            for (int i = 0; i < n_keep; ++i) {
                cum += probs[static_cast<size_t>(i)] / sum;
                if (cum >= static_cast<double>(params.top_p)) { nk = i + 1; break; }
            }
            if (nk < n_keep) {
                n_keep = nk;
                sum = 0.0;
                for (int i = 0; i < n_keep; ++i) sum += probs[static_cast<size_t>(i)];
            }
        }

        // 5. Multi-child SpecInfer / EAGLE-2 sequential deterministic-proposal rejection walk
        int accepted_child = -1;
        for (int ci = 0; ci < n_children; ++ci) {
            const int c = children[ci];
            const int32_t c_row_idx = map_vocab_to_hot(trie.toks[c]);
            if (c_row_idx < 0) continue;
            int c_pos = -1;
            for (int i = 0; i < n_keep; ++i) {
                if (cands[static_cast<size_t>(i)].second == c_row_idx) {
                    c_pos = i;
                    break;
                }
            }
            if (c_pos < 0) continue;
            const double w_c = probs[static_cast<size_t>(c_pos)];
            if (w_c <= 0.0 || sum <= 0.0) continue;

            const double p_c = w_c / sum;
            const bool accept = (p_c >= 1.0) || (next_u01_cpu(rng_state) < p_c);
            if (accept) {
                accepted_child = c;
                break;
            }
            sum -= w_c;
            probs[static_cast<size_t>(c_pos)] = 0.0;
            if (sum < 0.0) sum = 0.0;
        }

        if (accepted_child >= 0) {
            const int32_t acc_vid = trie.toks[accepted_child];
            out_accepted_nodes[out_n_accepted] = accepted_child;
            out_accepted_toks[out_n_accepted] = acc_vid;
            ++out_n_accepted;
            if (trie.branch_tag[accepted_child] >= 0) {
                out_matched_suf_branch = trie.branch_tag[accepted_child];
                ++out_n_suf_accepted;
            }
            out_last_node = accepted_child;
            u = accepted_child;
            inout_keep_going = emit_tok_fn(acc_vid);
            if (!inout_keep_going) return;
            continue;
        }

        int32_t bonus_row_idx = cands[0].second;
        if (sum > 0.0) {
            const double target = next_u01_cpu(rng_state) * sum;
            double acc = 0.0;
            bonus_row_idx = cands[static_cast<size_t>(n_keep - 1)].second;
            for (int i = 0; i < n_keep; ++i) {
                const double w = probs[static_cast<size_t>(i)];
                if (w <= 0.0) continue;
                acc += w;
                if (acc >= target) {
                    bonus_row_idx = cands[static_cast<size_t>(i)].second;
                    break;
                }
            }
        } else {
            for (int i = 0; i < n_keep; ++i) {
                const int32_t cand_ri = cands[static_cast<size_t>(i)].second;
                bool was_rejected_child = false;
                for (int ci = 0; ci < n_children; ++ci) {
                    if (map_vocab_to_hot(trie.toks[children[ci]]) == cand_ri) {
                        was_rejected_child = true;
                        break;
                    }
                }
                if (!was_rejected_child) {
                    bonus_row_idx = cand_ri;
                    break;
                }
            }
        }
        out_bonus_tok = map_hot_to_vocab(bonus_row_idx);
        return;
    }
}

// Shared Wave-3 Top-2 Self-Speculative + Suffix + Online 2D Lookahead SpecTrie builder for Muse-Glimmer
void build_muse_spec_trie(InferenceModel* model,
                          PagedKVCache& kv,
                          cudaStream_t stream,
                          const SuffixLookupDrafter& suffix,
                          bool use_self_spec,
                          bool use_hybrid,
                          bool is_sonic_model,
                          int32_t root_tok,
                          int cur_pos,
                          int rem_toks,
                          int self_k,
                          int last_suffix_streak,
                          SpecTrie& trie,
                          std::vector<SuffixBranch>& suf_branches,
                          int& out_target_m,
                          int& out_real_size,
                          int& out_spine_len,
                          bool& out_used_self_draft) {
    trie.init(root_tok);
    suf_branches.clear();
    out_target_m = 0;
    out_real_size = 1;
    out_spine_len = 0;
    out_used_self_draft = false;

    const int env_tm = query_muse_env_tree_m();
    const int base_m = (env_tm > 0) ? env_tm : 8;

    std::vector<SuffixBranch> la_branches;
    if (use_hybrid) {
        suffix.collect_branches(15, 6, suf_branches);
        suffix.collect_lookahead_branches(10, 4, la_branches);
    }

    const bool has_strong_suffix = !suf_branches.empty() && (
        (suf_branches[0].match_len >= 4 && suf_branches[0].tokens.size() >= 3) ||
        (suf_branches[0].match_len == 3 &&
         (!suf_branches[0].from_prompt || suf_branches[0].tokens.size() >= 5 || last_suffix_streak >= 2)) ||
        (!use_self_spec && suf_branches[0].match_len >= 2 && suf_branches[0].tokens.size() >= 2));

    if (has_strong_suffix) {
        const auto& b0 = suf_branches[0];
        const int b0_len = static_cast<int>(b0.tokens.size());
        int target_m = ((b0.match_len >= 4 && is_sonic_model && rem_toks >= 9) || base_m >= 16)
                           ? std::max(base_m, 16)
                           : base_m;
        const int n_br = static_cast<int>(suf_branches.size());
        const int pri_budget = (n_br > 1 || !la_branches.empty()) ? std::max(4, target_m - 3) : (target_m - 1);
        trie.add_chain(0, b0.tokens.data(), b0_len, pri_budget, target_m, 0);
        for (int bi = 1; bi < n_br && trie.size < target_m; ++bi) {
            const auto& sb = suf_branches[static_cast<size_t>(bi)];
            trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                           (target_m >= 16) ? 4 : 2, target_m, bi);
        }
        for (const auto& lb : la_branches) {
            if (trie.size >= target_m) break;
            trie.add_chain(0, lb.tokens.data(), static_cast<int>(lb.tokens.size()),
                           (target_m >= 16) ? 3 : 2, target_m, -2);
        }
        for (int bi = 0; bi < n_br && trie.size < target_m; ++bi) {
            const auto& sb = suf_branches[static_cast<size_t>(bi)];
            trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                           target_m - 1, target_m, bi);
        }
        if (target_m == 16 && base_m == 8 && trie.size <= 8) {
            target_m = 8;
        }
        out_real_size = trie.size;
        trie.pad_to(target_m, b0.tokens.back());
        out_target_m = target_m;
        return;
    }

    if (use_self_spec) {
        int target_m = (!suf_branches.empty() && suf_branches[0].match_len >= 4 &&
                        is_sonic_model && rem_toks >= 9)
                           ? std::max(base_m, 16)
                           : base_m;
        const int k_try = std::min({self_k, target_m - 1, rem_toks - 1});
        std::vector<SelfSpecDraftStep> steps;
        Status dst = model->draft_self_spec_tree(root_tok, cur_pos, k_try, kv, stream, steps);
        if (kv.seq_len() != cur_pos) {
            kv.truncate(cur_pos, stream);
        }
        if (dst && !steps.empty()) {
            out_used_self_draft = true;
            const int raw_k = static_cast<int>(steps.size());
            int n_uncertain = 0;
            for (int s = 0; s < raw_k; ++s) {
                if (steps[static_cast<size_t>(s)].top2 >= 0 &&
                    steps[static_cast<size_t>(s)].top2 != steps[static_cast<size_t>(s)].top1 &&
                    steps[static_cast<size_t>(s)].margin < 3.0f) {
                    ++n_uncertain;
                }
            }

            int spine_cap = target_m - 1;
            if (target_m <= 8) {
                const bool has_aux = !suf_branches.empty() || !la_branches.empty();
                if (n_uncertain >= 2 || (n_uncertain >= 1 && has_aux)) {
                    spine_cap = 5;
                } else if (n_uncertain == 1 || has_aux) {
                    spine_cap = 6;
                } else {
                    spine_cap = 7;
                }
            }
            const int spine_len = std::max(1, std::min(raw_k, spine_cap));
            out_spine_len = spine_len;

            // 1. Contiguous primary spine top1[0 .. spine_len - 1] (0-copy KV on spine hits!)
            int spine_node[32]{};
            spine_node[0] = 0;
            for (int s = 0; s < spine_len; ++s) {
                spine_node[s + 1] = trie.add_child(spine_node[s],
                                                   steps[static_cast<size_t>(s)].top1,
                                                   target_m, -1);
            }

            // 2. Sort Top-2 siblings by ascending margin[s] (lowest margin = highest uncertainty!)
            struct SibCand {
                float margin;
                int   step;
            };
            std::vector<SibCand> sib_cands;
            sib_cands.reserve(static_cast<size_t>(spine_len));
            for (int s = 0; s < spine_len; ++s) {
                const auto& ds = steps[static_cast<size_t>(s)];
                if (ds.top2 >= 0 && ds.top2 != ds.top1 && spine_node[s] >= 0) {
                    sib_cands.push_back({ds.margin, s});
                }
            }
            std::sort(sib_cands.begin(), sib_cands.end(),
                      [](const SibCand& a, const SibCand& b) {
                          return (a.margin < b.margin) || (a.margin == b.margin && a.step < b.step);
                      });

            int sib_node[32];
            std::fill(std::begin(sib_node), std::end(sib_node), -1);
            for (const auto& sc : sib_cands) {
                if (trie.size >= target_m) break;
                if (sc.margin <= 5.0f || (suf_branches.empty() && la_branches.empty())) {
                    sib_node[sc.step] = trie.add_child(spine_node[sc.step],
                                                       steps[static_cast<size_t>(sc.step)].top2,
                                                       target_m, -1);
                }
            }

            // 3. Moderate Suffix & Online 2D Lookahead N-Gram Pool continuations in remaining slots
            for (size_t bi = 0; bi < suf_branches.size() && trie.size < target_m; ++bi) {
                const auto& sb = suf_branches[bi];
                trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                               std::max(1, target_m - trie.size), target_m, static_cast<int>(bi));
            }
            for (const auto& lb : la_branches) {
                if (trie.size >= target_m) break;
                trie.add_chain(0, lb.tokens.data(), static_cast<int>(lb.tokens.size()),
                               std::max(1, target_m - trie.size), target_m, -2);
            }

            // Extend spine tip & Top-2 sibling tips via Online Lookahead N-Gram Pool when slots remain
            if (use_hybrid && trie.size < target_m && spine_node[spine_len] > 0) {
                const int32_t sp_prev = (spine_len >= 2)
                                            ? steps[static_cast<size_t>(spine_len - 2)].top1
                                            : root_tok;
                const int32_t sp_cur = steps[static_cast<size_t>(spine_len - 1)].top1;
                int32_t ext[3]{};
                const int n_ext = suffix.extend_token_lookahead(sp_prev, sp_cur,
                                                                target_m - trie.size, ext);
                if (n_ext > 0) {
                    trie.add_chain(spine_node[spine_len], ext, n_ext, n_ext, target_m, -2);
                }
            }
            if (use_hybrid && trie.size < target_m) {
                for (const auto& sc : sib_cands) {
                    if (trie.size >= target_m) break;
                    const int sn = sib_node[sc.step];
                    if (sn <= 0) continue;
                    const int32_t p_tok = trie.toks[spine_node[sc.step]];
                    const int32_t c_tok = trie.toks[sn];
                    int32_t ext[3]{};
                    const int n_ext = suffix.extend_token_lookahead(p_tok, c_tok,
                                                                    std::min(2, target_m - trie.size), ext);
                    if (n_ext > 0) {
                        trie.add_chain(sn, ext, n_ext, n_ext, target_m, -2);
                    }
                }
            }

            // 4. Attach any remaining high-margin Top-2 siblings before padding
            for (const auto& sc : sib_cands) {
                if (trie.size >= target_m) break;
                if (sib_node[sc.step] < 0) {
                    sib_node[sc.step] = trie.add_child(spine_node[sc.step],
                                                       steps[static_cast<size_t>(sc.step)].top2,
                                                       target_m, -1);
                }
            }

            out_real_size = trie.size;
            trie.pad_to(target_m, steps[static_cast<size_t>(spine_len - 1)].top1);
            out_target_m = target_m;
            return;
        }
    }

    // Pure CPU Lookahead + weak-Suffix SpecTrie fallback when self-spec is disabled
    if (use_hybrid && (!la_branches.empty() || !suf_branches.empty())) {
        const bool worth_verify =
            (!la_branches.empty() && la_branches[0].tokens.size() >= 2) ||
            (!suf_branches.empty() && suf_branches[0].tokens.size() >= 2);
        if (worth_verify) {
            const int target_m = 8;
            int32_t fallback_tok = root_tok;
            for (const auto& lb : la_branches) {
                if (trie.size >= target_m || lb.tokens.empty()) break;
                fallback_tok = lb.tokens.back();
                trie.add_chain(0, lb.tokens.data(), static_cast<int>(lb.tokens.size()),
                               target_m - 1, target_m, -2);
            }
            for (size_t bi = 0; bi < suf_branches.size() && trie.size < target_m; ++bi) {
                const auto& sb = suf_branches[bi];
                if (sb.tokens.empty()) continue;
                fallback_tok = sb.tokens.back();
                trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                               target_m - 1, target_m, static_cast<int>(bi));
            }
            if (trie.size >= 3) {
                out_real_size = trie.size;
                trie.pad_to(target_m, fallback_tok);
                out_target_m = target_m;
            }
        }
    }
}

} // namespace

const ModelConfig& SonicEngine::model_config() const {
    static const ModelConfig empty;
    return model_ ? model_->config() : empty;
}

void SonicEngine::unload() {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (compute_stream_.get()) {
        cudaStreamSynchronize(compute_stream_.get());
    }
    muse_eagle_.unload();
    mtp_.unload();
    mm_.unload();
    if (model_) {
        model_->unload();
        model_.reset();
    }
    kv_.free();
    mem_.shutdown();
    lora_gguf_.close();
    gguf_.close();
    safetensors_.close();
    {
        std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
        g_engine_sonic_files.erase(this);
    }
    erase_engine_aux(this);
    d_sample_scratch_.free();
    d_mm_mixed_.free();
    compute_stream_.destroy();
    last_prompt_tokens_.clear();
}

Status SonicEngine::load(const LoadOptions& opts) {
    unload();
    std::lock_guard<std::mutex> lk(exec_mu_);
    opts_ = opts;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path mp(opts.model_path);
    if (!fs::exists(mp, ec)) {
        return Status::Error(1, "Model path does not exist: " + opts.model_path);
    }

    const std::string ext_low = to_lower_ascii(mp.extension().string());
    const bool is_gguf = fs::is_regular_file(mp, ec) && ext_low == ".gguf";
    const bool is_sonic = fs::is_regular_file(mp, ec) && ext_low == ".sonic";

    auto cleanup_on_error = [&]() {
        muse_eagle_.unload();
        mtp_.unload();
        mm_.unload();
        if (model_) {
            model_->unload();
            model_.reset();
        }
        kv_.free();
        mem_.shutdown();
        lora_gguf_.close();
        gguf_.close();
        safetensors_.close();
        {
            std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
            g_engine_sonic_files.erase(this);
        }
        erase_engine_aux(this);
        d_sample_scratch_.free();
        d_mm_mixed_.free();
        compute_stream_.destroy();
    };

    // 1. Open model container, load tokenizer, and parse architecture config first (0 VRAM)
    std::unique_ptr<SonicFormatFile> sf;
    ModelConfig cfg;
    Status st = Status::Ok();
    if (is_sonic) {
        sf = std::make_unique<SonicFormatFile>();
        st = sf->open(opts_.model_path, true);
        if (!st) return st;

        st = sf->load_tokenizer(tokenizer_);
        if (!st) return st;

        cfg = sf->model_config();
    } else if (is_gguf) {
        st = gguf_.open(opts_.model_path);
        if (!st) return st;

        st = tokenizer_.load_from_gguf(gguf_);
        if (!st) {
            cleanup_on_error();
            return st;
        }

        cfg = parse_config_from_gguf(gguf_);
    } else {
        st = safetensors_.open(opts_.model_path);
        if (!st) return st;

        fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
        fs::path tok_path = dir / "tokenizer.json";
        if (fs::exists(tok_path, ec)) {
            st = tokenizer_.load_from_tokenizer_json(tok_path.string());
            if (!st) {
                cleanup_on_error();
                return st;
            }
        }

        cfg = parse_config_from_safetensors(safetensors_);
    }

    // 2. Auto-discover sibling companions:
    //    - mmproj / mtp GGUFs are Gemma 4 companions only (avoid loading non-Gemma-4 mmproj files!)
    //    - LoRA GGUF auto-discovery ("AUTO"/"auto") scans sibling *lora*.gguf case-insensitively
    const std::string mm_upper = to_upper_ascii(opts_.mmproj_path);
    const std::string mtp_upper = to_upper_ascii(opts_.mtp_path);
    const std::string lora_upper = to_upper_ascii(opts_.lora_path);
    const std::string eagle_upper = to_upper_ascii(opts_.eagle_path);

    const bool suppress_mm = (mm_upper == "NONE");
    const bool suppress_mtp = (mtp_upper == "NONE");
    if (suppress_mm) opts_.mmproj_path.clear();
    if (suppress_mtp) opts_.mtp_path.clear();
    if (lora_upper == "NONE") opts_.lora_path.clear();
    if (eagle_upper == "NONE") opts_.eagle_path.clear();

    fs::path model_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();

    if (cfg.arch == ModelArch::GEMMA4) {
        if (eagle_upper == "AUTO") opts_.eagle_path.clear();
        if (opts_.auto_discover_companions || mtp_upper == "AUTO" || mm_upper == "AUTO") {
            const bool want_mm = !suppress_mm && (opts_.auto_discover_companions || (mm_upper == "AUTO"));
            const bool want_mtp = !suppress_mtp && (opts_.auto_discover_companions || (mtp_upper == "AUTO"));
            if (mtp_upper == "AUTO") opts_.mtp_path.clear();
            if (mm_upper == "AUTO") opts_.mmproj_path.clear();
            if (fs::exists(model_dir, ec)) {
                for (const auto& e : fs::directory_iterator(model_dir, ec)) {
                    if (!e.is_regular_file() || to_lower_ascii(e.path().extension().string()) != ".gguf") continue;
                    const std::string fn = to_lower_ascii(e.path().filename().string());
                    if (want_mm && opts_.mmproj_path.empty() && fn.find("mmproj") != std::string::npos) {
                        opts_.mmproj_path = e.path().string();
                    }
                    if (want_mtp && opts_.mtp_path.empty() && fn.find("mtp") != std::string::npos) {
                        opts_.mtp_path = e.path().string();
                    }
                }
            }
        }
    } else {
        if (mtp_upper == "AUTO") opts_.mtp_path.clear();

        if (cfg.arch == ModelArch::MUSE_GLIMMER) {
            const bool want_mm = !suppress_mm && (opts_.auto_discover_companions || (mm_upper == "AUTO"));
            if (mm_upper == "AUTO") opts_.mmproj_path.clear();
            if (want_mm && opts_.mmproj_path.empty()) {
                if (fs::exists(model_dir, ec)) {
                    const std::string stem_low = to_lower_ascii(mp.stem().string());
                    std::vector<std::string> mm_cands;
                    std::vector<std::string> muse_cands;
                    std::string stem_match;
                    for (const auto& e : fs::directory_iterator(model_dir, ec)) {
                        if (!e.is_regular_file()) continue;
                        std::error_code eq_ec;
                        if (fs::equivalent(e.path(), mp, eq_ec)) continue;
                        if (to_lower_ascii(e.path().extension().string()) != ".gguf") continue;
                        const std::string fn_low = to_lower_ascii(e.path().filename().string());
                        if (fn_low.find("mmproj") == std::string::npos) continue;
                        if (fn_low.find("gemma") != std::string::npos) continue;
                        const std::string full = e.path().string();
                        mm_cands.push_back(full);
                        if (!stem_low.empty() && fn_low.find(stem_low) != std::string::npos && stem_match.empty()) {
                            stem_match = full;
                        }
                        if (fn_low.find("muse") != std::string::npos || fn_low.find("glimmer") != std::string::npos) {
                            muse_cands.push_back(full);
                        }
                    }
                    if (!stem_match.empty()) {
                        opts_.mmproj_path = stem_match;
                    } else if (!muse_cands.empty()) {
                        std::sort(muse_cands.begin(), muse_cands.end());
                        opts_.mmproj_path = muse_cands.front();
                    } else if (!mm_cands.empty()) {
                        std::sort(mm_cands.begin(), mm_cands.end());
                        opts_.mmproj_path = mm_cands.front();
                    }
                }
            } else if (!opts_.mmproj_path.empty() && !fs::exists(opts_.mmproj_path, ec)) {
                cleanup_on_error();
                return Status::Error(1, "mmproj path does not exist: " + opts_.mmproj_path);
            }
        } else if (mm_upper == "AUTO") {
            opts_.mmproj_path.clear();
        }

        if (cfg.arch == ModelArch::MUSE_GLIMMER && eagle_upper != "NONE") {
            if (eagle_upper == "AUTO" || opts_.eagle_path.empty()) {
                opts_.eagle_path.clear();
                if (fs::exists(model_dir, ec)) {
                    const std::string stem_low = to_lower_ascii(mp.stem().string());
                    std::vector<std::string> eagle_cands;
                    std::string stem_match;
                    for (const auto& e : fs::directory_iterator(model_dir, ec)) {
                        if (!e.is_regular_file()) continue;
                        if (to_lower_ascii(e.path().extension().string()) != ".bin") continue;
                        const std::string fn_low = to_lower_ascii(e.path().filename().string());
                        if (fn_low.find("eagle") != std::string::npos) {
                            eagle_cands.push_back(e.path().string());
                            if (!stem_low.empty() && fn_low.find(stem_low) != std::string::npos && stem_match.empty()) {
                                stem_match = e.path().string();
                            }
                        }
                    }
                    if (!stem_match.empty()) {
                        opts_.eagle_path = stem_match;
                    } else if (!eagle_cands.empty()) {
                        std::sort(eagle_cands.begin(), eagle_cands.end());
                        opts_.eagle_path = eagle_cands.front();
                    }
                }
            } else if (!opts_.eagle_path.empty() && !fs::exists(opts_.eagle_path, ec)) {
                cleanup_on_error();
                return Status::Error(1, "EAGLE drafter path does not exist: " + opts_.eagle_path);
            }
        } else if (eagle_upper == "AUTO") {
            opts_.eagle_path.clear();
        }
    }

    if (lora_upper == "AUTO") {
        opts_.lora_path.clear();
        if (fs::exists(model_dir, ec)) {
            std::vector<std::string> lora_cands;
            for (const auto& e : fs::directory_iterator(model_dir, ec)) {
                if (!e.is_regular_file()) continue;
                std::error_code eq_ec;
                if (fs::equivalent(e.path(), mp, eq_ec)) continue;
                if (to_lower_ascii(e.path().extension().string()) != ".gguf") continue;
                const std::string fn_low = to_lower_ascii(e.path().filename().string());
                if (fn_low.find("lora") != std::string::npos) {
                    lora_cands.push_back(e.path().string());
                }
            }
            std::sort(lora_cands.begin(), lora_cands.end());
            if (!lora_cands.empty()) {
                opts_.lora_path = lora_cands.front();
            }
        }
    } else if (!opts_.lora_path.empty() && !fs::exists(opts_.lora_path, ec)) {
        cleanup_on_error();
        return Status::Error(1, "LoRA path does not exist: " + opts_.lora_path);
    }

    compute_stream_.create(cudaStreamNonBlocking);
    d_sample_scratch_.allocate(8192);

    // 3. Compute VRAM budget:
    //    - Muse-Glimmer (no mtp; Muse-Glimmer mmproj streams layer-by-layer from host RAM with 0 persistent VRAM!):
    //      lean ~450 MiB reserve on Windows (~320 MiB on Linux) so 6.5+ GiB remains available for
    //      VRAM-resident .sonic weights without spilling!
    //    - Gemma 4 / persistent-VRAM multimodal models: 950 MiB base reserve + MTP/mmproj headroom.
    size_t vram_budget = opts_.vram_budget_bytes;
    if (vram_budget == 0) {
        const GpuMemoryInfo gi = query_gpu_memory_info(0);
        size_t reserve = 950ULL * 1024 * 1024;
        if (cfg.arch == ModelArch::MUSE_GLIMMER && opts_.mtp_path.empty()) {
#ifdef _WIN32
            reserve = 450ULL * 1024 * 1024;
#else
            reserve = 320ULL * 1024 * 1024;
#endif
            const size_t est_kv = estimate_muse_kv_bytes(cfg, opts_.max_context, opts_.kv_dtype);
            constexpr size_t kBaseKvIncluded = 224ULL * 1024 * 1024;
            if (est_kv > kBaseKvIncluded) {
                reserve += (est_kv - kBaseKvIncluded);
            }
            if (!opts_.lora_path.empty() && fs::exists(opts_.lora_path, ec)) {
                const uint64_t lora_sz = fs::file_size(opts_.lora_path, ec);
                if (lora_sz > 32ULL * 1024 * 1024) {
                    reserve += static_cast<size_t>(lora_sz) * 2;
                }
            }
        } else {
            if (!opts_.mtp_path.empty()) reserve += 220ULL * 1024 * 1024;
            if (!opts_.mmproj_path.empty() && fs::exists(opts_.mmproj_path, ec)) {
                const uint64_t mm_sz = fs::file_size(opts_.mmproj_path, ec);
                reserve += (mm_sz > 0) ? (static_cast<size_t>(mm_sz) + 64ULL * 1024 * 1024)
                                       : (960ULL * 1024 * 1024);
            }
        }
        vram_budget = (gi.free_bytes > reserve) ? (gi.free_bytes - reserve) : (gi.free_bytes * 70 / 100);
    }

    st = mem_.init(opts_.tier_mode, vram_budget, opts_.ram_cache_bytes);
    if (!st) {
        cleanup_on_error();
        return st;
    }

    model_ = create_model_for_arch(cfg.arch);
    model_->set_lm_head_q4(opts_.lm_head_q4);

    if (is_sonic) {
        bind_pending_sonic_file(model_.get(), sf.get());
        st = model_->load_gguf(gguf_, mem_);
        bind_pending_sonic_file(model_.get(), nullptr);
        if (!st) {
            cleanup_on_error();
            return st;
        }
        {
            std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
            g_engine_sonic_files[this] = std::move(sf);
        }
    } else if (is_gguf) {
        st = model_->load_gguf(gguf_, mem_);
        if (!st) {
            cleanup_on_error();
            return st;
        }
    } else {
        st = model_->load_safetensors(safetensors_, mem_);
        if (!st) {
            cleanup_on_error();
            return st;
        }
    }

    // Optional GGUF LoRA Adapter
    if (!opts_.lora_path.empty()) {
        st = lora_gguf_.open(opts_.lora_path);
        if (!st) {
            cleanup_on_error();
            return st;
        }
        st = model_->attach_lora(&lora_gguf_, opts_.lora_scale);
        if (!st) {
            cleanup_on_error();
            return st;
        }
    }

    // Allocate 4 KiB-aligned Paged KV cache (with Gemma 4 shared KV zero-duplication!)
    // On 8 GiB GPUs (e.g. RTX 4060 physical GDDR6 cliff at ~6,500 MiB):
    // - When active Muse-Glimmer weights > 5.8 GiB (e.g. 6.26 GiB 30B muse-vq8.sonic), auto-compact
    //   default F16 KV to Q4_0 (~56 MiB vs ~111 MiB FP8 / ~223 MiB F16 at ctx 4096) so LoRA + EAGLE-3
    //   + transient Vision streaming ALL remain 100% resident in physical GDDR6 with zero WDDM spill!
    // - Otherwise when active weights + F16 KV would cross the cliff, compact to FP8_E4M3.
    KVCacheDType eff_kv_dtype = opts_.kv_dtype;
    if (cfg.arch == ModelArch::MUSE_GLIMMER && eff_kv_dtype == KVCacheDType::F16) {
        const GpuMemoryInfo gi_kv = query_gpu_memory_info(0);
        const size_t kv_f16_bytes = estimate_muse_kv_bytes(cfg, opts_.max_context, KVCacheDType::F16);
        const size_t active_w_bytes = static_cast<size_t>(mem_.vram_allocated_bytes());
        constexpr size_t kEightGiB = 9ULL * 1024 * 1024 * 1024;
        constexpr size_t kTightWeightBytes = 5000ULL * 1024 * 1024;
        constexpr size_t kGddr6CliffBytes = 6480ULL * 1024 * 1024;
        if (gi_kv.total_bytes > 0 && gi_kv.total_bytes <= kEightGiB) {
            if (active_w_bytes > kTightWeightBytes) {
                eff_kv_dtype = KVCacheDType::Q4_0;
                opts_.kv_dtype = eff_kv_dtype;
            } else if (active_w_bytes + kv_f16_bytes + (96ULL * 1024 * 1024) > kGddr6CliffBytes) {
                eff_kv_dtype = KVCacheDType::FP8_E4M3;
                opts_.kv_dtype = eff_kv_dtype;
            }
        }
    }
    KVCacheConfig kv_cfg = model_->build_kv_config(opts_.max_context, eff_kv_dtype, opts_.tier_mode);
    st = kv_.init(kv_cfg);
    if (!st) {
        cleanup_on_error();
        return st;
    }

    // Optional Gemma 4 Multimodal Projector (mmproj) & Multi-Token Prediction (MTP) drafter
    if (cfg.arch == ModelArch::GEMMA4) {
        if (!opts_.mmproj_path.empty() && fs::exists(opts_.mmproj_path, ec)) {
            st = mm_.load(opts_.mmproj_path);
            if (!st) {
                cleanup_on_error();
                return st;
            }
        }
        if (!opts_.mtp_path.empty() && fs::exists(opts_.mtp_path, ec)) {
            st = mtp_.load(opts_.mtp_path, model_->config());
            if (!st) {
                cleanup_on_error();
                return st;
            }
        }
    } else if (cfg.arch == ModelArch::MUSE_GLIMMER) {
        if (!opts_.mmproj_path.empty() && fs::exists(opts_.mmproj_path, ec)) {
            st = mm_.load(opts_.mmproj_path);
            if (!st) {
                cleanup_on_error();
                return st;
            }
            if (mm_.projection_dim() != model_->config().n_embd) {
                cleanup_on_error();
                return Status::Error(
                    2,
                    "mmproj projection_dim (" + std::to_string(mm_.projection_dim()) +
                        ") does not match Muse-Glimmer n_embd (" +
                        std::to_string(model_->config().n_embd) + ")");
            }
        }
        if (!opts_.eagle_path.empty()) {
            st = muse_eagle_.load(opts_.eagle_path, kv_.config().max_context);
            if (!st) {
                cleanup_on_error();
                return st;
            }
            st = muse_eagle_.prepare_for_target(*model_, compute_stream_.get());
            if (!st) {
                cleanup_on_error();
                return st;
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        }
    }

    // Pre-capture static decode & tree-verify CUDA Graphs during load to eliminate first-prompt spike.
    // For Muse-Glimmer, skip eager M=8/16 tree-verify warmup when EAGLE is not loaded (--no-eagle).
    if (cfg.arch != ModelArch::MUSE_GLIMMER || muse_eagle_.is_loaded()) {
        st = model_->warmup_decode_graphs(kv_, compute_stream_.get());
        if (!st) {
            cleanup_on_error();
            return st;
        }
    }

    return Status::Ok();
}

void SonicEngine::cancel() {
    cancel_.store(true, std::memory_order_relaxed);
}

Status SonicEngine::prefill_prompt_with_multimodal(
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<MultimodalEmbeddings>& images,
    const std::vector<MultimodalEmbeddings>& audios,
    bool reuse_prefix,
    int& out_cached,
    ForwardResult& out_fwd) {

    const bool has_mm = !images.empty() || !audios.empty();
    out_cached = 0;

    EngineAuxState& aux = get_engine_aux(this);
    auto sync_and_clear_kv = [&]() {
        if (compute_stream_.get()) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        }
        kv_.clear();
    };
    auto cleanup_prefill_error = [&]() {
        if (compute_stream_.get()) {
            cudaStreamSynchronize(compute_stream_.get());
        }
        kv_.clear();
        aux.eagle_synced_tokens.clear();
        aux.eagle_prefill_ready = false;
        if (muse_eagle_.is_loaded()) {
            muse_eagle_.reset_kv(compute_stream_.get());
        }
    };

    if (!has_mm) {
        aux.eagle_prefill_ready = false;
        const int total = static_cast<int>(prompt_tokens.size());
        if (total > kv_.config().max_context) {
            return Status::Error(2, "Prompt length (" + std::to_string(total) +
                                        ") exceeds KV cache max_context (" +
                                        std::to_string(kv_.config().max_context) + ")");
        }
        const bool track_eagle = aux.want_eagle_prefill && muse_eagle_.is_loaded() &&
                                 model_->config().arch == ModelArch::MUSE_GLIMMER &&
                                 total <= muse_eagle_.config().max_context;
        const bool muse_greedy_last = aux.want_greedy_prefill &&
                                      model_->config().arch == ModelArch::MUSE_GLIMMER;
        const int d_model = model_->config().n_embd;

        int start_pos = 0;
        if (reuse_prefix) {
            out_cached = kv_.match_prefix(prompt_tokens);
            if (out_cached > 0) {
                kv_.truncate(out_cached, compute_stream_.get());
                start_pos = out_cached;
            } else {
                sync_and_clear_kv();
            }
        } else {
            sync_and_clear_kv();
        }

        if (track_eagle) {
            aux.ensure_eagle_buffers(d_model);
            if (start_pos > 0) {
                const int esync = static_cast<int>(aux.eagle_synced_tokens.size());
                const bool eagle_prefix_ok =
                    (start_pos <= esync) &&
                    (muse_eagle_.kv_len() >= start_pos - 1) &&
                    std::equal(prompt_tokens.begin(), prompt_tokens.begin() + start_pos,
                               aux.eagle_synced_tokens.begin());
                if (eagle_prefix_ok && start_pos == esync && muse_eagle_.kv_len() == start_pos - 1 &&
                    start_pos < total) {
                    // Exact end-of-previous-turn match: d_eagle_h_{low,mid,high}_last already hold h[start_pos - 1]!
                    Status est = muse_eagle_.advance_kv(*model_,
                                                        aux.d_eagle_h_low_last.as<float>(),
                                                        aux.d_eagle_h_mid_last.as<float>(),
                                                        aux.d_eagle_h_high_last.as<float>(),
                                                        &prompt_tokens[static_cast<size_t>(start_pos)],
                                                        1, start_pos - 1, compute_stream_.get());
                    if (!est) { cleanup_prefill_error(); return est; }
                } else if (eagle_prefix_ok) {
                    // Partial prefix match: back up 1 token to refresh h[start_pos - 1] cleanly
                    start_pos = std::max(0, start_pos - 1);
                    out_cached = start_pos;
                    kv_.truncate(start_pos, compute_stream_.get());
                    muse_eagle_.truncate_kv(start_pos, compute_stream_.get());
                } else {
                    start_pos = 0;
                    out_cached = 0;
                    sync_and_clear_kv();
                    muse_eagle_.reset_kv(compute_stream_.get());
                }
            } else {
                muse_eagle_.reset_kv(compute_stream_.get());
            }

            constexpr int EAGLE_CHUNK = 64;
            for (int off = start_pos; off < total; off += EAGLE_CHUNK) {
                const int n = std::min(EAGLE_CHUNK, total - off);
                const bool is_last = (off + n == total);
                ForwardRequest req;
                req.tokens = prompt_tokens.data() + off;
                req.n_tokens = n;
                req.start_pos = off;
                req.return_all_logits = false;
                req.return_all_hidden = true;
                req.greedy_argmax_only = (is_last && muse_greedy_last);
                req.skip_logits = !is_last;
                Status st = model_->forward(req, kv_, compute_stream_.get(), out_fwd);
                if (!st) { cleanup_prefill_error(); return st; }
                if (out_fwd.d_h_nextn == nullptr) {
                    cleanup_prefill_error();
                    return Status::Error(3, "Model forward did not return d_h_nextn for SonicMuseEagle prefill");
                }
                const float* h_high_seq = out_fwd.d_h_nextn;
                const float* h_low_seq  = (out_fwd.d_h_low != nullptr) ? out_fwd.d_h_low : h_high_seq;
                const float* h_mid_seq  = (out_fwd.d_h_mid != nullptr) ? out_fwd.d_h_mid : h_high_seq;
                const int n_pairs = is_last ? (n - 1) : n;
                if (n_pairs > 0) {
                    Status est = muse_eagle_.advance_kv(*model_, h_low_seq, h_mid_seq, h_high_seq,
                                                        prompt_tokens.data() + off + 1,
                                                        n_pairs, off, compute_stream_.get());
                    if (!est) { cleanup_prefill_error(); return est; }
                }
                if (is_last) {
                    aux.save_eagle_last_row(h_low_seq, h_mid_seq, h_high_seq,
                                            n - 1, d_model, compute_stream_.get());
                }
            }
            aux.eagle_synced_tokens = prompt_tokens;
            aux.eagle_prefill_ready = true;
        } else {
            aux.eagle_synced_tokens.clear();
            const int chunk_sz = (model_->config().arch == ModelArch::MUSE_GLIMMER) ? 64 : 1024;
            for (int off = start_pos; off < total; off += chunk_sz) {
                const int n = std::min(chunk_sz, total - off);
                const bool is_last = (off + n == total);
                ForwardRequest req;
                req.tokens = prompt_tokens.data() + off;
                req.n_tokens = n;
                req.start_pos = off;
                req.return_all_logits = false;
                req.greedy_argmax_only = (is_last && muse_greedy_last);
                req.skip_logits = !is_last;
                Status st = model_->forward(req, kv_, compute_stream_.get(), out_fwd);
                if (!st) { cleanup_prefill_error(); return st; }
            }
        }
        kv_.record_prefix_tokens(prompt_tokens);
        last_prompt_tokens_ = prompt_tokens;
        return Status::Ok();
    }

    // Multimodal sequence assembly: replace <|image|> / <|audio|> marker tokens with
    // Gemma 4 BOI/EOI (<|image> ... <image|>) / BOA/EOA (<|audio> ... <audio|>) framing
    // around projected GPU embeddings while keeping text tokens scaled by sqrt(n_embd)!
    sync_and_clear_kv();
    aux.eagle_prefill_ready = false;
    aux.eagle_synced_tokens.clear();
    const int d = model_->config().n_embd;
    const int32_t img_tok = tokenizer_.image_token_id();
    const int32_t aud_tok = tokenizer_.audio_token_id();
    const int32_t boi_tok = tokenizer_.boi_token_id();
    const int32_t eoi_tok = tokenizer_.eoi_token_id();
    const int32_t boa_tok = tokenizer_.boa_token_id();
    const int32_t eoa_tok = tokenizer_.eoa_token_id();

    std::vector<int32_t> expanded_tokens;
    std::vector<uint8_t> is_raw_mask;
    struct SliceCopy {
        int dst_row = 0;
        const float* src_gpu = nullptr;
        int n_rows = 0;
    };
    std::vector<SliceCopy> copies;

    auto append_mm_slice = [&](const MultimodalEmbeddings& emb,
                               int32_t open_tok,
                               int32_t close_tok,
                               int32_t marker_tok,
                               bool next_is_close) -> Status {
        if (emb.proj_dim != d) {
            return Status::Error(
                2,
                "Multimodal embedding dim (" + std::to_string(emb.proj_dim) +
                    ") does not match model n_embd (" + std::to_string(d) + ")");
        }
        const bool emit_open = (open_tok >= 0 && open_tok != marker_tok &&
                                (expanded_tokens.empty() || expanded_tokens.back() != open_tok));
        if (emit_open) {
            expanded_tokens.push_back(open_tok);
            is_raw_mask.push_back(0);
        }
        copies.push_back({static_cast<int>(expanded_tokens.size()), emb.d_embeddings.as<float>(), emb.n_tokens});
        for (int r = 0; r < emb.n_tokens; ++r) {
            expanded_tokens.push_back(0);
            is_raw_mask.push_back(1);
        }
        if (close_tok >= 0 && close_tok != marker_tok && !next_is_close) {
            expanded_tokens.push_back(close_tok);
            is_raw_mask.push_back(0);
        }
        return Status::Ok();
    };

    size_t img_idx = 0;
    size_t aud_idx = 0;
    for (size_t ti = 0; ti < prompt_tokens.size(); ++ti) {
        const int32_t tok = prompt_tokens[ti];
        if (img_tok >= 0 && tok == img_tok && img_idx < images.size()) {
            const bool next_is_eoi = (eoi_tok >= 0 && ti + 1 < prompt_tokens.size() && prompt_tokens[ti + 1] == eoi_tok);
            Status mst = append_mm_slice(images[img_idx++], boi_tok, eoi_tok, img_tok, next_is_eoi);
            if (!mst) return mst;
        } else if (aud_tok >= 0 && tok == aud_tok && aud_idx < audios.size()) {
            const bool next_is_eoa = (eoa_tok >= 0 && ti + 1 < prompt_tokens.size() && prompt_tokens[ti + 1] == eoa_tok);
            Status mst = append_mm_slice(audios[aud_idx++], boa_tok, eoa_tok, aud_tok, next_is_eoa);
            if (!mst) return mst;
        } else {
            expanded_tokens.push_back(tok);
            is_raw_mask.push_back(0);
        }
    }

    // If user passed images/audios without explicit markers, append them cleanly framed
    while (img_idx < images.size()) {
        Status mst = append_mm_slice(images[img_idx++], boi_tok, eoi_tok, img_tok, false);
        if (!mst) return mst;
    }
    while (aud_idx < audios.size()) {
        Status mst = append_mm_slice(audios[aud_idx++], boa_tok, eoa_tok, aud_tok, false);
        if (!mst) return mst;
    }

    const int total = static_cast<int>(expanded_tokens.size());
    if (total > kv_.config().max_context) {
        cleanup_prefill_error();
        return Status::Error(2, "Multimodal prompt length (" + std::to_string(total) +
                                    ") exceeds KV cache max_context (" +
                                    std::to_string(kv_.config().max_context) + ")");
    }

    const bool is_muse = (model_->config().arch == ModelArch::MUSE_GLIMMER);
    const bool track_eagle_mm = is_muse && aux.want_eagle_prefill && muse_eagle_.is_loaded() &&
                                total <= muse_eagle_.config().max_context;
    const bool muse_greedy_last = is_muse && aux.want_greedy_prefill;
    const bool norm_mm_embd = model_->config().norm_embeddings;

    // Chunk multimodal prefill into 64-token slices on Muse-Glimmer (1.63 MiB scratch, matching
    // MuseGlimmerModel's prefill scratch & EAGLE-3 chunking) and 1024-token slices on Gemma 4.
    const int chunk_sz = is_muse ? 64 : 1024;
    const int chunk_cap = std::max(1, std::min(total, chunk_sz));
    const size_t mm_need_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(d) * sizeof(float);
    if (d_mm_mixed_.size() < mm_need_bytes) {
        d_mm_mixed_.allocate(mm_need_bytes);
    }

    if (track_eagle_mm) {
        aux.ensure_eagle_buffers(d);
        aux.ensure_eagle_mm_buffer(d, chunk_sz);
        muse_eagle_.reset_kv(compute_stream_.get());
    }

    for (int off = 0; off < total; off += chunk_sz) {
        const int n = std::min(chunk_sz, total - off);
        const bool is_last = (off + n == total);
        bool chunk_has_mm = false;
        for (const auto& c : copies) {
            const int c_start = c.dst_row;
            const int c_end   = c.dst_row + c.n_rows;
            const int ov_start = std::max(off, c_start);
            const int ov_end   = std::min(off + n, c_end);
            if (ov_start < ov_end) {
                chunk_has_mm = true;
                const int copy_rows = ov_end - ov_start;
                const int dst_local = ov_start - off;
                const int src_local = ov_start - c_start;
                SONIC_CUDA_CHECK(cudaMemcpyAsync(
                    d_mm_mixed_.as<float>() + static_cast<size_t>(dst_local) * d,
                    c.src_gpu + static_cast<size_t>(src_local) * d,
                    static_cast<size_t>(copy_rows) * static_cast<size_t>(d) * sizeof(float),
                    cudaMemcpyDeviceToDevice, compute_stream_.get()));
            }
        }

        ForwardRequest req;
        req.tokens = expanded_tokens.data() + off;
        req.d_raw_embeddings = chunk_has_mm ? d_mm_mixed_.as<float>() : nullptr;
        req.is_raw_embd_mask = chunk_has_mm ? (is_raw_mask.data() + off) : nullptr;
        req.n_tokens = n;
        req.start_pos = off;
        if (track_eagle_mm) {
            req.return_all_logits = false;
            req.return_all_hidden = true;
            req.greedy_argmax_only = (is_last && muse_greedy_last);
            req.skip_logits = !is_last;
        } else {
            req.return_all_logits = false;
            req.greedy_argmax_only = (is_last && muse_greedy_last);
            req.skip_logits = !is_last;
        }
        Status st = model_->forward(req, kv_, compute_stream_.get(), out_fwd);
        if (!st) { cleanup_prefill_error(); return st; }

        if (track_eagle_mm) {
            if (out_fwd.d_h_nextn == nullptr) {
                cleanup_prefill_error();
                return Status::Error(3, "Model forward did not return d_h_nextn for SonicMuseEagle multimodal prefill");
            }
            const float* h_high_seq = out_fwd.d_h_nextn;
            const float* h_low_seq  = (out_fwd.d_h_low != nullptr) ? out_fwd.d_h_low : h_high_seq;
            const float* h_mid_seq  = (out_fwd.d_h_mid != nullptr) ? out_fwd.d_h_mid : h_high_seq;
            const int n_pairs = is_last ? (n - 1) : n;
            if (n_pairs > 0) {
                float* d_next_embd = aux.d_eagle_mm_next_embd.as<float>();
                Status gst = model_->gather_normed_embeddings_gpu(
                    expanded_tokens.data() + off + 1, n_pairs, d_next_embd, compute_stream_.get());
                if (!gst) { cleanup_prefill_error(); return gst; }

                const int next_win_s = off + 1;
                const int next_win_e = off + 1 + n_pairs;
                for (const auto& c : copies) {
                    const int ov_s = std::max(next_win_s, c.dst_row);
                    const int ov_e = std::min(next_win_e, c.dst_row + c.n_rows);
                    if (ov_s < ov_e) {
                        const int cnt = ov_e - ov_s;
                        const int dst_pair_idx = ov_s - next_win_s;
                        const int src_emb_idx  = ov_s - c.dst_row;
                        const float* src_ptr = c.src_gpu + static_cast<size_t>(src_emb_idx) * static_cast<size_t>(d);
                        float* dst_ptr = d_next_embd + static_cast<size_t>(dst_pair_idx) * static_cast<size_t>(d);
                        if (norm_mm_embd) {
                            kernels::rms_norm(src_ptr, nullptr, dst_ptr, cnt, d,
                                              model_->config().rms_eps, 1.0f, compute_stream_.get());
                        } else {
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                                dst_ptr, src_ptr,
                                static_cast<size_t>(cnt) * static_cast<size_t>(d) * sizeof(float),
                                cudaMemcpyDeviceToDevice, compute_stream_.get()));
                        }
                    }
                }

                Status est = muse_eagle_.advance_kv_f32_embd(
                    h_low_seq, h_mid_seq, h_high_seq, d_next_embd,
                    n_pairs, off, compute_stream_.get());
                if (!est) { cleanup_prefill_error(); return est; }
            }
            if (is_last) {
                aux.save_eagle_last_row(h_low_seq, h_mid_seq, h_high_seq,
                                        n - 1, d, compute_stream_.get());
            }
        }
    }
    if (track_eagle_mm && total > 0) {
        aux.eagle_prefill_ready = true;
    }
    last_prompt_tokens_ = expanded_tokens;
    return Status::Ok();
}

Status SonicEngine::generate(const GenerateRequest& req,
                             GenerateResult& out,
                             const TokenCallback& on_token) try {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!model_) return Status::Error(1, "No model loaded");

    cancel_.store(false, std::memory_order_relaxed);
    active_seqs_.store(1, std::memory_order_relaxed);
    out = GenerateResult{};

    // 1. Encode multimodal inputs if any
    std::vector<MultimodalEmbeddings> img_embs;
    std::vector<MultimodalEmbeddings> aud_embs;
    for (const auto& p : req.image_paths) {
        if (!mm_.is_loaded()) return Status::Error(2, "Image supplied but mmproj is not loaded");
        MultimodalEmbeddings e;
        Status st = mm_.encode_image_file(p, compute_stream_.get(), e);
        if (!st) { active_seqs_.store(0); return st; }
        out.vision_encode_ms += e.encode_ms;
        img_embs.push_back(std::move(e));
    }
    for (const auto& p : req.audio_paths) {
        if (!mm_.is_loaded()) return Status::Error(2, "Audio supplied but mmproj is not loaded");
        MultimodalEmbeddings e;
        Status st = mm_.encode_audio_file(p, compute_stream_.get(), e);
        if (!st) { active_seqs_.store(0); return st; }
        out.audio_encode_ms += e.encode_ms;
        aud_embs.push_back(std::move(e));
    }

    // 2. Format prompt & tokenize
    std::string prompt_str = req.prompt;
    if (!req.messages.empty()) {
        prompt_str = tokenizer_.format_chat(req.messages, req.tools_json, true, req.enable_thinking);
    }
    std::vector<int32_t> prompt_tokens = tokenizer_.encode(prompt_str, tokenizer_.add_bos_default(), true);
    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(tokenizer_.bos_id());
    }
    out.prompt_tokens = static_cast<int>(prompt_tokens.size());

    // 3. Prefill
    const int vocab_size = model_->config().n_vocab;
    const int d_model = model_->config().n_embd;
    const ModelArch arch = model_->config().arch;
    const bool is_gemma4 = (arch == ModelArch::GEMMA4);
    const bool mtp_kv_ok = !is_kv_k8v4(kv_.dtype());
    const bool greedy_mode = req.sampling.is_pure_greedy();
    const bool req_wants_spec = (req.use_mtp || req.use_spec_tree || req.use_spec_hybrid);
    const bool use_eagle = !is_gemma4 && muse_eagle_.is_loaded() && mtp_kv_ok &&
                           aud_embs.empty() && req_wants_spec;

    EngineAuxState& aux = get_engine_aux(this);
    aux.want_eagle_prefill = use_eagle;
    aux.want_greedy_prefill = greedy_mode;

    const auto t_pp0 = std::chrono::steady_clock::now();
    ForwardResult fwd{};
    int cached = 0;
    Status st = prefill_prompt_with_multimodal(
        prompt_tokens, img_embs, aud_embs,
        req.reuse_prefix_kv && !req.reset_kv, cached, fwd);
    aux.want_eagle_prefill = false;
    aux.want_greedy_prefill = false;
    if (!st) { active_seqs_.store(0); return st; }
    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    const auto t_pp1 = std::chrono::steady_clock::now();

    out.prefix_cached_tokens = cached;
    out.prompt_tokens = static_cast<int>(last_prompt_tokens_.size());
    out.prefill_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
    const int computed_pp = std::max(1, static_cast<int>(last_prompt_tokens_.size()) - cached);
    out.prefill_tok_per_sec = (out.prefill_ms > 0.0) ? (computed_pp * 1000.0 / out.prefill_ms) : 0.0;
    last_pp_tps_.store(out.prefill_tok_per_sec, std::memory_order_relaxed);

    // MTP natively supports both RepackedQ6K and SONIC_Q4_G32 tied embeddings via get_rows_sonic_q4_g32!
    const bool use_mtp = req.use_mtp && mtp_.is_loaded() && mtp_kv_ok && is_gemma4;
    const bool eagle_active = use_eagle && aux.eagle_prefill_ready;
    const bool use_self_spec = req.use_mtp && !use_mtp && !eagle_active &&
                               mtp_kv_ok && model_->supports_self_speculation();
    const bool use_hybrid = (req.use_spec_hybrid || use_self_spec || eagle_active) && mtp_kv_ok &&
                            (is_gemma4 || arch == ModelArch::MUSE_GLIMMER || model_->supports_self_speculation());
    const bool use_tree = req.use_spec_tree && use_mtp && greedy_mode;
    bool is_sonic_model = false;
    {
        std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
        is_sonic_model = (g_engine_sonic_files.find(this) != g_engine_sonic_files.end());
    }
    uint64_t spec_rng_state = (req.sampling.seed != 0)
                                  ? static_cast<uint64_t>(req.sampling.seed) ^ 0x9E3779B97F4A7C15ULL
                                  : (now_us() ^ 0xD1B54A32D192ED03ULL);
    if (use_mtp || eagle_active || use_self_spec || use_hybrid) mtp_.reset_stats();
    if (use_mtp) mtp_.prepare_for_prompt(prompt_tokens, compute_stream_.get());

    SuffixLookupDrafter suffix;
    if (eagle_active || use_hybrid) {
        const std::string user_turn_text = extract_user_turn_text(req);
        const std::vector<int32_t> user_prompt_tokens =
            user_turn_text.empty()
                ? std::vector<int32_t>{}
                : tokenizer_.encode(user_turn_text, false, false);
        if (use_hybrid) {
            suffix.reset(prompt_tokens);
            suffix.set_user_prompt_ci(user_prompt_tokens, tokenizer_);
        }
        if (eagle_active) {
            const float prompt_bias = query_eagle_prompt_bias();
            if (prompt_bias > 0.0f) {
                std::vector<int32_t> boost_ids;
                build_user_prompt_boost_ids(user_turn_text, user_prompt_tokens,
                                            tokenizer_, vocab_size, boost_ids);
                if (!boost_ids.empty()) {
                    Status bst = muse_eagle_.set_prompt_boost(
                        boost_ids, prompt_bias, compute_stream_.get());
                    if (!bst) {
                        muse_eagle_.clear_prompt_boost();
                    }
                } else {
                    muse_eagle_.clear_prompt_boost();
                }
            } else {
                muse_eagle_.clear_prompt_boost();
            }
        }
    } else if (muse_eagle_.is_loaded()) {
        muse_eagle_.clear_prompt_boost();
    }

    // Unified GPU token sampler supporting greedy fused IDs, Fast Hot-80K GPU logits, & full-vocab logits!
    std::vector<int32_t> recent_hot_buf;
    auto sample_row_from_fwd = [&](const ForwardResult& fr, int row, const std::vector<int32_t>& rec_vocab) -> int32_t {
        if (greedy_mode && fr.d_greedy_ids != nullptr) {
            int32_t gid = 0;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(&gid, fr.d_greedy_ids + row, sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            return gid;
        }
        if (fr.d_hot_logits != nullptr && fr.n_hot > 0 && fr.h_hot_ids != nullptr) {
            aux.ensure_hot_map(fr.h_hot_ids, fr.n_hot, vocab_size);
            if (req.sampling.has_penalties()) {
                aux.map_recent_to_hot(rec_vocab, recent_hot_buf);
            } else {
                recent_hot_buf.clear();
            }
            const int32_t hot_idx = kernels::sample_token_gpu(
                fr.d_hot_logits + static_cast<size_t>(row) * fr.n_hot,
                fr.n_hot, req.sampling, recent_hot_buf,
                d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
            return (hot_idx >= 0 && hot_idx < fr.n_hot) ? fr.h_hot_ids[hot_idx] : 0;
        }
        return kernels::sample_token_gpu(
            fr.d_logits + static_cast<size_t>(row) * vocab_size,
            vocab_size, req.sampling, rec_vocab,
            d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
    };

    // Sample first generated token from prefill's final row
    const auto t_tg0 = std::chrono::steady_clock::now();
    std::vector<int32_t> recent;
    const int prefill_last_row = std::max(0, fwd.n_out - 1);
    int32_t next_tok = sample_row_from_fwd(fwd, prefill_last_row, recent);

    StopStringStreamGuard stop_guard(req.stop_strings);
    bool stopped_by_eos_or_stop = false;
    bool stopped_by_callback = false;
    int32_t last_emitted_tok = next_tok;

    auto emit_token = [&](int32_t tok) -> bool {
        if (tokenizer_.is_eos(tok)) {
            stopped_by_eos_or_stop = true;
            out.finish_reason = "stop";
            if (on_token) {
                const auto now = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double, std::milli>(now - t_tg0).count();
                if (stop_guard.active() && stop_guard.streamed_len < out.text.size()) {
                    std::string tail = out.text.substr(stop_guard.streamed_len);
                    stop_guard.streamed_len = out.text.size();
                    if (!on_token({last_emitted_tok, tail, false, elapsed})) {
                        stopped_by_callback = true;
                        out.finish_reason = "cancelled";
                        return false;
                    }
                }
                on_token({tok, "", true, elapsed});
            }
            return false;
        }
        std::string piece = tokenizer_.decode_token(tok, true);
        const size_t prev_len = out.text.size();
        out.generated_tokens.push_back(tok);
        out.text.append(piece);
        last_emitted_tok = tok;
        recent.push_back(tok);
        if (recent.size() > 64) recent.erase(recent.begin());
        if (use_hybrid) suffix.push(tok);

        if (stop_guard.active()) {
            const size_t stop_pos = stop_guard.find_earliest_stop(out.text, prev_len);
            if (stop_pos != std::string::npos) {
                out.text.resize(stop_pos);
                stopped_by_eos_or_stop = true;
                out.finish_reason = "stop";
                if (on_token && stop_pos > stop_guard.streamed_len) {
                    const auto now = std::chrono::steady_clock::now();
                    std::string clean_prefix = out.text.substr(
                        stop_guard.streamed_len, stop_pos - stop_guard.streamed_len);
                    stop_guard.streamed_len = stop_pos;
                    if (!on_token({tok, clean_prefix, false,
                                   std::chrono::duration<double, std::milli>(now - t_tg0).count()})) {
                        stopped_by_callback = true;
                        out.finish_reason = "cancelled";
                    }
                }
                return false;
            }
            if (on_token) {
                const size_t safe_end = stop_guard.safe_stream_end(out.text);
                if (safe_end > stop_guard.streamed_len) {
                    const auto now = std::chrono::steady_clock::now();
                    std::string chunk = out.text.substr(
                        stop_guard.streamed_len, safe_end - stop_guard.streamed_len);
                    stop_guard.streamed_len = safe_end;
                    if (!on_token({tok, chunk, false,
                                   std::chrono::duration<double, std::milli>(now - t_tg0).count()})) {
                        stopped_by_callback = true;
                        out.finish_reason = "cancelled";
                        return false;
                    }
                }
            }
        } else if (on_token) {
            const auto now = std::chrono::steady_clock::now();
            if (!on_token({tok, piece, false, std::chrono::duration<double, std::milli>(now - t_tg0).count()})) {
                stopped_by_callback = true;
                out.finish_reason = "cancelled";
                return false;
            }
        }
        return static_cast<int>(out.generated_tokens.size()) < req.max_tokens;
    };

    int cur_pos = kv_.seq_len();
    bool keep_going = emit_token(next_tok);
    int last_suffix_streak = 0;
    const int self_max_k = (!is_gemma4 && req.mtp_draft_tokens <= 4)
                               ? 7
                               : std::clamp(req.mtp_draft_tokens, 3, 7);
    int self_k = std::clamp(5, 3, self_max_k);

    struct TreeModeCfg {
        int target_m = 16;
        int k_draft  = 11;
        int n_sib    = 5;
        int b_br     = 0;
        int d_br     = 0;
        bool eagle_prob = true;
        bool dyn_sib    = true;
    };
    static const TreeModeCfg tcfg = []() -> TreeModeCfg {
        std::string m = "eagle16";
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_TREE_MODE") == 0 && v) { m = v; std::free(v); }
#else
        if (const char* e = std::getenv("SONIC_TREE_MODE")) m = e;
#endif
        if (m == "16")           return {16, 8,  7, 0, 0, false, false};
        if (m == "16k10")        return {16, 10, 5, 0, 0, false, true};
        if (m == "16k11")        return {16, 11, 4, 0, 0, false, true};
        if (m == "16k12")        return {16, 12, 3, 0, 0, false, true};
        if (m == "16k9d2")       return {16, 9,  4, 2, 1, false, true};
        if (m == "16k8d2")       return {16, 8,  5, 2, 1, false, true};
        if (m == "16k9d3")       return {16, 9,  3, 3, 1, false, true};
        if (m == "20")           return {20, 13, 6, 3, 2, true,  true};
        if (m == "24")           return {24, 15, 7, 4, 2, true,  true};
        if (m == "24k14")        return {24, 14, 9, 0, 0, false, true};
        if (m == "32")           return {32, 15, 9, 4, 3, true,  true};
        if (m == "eagle16")      return {16, 11, 5, 0, 0, true,  true};
        if (m == "eagle16_br")   return {16, 11, 5, 2, 1, true,  true};
        if (m == "eagle16_nobr") return {16, 11, 5, 0, 0, true,  true};
        if (m == "eagle24")      return {24, 14, 7, 3, 2, true,  true};
        if (m == "eagle24_nobr") return {24, 14, 9, 0, 0, true,  true};
        if (m == "eagle32")      return {32, 15, 9, 4, 3, true,  true};
        return {16, 11, 5, 0, 0, true, true}; // "eagle16" adaptive 9..11 spine + active-fork siblings!
    }();
    static const int hybrid_max_m = []() {
        int hm = 32;
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_HYBRID_MAX_M") == 0 && v) { hm = std::atoi(v); std::free(v); }
#else
        if (const char* e = std::getenv("SONIC_HYBRID_MAX_M")) hm = std::atoi(e);
#endif
        return (hm == 16 || hm == 24 || hm == 32) ? hm : 32;
    }();
    static const bool prof_tree = []() {
        bool on = false;
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "SONIC_PROFILE") == 0 && v) { on = (v[0] == '1'); std::free(v); }
#else
        if (const char* e = std::getenv("SONIC_PROFILE")) on = (e[0] == '1');
#endif
        return on;
    }();

    // Helper: Populate `trie` up to `target_m` using raw-logit-margin ranked siblings (Pure MTP-Tree)
    // or true EAGLE-2 cumulative log-probability + batched branch frontier (Hybrid Suffix+MTP completion)!
    auto populate_eagle_mtp_trie = [&](SpecTrie& trie, int target_m) -> bool {
        if (!use_mtp || fwd.d_h_nextn == nullptr || trie.size >= target_m) return false;
        const bool is_hybrid_fill = (trie.size > 1);
        const int k_draft = is_hybrid_fill ? 12 : std::min(15, std::max(8, tcfg.k_draft));
        const int eff_b_br = is_hybrid_fill ? 3 : tcfg.b_br;
        const int eff_d_br = is_hybrid_fill ? 2 : tcfg.d_br;
        std::vector<int32_t> top1, top2;
        std::vector<float> logp1, logp2, raw_margins;
        Status dst = mtp_.draft_tokens_top2_lse(model_->token_embd_tensor(), next_tok,
                                                fwd.d_h_nextn, kv_, cur_pos, k_draft,
                                                compute_stream_.get(), top1, top2, logp1, logp2, &raw_margins);
        if (!dst || static_cast<int>(top1.size()) != k_draft) return false;

        if (!tcfg.eagle_prob && trie.size == 1) {
            // Fixed spine + un-softcapped raw-logit margin sibling layout (avoids tanh softcap margin compression!)
            const int ks = std::min(k_draft, target_m - 1);
            for (int i = 0; i < ks; ++i) {
                trie.add_child(i, top1[static_cast<size_t>(i)], target_m, -1);
            }
            std::vector<int> sib_steps;
            if (tcfg.dyn_sib) {
                std::vector<std::pair<float, int>> cand;
                for (int p = 0; p < ks - 1; ++p) {
                    const float margin = (p < static_cast<int>(raw_margins.size()))
                        ? raw_margins[static_cast<size_t>(p)]
                        : (logp1[static_cast<size_t>(p)] - logp2[static_cast<size_t>(p)]);
                    cand.push_back({margin + 0.35f * static_cast<float>(p), p});
                }
                std::sort(cand.begin(), cand.end());
                for (int i = 0; i < tcfg.n_sib && i < static_cast<int>(cand.size()); ++i) {
                    sib_steps.push_back(cand[static_cast<size_t>(i)].second);
                }
            } else {
                for (int p = 0; p < tcfg.n_sib && p < ks; ++p) sib_steps.push_back(p);
            }
            int sib_nodes[16]{};
            int n_added_sib = 0;
            for (int p : sib_steps) {
                const int idx = trie.add_child(p, top2[static_cast<size_t>(p)], target_m, -1);
                if (idx >= 0 && n_added_sib < 16) sib_nodes[n_added_sib++] = idx;
            }
            if (eff_b_br > 0 && eff_d_br > 0 && trie.size < target_m) {
                int32_t br_seeds[8]{}, br_steps[8]{}, br_pos[8]{}, br_par[8]{};
                int n_sel = 0;
                for (int b = 0; b < eff_b_br && b < n_added_sib && b < static_cast<int>(sib_steps.size()); ++b) {
                    const int p = sib_steps[static_cast<size_t>(b)];
                    if (p >= ks - 1) continue;
                    br_seeds[n_sel] = top2[static_cast<size_t>(p)];
                    br_steps[n_sel] = p;
                    br_pos[n_sel]   = cur_pos + p + 1;
                    br_par[n_sel]   = sib_nodes[b];
                    ++n_sel;
                }
                std::vector<int32_t> br_toks;
                if (n_sel > 0 &&
                    mtp_.draft_branches_batched(model_->token_embd_tensor(),
                                                br_seeds, br_steps, br_pos,
                                                n_sel, eff_d_br, kv_, compute_stream_.get(), br_toks) &&
                    static_cast<int>(br_toks.size()) == n_sel * eff_d_br) {
                    for (int s = 0; s < eff_d_br; ++s) {
                        for (int b = 0; b < n_sel; ++b) {
                            if (br_par[b] < 0) continue;
                            br_par[b] = trie.add_child(
                                br_par[b], br_toks[static_cast<size_t>(s * n_sel + b)], target_m, -1);
                        }
                    }
                }
            }
            trie.pad_to(target_m, top1.back());
            return true;
        }

        // Pure MTP-Tree Fast Path (trie.size == 1 && b_br == 0):
        // Adaptive 9..11 Spine + Margin-Ranked Siblings (eliminates premature spine truncation when the
        // tiny d=256 assistant has moderate margin on tokens the 42L target still accepts, while extending
        // spine to 11 on high-confidence algebra/code spans and widening to 6 siblings on ambiguous lines!).
        if (tcfg.eagle_prob && trie.size == 1 && tcfg.b_br == 0) {
            int plausible_forks = 0;
            int tight_forks = 0;
            for (int p = 0; p < std::min(9, k_draft - 1); ++p) {
                if (top2[static_cast<size_t>(p)] == top1[static_cast<size_t>(p)]) continue;
                const float m = logp1[static_cast<size_t>(p)] - logp2[static_cast<size_t>(p)];
                if (m < 3.6f) ++plausible_forks;
                if (m < 1.35f) ++tight_forks;
            }
            const int max_slots = target_m - 1;
            int ks = std::min(k_draft, (target_m <= 16) ? 10 : std::min(14, max_slots - 6));
            if (target_m <= 16) {
                if (plausible_forks <= 3 && k_draft >= 11) {
                    ks = 11; // Confident span -> 11 spine + 4 siblings!
                } else if (tight_forks >= 6) {
                    ks = 9;  // Multi-fork code line -> 9 spine + 6 siblings!
                }
            }
            for (int i = 0; i < ks; ++i) {
                trie.add_child(i, top1[static_cast<size_t>(i)], target_m, -1);
            }
            std::vector<std::pair<float, int>> cand;
            cand.reserve(static_cast<size_t>(ks));
            for (int p = 0; p < ks - 1; ++p) {
                if (top2[static_cast<size_t>(p)] == top1[static_cast<size_t>(p)]) continue;
                const float margin = logp1[static_cast<size_t>(p)] - logp2[static_cast<size_t>(p)];
                cand.push_back({margin + 0.25f * static_cast<float>(p), p});
            }
            std::sort(cand.begin(), cand.end());
            for (const auto& [sc, p] : cand) {
                (void)sc;
                if (trie.size >= target_m) break;
                trie.add_child(p, top2[static_cast<size_t>(p)], target_m, -1);
            }
            trie.pad_to(target_m, top1.back());
            return true;
        }

        // Compute exact cumulative spine & sibling log-probabilities for EAGLE-2 / Hybrid frontier completion!
        float cum_spine[17]{};
        cum_spine[0] = 0.0f;
        float sib_cum_score[16]{};
        float step_margin[16]{};
        for (int s = 0; s < k_draft; ++s) {
            step_margin[s] = std::max(0.0f, logp1[static_cast<size_t>(s)] - logp2[static_cast<size_t>(s)]);
            cum_spine[s + 1] = cum_spine[s] + logp1[static_cast<size_t>(s)];
            sib_cum_score[s] = (top2[static_cast<size_t>(s)] != top1[static_cast<size_t>(s)])
                ? (cum_spine[s] + logp2[static_cast<size_t>(s)])
                : -1e20f;
        }

        // Adaptive Depth-2/3 Batched Branch Expansion:
        // Only launch the branch graph when an early fork (s <= 3) has low margin (< 1.15)
        // AND its continuation score beats the top-(target_m - 1) cutoff!
        int br_step_for_b[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        int sib_to_b[16];
        std::fill(std::begin(sib_to_b), std::end(sib_to_b), -1);
        std::vector<int32_t> br_toks;
        int n_br_active = 0;
        const int rem_slots = target_m - trie.size;

        if (eff_b_br > 0 && eff_d_br > 0 && rem_slots >= 6) {
            std::vector<float> base_scores;
            base_scores.reserve(static_cast<size_t>(2 * k_draft));
            for (int s = 0; s < k_draft; ++s) {
                base_scores.push_back(cum_spine[s + 1]);
                if (sib_cum_score[s] > -1e10f) base_scores.push_back(sib_cum_score[s]);
            }
            std::sort(base_scores.begin(), base_scores.end(), std::greater<float>());
            const float cutoff = (rem_slots - 1 < static_cast<int>(base_scores.size()))
                ? base_scores[static_cast<size_t>(rem_slots - 1)]
                : -1e20f;

            std::vector<std::pair<float, int>> cand_sibs;
            for (int s = 0; s < std::min(4, k_draft - 1); ++s) {
                if (step_margin[s] < 1.15f &&
                    sib_cum_score[s] - 0.18f > cutoff &&
                    sib_cum_score[s] > -1.75f) {
                    cand_sibs.push_back({sib_cum_score[s], s});
                }
            }
            std::sort(cand_sibs.begin(), cand_sibs.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

            int32_t br_seeds[8]{}, br_steps[8]{}, br_pos[8]{};
            for (int b = 0; b < eff_b_br && b < static_cast<int>(cand_sibs.size()); ++b) {
                const int s = cand_sibs[static_cast<size_t>(b)].second;
                br_seeds[n_br_active] = top2[static_cast<size_t>(s)];
                br_steps[n_br_active] = s;
                br_pos[n_br_active]   = cur_pos + s + 1;
                br_step_for_b[n_br_active] = s;
                sib_to_b[s] = n_br_active;
                ++n_br_active;
            }
            if (n_br_active > 0) {
                const int fixed_b = eff_b_br;
                for (int b = n_br_active; b < fixed_b; ++b) {
                    br_seeds[b] = br_seeds[0];
                    br_steps[b] = br_steps[0];
                    br_pos[b]   = br_pos[0];
                }
                if (!mtp_.draft_branches_batched(model_->token_embd_tensor(),
                                                 br_seeds, br_steps, br_pos,
                                                 fixed_b, eff_d_br, kv_, compute_stream_.get(), br_toks) ||
                    static_cast<int>(br_toks.size()) != fixed_b * eff_d_br) {
                    n_br_active = 0;
                    std::fill(std::begin(sib_to_b), std::end(sib_to_b), -1);
                }
            }
        }

        // Best-First EAGLE-2 Node Selection, followed by SPINE-FIRST Contiguous Trie Layout!
        // Placing selected spine nodes at contiguous indices 1..K_sel guarantees node_idx == depth
        // (100% identical FlashAttention warp-reduction order to linear verification AND 0-copy KV on spine hits!).
        if (trie.size == 1) {
            struct CandSel {
                float score;
                int   kind; // 0 = spine step s, 1 = sibling at step s, 2 = branch b at sub-step sub
                int   idx;
                int   sub;
            };
            std::vector<CandSel> pool;
            pool.reserve(48);
            pool.push_back({cum_spine[1], 0, 0, 0});
            if (sib_cum_score[0] > -1e10f) pool.push_back({sib_cum_score[0], 1, 0, 0});

            int sel_spine_len = 0;
            std::vector<int> sel_sibs;
            struct BrSel { int b; int sub; int sib_step; };
            std::vector<BrSel> sel_brs;
            int chosen_cnt = 0;

            while (chosen_cnt < target_m - 1 && !pool.empty()) {
                size_t best_k = 0;
                for (size_t k = 1; k < pool.size(); ++k) {
                    if (pool[k].score > pool[best_k].score) best_k = k;
                }
                const CandSel cur = pool[best_k];
                pool[best_k] = pool.back();
                pool.pop_back();
                ++chosen_cnt;

                if (cur.kind == 0) {
                    sel_spine_len = cur.idx + 1;
                    const int ns = cur.idx + 1;
                    if (ns < k_draft) {
                        pool.push_back({cum_spine[ns + 1], 0, ns, 0});
                        if (sib_cum_score[ns] > -1e10f) pool.push_back({sib_cum_score[ns], 1, ns, 0});
                    }
                } else if (cur.kind == 1) {
                    sel_sibs.push_back(cur.idx);
                    const int b = sib_to_b[cur.idx];
                    if (b >= 0 && b < n_br_active) {
                        pool.push_back({cur.score - 0.18f, 2, b, 0});
                    }
                } else {
                    sel_brs.push_back({cur.idx, cur.sub, br_step_for_b[cur.idx]});
                    if (cur.sub + 1 < tcfg.d_br) {
                        pool.push_back({cur.score - 0.22f, 2, cur.idx, cur.sub + 1});
                    }
                }
            }
            if (sel_spine_len == 0) sel_spine_len = 1;

            // 1. Contiguous spine 1 .. sel_spine_len
            int spine_node[17]{};
            spine_node[0] = 0;
            for (int s = 0; s < sel_spine_len; ++s) {
                spine_node[s + 1] = trie.add_child(spine_node[s], top1[static_cast<size_t>(s)], target_m, -1);
            }
            // 2. Selected siblings
            int sib_node[16];
            std::fill(std::begin(sib_node), std::end(sib_node), -1);
            for (int s : sel_sibs) {
                if (s <= sel_spine_len) {
                    sib_node[s] = trie.add_child(spine_node[s], top2[static_cast<size_t>(s)], target_m, -1);
                }
            }
            // 3. Selected depth-2/3 branch continuations in ascending sub-step order
            std::sort(sel_brs.begin(), sel_brs.end(),
                      [](const BrSel& a, const BrSel& b) { return a.sub < b.sub; });
            int br_tail_node[8];
            for (int b = 0; b < 8; ++b) {
                const int stp = br_step_for_b[b];
                br_tail_node[b] = (stp >= 0 && stp < 16) ? sib_node[stp] : -1;
            }
            const int fixed_b = tcfg.b_br;
            for (const auto& br : sel_brs) {
                const int par = br_tail_node[br.b];
                if (par >= 0) {
                    const int32_t ctok = br_toks[static_cast<size_t>(br.sub * fixed_b + br.b)];
                    br_tail_node[br.b] = trie.add_child(par, ctok, target_m, -1);
                }
            }
            trie.pad_to(target_m, top1.back());
            return true;
        }

        // Hybrid suffix-prefilled trie completion: best-first frontier into remaining slots!
        struct FrontierNode {
            float   score;
            int     parent_node;
            int32_t tok;
            int     kind; // 0 = spine step `idx`, 1 = sibling at step `idx`, 2 = branch `b` at sub-step `sub`
            int     idx;
            int     sub;
        };
        std::vector<FrontierNode> frontier;
        frontier.reserve(48);
        auto push_cand = [&](FrontierNode fn) { frontier.push_back(fn); };

        push_cand({cum_spine[1], 0, top1[0], 0, 0, 0});
        if (sib_cum_score[0] > -1e10f) {
            push_cand({sib_cum_score[0], 0, top2[0], 1, 0, 0});
        }

        const int fixed_b = eff_b_br;
        while (trie.size < target_m && !frontier.empty()) {
            size_t best_k = 0;
            for (size_t k = 1; k < frontier.size(); ++k) {
                if (frontier[k].score > frontier[best_k].score) best_k = k;
            }
            const FrontierNode cur = frontier[best_k];
            frontier[best_k] = frontier.back();
            frontier.pop_back();

            const int u = trie.add_child(cur.parent_node, cur.tok, target_m, -1);
            if (u < 0) continue;

            if (cur.kind == 0) {
                const int next_s = cur.idx + 1;
                if (next_s < k_draft) {
                    push_cand({cum_spine[next_s + 1], u, top1[static_cast<size_t>(next_s)], 0, next_s, 0});
                    if (sib_cum_score[next_s] > -1e10f) {
                        push_cand({sib_cum_score[next_s], u, top2[static_cast<size_t>(next_s)], 1, next_s, 0});
                    }
                }
            } else if (cur.kind == 1) {
                const int b = sib_to_b[cur.idx];
                if (b >= 0 && b < n_br_active) {
                    const int32_t ctok = br_toks[static_cast<size_t>(0 * fixed_b + b)];
                    push_cand({cur.score - 0.18f, u, ctok, 2, b, 0});
                }
            } else if (cur.kind == 2) {
                const int next_sub = cur.sub + 1;
                if (next_sub < eff_d_br) {
                    const int32_t ctok = br_toks[static_cast<size_t>(next_sub * fixed_b + cur.idx)];
                    push_cand({cur.score - 0.22f, u, ctok, 2, cur.idx, next_sub});
                }
            }
        }
        trie.pad_to(target_m, top1.back());
        return true;
    };

    // 4. Autoregressive Decode Loop (Unified Multi-Branch Suffix-Trie + L2 EAGLE-2 MTP-Tree + Linear MTP!)
    const int eagle_max_ctx = eagle_active ? muse_eagle_.config().max_context : kv_.config().max_context;
    while (keep_going && !cancel_.load(std::memory_order_relaxed) &&
           cur_pos + 1 < kv_.config().max_context) {
        const int rem_toks = req.max_tokens - static_cast<int>(out.generated_tokens.size());
        const bool can_spec = (rem_toks > 1 && cur_pos + 34 < kv_.config().max_context &&
                               (!eagle_active || cur_pos + 34 < eagle_max_ctx));

        // Muse-Glimmer Multi-Layer EAGLE-3 / Self-Speculative / Hybrid Suffix-Trie Path:
        // Unified 8/16-Node SpecTrie for BOTH Greedy & Lossless Multi-Branch Stochastic EAGLE-2/3 Tree Verification!
        if (!is_gemma4 && can_spec && (eagle_active || use_self_spec || use_hybrid)) {
            SpecTrie trie;
            std::vector<SuffixBranch> suf_branches;
            int target_m = 0;
            int trie_real_size = 1;
            int spine_len = 0;
            bool used_self_draft = false;

            if (eagle_active) {
                build_eagle_spec_trie(muse_eagle_, *model_,
                                      aux.d_eagle_h_low_last.as<float>(),
                                      aux.d_eagle_h_mid_last.as<float>(),
                                      aux.d_eagle_h_high_last.as<float>(),
                                      next_tok, cur_pos - 1, compute_stream_.get(),
                                      suffix, use_hybrid, last_suffix_streak,
                                      trie, suf_branches, target_m, trie_real_size);
            } else {
                build_muse_spec_trie(model_.get(), kv_, compute_stream_.get(), suffix,
                                     use_self_spec, use_hybrid, is_sonic_model,
                                     next_tok, cur_pos, rem_toks, self_k, last_suffix_streak,
                                     trie, suf_branches, target_m, trie_real_size,
                                     spine_len, used_self_draft);
            }

            if (target_m > 0 && trie.size == target_m) {
                const int old_cur_pos = cur_pos;
                const int32_t old_root_tok = next_tok;

                ForwardRequest vreq;
                vreq.tokens = trie.toks;
                vreq.tree_depths = trie.depths;
                vreq.tree_masks = trie.masks;
                vreq.n_tokens = target_m;
                vreq.start_pos = cur_pos;
                vreq.return_all_logits = true;
                vreq.greedy_argmax_only = greedy_mode;
                st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
                if (!st) break;

                int accepted_nodes[32]{};
                int32_t accepted_toks[32]{};
                int n_accepted = 0;
                int last_node = 0;
                int matched_suf_branch = -1;
                int n_suf_accepted = 0;
                int32_t bonus_tok = 0;

                if (greedy_mode) {
                    int32_t target_preds[32]{};
                    if (fwd.d_greedy_ids) {
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, fwd.d_greedy_ids,
                                                         static_cast<size_t>(target_m) * sizeof(int32_t),
                                                         cudaMemcpyDeviceToHost, compute_stream_.get()));
                    } else {
                        int32_t* d_ids = reinterpret_cast<int32_t*>(
                            static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
                        kernels::argmax_batch_gpu(fwd.d_logits, target_m, vocab_size,
                                                  d_ids, d_sample_scratch_.data(), compute_stream_.get());
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, d_ids,
                                                         static_cast<size_t>(target_m) * sizeof(int32_t),
                                                         cudaMemcpyDeviceToHost, compute_stream_.get()));
                    }
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));

                    // Harvest Online 2D Lookahead bigrams/trigrams from ALL verified & rejected nodes before emit_token!
                    if (use_hybrid) {
                        suffix.record_verified_trie(trie.toks, trie.parent, target_preds, trie_real_size);
                    }

                    bonus_tok = target_preds[0];
                    while (true) {
                        const int32_t pred = target_preds[last_node];
                        int matched_child = -1;
                        for (int c = last_node + 1; c < target_m; ++c) {
                            if (trie.parent[c] == last_node && trie.toks[c] == pred) {
                                matched_child = c;
                                break;
                            }
                        }
                        if (matched_child < 0) {
                            bonus_tok = pred;
                            break;
                        }
                        accepted_nodes[n_accepted] = matched_child;
                        accepted_toks[n_accepted] = pred;
                        ++n_accepted;
                        if (trie.branch_tag[matched_child] >= 0) {
                            matched_suf_branch = trie.branch_tag[matched_child];
                            ++n_suf_accepted;
                        }
                        last_node = matched_child;
                        keep_going = emit_token(pred);
                        if (!keep_going) break;
                    }
                } else {
                    const bool use_hot_verify = (fwd.d_hot_logits != nullptr && fwd.n_hot > 0 && fwd.h_hot_ids != nullptr);
                    const float* d_src_logits = use_hot_verify ? fwd.d_hot_logits : fwd.d_logits;
                    const int V_verify = use_hot_verify ? fwd.n_hot : vocab_size;
                    if (d_src_logits == nullptr || V_verify <= 0) {
                        st = Status::Error(4, "Model forward did not return logits for stochastic tree verification");
                        break;
                    }
                    if (use_hot_verify) {
                        aux.ensure_hot_map(fwd.h_hot_ids, fwd.n_hot, vocab_size);
                    }
                    if (use_hot_verify && V_verify > 512 && target_m <= EngineAuxState::kTreeMaxM) {
                        aux.ensure_tree_topk_buffers();
                        int32_t* h_extra_ids = aux.h_topk_extra_ids();
                        int n_extra = 0;
                        auto push_unique_hot = [&](int32_t vid) {
                            if (vid < 0 || vid >= vocab_size ||
                                vid >= static_cast<int>(aux.vocab_to_hot.size())) {
                                return;
                            }
                            const int32_t hi = aux.vocab_to_hot[static_cast<size_t>(vid)];
                            if (hi < 0 || hi >= V_verify) return;
                            for (int e = 0; e < n_extra; ++e) {
                                if (h_extra_ids[e] == hi) return;
                            }
                            if (n_extra < EngineAuxState::kTreeMaxExtra) {
                                h_extra_ids[n_extra++] = hi;
                            }
                        };
                        if (req.sampling.has_penalties()) {
                            for (int32_t vid : recent) push_unique_hot(vid);
                        }
                        const int gather_lim = std::min(std::max(1, trie_real_size), target_m);
                        for (int c = 0; c < gather_lim; ++c) {
                            push_unique_hot(trie.toks[c]);
                        }
                        if (n_extra > 0) {
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                                aux.d_topk_extra_ids(), h_extra_ids,
                                static_cast<size_t>(n_extra) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_.get()));
                        }
                        kernels::muse_hot_logits_topk_gather_gpu(
                            d_src_logits, target_m, V_verify, EngineAuxState::kTreeTopK,
                            aux.d_topk_extra_ids(), n_extra,
                            aux.d_topk_vals(), aux.d_topk_ids(), aux.d_topk_extra_vals(),
                            compute_stream_.get());

                        const size_t topk_elems =
                            static_cast<size_t>(target_m) * static_cast<size_t>(EngineAuxState::kTreeTopK);
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(
                            aux.h_topk_vals(), aux.d_topk_vals(),
                            topk_elems * sizeof(float),
                            cudaMemcpyDeviceToHost, compute_stream_.get()));
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(
                            aux.h_topk_ids(), aux.d_topk_ids(),
                            topk_elems * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, compute_stream_.get()));
                        if (n_extra > 0) {
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                                aux.h_topk_extra_vals(), aux.d_topk_extra_vals(),
                                static_cast<size_t>(target_m) * static_cast<size_t>(n_extra) * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_.get()));
                        }
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));

                        bool need_full_fallback = false;
                        int fallback_u = 0;
                        verify_stochastic_tree_topk_cpu(
                            aux.h_topk_vals(), aux.h_topk_ids(), EngineAuxState::kTreeTopK,
                            h_extra_ids, aux.h_topk_extra_vals(), n_extra,
                            target_m, trie_real_size, V_verify,
                            trie, req.sampling, fwd.h_hot_ids, fwd.n_hot, vocab_size,
                            aux, recent, spec_rng_state, emit_token,
                            accepted_nodes, accepted_toks, n_accepted, last_node,
                            matched_suf_branch, n_suf_accepted, bonus_tok, keep_going,
                            need_full_fallback, fallback_u);
                        if (need_full_fallback && keep_going) {
                            const size_t total_floats =
                                static_cast<size_t>(target_m) * static_cast<size_t>(V_verify);
                            aux.ensure_pinned_tree_logits(total_floats);
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                                aux.h_pinned_tree_logits, d_src_logits,
                                total_floats * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_.get()));
                            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                            verify_stochastic_tree_cpu(
                                aux.h_pinned_tree_logits, target_m, trie_real_size, V_verify,
                                trie, req.sampling, use_hot_verify, fwd.h_hot_ids, fwd.n_hot, vocab_size,
                                aux, recent, spec_rng_state, emit_token,
                                accepted_nodes, accepted_toks, n_accepted, last_node,
                                matched_suf_branch, n_suf_accepted, bonus_tok, keep_going,
                                fallback_u);
                        }
                    } else {
                        const size_t total_floats = static_cast<size_t>(target_m) * static_cast<size_t>(V_verify);
                        aux.ensure_pinned_tree_logits(total_floats);
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(aux.h_pinned_tree_logits, d_src_logits,
                                                         total_floats * sizeof(float),
                                                         cudaMemcpyDeviceToHost, compute_stream_.get()));
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));

                        verify_stochastic_tree_cpu(
                            aux.h_pinned_tree_logits, target_m, trie_real_size, V_verify,
                            trie, req.sampling, use_hot_verify, fwd.h_hot_ids, fwd.n_hot, vocab_size,
                            aux, recent, spec_rng_state, emit_token,
                            accepted_nodes, accepted_toks, n_accepted, last_node,
                            matched_suf_branch, n_suf_accepted, bonus_tok, keep_going);
                    }
                }

                if (eagle_active) {
                    st = commit_eagle_verify_step(
                        muse_eagle_, *model_, aux, d_model, old_cur_pos, old_root_tok,
                        fwd.d_h_low, fwd.d_h_mid, fwd.d_h_nextn,
                        accepted_nodes, accepted_toks, n_accepted,
                        compute_stream_.get());
                    if (!st) break;
                    if (!aux.eagle_synced_tokens.empty()) {
                        aux.eagle_synced_tokens.push_back(old_root_tok);
                        for (int i = 0; i < n_accepted; ++i) {
                            aux.eagle_synced_tokens.push_back(accepted_toks[i]);
                        }
                    }
                }

                if (use_hybrid) {
                    last_suffix_streak = n_suf_accepted;
                    if (matched_suf_branch >= 0 &&
                        matched_suf_branch < static_cast<int>(suf_branches.size())) {
                        suffix.notify_accepted_match(
                            suf_branches[static_cast<size_t>(matched_suf_branch)].match_end,
                            n_suf_accepted);
                    }
                }

                // Keep adaptive self_k in [3..7] with ZERO cooldown stalls so we always pack M=8/M=16 cleanly!
                if (!eagle_active && used_self_draft && spine_len > 0) {
                    if (n_accepted >= spine_len) {
                        self_k = std::min(self_max_k, self_k + 1);
                    } else if (n_accepted <= 1) {
                        self_k = std::max(3, self_k - 1);
                    } else if (n_accepted >= 4 && self_k < 5) {
                        self_k = std::min(self_max_k, self_k + 1);
                    }
                }

                mtp_.record_verification(std::max(1, trie.max_depth), n_accepted);

                if (n_accepted > 0) {
                    int32_t dst_slots[32]{};
                    int32_t src_slots[32]{};
                    for (int i = 0; i < n_accepted; ++i) {
                        dst_slots[i] = cur_pos + 1 + i;
                        src_slots[i] = cur_pos + accepted_nodes[i];
                    }
                    kernels::compact_kv_slots_gpu(kv_, dst_slots, src_slots,
                                                  n_accepted, compute_stream_.get());
                    const auto& mcfg = model_->config();
                    for (int il = 0; il < mcfg.n_layers; ++il) {
                        if (!mcfg.is_swa[il] && kv_.layer_owns_kv(il) && kv_.layer_has_sparse_index(il)) {
                            kv_.update_sparse_bboxes(il, cur_pos + 1, n_accepted, compute_stream_.get());
                        }
                    }
                }
                cur_pos += (n_accepted + 1);
                kv_.truncate(cur_pos, compute_stream_.get());
                if (fwd.d_h_nextn) {
                    fwd.d_h_nextn = fwd.d_h_nextn + static_cast<size_t>(last_node) * d_model;
                }
                if (fwd.d_h_low) {
                    fwd.d_h_low = fwd.d_h_low + static_cast<size_t>(last_node) * d_model;
                }
                if (fwd.d_h_mid) {
                    fwd.d_h_mid = fwd.d_h_mid + static_cast<size_t>(last_node) * d_model;
                }
                if (keep_going) {
                    next_tok = bonus_tok;
                    keep_going = emit_token(next_tok);
                }
                continue;
            }
        }

        // Non-greedy hybrid fallback (temperature > 0): linear suffix lookup verification
        if (is_gemma4 && use_hybrid && !greedy_mode && can_spec) {
            std::vector<int32_t> suffix_drafts;
            suffix.draft(std::min(15, rem_toks - 1), suffix_drafts);
            if (suffix_drafts.size() >= 3) {
                std::vector<int32_t> verify_batch;
                verify_batch.reserve(1 + suffix_drafts.size());
                verify_batch.push_back(next_tok);
                verify_batch.insert(verify_batch.end(), suffix_drafts.begin(), suffix_drafts.end());

                ForwardRequest vreq;
                vreq.tokens = verify_batch.data();
                vreq.n_tokens = static_cast<int>(verify_batch.size());
                vreq.start_pos = cur_pos;
                vreq.return_all_logits = true;
                vreq.greedy_argmax_only = false;
                st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
                if (!st) break;

                int n_accepted = 0;
                int32_t bonus_tok = 0;
                for (int j = 0; j < static_cast<int>(suffix_drafts.size()); ++j) {
                    int32_t target_tok = kernels::sample_token_gpu(
                        fwd.d_logits + static_cast<size_t>(j) * vocab_size,
                        vocab_size, req.sampling, recent,
                        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                    if (target_tok == suffix_drafts[static_cast<size_t>(j)]) {
                        ++n_accepted;
                        keep_going = emit_token(target_tok);
                        if (!keep_going) break;
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                }
                if (keep_going && n_accepted == static_cast<int>(suffix_drafts.size())) {
                    bonus_tok = kernels::sample_token_gpu(
                        fwd.d_logits + static_cast<size_t>(suffix_drafts.size()) * vocab_size,
                        vocab_size, req.sampling, recent,
                        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                }
                mtp_.record_verification(static_cast<int>(suffix_drafts.size()), n_accepted);
                cur_pos += (n_accepted + 1);
                kv_.truncate(cur_pos, compute_stream_.get());
                if (fwd.d_h_nextn) {
                    fwd.d_h_nextn = fwd.d_h_nextn + static_cast<size_t>(n_accepted) * model_->config().n_embd;
                }
                if (keep_going) {
                    next_tok = bonus_tok;
                    keep_going = emit_token(next_tok);
                }
                continue;
            }
        }

        // Unified Greedy Tree Speculation Path:
        //   - Hybrid Multi-Branch Suffix-Trie (M=32 on strong verbatim/schema hits, M=16 fused Suffix+MTP-Tree on 2/3/4-grams!)
        //   - Pure L2-Resident EAGLE-2 Cumulative-Probability MTP-Tree!
        if (greedy_mode && can_spec && is_gemma4 && (use_tree || use_hybrid)) {
            const auto tp0 = std::chrono::steady_clock::now();
            SpecTrie trie;
            trie.init(next_tok);
            int target_m = 0;
            std::vector<SuffixBranch> suf_branches;

            if (use_hybrid) {
                suffix.collect_branches(31, 6, suf_branches);
            }

            if (!suf_branches.empty()) {
                const auto& b0 = suf_branches[0];
                const int b0_len = static_cast<int>(b0.tokens.size());
                const bool long_ctx = (cur_pos >= 16384);
                const bool high_conf_suffix =
                    (b0.match_len >= (long_ctx ? 10 : 6) && b0_len >= 5) ||
                    (b0.match_len >= 4 && (!b0.from_prompt || (!long_ctx && last_suffix_streak >= 4)) && b0_len >= 6) ||
                    (b0.match_len == 3 && !b0.from_prompt && b0_len >= 8) ||
                    (!use_mtp && b0.match_len >= 3 && b0_len >= 3);

                if (high_conf_suffix) {
                    // Pure CPU Multi-Branch Suffix-Trie (0.003 ms draft! Keep M=16 at >=16K so 128K KV is read once!)
                    target_m = (!long_ctx && hybrid_max_m > 16 && b0_len >= 14 && rem_toks >= 18)
                        ? hybrid_max_m
                        : tcfg.target_m;
                    int n_comp_alt = 0;
                    const int n_br = static_cast<int>(suf_branches.size());
                    for (int bi = 1; bi < n_br; ++bi) {
                        if (suf_branches[static_cast<size_t>(bi)].match_len + 1 >= b0.match_len) ++n_comp_alt;
                    }
                    int pri_budget = target_m - 1;
                    if (!b0.from_prompt && n_br > 1) {
                        pri_budget = (target_m >= 32) ? 22 : ((target_m >= 24) ? 16 : 11);
                    } else if (n_comp_alt > 0 && b0.match_len < 6) {
                        pri_budget = (target_m >= 32) ? 24 : ((target_m >= 24) ? 18 : 11);
                    }
                    trie.add_chain(0, b0.tokens.data(), b0_len, pri_budget, target_m, 0);
                    for (int bi = 1; bi < n_br && trie.size < target_m; ++bi) {
                        const auto& sb = suf_branches[static_cast<size_t>(bi)];
                        if (b0.from_prompt && b0.match_len >= 6 && sb.match_len < 5) continue;
                        const int per_alt = (target_m >= 32) ? 5 : 3;
                        trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                                       per_alt, target_m, bi);
                    }
                    // Top off remaining slots with deeper continuation of primary & secondary branches
                    for (int bi = 0; bi < n_br && trie.size < target_m; ++bi) {
                        const auto& sb = suf_branches[static_cast<size_t>(bi)];
                        trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                                       target_m - 1, target_m, bi);
                    }
                    if (trie.size < target_m && use_mtp && fwd.d_h_nextn != nullptr) {
                        populate_eagle_mtp_trie(trie, target_m);
                    } else {
                        trie.pad_to(target_m, b0.tokens.back());
                    }
                } else if (use_mtp && fwd.d_h_nextn != nullptr) {
                    // Fused Suffix-Trie + L2 EAGLE-2 MTP-Tree inside ONE verify pass!
                    target_m = tcfg.target_m;
                    const int total_suf_budget = (b0.match_len >= 4) ? 9 : ((b0.match_len == 3) ? 7 : ((b0.match_len == 2) ? 5 : 4));
                    const int pri_budget = (suf_branches.size() > 1)
                        ? std::max(2, total_suf_budget - 2)
                        : total_suf_budget;
                    trie.add_chain(0, b0.tokens.data(), b0_len, pri_budget, 1 + total_suf_budget, 0);
                    for (size_t bi = 1; bi < suf_branches.size() && trie.size < 1 + total_suf_budget; ++bi) {
                        const auto& sb = suf_branches[bi];
                        trie.add_chain(0, sb.tokens.data(), static_cast<int>(sb.tokens.size()),
                                       2, 1 + total_suf_budget, static_cast<int>(bi));
                    }
                    if (!populate_eagle_mtp_trie(trie, target_m)) {
                        trie.pad_to(target_m, b0.tokens.back());
                    }
                }
            }

            // Pure EAGLE-2 MTP-Tree when no suffix candidates applied
            if (target_m == 0 && (use_tree || (use_hybrid && use_mtp)) && fwd.d_h_nextn != nullptr) {
                target_m = tcfg.target_m;
                if (!populate_eagle_mtp_trie(trie, target_m)) {
                    target_m = 0;
                }
            }

            if (target_m > 0 && trie.size == target_m) {
                const auto tp1 = std::chrono::steady_clock::now();

                ForwardRequest vreq;
                vreq.tokens = trie.toks;
                vreq.tree_depths = trie.depths;
                vreq.tree_masks = trie.masks;
                vreq.n_tokens = target_m;
                vreq.start_pos = cur_pos;
                vreq.return_all_logits = true;
                vreq.greedy_argmax_only = true;
                st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
                if (!st) break;
                if (prof_tree) SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                const auto tp2 = std::chrono::steady_clock::now();

                int32_t target_preds[32]{};
                if (fwd.d_greedy_ids) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, fwd.d_greedy_ids,
                                                     static_cast<size_t>(target_m) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                } else {
                    int32_t* d_ids = reinterpret_cast<int32_t*>(
                        static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
                    kernels::argmax_batch_gpu(fwd.d_logits, target_m, vocab_size,
                                              d_ids, d_sample_scratch_.data(), compute_stream_.get());
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, d_ids,
                                                     static_cast<size_t>(target_m) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                }
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                const auto tp3 = std::chrono::steady_clock::now();
                if (prof_tree) {
                    std::printf("[TREE M=%d STEP] draft=%.2fms verify=%.2fms argmax=%.2fms | total=%.2fms\n",
                                target_m,
                                std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                                std::chrono::duration<double, std::milli>(tp2 - tp1).count(),
                                std::chrono::duration<double, std::milli>(tp3 - tp2).count(),
                                std::chrono::duration<double, std::milli>(tp3 - tp0).count());
                }

                // Exact lossless greedy tree walk
                int accepted_nodes[32]{};
                int n_accepted = 0;
                int last_node = 0;
                int matched_suf_branch = -1;
                int n_suf_accepted = 0;
                int32_t bonus_tok = target_preds[0];
                while (true) {
                    const int32_t pred = target_preds[last_node];
                    int matched_child = -1;
                    for (int c = last_node + 1; c < target_m; ++c) {
                        if (trie.parent[c] == last_node && trie.toks[c] == pred) {
                            matched_child = c;
                            break;
                        }
                    }
                    if (matched_child < 0) {
                        bonus_tok = pred;
                        break;
                    }
                    accepted_nodes[n_accepted++] = matched_child;
                    if (trie.branch_tag[matched_child] >= 0) {
                        matched_suf_branch = trie.branch_tag[matched_child];
                        ++n_suf_accepted;
                    }
                    last_node = matched_child;
                    keep_going = emit_token(pred);
                    if (!keep_going) break;
                }

                if (use_hybrid) {
                    last_suffix_streak = n_suf_accepted;
                    if (matched_suf_branch >= 0 &&
                        matched_suf_branch < static_cast<int>(suf_branches.size())) {
                        suffix.notify_accepted_match(
                            suf_branches[static_cast<size_t>(matched_suf_branch)].match_end,
                            n_suf_accepted);
                    }
                }

                mtp_.record_verification(std::max(1, trie.max_depth), n_accepted);

                // Single-launch GPU batched KV compaction across all 24 physical KV layers at once!
                if (n_accepted > 0) {
                    int32_t dst_slots[32]{};
                    int32_t src_slots[32]{};
                    for (int i = 0; i < n_accepted; ++i) {
                        dst_slots[i] = cur_pos + 1 + i;
                        src_slots[i] = cur_pos + accepted_nodes[i];
                    }
                    kernels::compact_kv_slots_gpu(kv_, dst_slots, src_slots,
                                                  n_accepted, compute_stream_.get());
                    // Refresh global sparse bboxes on the compacted tail range
                    const auto& mcfg = model_->config();
                    for (int il = 0; il < mcfg.n_layers; ++il) {
                        if (!mcfg.is_swa[il] && kv_.layer_owns_kv(il) && kv_.layer_has_sparse_index(il)) {
                            kv_.update_sparse_bboxes(il, cur_pos + 1, n_accepted, compute_stream_.get());
                        }
                    }
                }
                cur_pos += (n_accepted + 1);
                kv_.truncate(cur_pos, compute_stream_.get());

                if (fwd.d_h_nextn) {
                    fwd.d_h_nextn = fwd.d_h_nextn + static_cast<size_t>(last_node) * model_->config().n_embd;
                }
                if (keep_going) {
                    next_tok = bonus_tok;
                    keep_going = emit_token(next_tok);
                }
                continue;
            }
        }

        // Path C: Linear Deep MTP Speculation (Greedy OR Exact Stochastic Leviathan Rejection Sampling!)
        const int stoch_k = (!greedy_mode && req.use_spec_tree && req.mtp_draft_tokens <= 4)
                                ? 8
                                : std::clamp(req.mtp_draft_tokens, 1, 12);
        const int active_k = greedy_mode ? req.mtp_draft_tokens : stoch_k;
        if (use_mtp && fwd.d_h_nextn != nullptr &&
            cur_pos + active_k + 2 < kv_.config().max_context &&
            static_cast<int>(out.generated_tokens.size()) + 1 < req.max_tokens) {

            // Step A: Always draft fixed K so draft & verify CUDA Graphs never recapture!
            const int K = active_k;
            std::vector<int32_t> draft_toks;
            Status dst = mtp_.draft_tokens(model_->token_embd_tensor(), next_tok,
                                           fwd.d_h_nextn, kv_, cur_pos, K,
                                           compute_stream_.get(), draft_toks);
            if (!dst || draft_toks.empty()) {
                // Fallback to standard single-token decode if draft fails
                ForwardRequest dreq;
                dreq.tokens = &next_tok;
                dreq.n_tokens = 1;
                dreq.start_pos = cur_pos;
                st = model_->forward(dreq, kv_, compute_stream_.get(), fwd);
                if (!st) break;
                cur_pos += 1;
                next_tok = kernels::sample_token_gpu(
                    fwd.d_logits, vocab_size, req.sampling, recent,
                    d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                keep_going = emit_token(next_tok);
                continue;
            }

            // Step B: Single batched verification pass of [next_tok, draft_0, ..., draft_{K-1}]!
            std::vector<int32_t> verify_batch;
            verify_batch.reserve(1 + draft_toks.size());
            verify_batch.push_back(next_tok);
            verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());

            const bool greedy_verify = req.sampling.is_pure_greedy();
            ForwardRequest vreq;
            vreq.tokens = verify_batch.data();
            vreq.n_tokens = static_cast<int>(verify_batch.size());
            vreq.start_pos = cur_pos;
            vreq.return_all_logits = true;
            vreq.greedy_argmax_only = greedy_verify;
            st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
            if (!st) break;

            // Step C: Verify draft tokens (fused zero-logits argmax when greedy; exact Leviathan rejection sampling when stochastic!)
            int n_accepted = 0;
            int32_t bonus_tok = 0;
            if (greedy_verify) {
                std::vector<int32_t> target_preds(verify_batch.size(), 0);
                if (fwd.d_greedy_ids) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds.data(), fwd.d_greedy_ids,
                                                     verify_batch.size() * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                } else {
                    int32_t* d_ids = reinterpret_cast<int32_t*>(
                        static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
                    kernels::argmax_batch_gpu(fwd.d_logits, static_cast<int>(verify_batch.size()), vocab_size,
                                              d_ids, d_sample_scratch_.data(), compute_stream_.get());
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds.data(), d_ids,
                                                     verify_batch.size() * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                }
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                for (int j = 0; j < static_cast<int>(draft_toks.size()); ++j) {
                    if (target_preds[static_cast<size_t>(j)] == draft_toks[static_cast<size_t>(j)]) {
                        ++n_accepted;
                        keep_going = emit_token(draft_toks[static_cast<size_t>(j)]);
                        if (!keep_going) break;
                    } else {
                        bonus_tok = target_preds[static_cast<size_t>(j)];
                        break;
                    }
                }
                if (keep_going && n_accepted == static_cast<int>(draft_toks.size())) {
                    bonus_tok = target_preds[draft_toks.size()];
                }
            } else if (req.sampling.temperature > 1e-5f) {
                // Exact GPU-native Leviathan Rejection Sampling + Residual Resampling (0% distribution drift!)
                int gpu_acc = 0;
                int32_t gpu_bonus = 0;
                const bool gpu_ok = kernels::verify_stochastic_spec_gpu(
                    fwd.d_logits, static_cast<int>(draft_toks.size()), vocab_size,
                    draft_toks.data(), req.sampling, recent, spec_rng_state,
                    gpu_acc, gpu_bonus, compute_stream_.get());
                if (!gpu_ok) {
                    verify_stochastic_spec_cpu(
                        fwd.d_logits, static_cast<int>(draft_toks.size()), vocab_size,
                        draft_toks.data(), req.sampling, recent, spec_rng_state,
                        gpu_acc, gpu_bonus, compute_stream_.get());
                }
                for (int j = 0; j < gpu_acc; ++j) {
                    ++n_accepted;
                    keep_going = emit_token(draft_toks[static_cast<size_t>(j)]);
                    if (!keep_going) break;
                }
                bonus_tok = gpu_bonus;
            } else {
                // Temperature == 0 with penalties: sequential exact GPU sampler
                for (int j = 0; j < static_cast<int>(draft_toks.size()); ++j) {
                    int32_t target_tok = kernels::sample_token_gpu(
                        fwd.d_logits + static_cast<size_t>(j) * vocab_size,
                        vocab_size, req.sampling, recent,
                        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                    if (target_tok == draft_toks[static_cast<size_t>(j)]) {
                        ++n_accepted;
                        keep_going = emit_token(target_tok);
                        if (!keep_going) break;
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                }
                if (keep_going && n_accepted == static_cast<int>(draft_toks.size())) {
                    bonus_tok = kernels::sample_token_gpu(
                        fwd.d_logits + static_cast<size_t>(draft_toks.size()) * vocab_size,
                        vocab_size, req.sampling, recent,
                        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                }
            }

            mtp_.record_verification(static_cast<int>(draft_toks.size()), n_accepted);

            // Step D: Rollback KV cache to exact accepted length (cur_pos + n_accepted + 1)
            cur_pos += (n_accepted + 1);
            kv_.truncate(cur_pos, compute_stream_.get());

            // Advance h_nextn pointer to the last accepted row for next draft iteration
            if (fwd.d_h_nextn) {
                fwd.d_h_nextn = fwd.d_h_nextn + static_cast<size_t>(n_accepted) * model_->config().n_embd;
            }

            if (keep_going) {
                next_tok = bonus_tok;
                keep_going = emit_token(next_tok);
            }
        } else {
            // Single-token CUDA Graph decode step
            const int old_cur_pos = cur_pos;
            const int32_t old_root_tok = next_tok;
            ForwardRequest dreq;
            dreq.tokens = &next_tok;
            dreq.n_tokens = 1;
            dreq.start_pos = cur_pos;
            dreq.greedy_argmax_only = greedy_mode;
            st = model_->forward(dreq, kv_, compute_stream_.get(), fwd);
            if (!st) break;
            cur_pos += 1;

            if (eagle_active && cur_pos <= eagle_max_ctx) {
                st = commit_eagle_verify_step(
                    muse_eagle_, *model_, aux, d_model, old_cur_pos, old_root_tok,
                    fwd.d_h_low, fwd.d_h_mid, fwd.d_h_nextn,
                    nullptr, nullptr, 0, compute_stream_.get());
                if (!st) break;
                if (!aux.eagle_synced_tokens.empty()) {
                    aux.eagle_synced_tokens.push_back(old_root_tok);
                }
            } else if (eagle_active) {
                aux.eagle_synced_tokens.clear();
                aux.eagle_prefill_ready = false;
            }

            next_tok = sample_row_from_fwd(fwd, 0, recent);
            keep_going = emit_token(next_tok);
        }
    }

    if (!st) {
        if (compute_stream_.get()) cudaStreamSynchronize(compute_stream_.get());
        kv_.clear();
        aux.eagle_synced_tokens.clear();
        aux.eagle_prefill_ready = false;
        if (muse_eagle_.is_loaded()) muse_eagle_.reset_kv(compute_stream_.get());
        active_seqs_.store(0, std::memory_order_relaxed);
        return st;
    }

    // Flush any remaining held-back safe bytes when generation ends without a stop-string match or cancel
    if (on_token && stop_guard.active() && !stopped_by_callback &&
        !cancel_.load(std::memory_order_relaxed) &&
        stop_guard.streamed_len < out.text.size()) {
        const auto now = std::chrono::steady_clock::now();
        std::string tail = out.text.substr(stop_guard.streamed_len);
        stop_guard.streamed_len = out.text.size();
        if (!on_token({last_emitted_tok, tail, false,
                       std::chrono::duration<double, std::milli>(now - t_tg0).count()})) {
            stopped_by_callback = true;
        }
    }

    if (cancel_.load(std::memory_order_relaxed) || stopped_by_callback) {
        out.finish_reason = "cancelled";
    } else if (!stopped_by_eos_or_stop &&
               (static_cast<int>(out.generated_tokens.size()) >= req.max_tokens ||
                (keep_going && cur_pos + 1 >= kv_.config().max_context))) {
        out.finish_reason = "length";
    }

    // Ensure all async KV compaction/truncation & EAGLE KV commits finish before returning to caller
    // (eliminates any stream-0 kv_.clear() race on back-to-back mixed text/Vision HTTP requests!)
    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));

    // Record exact KV-resident prefix (prompt + generated tokens actually present in KV) for multi-turn reuse
    if (img_embs.empty() && aud_embs.empty() && !cancel_.load(std::memory_order_relaxed) &&
        !stopped_by_callback) {
        std::vector<int32_t> full_seq = prompt_tokens;
        full_seq.insert(full_seq.end(), out.generated_tokens.begin(), out.generated_tokens.end());
        const size_t kv_len_u = static_cast<size_t>(std::max(0, kv_.seq_len()));
        if (full_seq.size() > kv_len_u) {
            full_seq.resize(kv_len_u);
        }
        if (!full_seq.empty()) {
            kv_.record_prefix_tokens(full_seq);
        }
    } else if (cancel_.load(std::memory_order_relaxed) || stopped_by_callback) {
        kv_.clear();
        aux.eagle_synced_tokens.clear();
        aux.eagle_prefill_ready = false;
        if (muse_eagle_.is_loaded()) muse_eagle_.reset_kv(compute_stream_.get());
    }

    const auto t_tg1 = std::chrono::steady_clock::now();
    out.completion_tokens = static_cast<int>(out.generated_tokens.size());
    out.decode_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
    out.decode_tok_per_sec = (out.decode_ms > 0.0 && out.completion_tokens > 0)
                                 ? (out.completion_tokens * 1000.0 / out.decode_ms)
                                 : 0.0;
    last_tg_tps_.store(out.decode_tok_per_sec, std::memory_order_relaxed);
    if (use_mtp || ((eagle_active || use_self_spec || use_hybrid) && mtp_.total_drafted() > 0)) {
        out.mtp_acceptance_rate = mtp_.acceptance_rate();
        out.mtp_speedup = mtp_.estimated_speedup();
    }

    active_seqs_.store(0, std::memory_order_relaxed);
    return Status::Ok();
} catch (const std::exception& e) {
    active_seqs_.store(0, std::memory_order_relaxed);
    return Status::Error(99, e.what());
}

Status SonicEngine::embed(const std::string& text, std::vector<float>& out_embedding) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!model_) return Status::Error(1, "No model loaded");

    std::vector<int32_t> tokens = tokenizer_.encode(text, tokenizer_.add_bos_default(), true);
    if (tokens.empty()) tokens.push_back(tokenizer_.bos_id());

    EngineAuxState& aux = get_engine_aux(this);
    aux.eagle_synced_tokens.clear();
    aux.eagle_prefill_ready = false;
    if (compute_stream_.get()) SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    kv_.clear();
    if (muse_eagle_.is_loaded()) muse_eagle_.reset_kv(compute_stream_.get());
    ForwardRequest req;
    req.tokens = tokens.data();
    req.n_tokens = static_cast<int>(tokens.size());
    req.start_pos = 0;
    req.return_embeddings = true;

    ForwardResult fwd{};
    Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
    if (!st) return st;

    const int d = model_->config().n_embd;
    std::vector<float> h(static_cast<size_t>(fwd.n_out) * d);
    SONIC_CUDA_CHECK(cudaMemcpyAsync(h.data(), fwd.d_h_nextn, h.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));

    // Mean pool over output rows and L2-normalize
    out_embedding.assign(d, 0.0f);
    for (int r = 0; r < fwd.n_out; ++r) {
        for (int i = 0; i < d; ++i) {
            out_embedding[i] += h[static_cast<size_t>(r) * d + i];
        }
    }
    double norm2 = 0.0;
    for (int i = 0; i < d; ++i) {
        out_embedding[i] /= static_cast<float>(std::max(1, fwd.n_out));
        norm2 += static_cast<double>(out_embedding[i]) * out_embedding[i];
    }
    const float inv = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 1.0f;
    for (float& v : out_embedding) v *= inv;
    return Status::Ok();
}

Status SonicEngine::extract_hidden_states(const std::vector<int32_t>& tokens,
                                          std::vector<uint16_t>& out_h_low_f16,
                                          std::vector<uint16_t>& out_h_mid_f16,
                                          std::vector<uint16_t>& out_h_high_f16,
                                          std::vector<uint16_t>& out_e_f16,
                                          std::vector<int32_t>& out_top1) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!model_) return Status::Error(1, "No model loaded");

    out_h_low_f16.clear();
    out_h_mid_f16.clear();
    out_h_high_f16.clear();
    out_e_f16.clear();
    out_top1.clear();
    if (tokens.empty()) return Status::Ok();

    const int total = static_cast<int>(tokens.size());
    if (total > kv_.config().max_context) {
        return Status::Error(2, "extract_hidden_states token count exceeds max_context");
    }

    const int d_model = model_->config().n_embd;
    const bool is_muse = (model_->config().arch == ModelArch::MUSE_GLIMMER);
    const size_t total_elems = static_cast<size_t>(total) * static_cast<size_t>(d_model);
    out_h_low_f16.resize(total_elems);
    out_h_mid_f16.resize(total_elems);
    out_h_high_f16.resize(total_elems);
    out_e_f16.resize(total_elems);
    // train_muse_eagle_gpu computes exact soft-target top-1 from d_hot_lm_f16 @ d_htgt;
    // skipping the target LM head projection cuts hidden-state extraction time ~2x!
    out_top1.assign(static_cast<size_t>(total), -1);

    EngineAuxState& aux = get_engine_aux(this);
    aux.eagle_synced_tokens.clear();
    aux.eagle_prefill_ready = false;
    kv_.clear();

    // Use CHUNK = 128 (single weight sweep per 128-tok sequence = 4x fewer sweeps than CHUNK=32!)
    // Since req.skip_logits=true, zero LM-head logit buffer is allocated.
    constexpr int CHUNK = 128;
    const int cap = std::min(total, CHUNK);
    const size_t chunk_f16_bytes = static_cast<size_t>(cap) * static_cast<size_t>(d_model) * sizeof(uint16_t);
    CudaBuffer d_tmp_e_f32(static_cast<size_t>(cap) * static_cast<size_t>(d_model) * sizeof(float));
    CudaBuffer d_tmp_low_f16(chunk_f16_bytes);
    CudaBuffer d_tmp_mid_f16(chunk_f16_bytes);
    CudaBuffer d_tmp_high_f16(chunk_f16_bytes);
    CudaBuffer d_tmp_e_f16(chunk_f16_bytes);

    for (int off = 0; off < total; off += CHUNK) {
        const int n = std::min(CHUNK, total - off);
        const int64_t n_elems = static_cast<int64_t>(n) * static_cast<int64_t>(d_model);
        const size_t copy_bytes = static_cast<size_t>(n_elems) * sizeof(uint16_t);
        const size_t dst_off = static_cast<size_t>(off) * static_cast<size_t>(d_model);

        ForwardRequest req;
        req.tokens = tokens.data() + off;
        req.n_tokens = n;
        req.start_pos = off;
        req.return_all_logits = true;
        req.greedy_argmax_only = false;
        req.skip_logits = true;

        ForwardResult fwd{};
        Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
        if (!st) {
            kv_.clear();
            return st;
        }
        if (fwd.d_h_nextn == nullptr) {
            kv_.clear();
            return Status::Error(3, "Model forward did not populate d_h_nextn");
        }
        if (is_muse && (fwd.d_h_low == nullptr || fwd.d_h_mid == nullptr)) {
            kv_.clear();
            return Status::Error(3, "MuseGlimmerModel forward did not populate multi-layer d_h_low / d_h_mid");
        }
        const float* src_high = fwd.d_h_nextn;
        const float* src_low  = (fwd.d_h_low != nullptr) ? fwd.d_h_low : src_high;
        const float* src_mid  = (fwd.d_h_mid != nullptr) ? fwd.d_h_mid : src_high;

        // 1. Copy multi-layer hidden states (h_low=L2, h_mid=L25, h_high=L51 post-output-norm) -> FP16
        kernels::cast_f32_to_f16(src_low, d_tmp_low_f16.data(), n_elems, compute_stream_.get());
        kernels::cast_f32_to_f16(src_mid, d_tmp_mid_f16.data(), n_elems, compute_stream_.get());
        kernels::cast_f32_to_f16(src_high, d_tmp_high_f16.data(), n_elems, compute_stream_.get());
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out_h_low_f16.data() + dst_off, d_tmp_low_f16.data(),
                                         copy_bytes, cudaMemcpyDeviceToHost, compute_stream_.get()));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out_h_mid_f16.data() + dst_off, d_tmp_mid_f16.data(),
                                         copy_bytes, cudaMemcpyDeviceToHost, compute_stream_.get()));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out_h_high_f16.data() + dst_off, d_tmp_high_f16.data(),
                                         copy_bytes, cudaMemcpyDeviceToHost, compute_stream_.get()));

        // 2. Gather normed token embeddings (+ LoRA if attached) -> FP16
        st = model_->gather_normed_embeddings_gpu(tokens.data() + off, n,
                                                  d_tmp_e_f32.as<float>(),
                                                  compute_stream_.get());
        if (!st) {
            kv_.clear();
            return st;
        }
        kernels::cast_f32_to_f16(d_tmp_e_f32.as<float>(), d_tmp_e_f16.data(), n_elems, compute_stream_.get());
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out_e_f16.data() + dst_off, d_tmp_e_f16.data(),
                                         copy_bytes, cudaMemcpyDeviceToHost, compute_stream_.get()));

        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    }

    kv_.clear();
    return Status::Ok();
}

Status SonicEngine::generate_batched_rollouts(const std::vector<std::string>& user_prompts,
                                              int max_gen_tokens,
                                              const kernels::SampleParams& sampling,
                                              int batch_size,
                                              std::vector<std::vector<int32_t>>& out_full_seqs) try {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!model_) return Status::Error(1, "No model loaded");

    out_full_seqs.clear();
    if (user_prompts.empty()) return Status::Ok();

    cancel_.store(false, std::memory_order_relaxed);
    EngineAuxState& aux = get_engine_aux(this);
    aux.eagle_synced_tokens.clear();
    aux.eagle_prefill_ready = false;

    const size_t n_prompts = user_prompts.size();
    out_full_seqs.resize(n_prompts);
    std::vector<std::vector<int32_t>> prompt_toks(n_prompts);
    for (size_t i = 0; i < n_prompts; ++i) {
        const std::string formatted = tokenizer_.format_chat(
            {ChatMessage{"user", user_prompts[i]}}, "", true, false);
        prompt_toks[i] = tokenizer_.encode(formatted, false, true);
        if (prompt_toks[i].empty()) {
            prompt_toks[i].push_back(tokenizer_.bos_id());
        }
    }

    int kv_cap = kv_.config().max_context;
    for (int il = 0; il < kv_.config().n_layers; ++il) {
        if (kv_.layer_owns_kv(il)) {
            kv_cap = std::min(kv_cap, kv_.layer_max_tokens(il));
        }
    }
    if (kv_cap < 16) {
        return Status::Error(2, "Insufficient KV cache capacity for generate_batched_rollouts");
    }

    const int page_toks = std::max(1, kv_.page_tokens());
    const int req_b = std::clamp(batch_size, 1, 16);
    const int req_gen = std::max(1, max_gen_tokens);
    const int vocab_size = model_->config().n_vocab;
    const bool pure_greedy = sampling.is_pure_greedy();
    const uint64_t seed_base = (sampling.seed != 0)
                                   ? static_cast<uint64_t>(sampling.seed)
                                   : 20261228ULL;

    auto make_step_seed = [&](size_t prompt_idx, int step_idx) -> uint32_t {
        uint64_t z = seed_base +
                     static_cast<uint64_t>(prompt_idx) * 0x9E3779B97F4A7C15ULL +
                     static_cast<uint64_t>(step_idx + 1) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        const uint32_t s32 = static_cast<uint32_t>(z);
        return (s32 != 0u) ? s32 : 1u;
    };

    std::vector<int32_t> recent_hot_buf;
    auto sample_batch_row = [&](const ForwardResult& fr,
                                int row,
                                const kernels::SampleParams& sp,
                                const std::vector<int32_t>& rec_vocab) -> int32_t {
        if (pure_greedy && fr.d_greedy_ids != nullptr) {
            int32_t gid = 0;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(&gid, fr.d_greedy_ids + row, sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            return gid;
        }
        if (fr.d_hot_logits != nullptr && fr.n_hot > 0 && fr.h_hot_ids != nullptr) {
            aux.ensure_hot_map(fr.h_hot_ids, fr.n_hot, vocab_size);
            if (sp.has_penalties()) {
                aux.map_recent_to_hot(rec_vocab, recent_hot_buf);
            } else {
                recent_hot_buf.clear();
            }
            const int32_t hot_idx = kernels::sample_token_gpu(
                fr.d_hot_logits + static_cast<size_t>(row) * fr.n_hot,
                fr.n_hot, sp, recent_hot_buf,
                d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
            return (hot_idx >= 0 && hot_idx < fr.n_hot) ? fr.h_hot_ids[hot_idx] : 0;
        }
        return kernels::sample_token_gpu(
            fr.d_logits + static_cast<size_t>(row) * vocab_size,
            vocab_size, sp, rec_vocab,
            d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
    };

    size_t wave_start = 0;
    while (wave_start < n_prompts && !cancel_.load(std::memory_order_relaxed)) {
        const int rem_prompts = static_cast<int>(n_prompts - wave_start);
        const int cand_b = std::min(req_b, rem_prompts);

        int max_p_cand = 1;
        for (int b = 0; b < cand_b; ++b) {
            max_p_cand = std::max(max_p_cand,
                                  static_cast<int>(prompt_toks[wave_start + static_cast<size_t>(b)].size()));
        }
        const int needed_raw = max_p_cand + req_gen + 2;
        const int needed_aligned = ((needed_raw + page_toks - 1) / page_toks) * page_toks;
        const int fit_b = (needed_aligned > 0) ? std::max(1, kv_cap / needed_aligned) : cand_b;
        const int wave_b = std::min(cand_b, fit_b);
        const int slot_stride = (wave_b == 1)
                                    ? kv_cap
                                    : std::max(page_toks, ((kv_cap / wave_b) / page_toks) * page_toks);

        if (wave_b == 1) {
            // Single-slot wave fallback (final remainder or ultra-long prompt)
            const size_t pidx = wave_start;
            std::vector<int32_t> ptoks = prompt_toks[pidx];
            if (static_cast<int>(ptoks.size()) > slot_stride - 2) {
                ptoks.resize(static_cast<size_t>(std::max(1, slot_stride - 2)));
            }
            const int plen = static_cast<int>(ptoks.size());
            const int max_g = std::min(req_gen, std::max(1, slot_stride - plen - 1));

            kv_.clear();
            active_seqs_.store(1, std::memory_order_relaxed);

            ForwardResult fwd{};
            const int chunk_sz = (model_->config().arch == ModelArch::MUSE_GLIMMER) ? 64 : 1024;
            for (int off = 0; off < plen; off += chunk_sz) {
                const int n = std::min(chunk_sz, plen - off);
                const bool is_last = (off + n == plen);
                ForwardRequest preq;
                preq.tokens = ptoks.data() + off;
                preq.n_tokens = n;
                preq.start_pos = off;
                preq.return_all_logits = false;
                preq.greedy_argmax_only = (is_last && pure_greedy);
                preq.skip_logits = !is_last;
                Status st = model_->forward(preq, kv_, compute_stream_.get(), fwd);
                if (!st) { active_seqs_.store(0); return st; }
            }

            std::vector<int32_t> full_seq = ptoks;
            full_seq.reserve(static_cast<size_t>(plen + max_g));
            std::vector<int32_t> rec;
            for (int32_t t : ptoks) {
                rec.push_back(t);
                if (rec.size() > 64) rec.erase(rec.begin());
            }

            kernels::SampleParams sp = sampling;
            if (!pure_greedy) sp.seed = make_step_seed(pidx, 0);
            int32_t cur_tok = sample_batch_row(fwd, std::max(0, fwd.n_out - 1), sp, rec);
            int cur_pos = plen;

            for (int g = 0; g < max_g && !cancel_.load(std::memory_order_relaxed); ++g) {
                if (tokenizer_.is_eos(cur_tok)) break;
                full_seq.push_back(cur_tok);
                rec.push_back(cur_tok);
                if (rec.size() > 64) rec.erase(rec.begin());
                if (g + 1 >= max_g || cur_pos + 1 >= slot_stride) break;

                ForwardRequest dreq;
                dreq.tokens = &cur_tok;
                dreq.n_tokens = 1;
                dreq.start_pos = cur_pos;
                dreq.greedy_argmax_only = pure_greedy;
                Status st = model_->forward(dreq, kv_, compute_stream_.get(), fwd);
                if (!st) { active_seqs_.store(0); return st; }
                ++cur_pos;

                if (!pure_greedy) sp.seed = make_step_seed(pidx, g + 1);
                cur_tok = sample_batch_row(fwd, 0, sp, rec);
            }

            out_full_seqs[pidx] = std::move(full_seq);
            wave_start += 1;
            continue;
        }

        // Multi-sequence continuous batched wave (B = 2..16 independent page-aligned KV partitions!)
        kv_.clear();
        Status pst = kv_.ensure_positions(0, wave_b * slot_stride, compute_stream_.get());
        if (!pst) return pst;
        active_seqs_.store(static_cast<uint32_t>(wave_b), std::memory_order_relaxed);

        int32_t kv_starts[16]{};
        int plen[16]{};
        int cur_len[16]{};
        int32_t cur_tok[16]{};
        bool done[16]{};
        std::vector<int32_t> ptoks_clamped[16];
        std::vector<int32_t> recent_slot[16];
        int max_plen = 1;

        for (int b = 0; b < wave_b; ++b) {
            const size_t pidx = wave_start + static_cast<size_t>(b);
            kv_starts[b] = b * slot_stride;
            ptoks_clamped[b] = prompt_toks[pidx];
            if (static_cast<int>(ptoks_clamped[b].size()) > slot_stride - 2) {
                ptoks_clamped[b].resize(static_cast<size_t>(std::max(1, slot_stride - 2)));
            }
            plen[b] = static_cast<int>(ptoks_clamped[b].size());
            cur_len[b] = plen[b];
            max_plen = std::max(max_plen, plen[b]);

            out_full_seqs[pidx] = ptoks_clamped[b];
            out_full_seqs[pidx].reserve(static_cast<size_t>(plen[b] + req_gen));
            for (int32_t t : ptoks_clamped[b]) {
                recent_slot[b].push_back(t);
                if (recent_slot[b].size() > 64) recent_slot[b].erase(recent_slot[b].begin());
            }
        }

        // 1. Right-aligned batched prefill across all `wave_b` slots (exact per-slot RoPE 0..plen-1 & isolated KV!)
        int32_t toks[16]{};
        int32_t pos[16]{};
        int32_t kv_lens[16]{};
        ForwardResult fwd{};
        for (int s = 0; s < max_plen; ++s) {
            const bool is_last_prefill = (s + 1 == max_plen);
            for (int b = 0; b < wave_b; ++b) {
                const int offset_b = max_plen - plen[b];
                if (s < offset_b) {
                    toks[b] = ptoks_clamped[b][0];
                    pos[b] = 0;
                    kv_lens[b] = 1;
                } else {
                    const int p_idx = s - offset_b;
                    toks[b] = ptoks_clamped[b][static_cast<size_t>(p_idx)];
                    pos[b] = p_idx;
                    kv_lens[b] = p_idx + 1;
                }
            }
            ForwardRequest req;
            req.tokens = toks;
            req.n_tokens = wave_b;
            req.start_pos = 0;
            req.return_all_logits = true;
            req.greedy_argmax_only = (!is_last_prefill || pure_greedy);
            req.is_batched_decode = true;
            req.batch_positions = pos;
            req.batch_kv_starts = kv_starts;
            req.batch_kv_lens = kv_lens;
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) { active_seqs_.store(0); return st; }
        }

        // Sample first generated token per slot from final prefill step
        int32_t batch_greedy[16]{};
        if (pure_greedy && fwd.d_greedy_ids != nullptr) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(batch_greedy, fwd.d_greedy_ids,
                                             static_cast<size_t>(wave_b) * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        }

        int n_active = 0;
        const int32_t pad_eos = (tokenizer_.eot_id() >= 0) ? tokenizer_.eot_id() : tokenizer_.eos_id();
        for (int b = 0; b < wave_b; ++b) {
            const size_t pidx = wave_start + static_cast<size_t>(b);
            int32_t sampled = 0;
            if (pure_greedy && fwd.d_greedy_ids != nullptr) {
                sampled = batch_greedy[b];
            } else {
                kernels::SampleParams sp = sampling;
                if (!pure_greedy) sp.seed = make_step_seed(pidx, 0);
                sampled = sample_batch_row(fwd, b, sp, recent_slot[b]);
            }
            if (tokenizer_.is_eos(sampled) || cur_len[b] + 1 >= slot_stride) {
                done[b] = true;
                cur_tok[b] = pad_eos;
            } else {
                cur_tok[b] = sampled;
                out_full_seqs[pidx].push_back(sampled);
                recent_slot[b].push_back(sampled);
                if (recent_slot[b].size() > 64) recent_slot[b].erase(recent_slot[b].begin());
                if (req_gen <= 1) {
                    done[b] = true;
                } else {
                    ++n_active;
                }
            }
        }

        // 2. Continuous batched generation loop (steps 1 .. req_gen - 1)
        for (int g = 1; g < req_gen && n_active > 0 && !cancel_.load(std::memory_order_relaxed); ++g) {
            for (int b = 0; b < wave_b; ++b) {
                if (!done[b]) {
                    toks[b] = cur_tok[b];
                    pos[b] = cur_len[b];
                    kv_lens[b] = cur_len[b] + 1;
                    ++cur_len[b];
                } else {
                    toks[b] = pad_eos;
                    pos[b] = std::max(0, cur_len[b] - 1);
                    kv_lens[b] = std::max(1, cur_len[b]);
                }
            }

            ForwardRequest req;
            req.tokens = toks;
            req.n_tokens = wave_b;
            req.start_pos = 0;
            req.return_all_logits = true;
            req.greedy_argmax_only = pure_greedy;
            req.is_batched_decode = true;
            req.batch_positions = pos;
            req.batch_kv_starts = kv_starts;
            req.batch_kv_lens = kv_lens;
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) { active_seqs_.store(0); return st; }

            if (pure_greedy && fwd.d_greedy_ids != nullptr) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(batch_greedy, fwd.d_greedy_ids,
                                                 static_cast<size_t>(wave_b) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, compute_stream_.get()));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            }

            n_active = 0;
            for (int b = 0; b < wave_b; ++b) {
                if (done[b]) continue;
                const size_t pidx = wave_start + static_cast<size_t>(b);
                int32_t sampled = 0;
                if (pure_greedy && fwd.d_greedy_ids != nullptr) {
                    sampled = batch_greedy[b];
                } else {
                    kernels::SampleParams sp = sampling;
                    if (!pure_greedy) sp.seed = make_step_seed(pidx, g);
                    sampled = sample_batch_row(fwd, b, sp, recent_slot[b]);
                }
                if (tokenizer_.is_eos(sampled)) {
                    done[b] = true;
                    cur_tok[b] = pad_eos;
                } else {
                    cur_tok[b] = sampled;
                    out_full_seqs[pidx].push_back(sampled);
                    recent_slot[b].push_back(sampled);
                    if (recent_slot[b].size() > 64) recent_slot[b].erase(recent_slot[b].begin());
                    if (cur_len[b] + 1 >= slot_stride) {
                        done[b] = true;
                    } else {
                        ++n_active;
                    }
                }
            }
        }

        wave_start += static_cast<size_t>(wave_b);
    }

    kv_.clear();
    active_seqs_.store(0, std::memory_order_relaxed);
    return Status::Ok();
} catch (const std::exception& e) {
    active_seqs_.store(0, std::memory_order_relaxed);
    return Status::Error(99, e.what());
}

Status SonicEngine::benchmark_tokens(int n_prompt,
                                     int n_gen,
                                     bool use_mtp,
                                     int mtp_k,
                                     double& out_pp_tps,
                                     double& out_tg_tps,
                                     double& out_mtp_accept) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!model_) return Status::Error(1, "No model loaded");

    out_pp_tps = 0.0;
    out_tg_tps = 0.0;
    out_mtp_accept = 0.0;

    // Build realistic token sequence from a repeated technical paragraph
    std::vector<int32_t> seed = tokenizer_.encode(
        "The RTX 4060 executes quantized matrix multiplications using warp-specialized CUDA kernels "
        "and paged attention with sliding window and shared key-value caches across layers. ",
        true, true);
    if (seed.size() < 4) seed = {2, 100, 200, 300, 400};

    std::vector<int32_t> prompt;
    prompt.reserve(static_cast<size_t>(n_prompt));
    while (static_cast<int>(prompt.size()) < n_prompt) {
        for (int32_t t : seed) {
            if (static_cast<int>(prompt.size()) < n_prompt) prompt.push_back(t);
        }
    }

    kv_.clear();
    ForwardResult fwd{};

    // Measure prefill (warmup ensures scratch + cuBLAS heuristics are hot, matching llama-bench)
    if (n_prompt > 0) {
        constexpr int CHUNK = 1024;
        // Single warmup pass for exact scratch sizing
        {
            ForwardRequest wreq;
            wreq.tokens = prompt.data();
            wreq.n_tokens = std::min(CHUNK, n_prompt);
            wreq.start_pos = 0;
            Status wst = model_->forward(wreq, kv_, compute_stream_.get(), fwd);
            if (!wst) return wst;
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            kv_.clear();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int off = 0; off < n_prompt; off += CHUNK) {
            const int n = std::min(CHUNK, n_prompt - off);
            ForwardRequest req;
            req.tokens = prompt.data() + off;
            req.n_tokens = n;
            req.start_pos = off;
            req.skip_logits = (off + n < n_prompt);
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        out_pp_tps = (secs > 0.0) ? (static_cast<double>(n_prompt) / secs) : 0.0;
        last_pp_tps_.store(out_pp_tps, std::memory_order_relaxed);
    }

    // Measure decode (tg)
    if (n_gen > 0) {
        const int vocab = model_->config().n_vocab;
        const int d_model = model_->config().n_embd;
        kernels::SampleParams greedy{};
        greedy.temperature = 0.0f;

        const bool is_muse = (model_->config().arch == ModelArch::MUSE_GLIMMER);
        const bool do_mtp = use_mtp && mtp_.is_loaded() && model_->config().arch == ModelArch::GEMMA4;
        const bool do_eagle = use_mtp && !do_mtp && !is_kv_k8v4(kv_.dtype()) &&
                              is_muse && muse_eagle_.is_loaded();
        const bool do_self_spec = use_mtp && !do_mtp && !do_eagle && !is_kv_k8v4(kv_.dtype()) &&
                                  model_->supports_self_speculation();

        EngineAuxState& aux = get_engine_aux(this);
        aux.eagle_synced_tokens.clear();
        aux.eagle_prefill_ready = false;

        if (do_eagle) {
            aux.ensure_eagle_buffers(d_model);
            muse_eagle_.clear_prompt_boost();
            muse_eagle_.reset_kv(compute_stream_.get());
            kv_.clear();
            if (n_prompt > 0) {
                constexpr int ECHUNK = 64;
                for (int off = 0; off < n_prompt; off += ECHUNK) {
                    const int n = std::min(ECHUNK, n_prompt - off);
                    const bool is_last = (off + n == n_prompt);
                    ForwardRequest ereq;
                    ereq.tokens = prompt.data() + off;
                    ereq.n_tokens = n;
                    ereq.start_pos = off;
                    ereq.return_all_logits = false;
                    ereq.return_all_hidden = true;
                    ereq.greedy_argmax_only = is_last;
                    ereq.skip_logits = !is_last;
                    Status est = model_->forward(ereq, kv_, compute_stream_.get(), fwd);
                    if (!est) return est;
                    const float* h_high_seq = fwd.d_h_nextn;
                    const float* h_low_seq  = (fwd.d_h_low != nullptr) ? fwd.d_h_low : h_high_seq;
                    const float* h_mid_seq  = (fwd.d_h_mid != nullptr) ? fwd.d_h_mid : h_high_seq;
                    const int n_pairs = is_last ? (n - 1) : n;
                    if (n_pairs > 0) {
                        est = muse_eagle_.advance_kv(*model_, h_low_seq, h_mid_seq, h_high_seq,
                                                     prompt.data() + off + 1,
                                                     n_pairs, off, compute_stream_.get());
                        if (!est) return est;
                    }
                    if (is_last) {
                        aux.save_eagle_last_row(h_low_seq, h_mid_seq, h_high_seq,
                                                n - 1, d_model, compute_stream_.get());
                    }
                }
            } else {
                int32_t bos = tokenizer_.bos_id();
                ForwardRequest req;
                req.tokens = &bos;
                req.n_tokens = 1;
                req.start_pos = 0;
                req.greedy_argmax_only = true;
                Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
                if (!st) return st;
                aux.save_eagle_last_row(fwd.d_h_low, fwd.d_h_mid, fwd.d_h_nextn,
                                        0, d_model, compute_stream_.get());
            }
        } else if (n_prompt == 0) {
            int32_t bos = tokenizer_.bos_id();
            ForwardRequest req;
            req.tokens = &bos;
            req.n_tokens = 1;
            req.start_pos = 0;
            req.greedy_argmax_only = is_muse;
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
        }

        int32_t cur_tok = 0;
        if (fwd.d_greedy_ids != nullptr) {
            const int last_row = std::max(0, fwd.n_out - 1);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(&cur_tok, fwd.d_greedy_ids + last_row, sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        } else if (fwd.d_hot_logits != nullptr && fwd.n_hot > 0 && fwd.h_hot_ids != nullptr) {
            const int last_row = std::max(0, fwd.n_out - 1);
            const int32_t hi = kernels::sample_token_gpu(
                fwd.d_hot_logits + static_cast<size_t>(last_row) * fwd.n_hot,
                fwd.n_hot, greedy, {}, d_sample_scratch_.data(), d_sample_scratch_.size(),
                compute_stream_.get());
            cur_tok = (hi >= 0 && hi < fwd.n_hot) ? fwd.h_hot_ids[hi] : 0;
        } else {
            const int last_row = std::max(0, fwd.n_out - 1);
            cur_tok = kernels::sample_token_gpu(
                fwd.d_logits + static_cast<size_t>(last_row) * vocab, vocab, greedy, {},
                d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
        }

        if (do_mtp || do_eagle || do_self_spec) {
            mtp_.reset_stats();
        }
        if (do_mtp) {
            mtp_.prepare_for_prompt(prompt, compute_stream_.get());
        }

        SuffixLookupDrafter bench_suffix;
        if (do_eagle || do_self_spec) {
            bench_suffix.reset(prompt);
            bench_suffix.push(cur_tok);
        }

        bool bench_is_sonic = false;
        {
            std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
            bench_is_sonic = (g_engine_sonic_files.find(this) != g_engine_sonic_files.end());
        }

        const int bench_self_max_k = (mtp_k <= 4) ? 7 : std::clamp(mtp_k, 3, 7);
        int bench_self_k = std::clamp(5, 3, bench_self_max_k);
        int bench_suffix_streak = 0;

        // Warmup decode/spec CUDA Graphs so graph capture/instantiation is excluded from steady-state tg timing!
        const int base_kv_len = kv_.seq_len();
        if (do_eagle && base_kv_len + 18 < kv_.config().max_context) {
            SpecTrie wtrie;
            std::vector<SuffixBranch> wsuf;
            int wm = 0, wreal = 1;
            build_eagle_spec_trie(muse_eagle_, *model_,
                                  aux.d_eagle_h_low_last.as<float>(),
                                  aux.d_eagle_h_mid_last.as<float>(),
                                  aux.d_eagle_h_high_last.as<float>(),
                                  cur_tok, base_kv_len - 1, compute_stream_.get(),
                                  bench_suffix, true, 0, wtrie, wsuf, wm, wreal);
            const int env_tm = query_muse_env_tree_m();
            const bool auto_m24 = query_muse_auto_m24();
            const int warm_ms[5] = {8, 12, 16, 24, 32};
            for (int cand_m : warm_ms) {
                if (env_tm > 0) {
                    if (cand_m != env_tm) continue;
                } else {
                    if (cand_m != 8 && cand_m != 16 && !(auto_m24 && cand_m == 24)) continue;
                }
                if (base_kv_len + cand_m + 2 >= kv_.config().max_context) continue;
                SpecTrie m_trie;
                m_trie.init(cur_tok);
                m_trie.pad_to(cand_m, cur_tok);
                ForwardRequest wvreq;
                wvreq.tokens = m_trie.toks;
                wvreq.tree_depths = m_trie.depths;
                wvreq.tree_masks = m_trie.masks;
                wvreq.n_tokens = cand_m;
                wvreq.start_pos = base_kv_len;
                wvreq.return_all_logits = true;
                wvreq.greedy_argmax_only = true;
                ForwardResult wvfwd{};
                (void)model_->forward(wvreq, kv_, compute_stream_.get(), wvfwd);
                kv_.truncate(base_kv_len, compute_stream_.get());
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            kv_.truncate(base_kv_len, compute_stream_.get());
            muse_eagle_.truncate_kv(base_kv_len - 1, compute_stream_.get());
            mtp_.reset_stats();
        } else if (do_self_spec && base_kv_len + 18 < kv_.config().max_context) {
            std::vector<SelfSpecDraftStep> wsteps;
            (void)model_->draft_self_spec_tree(cur_tok, base_kv_len, bench_self_k,
                                               kv_, compute_stream_.get(), wsteps);
            kv_.truncate(base_kv_len, compute_stream_.get());

            const int env_tm = query_muse_env_tree_m();
            const int wm = (env_tm > 0) ? env_tm : 8;
            SpecTrie wtrie;
            wtrie.init(cur_tok);
            for (const auto& ws : wsteps) {
                if (wtrie.size >= wm) break;
                wtrie.add_child(wtrie.size - 1, ws.top1, wm, -1);
            }
            wtrie.pad_to(wm, cur_tok);

            ForwardRequest wvreq;
            wvreq.tokens = wtrie.toks;
            wvreq.tree_depths = wtrie.depths;
            wvreq.tree_masks = wtrie.masks;
            wvreq.n_tokens = wm;
            wvreq.start_pos = base_kv_len;
            wvreq.return_all_logits = true;
            wvreq.greedy_argmax_only = true;
            ForwardResult wvfwd{};
            (void)model_->forward(wvreq, kv_, compute_stream_.get(), wvfwd);

            if (bench_is_sonic && wm != 16 && base_kv_len + 18 < kv_.config().max_context) {
                kv_.truncate(base_kv_len, compute_stream_.get());
                wtrie.pad_to(16, cur_tok);
                wvreq.n_tokens = 16;
                (void)model_->forward(wvreq, kv_, compute_stream_.get(), wvfwd);
            }

            kv_.truncate(base_kv_len, compute_stream_.get());
            ForwardRequest w1;
            w1.tokens = &cur_tok;
            w1.n_tokens = 1;
            w1.start_pos = base_kv_len;
            w1.greedy_argmax_only = true;
            ForwardResult wf1{};
            (void)model_->forward(w1, kv_, compute_stream_.get(), wf1);
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            kv_.truncate(base_kv_len, compute_stream_.get());
            mtp_.reset_stats();
        } else if (!do_mtp && base_kv_len + 1 < kv_.config().max_context) {
            ForwardRequest wreq;
            wreq.tokens = &cur_tok;
            wreq.n_tokens = 1;
            wreq.start_pos = base_kv_len;
            wreq.greedy_argmax_only = true;
            ForwardResult wfwd{};
            model_->forward(wreq, kv_, compute_stream_.get(), wfwd);
            SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            kv_.truncate(base_kv_len, compute_stream_.get());
        }

        int produced = 0;
        int cur_pos = base_kv_len;
        const auto t0 = std::chrono::steady_clock::now();

        while (produced < n_gen && cur_pos + 1 < kv_.config().max_context) {
            if (do_mtp && fwd.d_h_nextn && cur_pos + mtp_k + 2 < kv_.config().max_context) {
                std::vector<int32_t> drafts;
                Status dst = mtp_.draft_tokens(model_->token_embd_tensor(), cur_tok,
                                               fwd.d_h_nextn, kv_, cur_pos, mtp_k,
                                               compute_stream_.get(), drafts);
                if (!dst || drafts.empty()) break;

                std::vector<int32_t> batch;
                batch.push_back(cur_tok);
                batch.insert(batch.end(), drafts.begin(), drafts.end());

                ForwardRequest vreq;
                vreq.tokens = batch.data();
                vreq.n_tokens = static_cast<int>(batch.size());
                vreq.start_pos = cur_pos;
                vreq.return_all_logits = true;
                vreq.greedy_argmax_only = true;
                Status st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
                if (!st) return st;

                int n_acc = 0;
                int32_t bonus = 0;
                std::vector<int32_t> target_preds(batch.size(), 0);
                if (fwd.d_greedy_ids) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds.data(), fwd.d_greedy_ids,
                                                     batch.size() * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                } else {
                    int32_t* d_ids = reinterpret_cast<int32_t*>(
                        static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
                    kernels::argmax_batch_gpu(fwd.d_logits, static_cast<int>(batch.size()), vocab,
                                              d_ids, d_sample_scratch_.data(), compute_stream_.get());
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds.data(), d_ids,
                                                     batch.size() * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                }
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                for (int j = 0; j < static_cast<int>(drafts.size()); ++j) {
                    if (target_preds[j] == drafts[j]) {
                        ++n_acc;
                    } else {
                        bonus = target_preds[j];
                        break;
                    }
                }
                if (n_acc == static_cast<int>(drafts.size())) {
                    bonus = target_preds[drafts.size()];
                }
                mtp_.record_verification(static_cast<int>(drafts.size()), n_acc);
                cur_pos += (n_acc + 1);
                kv_.truncate(cur_pos, compute_stream_.get());
                if (fwd.d_h_nextn) {
                    fwd.d_h_nextn = fwd.d_h_nextn + static_cast<size_t>(n_acc) * model_->config().n_embd;
                }
                cur_tok = bonus;
                produced += (n_acc + 1);
            } else if ((do_eagle || do_self_spec) && (n_gen - produced) > 1 &&
                       cur_pos + 34 < kv_.config().max_context) {
                const int rem_bench = n_gen - produced;
                const int old_cur_pos = cur_pos;
                const int32_t old_root_tok = cur_tok;
                SpecTrie trie;
                std::vector<SuffixBranch> suf_branches;
                int target_m = 0;
                int trie_real_size = 1;
                int spine_len = 0;
                bool used_self_draft = false;

                if (do_eagle) {
                    build_eagle_spec_trie(muse_eagle_, *model_,
                                          aux.d_eagle_h_low_last.as<float>(),
                                          aux.d_eagle_h_mid_last.as<float>(),
                                          aux.d_eagle_h_high_last.as<float>(),
                                          cur_tok, cur_pos - 1, compute_stream_.get(),
                                          bench_suffix, true, bench_suffix_streak,
                                          trie, suf_branches, target_m, trie_real_size);
                } else {
                    build_muse_spec_trie(model_.get(), kv_, compute_stream_.get(), bench_suffix,
                                         true, true, bench_is_sonic,
                                         cur_tok, cur_pos, rem_bench, bench_self_k, bench_suffix_streak,
                                         trie, suf_branches, target_m, trie_real_size,
                                         spine_len, used_self_draft);
                }

                if (target_m <= 0 || trie.size != target_m) {
                    ForwardRequest req;
                    req.tokens = &cur_tok;
                    req.n_tokens = 1;
                    req.start_pos = cur_pos;
                    req.greedy_argmax_only = true;
                    Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
                    if (!st) return st;
                    cur_pos += 1;
                    if (do_eagle) {
                        st = commit_eagle_verify_step(
                            muse_eagle_, *model_, aux, d_model, old_cur_pos, old_root_tok,
                            fwd.d_h_low, fwd.d_h_mid, fwd.d_h_nextn,
                            nullptr, nullptr, 0, compute_stream_.get());
                        if (!st) return st;
                    }
                    if (fwd.d_greedy_ids) {
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(&cur_tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                         cudaMemcpyDeviceToHost, compute_stream_.get()));
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                    } else {
                        cur_tok = kernels::sample_token_gpu(
                            fwd.d_logits, vocab, greedy, {},
                            d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                    }
                    bench_suffix.push(cur_tok);
                    ++produced;
                    continue;
                }

                ForwardRequest vreq;
                vreq.tokens = trie.toks;
                vreq.tree_depths = trie.depths;
                vreq.tree_masks = trie.masks;
                vreq.n_tokens = target_m;
                vreq.start_pos = cur_pos;
                vreq.return_all_logits = true;
                vreq.greedy_argmax_only = true;
                Status st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
                if (!st) return st;

                int32_t target_preds[32]{};
                if (fwd.d_greedy_ids) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, fwd.d_greedy_ids,
                                                     static_cast<size_t>(target_m) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                } else {
                    int32_t* d_ids = reinterpret_cast<int32_t*>(
                        static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
                    kernels::argmax_batch_gpu(fwd.d_logits, target_m, vocab,
                                              d_ids, d_sample_scratch_.data(), compute_stream_.get());
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, d_ids,
                                                     static_cast<size_t>(target_m) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                }
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));

                bench_suffix.record_verified_trie(trie.toks, trie.parent, target_preds, trie_real_size);

                int accepted_nodes[32]{};
                int32_t accepted_toks[32]{};
                int n_acc = 0;
                int last_node = 0;
                int matched_suf_branch = -1;
                int n_suf_acc = 0;
                int32_t bonus = target_preds[0];
                while (true) {
                    const int32_t pred = target_preds[last_node];
                    int matched_child = -1;
                    for (int c = last_node + 1; c < target_m; ++c) {
                        if (trie.parent[c] == last_node && trie.toks[c] == pred) {
                            matched_child = c;
                            break;
                        }
                    }
                    if (matched_child < 0) {
                        bonus = pred;
                        break;
                    }
                    accepted_nodes[n_acc] = matched_child;
                    accepted_toks[n_acc] = pred;
                    ++n_acc;
                    if (trie.branch_tag[matched_child] >= 0) {
                        matched_suf_branch = trie.branch_tag[matched_child];
                        ++n_suf_acc;
                    }
                    last_node = matched_child;
                    bench_suffix.push(pred);
                    if (produced + n_acc >= n_gen) break;
                }
                bench_suffix.push(bonus);

                if (do_eagle) {
                    st = commit_eagle_verify_step(
                        muse_eagle_, *model_, aux, d_model, old_cur_pos, old_root_tok,
                        fwd.d_h_low, fwd.d_h_mid, fwd.d_h_nextn,
                        accepted_nodes, accepted_toks, n_acc,
                        compute_stream_.get());
                    if (!st) return st;
                }

                bench_suffix_streak = n_suf_acc;
                if (matched_suf_branch >= 0 &&
                    matched_suf_branch < static_cast<int>(suf_branches.size())) {
                    bench_suffix.notify_accepted_match(
                        suf_branches[static_cast<size_t>(matched_suf_branch)].match_end,
                        n_suf_acc);
                }

                if (!do_eagle && used_self_draft && spine_len > 0) {
                    if (n_acc >= spine_len) {
                        bench_self_k = std::min(bench_self_max_k, bench_self_k + 1);
                    } else if (n_acc <= 1) {
                        bench_self_k = std::max(3, bench_self_k - 1);
                    } else if (n_acc >= 4 && bench_self_k < 5) {
                        bench_self_k = std::min(bench_self_max_k, bench_self_k + 1);
                    }
                }

                mtp_.record_verification(std::max(1, trie.max_depth), n_acc);

                if (n_acc > 0) {
                    int32_t dst_slots[32]{};
                    int32_t src_slots[32]{};
                    for (int i = 0; i < n_acc; ++i) {
                        dst_slots[i] = cur_pos + 1 + i;
                        src_slots[i] = cur_pos + accepted_nodes[i];
                    }
                    kernels::compact_kv_slots_gpu(kv_, dst_slots, src_slots,
                                                  n_acc, compute_stream_.get());
                    const auto& mcfg = model_->config();
                    for (int il = 0; il < mcfg.n_layers; ++il) {
                        if (!mcfg.is_swa[il] && kv_.layer_owns_kv(il) && kv_.layer_has_sparse_index(il)) {
                            kv_.update_sparse_bboxes(il, cur_pos + 1, n_acc, compute_stream_.get());
                        }
                    }
                }
                cur_pos += (n_acc + 1);
                kv_.truncate(cur_pos, compute_stream_.get());
                if (fwd.d_h_nextn) {
                    fwd.d_h_nextn = fwd.d_h_nextn + static_cast<size_t>(last_node) * d_model;
                }
                if (fwd.d_h_low) {
                    fwd.d_h_low = fwd.d_h_low + static_cast<size_t>(last_node) * d_model;
                }
                if (fwd.d_h_mid) {
                    fwd.d_h_mid = fwd.d_h_mid + static_cast<size_t>(last_node) * d_model;
                }
                cur_tok = bonus;
                produced += (n_acc + 1);
            } else {
                const int old_cur_pos = cur_pos;
                const int32_t old_root_tok = cur_tok;
                ForwardRequest req;
                req.tokens = &cur_tok;
                req.n_tokens = 1;
                req.start_pos = cur_pos;
                req.greedy_argmax_only = true;
                Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
                if (!st) return st;
                cur_pos += 1;
                if (do_eagle) {
                    st = commit_eagle_verify_step(
                        muse_eagle_, *model_, aux, d_model, old_cur_pos, old_root_tok,
                        fwd.d_h_low, fwd.d_h_mid, fwd.d_h_nextn,
                        nullptr, nullptr, 0, compute_stream_.get());
                    if (!st) return st;
                }
                if (fwd.d_greedy_ids) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(&cur_tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                } else {
                    cur_tok = kernels::sample_token_gpu(
                        fwd.d_logits, vocab, greedy, {},
                        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                }
                if (do_eagle || do_self_spec) bench_suffix.push(cur_tok);
                ++produced;
            }
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        out_tg_tps = (secs > 0.0) ? (static_cast<double>(produced) / secs) : 0.0;
        last_tg_tps_.store(out_tg_tps, std::memory_order_relaxed);
        if (do_mtp || do_eagle || do_self_spec) out_mtp_accept = mtp_.acceptance_rate();
    }

    return Status::Ok();
}

Status SonicEngine::benchmark_batched_decode(int batch_size,
                                             int n_steps,
                                             double& out_agg_tps,
                                             double& out_per_seq_tps,
                                             bool& out_seq0_exact) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    if (!model_) return Status::Error(1, "No model loaded");
    if (batch_size < 1 || batch_size > 128 || n_steps <= 0) {
        return Status::Error(2, "Invalid batch_size (1..128) or n_steps");
    }

    const int vocab = model_->config().n_vocab;
    const int32_t bos = tokenizer_.bos_id();
    const int seq_stride = std::min(128, kv_.layer_max_tokens(0) / std::max(1, batch_size));
    // Seed seq 0 with a real prompt prefix so greedy decode isn't unconstrained BOS tie-breaking
    std::vector<int32_t> seed_prompt = tokenizer_.encode("The capital of France is", true, false);
    if (seed_prompt.empty()) seed_prompt.push_back(bos);
    const int pre_len = static_cast<int>(seed_prompt.size());
    const int steps = std::min(n_steps, seq_stride - pre_len - 2);
    if (steps <= 0) return Status::Error(3, "Insufficient KV capacity for batched decode");

    // 1. Reference single-sequence B=1 greedy run for sequence 0 exact parity verification!
    EngineAuxState& aux = get_engine_aux(this);
    aux.eagle_synced_tokens.clear();
    aux.eagle_prefill_ready = false;
    if (compute_stream_.get()) SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    if (muse_eagle_.is_loaded()) muse_eagle_.reset_kv(compute_stream_.get());
    const bool ref_greedy_argmax = (model_->config().arch == ModelArch::MUSE_GLIMMER);
    std::vector<int32_t> ref_seq0;
    ref_seq0.reserve(static_cast<size_t>(steps));
    {
        kv_.clear();
        kernels::SampleParams greedy{};
        greedy.temperature = 0.0f;
        int32_t tok = bos;
        for (int s = 0; s < pre_len + steps; ++s) {
            const int32_t in_tok = (s < pre_len) ? seed_prompt[s] : tok;
            ForwardRequest req;
            req.tokens = &in_tok;
            req.n_tokens = 1;
            req.start_pos = s;
            req.greedy_argmax_only = ref_greedy_argmax;
            ForwardResult fwd{};
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
            if (fwd.d_greedy_ids) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(&tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, compute_stream_.get()));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            } else {
                tok = kernels::sample_token_gpu(fwd.d_logits, vocab, greedy, {},
                                                d_sample_scratch_.data(), d_sample_scratch_.size(),
                                                compute_stream_.get());
            }
            if (s >= pre_len - 1 && static_cast<int>(ref_seq0.size()) < steps) {
                ref_seq0.push_back(tok);
            }
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    }

    if (batch_size == 1) {
        kv_.clear();
        kernels::SampleParams greedy{};
        greedy.temperature = 0.0f;
        int32_t tok = bos;
        for (int s = 0; s < pre_len; ++s) {
            ForwardRequest req;
            req.tokens = &seed_prompt[s];
            req.n_tokens = 1;
            req.start_pos = s;
            req.greedy_argmax_only = ref_greedy_argmax;
            ForwardResult fwd{};
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
            if (fwd.d_greedy_ids) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(&tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, compute_stream_.get()));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            } else {
                tok = kernels::sample_token_gpu(fwd.d_logits, vocab, greedy, {},
                                                d_sample_scratch_.data(), d_sample_scratch_.size(),
                                                compute_stream_.get());
            }
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < steps; ++s) {
            ForwardRequest req;
            req.tokens = &tok;
            req.n_tokens = 1;
            req.start_pos = pre_len + s;
            req.greedy_argmax_only = true;
            ForwardResult fwd{};
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
            if (fwd.d_greedy_ids) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(&tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, compute_stream_.get()));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            } else {
                tok = kernels::sample_token_gpu(fwd.d_logits, vocab, greedy, {},
                                                d_sample_scratch_.data(), d_sample_scratch_.size(),
                                                compute_stream_.get());
            }
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        out_agg_tps = (secs > 0.0) ? (static_cast<double>(steps) / secs) : 0.0;
        out_per_seq_tps = out_agg_tps;
        out_seq0_exact = true;
        return Status::Ok();
    }

    // 2. Warmup batched CUDA Graph + feed prompt prefix across all B sequences
    int32_t toks[128], pos[128], kv_starts[128], kv_lens[128];
    int32_t* d_ids = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
    kv_.clear();
    for (int b = 0; b < batch_size; ++b) kv_starts[b] = b * seq_stride;

    std::vector<int32_t> got_seq0;
    got_seq0.reserve(static_cast<size_t>(steps));
    active_seqs_.store(batch_size, std::memory_order_relaxed);

    // Feed seed prompt tokens (step 0 captures CUDA graph, step pre_len-1 yields first generated token)
    for (int s = 0; s < pre_len; ++s) {
        for (int b = 0; b < batch_size; ++b) {
            toks[b] = (b == 0) ? seed_prompt[s] : (bos + 10 + b + s);
            pos[b] = s;
            kv_lens[b] = s + 1;
        }
        ForwardRequest req;
        req.tokens = toks;
        req.n_tokens = batch_size;
        req.start_pos = 0;
        req.return_all_logits = true;
        req.greedy_argmax_only = true;
        req.is_batched_decode = true;
        req.batch_positions = pos;
        req.batch_kv_starts = kv_starts;
        req.batch_kv_lens = kv_lens;
        ForwardResult fwd{};
        Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
        if (!st) { active_seqs_.store(0); return st; }
        if (fwd.d_greedy_ids) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(toks, fwd.d_greedy_ids,
                                             static_cast<size_t>(batch_size) * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
        } else {
            kernels::argmax_batch_gpu(fwd.d_logits, batch_size, vocab,
                                      d_ids, d_sample_scratch_.data(), compute_stream_.get());
            SONIC_CUDA_CHECK(cudaMemcpyAsync(toks, d_ids,
                                             static_cast<size_t>(batch_size) * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    }
    got_seq0.push_back(toks[0]);

    // 3. Timed Continuous Batched Multi-Agent Decode across B independent sequences!
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        for (int b = 0; b < batch_size; ++b) {
            pos[b] = pre_len + s;
            kv_lens[b] = pre_len + s + 1;
        }
        ForwardRequest req;
        req.tokens = toks;
        req.n_tokens = batch_size;
        req.start_pos = 0;
        req.return_all_logits = true;
        req.greedy_argmax_only = true;
        req.is_batched_decode = true;
        req.batch_positions = pos;
        req.batch_kv_starts = kv_starts;
        req.batch_kv_lens = kv_lens;
        ForwardResult fwd{};
        Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
        if (!st) { active_seqs_.store(0); return st; }

        if (fwd.d_greedy_ids) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(toks, fwd.d_greedy_ids,
                                             static_cast<size_t>(batch_size) * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
        } else {
            kernels::argmax_batch_gpu(fwd.d_logits, batch_size, vocab,
                                      d_ids, d_sample_scratch_.data(), compute_stream_.get());
            SONIC_CUDA_CHECK(cudaMemcpyAsync(toks, d_ids,
                                             static_cast<size_t>(batch_size) * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, compute_stream_.get()));
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        if (static_cast<int>(got_seq0.size()) < steps) got_seq0.push_back(toks[0]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    active_seqs_.store(0, std::memory_order_relaxed);

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    out_agg_tps = (secs > 0.0) ? (static_cast<double>(batch_size) * steps / secs) : 0.0;
    out_per_seq_tps = out_agg_tps / static_cast<double>(batch_size);
    out_seq0_exact = (got_seq0 == ref_seq0);
    if (!out_seq0_exact) {
        for (size_t i = 0; i < std::min(got_seq0.size(), ref_seq0.size()); ++i) {
            if (got_seq0[i] != ref_seq0[i]) {
                std::printf("  [SEQ0 DIFF B=%d] step %zu/%zu: got=%d ref=%d\n",
                            batch_size, i, ref_seq0.size(), got_seq0[i], ref_seq0[i]);
                break;
            }
        }
    }
    return Status::Ok();
}

Status SonicEngine::save_kv_prefix(const std::string& path) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    return kv_.save_to_nvme(path, last_prompt_tokens_);
}

Status SonicEngine::load_kv_prefix(const std::string& path) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    EngineAuxState& aux = get_engine_aux(this);
    aux.eagle_synced_tokens.clear();
    aux.eagle_prefill_ready = false;
    if (muse_eagle_.is_loaded() && compute_stream_.get()) {
        muse_eagle_.reset_kv(compute_stream_.get());
    }
    return kv_.load_from_nvme(path, last_prompt_tokens_);
}

TelemetrySnapshot SonicEngine::telemetry() const {
    TelemetrySnapshot t;
    t.timestamp_us = now_us();
    const GpuMemoryInfo gi = query_gpu_memory_info(0);
    t.vram_used_bytes = gi.used_bytes;
    t.vram_total_bytes = gi.total_bytes;
    t.ram_cache_bytes = mem_.ram_allocated_bytes();
    t.nvme_bytes_read = mem_.nvme_bytes_read();
    t.nvme_read_ops = mem_.nvme_read_ops();
    t.nvme_bandwidth_gbps = mem_.nvme_bandwidth_gbps();
    t.prefill_tok_per_sec = last_pp_tps_.load(std::memory_order_relaxed);
    t.decode_tok_per_sec = last_tg_tps_.load(std::memory_order_relaxed);
    t.mtp_acceptance_rate = mtp_.acceptance_rate();
    t.mtp_speedup = mtp_.estimated_speedup();
    t.kv_pages_vram = kv_.pages_in_vram();
    t.kv_pages_ram = kv_.pages_in_ram();
    t.kv_pages_nvme = kv_.pages_in_nvme();
    t.kv_pages_total = kv_.pages_total();
    t.active_sequences = active_seqs_.load(std::memory_order_relaxed);
    t.cuda_graph_hits = model_ ? model_->cuda_graph_hits() : 0;
    t.tier_mode = opts_.tier_mode;
    t.kv_dtype = opts_.kv_dtype;
    t.model_loaded = (model_ != nullptr);
    t.mmproj_loaded = mm_.is_loaded();
    t.mtp_loaded = mtp_.is_loaded();
    return t;
}

} // namespace sonic
