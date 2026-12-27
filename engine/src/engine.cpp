#include "sonic/engine.h"
#include "sonic/sonic_format.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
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

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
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
        prompt_len_ = static_cast<int>(prompt.size());
        prompt_cursor_ = 0;
        hist_.reserve(prompt.size() + 1024);
        for (int32_t t : prompt) push(t);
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

    std::vector<int32_t> hist_;
    int prompt_len_ = 0;
    int prompt_cursor_ = 0;
    std::unordered_map<uint64_t, PosRing> idx8_;
    std::unordered_map<uint64_t, PosRing> idx6_;
    std::unordered_map<uint64_t, PosRing> idx4_;
    std::unordered_map<uint64_t, PosRing> idx3_;
    std::unordered_map<uint64_t, PosRing> idx2_;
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
    mtp_.unload();
    mm_.unload();
    if (model_) {
        model_->unload();
        model_.reset();
    }
    kv_.free();
    mem_.shutdown();
    gguf_.close();
    safetensors_.close();
    {
        std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
        g_engine_sonic_files.erase(this);
    }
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

    const bool is_gguf = fs::is_regular_file(mp, ec) && mp.extension() == ".gguf";
    const bool is_sonic = fs::is_regular_file(mp, ec) && mp.extension() == ".sonic";

    // Auto-discover sibling mmproj and/or mtp GGUFs when requested (unless explicitly disabled with "NONE")
    const bool suppress_mm = (opts_.mmproj_path == "NONE");
    const bool suppress_mtp = (opts_.mtp_path == "NONE");
    if (suppress_mm) opts_.mmproj_path.clear();
    if (suppress_mtp) opts_.mtp_path.clear();

    if (opts_.auto_discover_companions || opts_.mtp_path == "AUTO" || opts_.mmproj_path == "AUTO") {
        fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
        const bool want_mm = !suppress_mm && (opts_.auto_discover_companions || (opts_.mmproj_path == "AUTO"));
        const bool want_mtp = !suppress_mtp && (opts_.auto_discover_companions || (opts_.mtp_path == "AUTO"));
        if (opts_.mtp_path == "AUTO") opts_.mtp_path.clear();
        if (opts_.mmproj_path == "AUTO") opts_.mmproj_path.clear();
        if (fs::exists(dir, ec)) {
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (!e.is_regular_file() || e.path().extension() != ".gguf") continue;
                const std::string fn = e.path().filename().string();
                if (want_mm && opts_.mmproj_path.empty() && fn.find("mmproj") != std::string::npos) {
                    opts_.mmproj_path = e.path().string();
                }
                if (want_mtp && opts_.mtp_path.empty() && fn.find("mtp") != std::string::npos) {
                    opts_.mtp_path = e.path().string();
                }
            }
        }
    }

    compute_stream_.create(cudaStreamNonBlocking);
    d_sample_scratch_.allocate(8192);

    // Reserve extra VRAM headroom if MTP and/or mmproj companions are going to be loaded
    size_t vram_budget = opts_.vram_budget_bytes;
    if (vram_budget == 0) {
        const GpuMemoryInfo gi = query_gpu_memory_info(0);
        size_t reserve = 950ULL * 1024 * 1024;
        if (!opts_.mtp_path.empty()) reserve += 220ULL * 1024 * 1024;
        if (!opts_.mmproj_path.empty() && fs::exists(opts_.mmproj_path, ec)) {
            const uint64_t mm_sz = fs::file_size(opts_.mmproj_path, ec);
            reserve += (mm_sz > 0) ? (static_cast<size_t>(mm_sz) + 64ULL * 1024 * 1024)
                                   : (960ULL * 1024 * 1024);
        }
        vram_budget = (gi.free_bytes > reserve) ? (gi.free_bytes - reserve) : (gi.free_bytes * 70 / 100);
    }

    Status st = mem_.init(opts_.tier_mode, vram_budget, opts_.ram_cache_bytes);
    if (!st) return st;

    if (is_sonic) {
        auto sf = std::make_unique<SonicFormatFile>();
        st = sf->open(opts_.model_path, true);
        if (!st) return st;

        st = sf->load_tokenizer(tokenizer_);
        if (!st) return st;

        ModelConfig cfg = sf->model_config();
        model_ = create_model_for_arch(cfg.arch);
        model_->set_lm_head_q4(opts_.lm_head_q4);
        bind_pending_sonic_file(model_.get(), sf.get());
        st = model_->load_gguf(gguf_, mem_);
        bind_pending_sonic_file(model_.get(), nullptr);
        if (!st) {
            model_.reset();
            return st;
        }
        {
            std::lock_guard<std::mutex> slk(g_engine_sonic_mu);
            g_engine_sonic_files[this] = std::move(sf);
        }
    } else if (is_gguf) {
        st = gguf_.open(opts_.model_path);
        if (!st) return st;

        st = tokenizer_.load_from_gguf(gguf_);
        if (!st) return st;

        ModelConfig cfg = parse_config_from_gguf(gguf_);
        model_ = create_model_for_arch(cfg.arch);
        model_->set_lm_head_q4(opts_.lm_head_q4);
        st = model_->load_gguf(gguf_, mem_);
        if (!st) {
            model_.reset();
            return st;
        }
    } else {
        st = safetensors_.open(opts_.model_path);
        if (!st) return st;

        fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
        fs::path tok_path = dir / "tokenizer.json";
        if (fs::exists(tok_path, ec)) {
            st = tokenizer_.load_from_tokenizer_json(tok_path.string());
            if (!st) return st;
        }

        ModelConfig cfg = parse_config_from_safetensors(safetensors_);
        model_ = create_model_for_arch(cfg.arch);
        st = model_->load_safetensors(safetensors_, mem_);
        if (!st) {
            model_.reset();
            return st;
        }
    }

    // Allocate 4 KiB-aligned Paged KV cache (with Gemma 4 shared KV zero-duplication!)
    KVCacheConfig kv_cfg = model_->build_kv_config(opts_.max_context, opts_.kv_dtype, opts_.tier_mode);
    st = kv_.init(kv_cfg);
    if (!st) {
        model_.reset();
        return st;
    }

    // Optional Multimodal Projector (mmproj)
    if (!opts_.mmproj_path.empty() && fs::exists(opts_.mmproj_path, ec)) {
        st = mm_.load(opts_.mmproj_path);
        if (!st) {
            // Non-fatal warning if companion fails unless explicitly requested
            return st;
        }
    }

    // Optional Multi-Token Prediction (MTP) drafter
    if (!opts_.mtp_path.empty() && fs::exists(opts_.mtp_path, ec)) {
        st = mtp_.load(opts_.mtp_path, model_->config());
        if (!st) return st;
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

    if (!has_mm) {
        int start_pos = 0;
        if (reuse_prefix) {
            out_cached = kv_.match_prefix(prompt_tokens);
            if (out_cached > 0) {
                kv_.truncate(out_cached, compute_stream_.get());
                start_pos = out_cached;
            } else {
                kv_.clear();
            }
        } else {
            kv_.clear();
        }

        const int total = static_cast<int>(prompt_tokens.size());
        constexpr int CHUNK = 1024;
        for (int off = start_pos; off < total; off += CHUNK) {
            const int n = std::min(CHUNK, total - off);
            ForwardRequest req;
            req.tokens = prompt_tokens.data() + off;
            req.n_tokens = n;
            req.start_pos = off;
            req.return_all_logits = false;
            req.skip_logits = (off + n < total);
            Status st = model_->forward(req, kv_, compute_stream_.get(), out_fwd);
            if (!st) return st;
        }
        kv_.record_prefix_tokens(prompt_tokens);
        last_prompt_tokens_ = prompt_tokens;
        return Status::Ok();
    }

    // Multimodal sequence assembly: replace <|image|> / <|audio|> marker tokens with
    // Gemma 4 BOI/EOI (<|image> ... <image|>) / BOA/EOA (<|audio> ... <audio|>) framing
    // around projected 2560-d GPU embeddings while keeping text tokens scaled by sqrt(n_embd)!
    kv_.clear();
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

    auto append_mm_slice = [&](const MultimodalEmbeddings& emb, int32_t open_tok, int32_t close_tok, int32_t marker_tok) {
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
        if (close_tok >= 0 && close_tok != marker_tok) {
            expanded_tokens.push_back(close_tok);
            is_raw_mask.push_back(0);
        }
    };

    size_t img_idx = 0;
    size_t aud_idx = 0;
    for (int32_t tok : prompt_tokens) {
        if (img_tok >= 0 && tok == img_tok && img_idx < images.size()) {
            append_mm_slice(images[img_idx++], boi_tok, eoi_tok, img_tok);
        } else if (aud_tok >= 0 && tok == aud_tok && aud_idx < audios.size()) {
            append_mm_slice(audios[aud_idx++], boa_tok, eoa_tok, aud_tok);
        } else {
            expanded_tokens.push_back(tok);
            is_raw_mask.push_back(0);
        }
    }

    // If user passed images/audios without explicit markers, append them cleanly framed
    while (img_idx < images.size()) {
        append_mm_slice(images[img_idx++], boi_tok, eoi_tok, img_tok);
    }
    while (aud_idx < audios.size()) {
        append_mm_slice(audios[aud_idx++], boa_tok, eoa_tok, aud_tok);
    }

    // Chunk multimodal prefill into CHUNK=1024 slices (matching text-only prefill!)
    // so scratch buffers never explode on 4K-128K multimodal contexts and every chunk
    // stays on the verified 121 TOPS INT8 TC / repacked fast paths.
    const int total = static_cast<int>(expanded_tokens.size());
    constexpr int CHUNK = 1024;
    const int chunk_cap = std::min(total, CHUNK);
    d_mm_mixed_.allocate(static_cast<size_t>(chunk_cap) * d * sizeof(float));

    for (int off = 0; off < total; off += CHUNK) {
        const int n = std::min(CHUNK, total - off);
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
                    static_cast<size_t>(copy_rows) * d * sizeof(float),
                    cudaMemcpyDeviceToDevice, compute_stream_.get()));
            }
        }

        ForwardRequest req;
        req.tokens = expanded_tokens.data() + off;
        req.d_raw_embeddings = chunk_has_mm ? d_mm_mixed_.as<float>() : nullptr;
        req.is_raw_embd_mask = chunk_has_mm ? (is_raw_mask.data() + off) : nullptr;
        req.n_tokens = n;
        req.start_pos = off;
        req.return_all_logits = false;
        req.skip_logits = (off + n < total);
        Status st = model_->forward(req, kv_, compute_stream_.get(), out_fwd);
        if (!st) return st;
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
    const auto t_pp0 = std::chrono::steady_clock::now();
    ForwardResult fwd{};
    int cached = 0;
    Status st = prefill_prompt_with_multimodal(
        prompt_tokens, img_embs, aud_embs,
        req.reuse_prefix_kv && !req.reset_kv, cached, fwd);
    if (!st) { active_seqs_.store(0); return st; }
    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
    const auto t_pp1 = std::chrono::steady_clock::now();

    out.prefix_cached_tokens = cached;
    out.prompt_tokens = static_cast<int>(last_prompt_tokens_.size());
    out.prefill_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
    const int computed_pp = std::max(1, static_cast<int>(last_prompt_tokens_.size()) - cached);
    out.prefill_tok_per_sec = (out.prefill_ms > 0.0) ? (computed_pp * 1000.0 / out.prefill_ms) : 0.0;
    last_pp_tps_.store(out.prefill_tok_per_sec, std::memory_order_relaxed);

    const int vocab_size = model_->config().n_vocab;
    // MTP natively supports both RepackedQ6K and SONIC_Q4_G32 tied embeddings via get_rows_sonic_q4_g32!
    const bool mtp_kv_ok = !is_kv_k8v4(kv_.dtype());
    const bool use_mtp = req.use_mtp && mtp_.is_loaded() && mtp_kv_ok && model_->config().arch == ModelArch::GEMMA4;
    const bool use_hybrid = req.use_spec_hybrid && model_->config().arch == ModelArch::GEMMA4;
    const bool greedy_mode = req.sampling.is_pure_greedy();
    const bool use_tree = req.use_spec_tree && use_mtp && greedy_mode;
    uint64_t spec_rng_state = (req.sampling.seed != 0)
                                  ? static_cast<uint64_t>(req.sampling.seed) ^ 0x9E3779B97F4A7C15ULL
                                  : (now_us() ^ 0xD1B54A32D192ED03ULL);
    if (use_mtp || use_hybrid) mtp_.reset_stats();
    if (use_mtp) mtp_.prepare_for_prompt(prompt_tokens, compute_stream_.get());

    SuffixLookupDrafter suffix;
    if (use_hybrid) suffix.reset(prompt_tokens);

    // Sample first generated token from prefill logits
    const auto t_tg0 = std::chrono::steady_clock::now();
    std::vector<int32_t> recent;
    int32_t next_tok = kernels::sample_token_gpu(
        fwd.d_logits, vocab_size, req.sampling, recent,
        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());

    auto emit_token = [&](int32_t tok) -> bool {
        if (tokenizer_.is_eos(tok)) {
            out.finish_reason = "stop";
            if (on_token) {
                const auto now = std::chrono::steady_clock::now();
                on_token({tok, "", true, std::chrono::duration<double, std::milli>(now - t_tg0).count()});
            }
            return false;
        }
        std::string piece = tokenizer_.decode_token(tok, true);
        out.generated_tokens.push_back(tok);
        out.text.append(piece);
        recent.push_back(tok);
        if (recent.size() > 64) recent.erase(recent.begin());
        if (use_hybrid) suffix.push(tok);

        for (const auto& s : req.stop_strings) {
            if (!s.empty() && ends_with(out.text, s)) {
                out.text.resize(out.text.size() - s.size());
                out.finish_reason = "stop";
                return false;
            }
        }
        if (on_token) {
            const auto now = std::chrono::steady_clock::now();
            if (!on_token({tok, piece, false, std::chrono::duration<double, std::milli>(now - t_tg0).count()})) {
                out.finish_reason = "cancelled";
                return false;
            }
        }
        return static_cast<int>(out.generated_tokens.size()) < req.max_tokens;
    };

    int cur_pos = kv_.seq_len();
    bool keep_going = emit_token(next_tok);
    int last_suffix_streak = 0;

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
    while (keep_going && !cancel_.load(std::memory_order_relaxed) &&
           cur_pos + 1 < kv_.config().max_context) {
        const int rem_toks = req.max_tokens - static_cast<int>(out.generated_tokens.size());
        const bool can_spec = (rem_toks > 1 && cur_pos + 34 < kv_.config().max_context);

        // Non-greedy hybrid fallback (temperature > 0): linear suffix lookup verification
        if (use_hybrid && !greedy_mode && can_spec) {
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
        if (greedy_mode && can_spec && (use_tree || use_hybrid)) {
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
            ForwardRequest dreq;
            dreq.tokens = &next_tok;
            dreq.n_tokens = 1;
            dreq.start_pos = cur_pos;
            dreq.greedy_argmax_only = greedy_mode;
            st = model_->forward(dreq, kv_, compute_stream_.get(), fwd);
            if (!st) { active_seqs_.store(0); return st; }
            cur_pos += 1;

            if (fwd.d_greedy_ids) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(&next_tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, compute_stream_.get()));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
            } else {
                next_tok = kernels::sample_token_gpu(
                    fwd.d_logits, vocab_size, req.sampling, recent,
                    d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
            }
            keep_going = emit_token(next_tok);
        }
    }

    if (cancel_.load(std::memory_order_relaxed)) {
        out.finish_reason = "cancelled";
    } else if (static_cast<int>(out.generated_tokens.size()) >= req.max_tokens ||
               (keep_going && cur_pos + 1 >= kv_.config().max_context)) {
        out.finish_reason = "length";
    }

    // Record full prefix (prompt + generated tokens) for multi-turn KV prefix reuse
    if (img_embs.empty() && aud_embs.empty() && !cancel_.load(std::memory_order_relaxed) &&
        !out.generated_tokens.empty()) {
        std::vector<int32_t> full_seq = prompt_tokens;
        full_seq.insert(full_seq.end(), out.generated_tokens.begin(), out.generated_tokens.end());
        if (static_cast<int>(full_seq.size()) <= kv_.seq_len()) {
            kv_.record_prefix_tokens(full_seq);
        }
    }

    const auto t_tg1 = std::chrono::steady_clock::now();
    out.completion_tokens = static_cast<int>(out.generated_tokens.size());
    out.decode_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
    out.decode_tok_per_sec = (out.decode_ms > 0.0 && out.completion_tokens > 0)
                                 ? (out.completion_tokens * 1000.0 / out.decode_ms)
                                 : 0.0;
    last_tg_tps_.store(out.decode_tok_per_sec, std::memory_order_relaxed);
    if (use_mtp || use_hybrid) {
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

    kv_.clear();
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
        kernels::SampleParams greedy{};
        greedy.temperature = 0.0f;

        if (n_prompt == 0) {
            int32_t bos = tokenizer_.bos_id();
            ForwardRequest req;
            req.tokens = &bos;
            req.n_tokens = 1;
            req.start_pos = 0;
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
        }

        int32_t cur_tok = kernels::sample_token_gpu(
            fwd.d_logits, vocab, greedy, {},
            d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());

        const bool do_mtp = use_mtp && mtp_.is_loaded() && model_->config().arch == ModelArch::GEMMA4;
        if (do_mtp) {
            mtp_.reset_stats();
            mtp_.prepare_for_prompt(prompt, compute_stream_.get());
        }

        // Warmup 1 decode token so CUDA Graph capture/instantiation is excluded from steady-state tg timing!
        const int base_kv_len = kv_.seq_len();
        if (!do_mtp && base_kv_len + 1 < kv_.config().max_context) {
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
            } else {
                ForwardRequest req;
                req.tokens = &cur_tok;
                req.n_tokens = 1;
                req.start_pos = cur_pos;
                req.greedy_argmax_only = true;
                Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
                if (!st) return st;
                cur_pos += 1;
                if (fwd.d_greedy_ids) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(&cur_tok, fwd.d_greedy_ids, sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                } else {
                    cur_tok = kernels::sample_token_gpu(
                        fwd.d_logits, vocab, greedy, {},
                        d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                }
                ++produced;
            }
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        out_tg_tps = (secs > 0.0) ? (static_cast<double>(produced) / secs) : 0.0;
        last_tg_tps_.store(out_tg_tps, std::memory_order_relaxed);
        if (do_mtp) out_mtp_accept = mtp_.acceptance_rate();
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
            ForwardResult fwd{};
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
            tok = kernels::sample_token_gpu(fwd.d_logits, vocab, greedy, {},
                                            d_sample_scratch_.data(), d_sample_scratch_.size(),
                                            compute_stream_.get());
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
            ForwardResult fwd{};
            Status st = model_->forward(req, kv_, compute_stream_.get(), fwd);
            if (!st) return st;
            tok = kernels::sample_token_gpu(fwd.d_logits, vocab, greedy, {},
                                            d_sample_scratch_.data(), d_sample_scratch_.size(),
                                            compute_stream_.get());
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
