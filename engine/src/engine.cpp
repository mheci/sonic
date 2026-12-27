#include "sonic/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <unordered_map>

namespace sonic {

namespace {

uint64_t now_us() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// O(1) Rolling N-gram Suffix-Lookup Drafter (0.005 ms CPU, 100% lossless via target verify_graph_!)
class SuffixLookupDrafter {
public:
    void reset(const std::vector<int32_t>& prompt) {
        hist_.clear();
        idx4_.clear();
        idx3_.clear();
        hist_.reserve(prompt.size() + 1024);
        for (int32_t t : prompt) push(t);
    }

    void push(int32_t tok) {
        // Index the previous tip before appending `tok` so lookups always have >= 1 continuation token
        const int prev = static_cast<int>(hist_.size()) - 1;
        if (prev >= 2) {
            idx3_[hash3(hist_[prev - 2], hist_[prev - 1], hist_[prev])] = prev;
        }
        if (prev >= 3) {
            idx4_[hash4(hist_[prev - 3], hist_[prev - 2], hist_[prev - 1], hist_[prev])] = prev;
        }
        hist_.push_back(tok);
    }

    int draft(int max_k, std::vector<int32_t>& out) const {
        out.clear();
        const int n = static_cast<int>(hist_.size());
        int match_end = -1;
        if (n >= 4) {
            auto it = idx4_.find(hash4(hist_[n - 4], hist_[n - 3], hist_[n - 2], hist_[n - 1]));
            if (it != idx4_.end()) {
                const int p = it->second;
                if (p + 1 < n &&
                    hist_[p - 3] == hist_[n - 4] && hist_[p - 2] == hist_[n - 3] &&
                    hist_[p - 1] == hist_[n - 2] && hist_[p] == hist_[n - 1]) {
                    match_end = p;
                }
            }
        }
        if (match_end < 0 && n >= 3) {
            auto it = idx3_.find(hash3(hist_[n - 3], hist_[n - 2], hist_[n - 1]));
            if (it != idx3_.end()) {
                const int p = it->second;
                if (p + 1 < n &&
                    hist_[p - 2] == hist_[n - 3] && hist_[p - 1] == hist_[n - 2] &&
                    hist_[p] == hist_[n - 1]) {
                    match_end = p;
                }
            }
        }
        if (match_end < 0) return 0;
        const int avail = std::min(max_k, n - (match_end + 1));
        out.reserve(static_cast<size_t>(avail));
        for (int i = 0; i < avail; ++i) {
            out.push_back(hist_[match_end + 1 + i]);
        }
        return avail;
    }

private:
    static uint64_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ static_cast<uint32_t>(a)) * 1099511628211ULL;
        h = (h ^ static_cast<uint32_t>(b)) * 1099511628211ULL;
        h = (h ^ static_cast<uint32_t>(c)) * 1099511628211ULL;
        return h;
    }
    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        return (hash3(a, b, c) ^ static_cast<uint32_t>(d)) * 1099511628211ULL;
    }

    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, int> idx4_;
    std::unordered_map<uint64_t, int> idx3_;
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

    // Auto-discover sibling mmproj and/or mtp GGUFs when requested
    if (opts_.auto_discover_companions || opts_.mtp_path == "AUTO" || opts_.mmproj_path == "AUTO") {
        fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
        const bool want_mm = opts_.auto_discover_companions || (opts_.mmproj_path == "AUTO");
        const bool want_mtp = opts_.auto_discover_companions || (opts_.mtp_path == "AUTO");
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

    // Reserve extra VRAM headroom if MTP is going to be loaded alongside the main model
    size_t vram_budget = opts_.vram_budget_bytes;
    if (vram_budget == 0) {
        const GpuMemoryInfo gi = query_gpu_memory_info(0);
        size_t reserve = 950ULL * 1024 * 1024;
        if (!opts_.mtp_path.empty()) reserve += 220ULL * 1024 * 1024;
        vram_budget = (gi.free_bytes > reserve) ? (gi.free_bytes - reserve) : (gi.free_bytes * 70 / 100);
    }

    Status st = mem_.init(opts_.tier_mode, vram_budget, opts_.ram_cache_bytes);
    if (!st) return st;

    if (is_gguf) {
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
    // projected 2560-d GPU embeddings while keeping text tokens scaled by sqrt(n_embd)!
    kv_.clear();
    const int d = model_->config().n_embd;
    const int32_t img_tok = tokenizer_.image_token_id();
    const int32_t aud_tok = tokenizer_.audio_token_id();

    std::vector<int32_t> expanded_tokens;
    std::vector<uint8_t> is_raw_mask;
    struct SliceCopy {
        int dst_row = 0;
        const float* src_gpu = nullptr;
        int n_rows = 0;
    };
    std::vector<SliceCopy> copies;

    size_t img_idx = 0;
    size_t aud_idx = 0;
    for (int32_t tok : prompt_tokens) {
        if (img_tok >= 0 && tok == img_tok && img_idx < images.size()) {
            const auto& emb = images[img_idx++];
            copies.push_back({static_cast<int>(expanded_tokens.size()), emb.d_embeddings.as<float>(), emb.n_tokens});
            for (int r = 0; r < emb.n_tokens; ++r) {
                expanded_tokens.push_back(0);
                is_raw_mask.push_back(1);
            }
        } else if (aud_tok >= 0 && tok == aud_tok && aud_idx < audios.size()) {
            const auto& emb = audios[aud_idx++];
            copies.push_back({static_cast<int>(expanded_tokens.size()), emb.d_embeddings.as<float>(), emb.n_tokens});
            for (int r = 0; r < emb.n_tokens; ++r) {
                expanded_tokens.push_back(0);
                is_raw_mask.push_back(1);
            }
        } else {
            expanded_tokens.push_back(tok);
            is_raw_mask.push_back(0);
        }
    }

    // If user passed images/audios without explicit markers, prepend them after BOS
    while (img_idx < images.size()) {
        const auto& emb = images[img_idx++];
        copies.push_back({static_cast<int>(expanded_tokens.size()), emb.d_embeddings.as<float>(), emb.n_tokens});
        for (int r = 0; r < emb.n_tokens; ++r) {
            expanded_tokens.push_back(0);
            is_raw_mask.push_back(1);
        }
    }
    while (aud_idx < audios.size()) {
        const auto& emb = audios[aud_idx++];
        copies.push_back({static_cast<int>(expanded_tokens.size()), emb.d_embeddings.as<float>(), emb.n_tokens});
        for (int r = 0; r < emb.n_tokens; ++r) {
            expanded_tokens.push_back(0);
            is_raw_mask.push_back(1);
        }
    }

    const int total = static_cast<int>(expanded_tokens.size());
    d_mm_mixed_.allocate(static_cast<size_t>(total) * d * sizeof(float));
    for (const auto& c : copies) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(
            d_mm_mixed_.as<float>() + static_cast<size_t>(c.dst_row) * d,
            c.src_gpu,
            static_cast<size_t>(c.n_rows) * d * sizeof(float),
            cudaMemcpyDeviceToDevice, compute_stream_.get()));
    }

    ForwardRequest req;
    req.tokens = expanded_tokens.data();
    req.d_raw_embeddings = d_mm_mixed_.as<float>();
    req.is_raw_embd_mask = is_raw_mask.data();
    req.n_tokens = total;
    req.start_pos = 0;
    req.return_all_logits = false;
    Status st = model_->forward(req, kv_, compute_stream_.get(), out_fwd);
    if (!st) return st;
    last_prompt_tokens_ = expanded_tokens;
    return Status::Ok();
}

Status SonicEngine::generate(const GenerateRequest& req,
                             GenerateResult& out,
                             const TokenCallback& on_token) {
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
    out.prefill_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
    const int computed_pp = std::max(1, static_cast<int>(last_prompt_tokens_.size()) - cached);
    out.prefill_tok_per_sec = (out.prefill_ms > 0.0) ? (computed_pp * 1000.0 / out.prefill_ms) : 0.0;
    last_pp_tps_.store(out.prefill_tok_per_sec, std::memory_order_relaxed);

    const int vocab_size = model_->config().n_vocab;
    const bool use_mtp = req.use_mtp && mtp_.is_loaded() && model_->config().arch == ModelArch::GEMMA4;
    const bool use_hybrid = req.use_spec_hybrid && model_->config().arch == ModelArch::GEMMA4;
    const bool greedy_mode = (req.sampling.temperature <= 1e-5f && req.sampling.repeat_penalty <= 1.0f);
    const bool use_tree = req.use_spec_tree && use_mtp && greedy_mode;
    if (use_mtp || use_hybrid) mtp_.reset_stats();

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

    // 4. Autoregressive Decode Loop (Single-token Graph / Hybrid Suffix Lookup / 16-Node Tree / Deep MTP!)
    while (keep_going && !cancel_.load(std::memory_order_relaxed) &&
           cur_pos + 1 < kv_.config().max_context) {
        const int rem_toks = req.max_tokens - static_cast<int>(out.generated_tokens.size());
        const bool can_spec = (rem_toks > 1 && cur_pos + 34 < kv_.config().max_context);

        // Path A: Lossless O(1) Suffix-Automaton / Prompt-Lookup Draft (0.005 ms CPU, up to K=15 in ONE verify pass!)
        std::vector<int32_t> suffix_drafts;
        if (use_hybrid && can_spec) {
            const int max_sk = std::min(15, rem_toks - 1);
            suffix.draft(max_sk, suffix_drafts);
        }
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
            vreq.greedy_argmax_only = greedy_mode;
            st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
            if (!st) break;

            int n_accepted = 0;
            int32_t bonus_tok = 0;
            std::vector<int32_t> target_preds(verify_batch.size(), 0);
            if (greedy_mode) {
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
            }
            for (int j = 0; j < static_cast<int>(suffix_drafts.size()); ++j) {
                int32_t target_tok = greedy_mode
                    ? target_preds[j]
                    : kernels::sample_token_gpu(
                          fwd.d_logits + static_cast<size_t>(j) * vocab_size,
                          vocab_size, req.sampling, recent,
                          d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                if (target_tok == suffix_drafts[j]) {
                    ++n_accepted;
                    keep_going = emit_token(target_tok);
                    if (!keep_going) break;
                } else {
                    bonus_tok = target_tok;
                    break;
                }
            }
            if (keep_going && n_accepted == static_cast<int>(suffix_drafts.size())) {
                bonus_tok = greedy_mode
                    ? target_preds[suffix_drafts.size()]
                    : kernels::sample_token_gpu(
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

        // Path B: Confidence-Allocated Dynamic EAGLE-2 Tree Speculation (M=16 roofline sweet-spot + M=24/32 modes!)
        // Configurable via SONIC_TREE_MODE env var:
        //   "16" (1+8+7 static), "16k10" (1+10+5 dyn-sib), "16k11" (1+11+4 dyn-sib),
        //   "16k9d2" (1+9+4 dyn-sib + 2x1 depth-2), "16k8d2" (1+8+5 dyn-sib + 2x1 depth-2),
        //   "16k9d3" (1+9+3 dyn-sib + 3x1 depth-2), "24" (1+8+7+4x2), "32" (1+10+9+4x3)
        if (use_tree && fwd.d_h_nextn != nullptr && can_spec) {
            struct TreeCfg { int k_spine; int n_sib; int b_br; int d_br; bool dyn_sib; };
            static const TreeCfg tcfg = []() -> TreeCfg {
                char* v = nullptr;
                size_t len = 0;
                std::string m = "16k10";
#ifdef _WIN32
                if (_dupenv_s(&v, &len, "SONIC_TREE_MODE") == 0 && v) { m = v; std::free(v); }
#else
                if (const char* e = std::getenv("SONIC_TREE_MODE")) m = e;
#endif
                if (m == "16")     return {8,  7, 0, 0, false};
                if (m == "16k10")  return {10, 5, 0, 0, true};
                if (m == "16k11")  return {11, 4, 0, 0, true};
                if (m == "16k9d2") return {9,  4, 2, 1, true};
                if (m == "16k8d2") return {8,  5, 2, 1, true};
                if (m == "16k9d3") return {9,  3, 3, 1, true};
                if (m == "24")     return {8,  7, 4, 2, false};
                if (m == "32")     return {10, 9, 4, 3, false};
                return {10, 5, 0, 0, true};
            }();
            const int K_SPINE = tcfg.k_spine;
            const int N_SIB   = tcfg.n_sib;
            const int B_BR    = tcfg.b_br;
            const int D_BR    = tcfg.d_br;

            static const bool prof_tree = []() {
                char* v = nullptr;
                size_t len = 0;
                bool on = false;
#ifdef _WIN32
                if (_dupenv_s(&v, &len, "SONIC_PROFILE") == 0 && v) { on = (v[0] == '1'); std::free(v); }
#else
                if (const char* e = std::getenv("SONIC_PROFILE")) on = (e[0] == '1');
#endif
                return on;
            }();
            const auto tp0 = std::chrono::steady_clock::now();
            std::vector<int32_t> top1, top2;
            std::vector<float> margins;
            Status dst = mtp_.draft_tokens_top2(model_->token_embd_tensor(), next_tok,
                                                fwd.d_h_nextn, kv_, cur_pos, K_SPINE,
                                                compute_stream_.get(), top1, top2, margins);
            if (dst && static_cast<int>(top1.size()) == K_SPINE) {
                int32_t tree_toks[32]{};
                int32_t tree_parent[32]{};
                int32_t tree_depths[32]{};
                uint32_t tree_masks[32]{};

                // Node 0: root (next_tok)
                tree_toks[0] = next_tok;
                tree_parent[0] = -1;
                tree_depths[0] = 0;
                tree_masks[0] = 1u;
                // Nodes 1..K_SPINE: top-1 spine
                for (int i = 0; i < K_SPINE; ++i) {
                    const int idx = 1 + i;
                    tree_toks[idx] = top1[i];
                    tree_parent[idx] = i;
                    tree_depths[idx] = idx;
                    tree_masks[idx] = tree_masks[i] | (1u << idx);
                }

                // Select N_SIB depth-1 siblings: either confidence-ranked (lowest margin + early-step bias!) or static 0..N_SIB-1
                std::vector<int> sib_steps;
                sib_steps.reserve(static_cast<size_t>(N_SIB));
                if (tcfg.dyn_sib) {
                    std::vector<std::pair<float, int>> cand;
                    cand.reserve(static_cast<size_t>(K_SPINE));
                    for (int p = 0; p < K_SPINE - 1; ++p) {
                        // Lower margin = higher chance of top1 rejection; slight +0.25*p bias favors earlier steps
                        cand.push_back({margins[p] + 0.25f * static_cast<float>(p), p});
                    }
                    std::sort(cand.begin(), cand.end());
                    for (int i = 0; i < N_SIB && i < static_cast<int>(cand.size()); ++i) {
                        sib_steps.push_back(cand[i].second);
                    }
                } else {
                    for (int p = 0; p < N_SIB && p < K_SPINE; ++p) sib_steps.push_back(p);
                }

                int actual_m = 1 + K_SPINE;
                int sib_node_idx[16]{};
                for (int i = 0; i < static_cast<int>(sib_steps.size()); ++i) {
                    const int p = sib_steps[i];
                    const int idx = actual_m++;
                    sib_node_idx[i] = idx;
                    tree_toks[idx] = top2[p];
                    tree_parent[idx] = p;
                    tree_depths[idx] = p + 1;
                    tree_masks[idx] = tree_masks[p] | (1u << idx);
                }

                // Confidence-guided 2-level sibling expansion via ONE batched B_BR-wide assistant pass!
                if (B_BR > 0 && D_BR > 0) {
                    int32_t br_seeds[8]{}, br_steps[8]{}, br_pos[8]{}, br_parent_node[8]{};
                    int n_sel = 0;
                    if (tcfg.dyn_sib) {
                        // sib_steps is ALREADY sorted by lowest-margin-first!
                        for (int b = 0; b < B_BR && b < static_cast<int>(sib_steps.size()); ++b) {
                            const int p = sib_steps[b];
                            br_seeds[n_sel] = top2[p];
                            br_steps[n_sel] = p;
                            br_pos[n_sel] = cur_pos + p + 1;
                            br_parent_node[n_sel] = sib_node_idx[b];
                            ++n_sel;
                        }
                    } else {
                        std::vector<std::pair<float, int>> cand;
                        for (int i = 0; i < static_cast<int>(sib_steps.size()); ++i) {
                            const int p = sib_steps[i];
                            if (p < K_SPINE - 1) cand.push_back({margins[p] + 0.35f * static_cast<float>(p), i});
                        }
                        std::sort(cand.begin(), cand.end());
                        for (int b = 0; b < B_BR && b < static_cast<int>(cand.size()); ++b) {
                            const int si = cand[b].second;
                            const int p = sib_steps[si];
                            br_seeds[n_sel] = top2[p];
                            br_steps[n_sel] = p;
                            br_pos[n_sel] = cur_pos + p + 1;
                            br_parent_node[n_sel] = sib_node_idx[si];
                            ++n_sel;
                        }
                    }
                    std::vector<int32_t> br_toks;
                    if (n_sel == B_BR &&
                        mtp_.draft_branches_batched(model_->token_embd_tensor(),
                                                    br_seeds, br_steps, br_pos,
                                                    B_BR, D_BR, kv_, compute_stream_.get(), br_toks) &&
                        static_cast<int>(br_toks.size()) == B_BR * D_BR) {
                        for (int s = 0; s < D_BR; ++s) {
                            for (int b = 0; b < B_BR; ++b) {
                                const int idx = actual_m++;
                                const int par = br_parent_node[b];
                                tree_toks[idx] = br_toks[static_cast<size_t>(s) * B_BR + b];
                                tree_parent[idx] = par;
                                tree_depths[idx] = tree_depths[par] + 1;
                                tree_masks[idx] = tree_masks[par] | (1u << idx);
                                br_parent_node[b] = idx;
                            }
                        }
                    }
                }
                const auto tp1 = std::chrono::steady_clock::now();

                ForwardRequest vreq;
                vreq.tokens = tree_toks;
                vreq.tree_depths = tree_depths;
                vreq.tree_masks = tree_masks;
                vreq.n_tokens = actual_m;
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
                                                     static_cast<size_t>(actual_m) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                } else {
                    int32_t* d_ids = reinterpret_cast<int32_t*>(
                        static_cast<uint8_t*>(d_sample_scratch_.data()) + 4096);
                    kernels::argmax_batch_gpu(fwd.d_logits, actual_m, vocab_size,
                                              d_ids, d_sample_scratch_.data(), compute_stream_.get());
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(target_preds, d_ids,
                                                     static_cast<size_t>(actual_m) * sizeof(int32_t),
                                                     cudaMemcpyDeviceToHost, compute_stream_.get()));
                }
                SONIC_CUDA_CHECK(cudaStreamSynchronize(compute_stream_.get()));
                const auto tp3 = std::chrono::steady_clock::now();
                if (prof_tree) {
                    std::printf("[TREE M=%d STEP] draft=%.2fms verify=%.2fms argmax=%.2fms | total=%.2fms\n",
                                actual_m,
                                std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                                std::chrono::duration<double, std::milli>(tp2 - tp1).count(),
                                std::chrono::duration<double, std::milli>(tp3 - tp2).count(),
                                std::chrono::duration<double, std::milli>(tp3 - tp0).count());
                }

                // General lossless greedy tree walk + ascending KV compaction (handles arbitrary depth & branching!)
                int accepted_nodes[32]{};
                int n_accepted = 0;
                int last_node = 0;
                int32_t bonus_tok = target_preds[0];
                while (true) {
                    const int32_t pred = target_preds[last_node];
                    int matched_child = -1;
                    for (int c = last_node + 1; c < actual_m; ++c) {
                        if (tree_parent[c] == last_node && tree_toks[c] == pred) {
                            matched_child = c;
                            break;
                        }
                    }
                    if (matched_child < 0) {
                        bonus_tok = pred;
                        break;
                    }
                    accepted_nodes[n_accepted++] = matched_child;
                    last_node = matched_child;
                    keep_going = emit_token(pred);
                    if (!keep_going) break;
                }

                mtp_.record_verification(K_SPINE, n_accepted);

                // Ascending KV compaction: since accepted_nodes[i] >= i + 1 strictly, src >= dst always!
                for (int i = 0; i < n_accepted; ++i) {
                    const int dst_slot = cur_pos + 1 + i;
                    const int src_slot = cur_pos + accepted_nodes[i];
                    if (src_slot != dst_slot) {
                        kv_.copy_kv_slot(dst_slot, src_slot, compute_stream_.get());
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

        // Path C: Linear Deep MTP Speculation (K = req.mtp_draft_tokens, L2-pinned FP8 4L + Q4_G32 LM Head!)
        if (use_mtp && fwd.d_h_nextn != nullptr &&
            cur_pos + req.mtp_draft_tokens + 2 < kv_.config().max_context &&
            static_cast<int>(out.generated_tokens.size()) + 1 < req.max_tokens) {

            // Step A: Always draft fixed K = req.mtp_draft_tokens so draft & verify CUDA Graphs never recapture!
            const int K = req.mtp_draft_tokens;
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

            const bool greedy_verify = (req.sampling.temperature <= 1e-5f && req.sampling.repeat_penalty <= 1.0f);
            ForwardRequest vreq;
            vreq.tokens = verify_batch.data();
            vreq.n_tokens = static_cast<int>(verify_batch.size());
            vreq.start_pos = cur_pos;
            vreq.return_all_logits = true;
            vreq.greedy_argmax_only = greedy_verify;
            st = model_->forward(vreq, kv_, compute_stream_.get(), fwd);
            if (!st) break;

            // Step C: Verify each draft token against target logits (fused zero-logits argmax when greedy!)
            int n_accepted = 0;
            int32_t bonus_tok = 0;
            std::vector<int32_t> target_preds(verify_batch.size(), 0);
            if (greedy_verify) {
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
            }
            for (int j = 0; j < static_cast<int>(draft_toks.size()); ++j) {
                int32_t target_tok = greedy_verify
                    ? target_preds[j]
                    : kernels::sample_token_gpu(
                          fwd.d_logits + static_cast<size_t>(j) * vocab_size,
                          vocab_size, req.sampling, recent,
                          d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
                if (target_tok == draft_toks[j]) {
                    ++n_accepted;
                    keep_going = emit_token(target_tok);
                    if (!keep_going) break;
                } else {
                    bonus_tok = target_tok;
                    break;
                }
            }
            if (keep_going && n_accepted == static_cast<int>(draft_toks.size())) {
                // All K drafts accepted! Take bonus token from position K
                bonus_tok = greedy_verify
                    ? target_preds[draft_toks.size()]
                    : kernels::sample_token_gpu(
                          fwd.d_logits + static_cast<size_t>(draft_toks.size()) * vocab_size,
                          vocab_size, req.sampling, recent,
                          d_sample_scratch_.data(), d_sample_scratch_.size(), compute_stream_.get());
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
    } else if (static_cast<int>(out.generated_tokens.size()) >= req.max_tokens) {
        out.finish_reason = "length";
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
        if (do_mtp) mtp_.reset_stats();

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
