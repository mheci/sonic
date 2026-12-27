#include "sonic/mtp.h"
#include "sonic/kernels.h"
#include "sonic/sonic_format.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace sonic {

namespace {

std::string get_env_str(const char* name, const char* def_val = "") {
#ifdef _WIN32
    char* ev = nullptr;
    size_t elen = 0;
    if (_dupenv_s(&ev, &elen, name) == 0 && ev) {
        std::string s(ev);
        std::free(ev);
        return s;
    }
    return def_val;
#else
    if (const char* ev = std::getenv(name)) return ev;
    return def_val;
#endif
}

bool is_unused_token(std::string_view s) {
    return s.size() > 8 && s.substr(0, 7) == "<unused" && s.back() == '>';
}

// Decode UTF-8 codepoint at s[pos], advancing pos.
uint32_t next_utf8_cp(std::string_view s, size_t& pos) {
    const unsigned char c0 = static_cast<unsigned char>(s[pos++]);
    if (c0 < 0x80u) return c0;
    if ((c0 & 0xE0u) == 0xC0u && pos < s.size()) {
        const uint32_t c1 = static_cast<unsigned char>(s[pos++]) & 0x3Fu;
        return ((c0 & 0x1Fu) << 6) | c1;
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 1 < s.size()) {
        const uint32_t c1 = static_cast<unsigned char>(s[pos++]) & 0x3Fu;
        const uint32_t c2 = static_cast<unsigned char>(s[pos++]) & 0x3Fu;
        return ((c0 & 0x0Fu) << 12) | (c1 << 6) | c2;
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 2 < s.size()) {
        const uint32_t c1 = static_cast<unsigned char>(s[pos++]) & 0x3Fu;
        const uint32_t c2 = static_cast<unsigned char>(s[pos++]) & 0x3Fu;
        const uint32_t c3 = static_cast<unsigned char>(s[pos++]) & 0x3Fu;
        return ((c0 & 0x07u) << 18) | (c1 << 12) | (c2 << 6) | c3;
    }
    return 0xFFFDu;
}

bool is_math_or_punct_cp(uint32_t cp) {
    if (cp >= 0x00A0u && cp <= 0x00FFu) {
        // Common Latin-1 math/symbols/degree/superscripts/currency (exclude pure accented letters here)
        return (cp < 0x00C0u) || cp == 0x00D7u || cp == 0x00F7u;
    }
    if (cp >= 0x0391u && cp <= 0x03C9u) return true; // Greek letters (alpha..omega, pi, theta, Delta...)
    if (cp >= 0x2010u && cp <= 0x203Au) return true; // En/em-dash, smart quotes, bullets, ellipsis
    if (cp >= 0x2070u && cp <= 0x209Fu) return true; // Superscripts / subscripts
    if (cp >= 0x20A0u && cp <= 0x20CFu) return true; // Currency symbols (Euro, etc.)
    if (cp >= 0x2190u && cp <= 0x21FFu) return true; // Arrows
    if (cp >= 0x2200u && cp <= 0x22FFu) return true; // Mathematical operators
    return false;
}

struct TokenAnalysis {
    bool pure_ws = true;
    bool all_ascii_sp = true;
    bool all_ascii_sp_or_math = true;
    bool has_digit_or_punct = false;
    bool has_lower = false;
    bool has_upper_after_first = false;
    bool first_alpha_upper = false;
    int  alpha_len = 0;
};

TokenAnalysis analyze_token(std::string_view s) {
    TokenAnalysis a;
    if (s.empty()) {
        a.pure_ws = false;
        a.all_ascii_sp = false;
        a.all_ascii_sp_or_math = false;
        return a;
    }
    size_t pos = 0;
    bool seen_alpha = false;
    while (pos < s.size()) {
        const uint32_t cp = next_utf8_cp(s, pos);
        if (cp == 0x2581u || cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
            continue;
        }
        a.pure_ws = false;
        if (cp < 0x80u) {
            const unsigned char ch = static_cast<unsigned char>(cp);
            if (std::isalpha(ch)) {
                ++a.alpha_len;
                if (std::islower(ch)) {
                    a.has_lower = true;
                } else {
                    if (!seen_alpha) a.first_alpha_upper = true;
                    else a.has_upper_after_first = true;
                }
                seen_alpha = true;
            } else {
                a.has_digit_or_punct = true;
            }
        } else {
            a.all_ascii_sp = false;
            if (!is_math_or_punct_cp(cp)) {
                a.all_ascii_sp_or_math = false;
            }
        }
    }
    return a;
}

std::string extract_ascii_lower_stem(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const uint32_t cp = next_utf8_cp(s, pos);
        if (cp == 0x2581u || cp == ' ') continue;
        if (cp < 0x80u && std::isalpha(static_cast<unsigned char>(cp))) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(cp))));
        } else {
            return {};
        }
    }
    return out;
}

bool is_priority_tech_stem(std::string_view stem) {
    if (stem.size() < 4) return false;
    static constexpr std::string_view kStems[] = {
        "constexpr", "nullptr", "typename", "template", "noexcept", "override",
        "virtual", "inline", "sizeof", "alignas", "popcount", "hamming",
        "uint", "float", "double", "bool", "char", "void", "size", "vector",
        "string", "struct", "class", "enum", "trait", "impl", "async", "await",
        "cuda", "kernel", "tensor", "matrix", "thread", "mutex", "atomic",
        "malloc", "memcpy", "memset", "printf", "stdlib", "stdint", "chrono",
        "optional", "variant", "tuple", "algebra", "equation", "substitut",
        "subtract", "divid", "multipl", "theorem", "proof", "complex", "refactor",
        "solve", "total", "answer", "cent", "dollar", "ball", "cost", "check",
        "verif", "final", "result", "value", "nickel"
    };
    for (std::string_view kw : kStems) {
        if (stem.find(kw) != std::string_view::npos) return true;
    }
    return false;
}

} // namespace

void Gemma4MtpDrafter::build_active_shortlist(const GGUFFile& gguf, int target_v_short) {
    use_shortlist_ = false;
    v_short_ = 0;
    v_static_ = 0;
    in_static_shortlist_.clear();
    default_overlay_ids_.clear();
    last_overlay_ids_.clear();
    active_overlay_count_ = 0;

    if (target_v_short <= kDynamicOverlaySlots * 2 || target_v_short >= n_vocab_) return;
    const auto* tok_kv = gguf.find_kv("tokenizer.ggml.tokens");
    if (!tok_kv || static_cast<int>(tok_kv->arr_str.size()) != n_vocab_) return;
    const auto* tt_kv = gguf.find_kv("tokenizer.ggml.token_type");
    const bool has_tt = (tt_kv && static_cast<int>(tt_kv->arr_i32.size()) == n_vocab_);

    // Pass 1: Build case-folded, space-stripped base-word minimum ID table so Markdown headings
    // and line-start words (`**Equations:**`, `**Substitution:**`, `\nSubstitute`, `\nDivide`)
    // inherit the high corpus frequency of their lowercase/space-prefixed base words!
    std::unordered_map<std::string, int32_t> base_min_id;
    base_min_id.reserve(96000);
    for (int32_t id = 0; id < n_vocab_; ++id) {
        const std::string& s = tok_kv->arr_str[static_cast<size_t>(id)];
        if (is_unused_token(s)) continue;
        std::string stem = extract_ascii_lower_stem(s);
        if (!stem.empty()) {
            auto [it, inserted] = base_min_id.emplace( std::move(stem), id );
            if (!inserted && id < it->second) it->second = id;
        }
    }

    std::vector<uint8_t> picked(static_cast<size_t>(n_vocab_), 0);
    std::vector<int32_t> mandatory;
    mandatory.reserve(10240);
    std::vector<std::pair<float, int32_t>> tier2;
    tier2.reserve(140000);

    for (int32_t id = 0; id < n_vocab_; ++id) {
        const std::string& s = tok_kv->arr_str[static_cast<size_t>(id)];
        if (is_unused_token(s)) continue;
        const int32_t ttype = has_tt ? tt_kv->arr_i32[static_cast<size_t>(id)] : 1;

        if (ttype != 1 || id < 6) {
            picked[static_cast<size_t>(id)] = 1;
            mandatory.push_back(id);
            continue;
        }

        const TokenAnalysis ta = analyze_token(s);
        if (ta.pure_ws ||
            (id >= 236743 && ta.all_ascii_sp) ||
            (ta.all_ascii_sp && ta.has_digit_or_punct) ||
            (!ta.all_ascii_sp && ta.all_ascii_sp_or_math)) {
            picked[static_cast<size_t>(id)] = 1;
            mandatory.push_back(id);
            continue;
        }

        if (ta.all_ascii_sp) {
            const std::string stem = extract_ascii_lower_stem(s);
            if (!stem.empty() && is_priority_tech_stem(stem)) {
                picked[static_cast<size_t>(id)] = 1;
                mandatory.push_back(id);
                continue;
            }
            int32_t base_id = id;
            if (!stem.empty()) {
                auto it = base_min_id.find(stem);
                if (it != base_min_id.end()) base_id = it->second;
            }
            float score = std::min(static_cast<float>(id),
                                   1.30f * static_cast<float>(base_id) + 1200.0f);
            if (ta.has_lower && ta.has_upper_after_first) {
                // camelCase code identifiers (only boost moderately so common English words stay ahead!)
                score *= 0.55f;
            } else if (!ta.has_lower && ta.alpha_len >= 2 && ta.alpha_len <= 5) {
                score *= 0.75f;
            } else if (ta.has_lower && !ta.first_alpha_upper) {
                score *= 0.85f;
            } else if (base_id >= 32768) {
                // Rare TitleCase proper noun whose lowercase stem is also rare (`Chadwick`, `Dortmund`)
                score *= 1.50f;
            }
            tier2.emplace_back(score, id);
        }
    }

    std::sort(tier2.begin(), tier2.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<int32_t> chosen;
    chosen.reserve(static_cast<size_t>(target_v_short));
    for (int32_t id : mandatory) {
        if (static_cast<int>(chosen.size()) >= target_v_short) break;
        chosen.push_back(id);
    }
    for (const auto& [sc, id] : tier2) {
        (void)sc;
        if (static_cast<int>(chosen.size()) >= target_v_short) break;
        if (!picked[static_cast<size_t>(id)]) {
            picked[static_cast<size_t>(id)] = 1;
            chosen.push_back(id);
        }
    }
    for (int32_t id = 0; id < n_vocab_ && static_cast<int>(chosen.size()) < target_v_short; ++id) {
        if (!picked[static_cast<size_t>(id)] && !is_unused_token(tok_kv->arr_str[static_cast<size_t>(id)])) {
            picked[static_cast<size_t>(id)] = 1;
            chosen.push_back(id);
        }
    }
    if (static_cast<int>(chosen.size()) < target_v_short) return;

    v_short_ = target_v_short;
    v_static_ = target_v_short - kDynamicOverlaySlots;

    // Static prefix [0 .. v_static_ - 1] sorted by original ID for cache-local gather & deterministic tie-breaks!
    std::sort(chosen.begin(), chosen.begin() + v_static_);
    in_static_shortlist_.assign(static_cast<size_t>(n_vocab_), 0);
    for (int i = 0; i < v_static_; ++i) {
        in_static_shortlist_[static_cast<size_t>(chosen[static_cast<size_t>(i)])] = 1;
    }
    default_overlay_ids_.assign(chosen.begin() + v_static_, chosen.end());
    std::sort(default_overlay_ids_.begin(), default_overlay_ids_.end());

    // Store initial full v_short_ list temporarily in last_overlay_ids_ during load()
    last_overlay_ids_ = std::move(chosen);
    std::copy(default_overlay_ids_.begin(), default_overlay_ids_.end(),
              last_overlay_ids_.begin() + v_static_);
    use_shortlist_ = true;
}

Status Gemma4MtpDrafter::load(const std::string& mtp_gguf_path, const ModelConfig& target_cfg) {
    unload();

    GGUFFile gguf;
    Status st = gguf.open(mtp_gguf_path);
    if (!st) return st;

    const std::string arch = gguf.get_str("general.architecture", "gemma4-assistant");
    const std::string p = arch + ".";

    n_layers_        = static_cast<int>(gguf.get_u32(p + "nextn_predict_layers", gguf.get_u32(p + "block_count", 4)));
    d_assist_        = static_cast<int>(gguf.get_u32(p + "embedding_length", 256));
    d_backbone_      = static_cast<int>(gguf.get_u32(p + "embedding_length_out", static_cast<uint32_t>(target_cfg.n_embd)));
    n_ff_            = static_cast<int>(gguf.get_u32(p + "feed_forward_length", 2048));
    n_heads_         = static_cast<int>(gguf.get_u32(p + "attention.head_count", 4));
    head_dim_global_ = static_cast<int>(gguf.get_u32(p + "attention.key_length", 512));
    head_dim_swa_    = static_cast<int>(gguf.get_u32(p + "attention.key_length_swa", 256));
    eps_             = gguf.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    freq_base_global_= gguf.get_f32(p + "rope.freq_base", 1000000.0f);
    freq_base_swa_   = gguf.get_f32(p + "rope.freq_base_swa", 10000.0f);
    logit_softcap_   = (target_cfg.final_logit_softcapping > 0.0f) ? target_cfg.final_logit_softcapping : 30.0f;

    if (const auto* pat = gguf.find_kv(p + "attention.sliding_window_pattern")) {
        is_swa_ = pat->arr_bool;
    }
    if (static_cast<int>(is_swa_.size()) != n_layers_) {
        is_swa_ = {true, true, true, false};
    }

    target_swa_kv_layer_ = std::max(0, target_cfg.n_layers - target_cfg.shared_kv_layers - 2);
    target_global_kv_layer_ = std::max(0, target_cfg.n_layers - target_cfg.shared_kv_layers - 1);

    // Configure L2-resident layer & shortlist dtype/size (env-overridable for A/B microbenchmarking)
    const std::string layer_dt_env = get_env_str("SONIC_MTP_LAYER_DTYPE", "q8");
    const bool want_q8_layers = (layer_dt_env != "fp8" && layer_dt_env != "FP8");

    std::string lm_dt_env = get_env_str("SONIC_MTP_LM_DTYPE", "");
    if (lm_dt_env.empty() && get_env_str("SONIC_MTP_LM_FP8", "") == "1") {
        lm_dt_env = "fp8";
    }
    if (lm_dt_env == "q8" || lm_dt_env == "Q8") {
        shortlist_lm_mode_ = 1; // Q8_G32 (272 B/row)
    } else if (lm_dt_env == "fp8" || lm_dt_env == "FP8") {
        shortlist_lm_mode_ = 2; // FP8_ROW (260 B/row)
    } else {
        shortlist_lm_mode_ = 0; // Default: Q4_G32 @ 49152 (6.94 MiB + 11.02 MiB Q8_G32 layers = 17.96 MiB 100% L2-resident!)
    }

    int target_v_short = (shortlist_lm_mode_ == 0) ? 49152 : 40960;
    const std::string vs_env = get_env_str("SONIC_MTP_SHORTLIST", "");
    if (!vs_env.empty()) {
        target_v_short = std::atoi(vs_env.c_str());
    }
    enable_l2_persist_ = (get_env_str("SONIC_MTP_L2_PERSIST", "0") == "1");
    use_megakernel_    = (get_env_str("SONIC_MTP_MEGA", "0") == "1");

    auto upload = [&](const std::string& name, CudaBuffer& dst, DType* out_dt = nullptr, bool required = true) {
        const TensorMeta* tm = gguf.find_tensor(name);
        if (!tm) {
            if (required) throw std::runtime_error("Missing MTP tensor: " + name);
            return;
        }
        dst.allocate(static_cast<size_t>(tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpy(dst.data(), gguf.tensor_data(*tm),
                                    static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice));
        vram_bytes_ += static_cast<size_t>(tm->nbytes);
        if (out_dt) *out_dt = tm->dtype;
    };

    try {
        if (const auto* te = gguf.find_tensor("token_embd.weight")) {
            n_vocab_ = static_cast<int>(te->dims[1]);
        }
        upload("token_embd.weight", w_tok_embd_, &w_tok_embd_dt_);
        upload("output_norm.weight", w_output_norm_);
        upload("rope_freqs.weight", w_rope_freqs_, nullptr, false);
        upload("nextn.pre_projection.weight", w_pre_proj_, &w_pre_proj_dt_);
        upload("nextn.post_projection.weight", w_post_proj_, &w_post_proj_dt_);

        layers_.resize(n_layers_);
        for (int i = 0; i < n_layers_; ++i) {
            auto& lw = layers_[i];
            const std::string lp = "blk." + std::to_string(i) + ".";
            upload(lp + "attn_norm.weight", lw.attn_norm);
            upload(lp + "attn_q.weight", lw.wq, &lw.wq_dt);
            upload(lp + "attn_output.weight", lw.wo, &lw.wo_dt);
            upload(lp + "attn_q_norm.weight", lw.attn_q_norm);
            upload(lp + "post_attention_norm.weight", lw.post_attn_norm);
            upload(lp + "ffn_norm.weight", lw.ffn_norm);
            upload(lp + "ffn_gate.weight", lw.ffn_gate, &lw.gate_dt);
            upload(lp + "ffn_up.weight", lw.ffn_up, &lw.up_dt);
            upload(lp + "ffn_down.weight", lw.ffn_down, &lw.down_dt);
            upload(lp + "post_ffw_norm.weight", lw.post_ffw_norm);
            upload(lp + "layer_output_scale.weight", lw.out_scale, nullptr, false);
        }

        // Build curated active-vocab shortlist from GGUF tokenizer metadata (< 4 ms CPU)
        if (w_tok_embd_dt_ == DType::BF16 && d_assist_ == 256 && target_v_short > 0) {
            build_active_shortlist(gguf, target_v_short);
        }

        // Pack ALL 4 assistant layers + pre/post projections (10.38 MiB FP8)
        // PLUS the curated Shortlist LM Head (4.6-9.5 MiB) into ONE single contiguous <20 MiB L2 pool!
        bool all_bf16 = (w_pre_proj_dt_ == DType::BF16 && w_post_proj_dt_ == DType::BF16 &&
                         (d_assist_ % 16) == 0 && (d_backbone_ % 16) == 0 && (n_ff_ % 16) == 0);
        for (int i = 0; i < n_layers_ && all_bf16; ++i) {
            const auto& lw = layers_[i];
            if (lw.wq_dt != DType::BF16 || lw.wo_dt != DType::BF16 ||
                lw.gate_dt != DType::BF16 || lw.up_dt != DType::BF16 || lw.down_dt != DType::BF16) {
                all_bf16 = false;
            }
        }

        auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
        if (all_bf16) {
            size_t data_bytes = 0, scale_bytes = 0;
            auto reserve_m = [&](int N, int K) {
                data_bytes += align256(static_cast<size_t>(N) * K);
                if (want_q8_layers) {
                    scale_bytes += align256(static_cast<size_t>(N) * static_cast<size_t>(K >> 5) * sizeof(uint16_t));
                } else {
                    scale_bytes += align256(static_cast<size_t>(N) * sizeof(float));
                }
            };
            reserve_m(d_assist_, 2 * d_backbone_);
            reserve_m(d_backbone_, d_assist_);
            for (int i = 0; i < n_layers_; ++i) {
                const int q_dim = n_heads_ * (is_swa_[i] ? head_dim_swa_ : head_dim_global_);
                reserve_m(q_dim, d_assist_);
                reserve_m(d_assist_, q_dim);
                reserve_m(n_ff_, d_assist_);
                reserve_m(n_ff_, d_assist_);
                reserve_m(d_assist_, n_ff_);
            }

            const size_t layer_scales_base = data_bytes;
            data_bytes += scale_bytes;

            size_t short_data_off = 0, short_scales_off = 0, short_ids_off = 0;
            if (use_shortlist_) {
                const int n_grp = d_assist_ >> 5;
                size_t s_data_sz = 0, s_sc_sz = 0;
                if (shortlist_lm_mode_ == 0) {
                    s_data_sz = static_cast<size_t>(v_short_) * n_grp * 16;
                    s_sc_sz   = static_cast<size_t>(v_short_) * n_grp * sizeof(uint16_t);
                } else if (shortlist_lm_mode_ == 1) {
                    s_data_sz = static_cast<size_t>(v_short_) * d_assist_;
                    s_sc_sz   = static_cast<size_t>(v_short_) * n_grp * sizeof(uint16_t);
                } else {
                    s_data_sz = static_cast<size_t>(v_short_) * d_assist_;
                    s_sc_sz   = static_cast<size_t>(v_short_) * sizeof(float);
                }
                short_data_off = data_bytes;
                data_bytes += align256(s_data_sz);
                short_scales_off = data_bytes;
                data_bytes += align256(s_sc_sz);
                short_ids_off = data_bytes;
                data_bytes += align256(static_cast<size_t>(v_short_) * sizeof(int32_t));
            }

            // Single contiguous <20 MiB L2 pool holding ALL layer weights, layer scales, shortlist LM head, & IDs!
            w_fp8_pool_.allocate(data_bytes);
            size_t d_off = 0, s_off = layer_scales_base;
            auto pack_bf16 = [&](CudaBuffer& src, int N, int K, Fp8Slice& dst) {
                dst.data   = w_fp8_pool_.as<uint8_t>() + d_off;
                dst.scales = reinterpret_cast<float*>(w_fp8_pool_.as<uint8_t>() + s_off);
                if (want_q8_layers) {
                    kernels::quantize_bf16_shortlist_to_q8_g32(
                        src.data(), nullptr, dst.data, dst.scales, N, K, nullptr);
                    s_off += align256(static_cast<size_t>(N) * static_cast<size_t>(K >> 5) * sizeof(uint16_t));
                } else {
                    kernels::quantize_bf16_to_fp8_rowwise(src.data(), dst.data, dst.scales, N, K, nullptr);
                    s_off += align256(static_cast<size_t>(N) * sizeof(float));
                }
                d_off += align256(static_cast<size_t>(N) * K);
            };
            pack_bf16(w_pre_proj_, d_assist_, 2 * d_backbone_, w_pre_proj_fp8_);
            pack_bf16(w_post_proj_, d_backbone_, d_assist_, w_post_proj_fp8_);
            for (int i = 0; i < n_layers_; ++i) {
                auto& lw = layers_[i];
                const int q_dim = n_heads_ * (is_swa_[i] ? head_dim_swa_ : head_dim_global_);
                pack_bf16(lw.wq, q_dim, d_assist_, lw.wq_fp8);
                pack_bf16(lw.wo, d_assist_, q_dim, lw.wo_fp8);
                pack_bf16(lw.ffn_gate, n_ff_, d_assist_, lw.gate_fp8);
                pack_bf16(lw.ffn_up, n_ff_, d_assist_, lw.up_fp8);
                pack_bf16(lw.ffn_down, d_assist_, n_ff_, lw.down_fp8);
            }

            // Populate Shortlist LM Head directly from exact BF16 token_embd.weight!
            if (use_shortlist_) {
                short_lm_data_   = w_fp8_pool_.as<uint8_t>() + short_data_off;
                short_lm_scales_ = w_fp8_pool_.as<uint8_t>() + short_scales_off;
                d_shortlist_ids_ = reinterpret_cast<int32_t*>(w_fp8_pool_.as<uint8_t>() + short_ids_off);
                SONIC_CUDA_CHECK(cudaMemcpy(d_shortlist_ids_, last_overlay_ids_.data(),
                                            static_cast<size_t>(v_short_) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice));
                if (shortlist_lm_mode_ == 0) {
                    kernels::quantize_bf16_shortlist_to_q4_g32(
                        w_tok_embd_.data(), d_shortlist_ids_, short_lm_data_, short_lm_scales_,
                        v_short_, d_assist_, nullptr);
                } else if (shortlist_lm_mode_ == 1) {
                    kernels::quantize_bf16_shortlist_to_q8_g32(
                        w_tok_embd_.data(), d_shortlist_ids_, short_lm_data_, short_lm_scales_,
                        v_short_, d_assist_, nullptr);
                } else {
                    kernels::quantize_bf16_shortlist_to_fp8_rowwise(
                        w_tok_embd_.data(), d_shortlist_ids_, short_lm_data_,
                        static_cast<float*>(short_lm_scales_), v_short_, d_assist_, nullptr);
                }
                last_overlay_ids_ = default_overlay_ids_;
            }

            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            auto release_old = [&](CudaBuffer& b) { vram_bytes_ -= b.size(); b.free(); };
            release_old(w_pre_proj_);
            release_old(w_post_proj_);
            for (auto& lw : layers_) {
                release_old(lw.wq); release_old(lw.wo);
                release_old(lw.ffn_gate); release_old(lw.ffn_up); release_old(lw.ffn_down);
            }
            vram_bytes_ += w_fp8_pool_.size() + w_fp8_scales_pool_.size();
            use_fp8_layers_ = true;
            use_q8_layers_  = want_q8_layers;
        } else {
            use_shortlist_ = false;
        }

        // Always keep compact 37.7 MiB Q4_G32 full-vocab LM head in VRAM for dynamic prompt overlay
        // and non-Latin full-262k fallback (or FP8 full-vocab when shortlist disabled + FP8 requested)
        if (w_tok_embd_dt_ == DType::BF16 && d_assist_ == 256 && n_vocab_ > 0) {
            if (!use_shortlist_ && shortlist_lm_mode_ == 2) {
                w_tok_embd_fp8_.allocate(static_cast<size_t>(n_vocab_) * d_assist_);
                w_tok_embd_fp8_scales_.allocate(static_cast<size_t>(n_vocab_) * sizeof(float));
                kernels::quantize_bf16_to_fp8_rowwise(
                    w_tok_embd_.data(), w_tok_embd_fp8_.data(), w_tok_embd_fp8_scales_.as<float>(),
                    n_vocab_, d_assist_, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                vram_bytes_ -= w_tok_embd_.size();
                w_tok_embd_.free();
                vram_bytes_ += w_tok_embd_fp8_.size() + w_tok_embd_fp8_scales_.size();
                use_fp8_lm_head_ = true;
            } else {
                w_tok_q4_qs_.allocate(static_cast<size_t>(n_vocab_) * (d_assist_ >> 5) * 16);
                w_tok_q4_scales_.allocate(static_cast<size_t>(n_vocab_) * (d_assist_ >> 5) * sizeof(uint16_t));
                kernels::quantize_bf16_to_q4_g32(
                    w_tok_embd_.data(), w_tok_q4_qs_.data(), w_tok_q4_scales_.data(),
                    n_vocab_, d_assist_, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                vram_bytes_ -= w_tok_embd_.size();
                w_tok_embd_.free();
                vram_bytes_ += w_tok_q4_qs_.size() + w_tok_q4_scales_.size();
                use_q4_lm_head_ = true;
            }
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(2, e.what());
    }

    // Allocate compact decode scratch (~1.5 MB)
    const int max_q_dim = n_heads_ * std::max(head_dim_swa_, head_dim_global_);
    d_draft_in_.allocate(24 * sizeof(int32_t));
    d_draft_pack_.allocate(80 * sizeof(int32_t));
    SONIC_CUDA_CHECK(cudaHostAlloc(&h_draft_pinned_, 112 * sizeof(int32_t), cudaHostAllocDefault));
    d_x_target_.allocate(static_cast<size_t>(d_backbone_) * sizeof(float));
    d_h_state_.allocate(static_cast<size_t>(d_backbone_) * sizeof(float));
    d_xh_.allocate(static_cast<size_t>(2 * d_backbone_) * sizeof(float));
    d_hidden_.allocate(static_cast<size_t>(d_assist_) * sizeof(float));
    d_norm_.allocate(static_cast<size_t>(d_assist_) * sizeof(float));
    d_q_.allocate(static_cast<size_t>(max_q_dim) * sizeof(float));
    d_attn_out_.allocate(static_cast<size_t>(max_q_dim) * sizeof(float));
    d_proj_.allocate(static_cast<size_t>(d_assist_) * sizeof(float));
    d_ffn_gate_.allocate(static_cast<size_t>(n_ff_) * sizeof(float));
    d_ffn_up_.allocate(static_cast<size_t>(n_ff_) * sizeof(float));
    if (!use_q4_lm_head_ && !use_fp8_lm_head_) {
        d_logits_.allocate(static_cast<size_t>(n_vocab_) * sizeof(float));
    }
    const int max_hd = std::max(head_dim_swa_, head_dim_global_);
    d_split_kv_.allocate(static_cast<size_t>(8 * n_heads_ * 40) * (max_hd + 2) * sizeof(float));
    d_attn_sem_.allocate(32 * sizeof(uint32_t));
    d_attn_sem_.zero();
    d_argmax_scratch_.allocate(64ULL * 1024);

    // Saved spine hidden states + batched B<=8 branch expansion scratch
    constexpr size_t MAX_BR = 8;
    d_h_spine_.allocate(16ULL * static_cast<size_t>(d_backbone_) * sizeof(float));
    d_br_out_.allocate(32 * sizeof(int32_t));
    d_br_x_target_.allocate(MAX_BR * static_cast<size_t>(d_backbone_) * sizeof(float));
    d_br_h_state_.allocate(MAX_BR * static_cast<size_t>(d_backbone_) * sizeof(float));
    d_br_xh_.allocate(MAX_BR * static_cast<size_t>(2 * d_backbone_) * sizeof(float));
    d_br_hidden_.allocate(MAX_BR * static_cast<size_t>(d_assist_) * sizeof(float));
    d_br_norm_.allocate(MAX_BR * static_cast<size_t>(d_assist_) * sizeof(float));
    d_br_q_.allocate(MAX_BR * static_cast<size_t>(max_q_dim) * sizeof(float));
    d_br_attn_out_.allocate(MAX_BR * static_cast<size_t>(max_q_dim) * sizeof(float));
    d_br_proj_.allocate(MAX_BR * static_cast<size_t>(d_assist_) * sizeof(float));
    d_br_ffn_gate_.allocate(MAX_BR * static_cast<size_t>(n_ff_) * sizeof(float));

    // Configure device persisting L2 cache set-aside so our <20 MiB pool stays pinned in Ada's 24 MiB L2!
    if (use_fp8_layers_ && enable_l2_persist_) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
            const size_t want = std::min(static_cast<size_t>(prop.persistingL2CacheMaxSize), w_fp8_pool_.size());
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want);
        }
    }

    loaded_ = true;
    return Status::Ok();
}

void Gemma4MtpDrafter::prepare_for_prompt(const std::vector<int32_t>& prompt_tokens, cudaStream_t stream) {
    prompt_force_full_vocab_ = false;
    if (!loaded_ || !use_shortlist_ || !use_q4_lm_head_) return;

    int missed_occurrences = 0;
    std::vector<int32_t> extra_ids;
    extra_ids.reserve(64);
    for (int32_t tok : prompt_tokens) {
        if (tok < 0 || tok >= n_vocab_) continue;
        if (!in_static_shortlist_[static_cast<size_t>(tok)]) {
            ++missed_occurrences;
            if (static_cast<int>(extra_ids.size()) < kDynamicOverlaySlots &&
                std::find(extra_ids.begin(), extra_ids.end(), tok) == extra_ids.end()) {
                extra_ids.push_back(tok);
            }
        }
    }

    // If > 25% of prompt tokens are outside the Latin/Code/Math shortlist (e.g. CJK / Arabic / Cyrillic prompt),
    // automatically use the full 262,144 vocab LM head so multilingual responses draft unconstrained!
    if (prompt_tokens.size() >= 8 &&
        missed_occurrences * 4 > static_cast<int>(prompt_tokens.size())) {
        prompt_force_full_vocab_ = true;
        return;
    }

    if (extra_ids.empty() && active_overlay_count_ == 0) {
        return; // Zero misses -> 0.000 ms fast path!
    }

    std::vector<int32_t> new_overlay = extra_ids;
    for (int32_t def_id : default_overlay_ids_) {
        if (static_cast<int>(new_overlay.size()) >= kDynamicOverlaySlots) break;
        if (std::find(extra_ids.begin(), extra_ids.end(), def_id) == extra_ids.end()) {
            new_overlay.push_back(def_id);
        }
    }
    while (static_cast<int>(new_overlay.size()) < kDynamicOverlaySlots) {
        new_overlay.push_back(0);
    }

    if (new_overlay == last_overlay_ids_) {
        return;
    }
    last_overlay_ids_ = new_overlay;
    active_overlay_count_ = static_cast<int>(extra_ids.size());

    int32_t* d_ov_ids = d_shortlist_ids_ + v_static_;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ov_ids, last_overlay_ids_.data(),
                                     static_cast<size_t>(kDynamicOverlaySlots) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));

    const int n_grp = d_assist_ >> 5;
    void* dst_data = nullptr;
    void* dst_sc = nullptr;
    if (shortlist_lm_mode_ == 0) {
        dst_data = static_cast<uint8_t*>(short_lm_data_) + static_cast<size_t>(v_static_) * n_grp * 16;
        dst_sc   = static_cast<uint8_t*>(short_lm_scales_) + static_cast<size_t>(v_static_) * n_grp * sizeof(uint16_t);
    } else if (shortlist_lm_mode_ == 1) {
        dst_data = static_cast<uint8_t*>(short_lm_data_) + static_cast<size_t>(v_static_) * d_assist_;
        dst_sc   = static_cast<uint8_t*>(short_lm_scales_) + static_cast<size_t>(v_static_) * n_grp * sizeof(uint16_t);
    } else {
        dst_data = static_cast<uint8_t*>(short_lm_data_) + static_cast<size_t>(v_static_) * d_assist_;
        dst_sc   = static_cast<uint8_t*>(short_lm_scales_) + static_cast<size_t>(v_static_) * sizeof(float);
    }
    kernels::overlay_q4_to_shortlist(w_tok_q4_qs_.data(), w_tok_q4_scales_.data(),
                                     d_ov_ids, dst_data, dst_sc,
                                     shortlist_lm_mode_, kDynamicOverlaySlots, d_assist_, stream);
}

void Gemma4MtpDrafter::destroy_draft_graph() {
    if (draft_graph_exec_) {
        cudaGraphExecDestroy(draft_graph_exec_);
        draft_graph_exec_ = nullptr;
    }
    if (draft_graph_) {
        cudaGraphDestroy(draft_graph_);
        draft_graph_ = nullptr;
    }
    if (branch_graph_exec_) {
        cudaGraphExecDestroy(branch_graph_exec_);
        branch_graph_exec_ = nullptr;
    }
    if (branch_graph_) {
        cudaGraphDestroy(branch_graph_);
        branch_graph_ = nullptr;
    }
    graph_kv_ptr_ = nullptr;
    graph_target_embd_ptr_ = nullptr;
    graph_n_draft_ = 0;
    graph_br_b_ = 0;
    graph_br_steps_ = 0;
    graph_full_vocab_ = false;
    graph_br_full_vocab_ = false;
}

void Gemma4MtpDrafter::unload() {
    destroy_draft_graph();
    layers_.clear();
    w_fp8_pool_.free();
    w_fp8_scales_pool_.free();
    use_fp8_layers_ = false;
    use_q8_layers_ = false;
    use_shortlist_ = false;
    prompt_force_full_vocab_ = false;
    short_lm_data_ = nullptr;
    short_lm_scales_ = nullptr;
    d_shortlist_ids_ = nullptr;
    in_static_shortlist_.clear();
    default_overlay_ids_.clear();
    last_overlay_ids_.clear();
    active_overlay_count_ = 0;
    w_tok_embd_.free();
    w_tok_q4_qs_.free();
    w_tok_q4_scales_.free();
    use_q4_lm_head_ = false;
    w_tok_embd_fp8_.free();
    w_tok_embd_fp8_scales_.free();
    use_fp8_lm_head_ = false;
    w_output_norm_.free();
    w_rope_freqs_.free();
    w_pre_proj_.free();
    w_post_proj_.free();
    d_draft_in_.free();
    d_draft_pack_.free();
    if (h_draft_pinned_) {
        cudaFreeHost(h_draft_pinned_);
        h_draft_pinned_ = nullptr;
    }
    l2_pinned_stream_ = nullptr;
    d_x_target_.free();
    d_h_state_.free();
    d_xh_.free();
    d_hidden_.free();
    d_norm_.free();
    d_q_.free();
    d_attn_out_.free();
    d_proj_.free();
    d_ffn_gate_.free();
    d_ffn_up_.free();
    d_logits_.free();
    d_split_kv_.free();
    d_attn_sem_.free();
    d_argmax_scratch_.free();
    d_h_spine_.free();
    d_br_out_.free();
    d_br_x_target_.free();
    d_br_h_state_.free();
    d_br_xh_.free();
    d_br_hidden_.free();
    d_br_norm_.free();
    d_br_q_.free();
    d_br_attn_out_.free();
    d_br_proj_.free();
    d_br_ffn_gate_.free();
    vram_bytes_ = 0;
    loaded_ = false;
}

void Gemma4MtpDrafter::run_draft_steps_body(const ManagedTensor* target_tok_embd,
                                            const PagedKVCache& target_kv,
                                            int n_draft,
                                            bool force_full_vocab,
                                            cudaStream_t stream) {
    const float target_embd_scale = std::sqrt(static_cast<float>(d_backbone_));
    kernels::MatmulWorkspace ws{};
    int32_t* d_tok_id = d_draft_in_.as<int32_t>();
    int32_t* d_pos0   = d_draft_in_.as<int32_t>() + 1;
    const bool run_shortlist = use_shortlist_ && !force_full_vocab;

    for (int step = 0; step < n_draft; ++step) {
        // 1. x = target_tok_embd[*d_tok_id] * sqrt(2560)
        if (target_tok_embd->sonic_weight_fmt == static_cast<uint8_t>(SonicWeightFormat::SONIC_Q4_G32)) {
            kernels::get_rows_sonic_q4_g32(target_tok_embd->gpu_ptr,
                                           d_tok_id, d_x_target_.as<float>(),
                                           1, static_cast<int>(target_tok_embd->meta.dims[1]),
                                           d_backbone_, target_embd_scale, stream);
        } else if (target_tok_embd->repacked && target_tok_embd->meta.dtype == DType::Q6_K) {
            kernels::get_rows_repacked_q6_k(target_tok_embd->gpu_ptr,
                                            d_tok_id, d_x_target_.as<float>(),
                                            1, static_cast<int>(target_tok_embd->meta.dims[1]),
                                            d_backbone_, target_embd_scale, stream);
        } else {
            kernels::get_rows_f32(target_tok_embd->gpu_ptr, target_tok_embd->meta.dtype,
                                  d_tok_id, d_x_target_.as<float>(),
                                  1, d_backbone_, target_embd_scale, stream);
        }

        // Step 0 reads target d_h_state_; steps 1..K-1 read directly from d_h_spine_[step - 1] (ZERO D2D memcpy!)
        const float* h_prev = (step == 0)
            ? d_h_state_.as<float>()
            : (d_h_spine_.as<float>() + static_cast<size_t>(step - 1) * d_backbone_);

        int32_t* d_top1_pack  = d_draft_pack_.as<int32_t>();
        int32_t* d_top2_pack  = d_draft_pack_.as<int32_t>() + 16;
        float*   d_logp1_pack = reinterpret_cast<float*>(d_draft_pack_.as<int32_t>() + 32);
        float*   d_logp2_pack = reinterpret_cast<float*>(d_draft_pack_.as<int32_t>() + 48);
        float*   d_rawm_pack  = reinterpret_cast<float*>(d_draft_pack_.as<int32_t>() + 64);

        // Ultra-fast 1-Launch Persistent Co-Resident 4-Layer Q8_G32 Step Megakernel!
        const int active_lm_mode = run_shortlist ? shortlist_lm_mode_ : (use_q4_lm_head_ ? 0 : -1);
        if (use_megakernel_ && use_q8_layers_ && n_layers_ == 4 && d_assist_ == 256 && n_heads_ == 4 &&
            target_kv.n_kv_heads() == 2 && (active_lm_mode == 0 || active_lm_mode == 1)) {
            kernels::MtpMegaStepArgs margs{};
            margs.d_x_target    = d_x_target_.as<float>();
            margs.h_prev        = h_prev;
            margs.w_pre_q8      = w_pre_proj_fp8_.data;
            margs.w_pre_sc      = w_pre_proj_fp8_.scales;
            for (int il = 0; il < 4; ++il) {
                const auto& lw = layers_[il];
                const bool is_swa = is_swa_[il];
                const int kv_layer = is_swa ? target_swa_kv_layer_ : target_global_kv_layer_;
                auto& md = margs.layers[il];
                md.attn_norm      = lw.attn_norm.as<float>();
                md.wq_q8          = lw.wq_fp8.data;
                md.wq_sc          = lw.wq_fp8.scales;
                md.attn_q_norm    = lw.attn_q_norm.as<float>();
                md.wo_q8          = lw.wo_fp8.data;
                md.wo_sc          = lw.wo_fp8.scales;
                md.post_attn_norm = lw.post_attn_norm.as<float>();
                md.ffn_norm       = lw.ffn_norm.as<float>();
                md.gate_q8        = lw.gate_fp8.data;
                md.gate_sc        = lw.gate_fp8.scales;
                md.up_q8          = lw.up_fp8.data;
                md.up_sc          = lw.up_fp8.scales;
                md.down_q8        = lw.down_fp8.data;
                md.down_sc        = lw.down_fp8.scales;
                md.post_ffw_norm  = lw.post_ffw_norm.as<float>();
                md.d_out_scale    = lw.out_scale ? lw.out_scale.as<float>() : nullptr;
                md.k_pool         = static_cast<const uint8_t*>(target_kv.k_pool_ptr(kv_layer));
                md.v_pool         = static_cast<const uint8_t*>(target_kv.v_pool_ptr(kv_layer));
                md.k_scales       = target_kv.k_scale_pool_ptr(kv_layer);
                md.v_scales       = target_kv.v_scale_pool_ptr(kv_layer);
                md.page_table     = target_kv.d_page_table(kv_layer);
                md.page_bytes     = target_kv.layer_page_bytes(kv_layer);
                md.max_tokens     = target_kv.layer_max_tokens(kv_layer);
                md.head_dim       = is_swa ? head_dim_swa_ : head_dim_global_;
                md.swa_window     = target_kv.layer_is_swa(kv_layer) ? target_kv.config().swa_window : 0;
                md.is_swa         = is_swa ? 1 : 0;
                md.freq_base      = is_swa ? freq_base_swa_ : freq_base_global_;
            }
            margs.w_output_norm   = w_output_norm_.as<float>();
            margs.rope_freqs      = w_rope_freqs_.as<float>();
            margs.w_post_q8       = w_post_proj_fp8_.data;
            margs.w_post_sc       = w_post_proj_fp8_.scales;
            margs.h_dst           = (step + 1 < n_draft)
                ? (d_h_spine_.as<float>() + static_cast<size_t>(step) * d_backbone_)
                : nullptr;
            margs.short_lm_data   = run_shortlist ? short_lm_data_   : w_tok_q4_qs_.data();
            margs.short_lm_scales = run_shortlist ? short_lm_scales_ : w_tok_q4_scales_.data();
            margs.d_shortlist_ids = run_shortlist ? d_shortlist_ids_ : nullptr;
            margs.lm_mode         = active_lm_mode;
            margs.v_short         = run_shortlist ? v_short_ : n_vocab_;
            margs.kv_dtype        = (target_kv.dtype() == KVCacheDType::FP8_E4M3) ? 1
                                  : ((target_kv.dtype() == KVCacheDType::Q8_0) ? 2
                                  : ((target_kv.dtype() == KVCacheDType::Q4_0) ? 3 : 0));
            margs.page_tokens     = target_kv.page_tokens();
            margs.d_backbone      = d_backbone_;
            margs.n_ff            = n_ff_;
            margs.step_offset     = step;
            margs.eps             = eps_;
            margs.softcap         = logit_softcap_;
            margs.d_base_pos      = d_pos0;
            margs.d_seq_len       = target_kv.d_seq_len();
            margs.d_q8_scratch    = d_xh_.data(); // 20 KB >= 160 * 36 B!
            margs.d_hidden        = d_hidden_.as<float>();
            margs.d_norm          = d_norm_.as<float>();
            margs.d_q             = d_q_.as<float>();
            margs.d_split_kv      = d_split_kv_.as<float>();
            margs.d_proj          = d_proj_.as<float>();
            margs.d_top2_scratch  = d_argmax_scratch_.data();
            margs.d_bar_cnt       = d_attn_sem_.as<uint32_t>() + 28;
            margs.d_bar_phase     = d_attn_sem_.as<uint32_t>() + 29;
            margs.d_tok_id        = d_tok_id;
            margs.d_top1_out      = d_top1_pack + step;
            margs.d_top2_out      = d_top2_pack + step;
            margs.d_logp1_out     = d_logp1_pack + step;
            margs.d_logp2_out     = d_logp2_pack + step;

            kernels::launch_mtp_step_megakernel(margs, stream);
            continue;
        }

        // 2 & 3. Fused concat(x, h_prev) + pre_projection -> [256]
        if (use_q8_layers_) {
            kernels::matmul_q8_g32_concat2_m1(w_pre_proj_fp8_.data, w_pre_proj_fp8_.scales,
                                              d_x_target_.as<float>(), h_prev,
                                              d_hidden_.as<float>(), d_assist_, d_backbone_, stream);
        } else if (use_fp8_layers_) {
            kernels::matmul_fp8_rowwise_concat2_m1(w_pre_proj_fp8_.data, w_pre_proj_fp8_.scales,
                                                   d_x_target_.as<float>(), h_prev,
                                                   d_hidden_.as<float>(), d_assist_, d_backbone_, stream);
        } else {
            kernels::concat_last_dim(d_x_target_.as<float>(), d_backbone_,
                                     h_prev, d_backbone_,
                                     d_xh_.as<float>(), 1, stream);
            kernels::matmul(w_pre_proj_.data(), w_pre_proj_dt_,
                            d_xh_.as<float>(), d_hidden_.as<float>(),
                            1, d_assist_, 2 * d_backbone_, ws, stream);
        }

        // 4. 4 L2-pinned Q8_G32 DP4A (or FP8) assistant layers sharing target KV (layer 22 SWA, layer 23 Global)
        uint32_t* d_gqa_sem = d_attn_sem_.as<uint32_t>();      // [0..15]
        uint32_t* d_q_sem   = d_attn_sem_.as<uint32_t>() + 16; // [16..19]
        uint32_t* d_res_sem = d_attn_sem_.as<uint32_t>() + 20; // [20]
        uint32_t* d_lm_sem  = d_attn_sem_.as<uint32_t>() + 21; // [21]

        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[il];
            const bool is_swa = is_swa_[il];
            const int hd = is_swa ? head_dim_swa_ : head_dim_global_;
            const float fbase = is_swa ? freq_base_swa_ : freq_base_global_;
            const int q_dim = n_heads_ * hd;
            const int kv_layer = is_swa ? target_swa_kv_layer_ : target_global_kv_layer_;

            if (use_q8_layers_ && d_assist_ == 256 && n_heads_ == 4 && (hd == 256 || hd == 512)) {
                kernels::matmul_q8_g32_rmsnorm256_wq_qnorm_rope_m1(
                    lw.wq_fp8.data, lw.wq_fp8.scales,
                    d_hidden_.as<float>(), lw.attn_norm.as<float>(), lw.attn_q_norm.as<float>(),
                    d_pos0, step, is_swa ? nullptr : w_rope_freqs_.as<float>(),
                    eps_, fbase, d_q_.as<float>(), d_q_sem, n_heads_, hd, stream);
            } else if (use_fp8_layers_ && d_assist_ == 256 && n_heads_ == 4 && (hd == 256 || hd == 512)) {
                kernels::matmul_fp8_rmsnorm256_wq_qnorm_rope_m1(
                    lw.wq_fp8.data, lw.wq_fp8.scales,
                    d_hidden_.as<float>(), lw.attn_norm.as<float>(), lw.attn_q_norm.as<float>(),
                    d_pos0, step, is_swa ? nullptr : w_rope_freqs_.as<float>(),
                    eps_, fbase, d_q_.as<float>(), d_q_sem, n_heads_, hd, stream);
            } else {
                kernels::rms_norm(d_hidden_.as<float>(), lw.attn_norm.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                if (use_fp8_layers_) {
                    kernels::matmul_fp8_rowwise_m1_anyk(lw.wq_fp8.data, lw.wq_fp8.scales,
                                                        d_norm_.as<float>(), d_q_.as<float>(),
                                                        q_dim, d_assist_, stream);
                } else {
                    kernels::matmul(lw.wq.data(), lw.wq_dt,
                                    d_norm_.as<float>(), d_q_.as<float>(),
                                    1, q_dim, d_assist_, ws, stream);
                }
                kernels::rms_norm_rope_inplace_step_offset(
                    d_q_.as<float>(), lw.attn_q_norm.as<float>(),
                    d_pos0, step,
                    is_swa ? nullptr : w_rope_freqs_.as<float>(),
                    1, n_heads_, hd, hd, eps_, fbase, stream);
            }

            // Single-launch GQA-2 shared assistant attention (zero-IDIV Marlin Q4_0 on Global 128K!)
            if (!kernels::flash_decoding_mtp_shared_kv_v3(
                    d_q_.as<float>(), target_kv, kv_layer,
                    d_attn_out_.as<float>(), d_split_kv_.as<float>(),
                    d_gqa_sem, target_kv.d_seq_len(), 1, 1.0f, stream)) {
                kernels::mtp_flash_decoding_l2(d_q_.as<float>(), target_kv, kv_layer,
                                               d_attn_out_.as<float>(), d_split_kv_.as<float>(),
                                               d_gqa_sem,
                                               target_kv.d_seq_len(), 1, 1.0f, stream);
            }

            if (use_q8_layers_ && d_assist_ == 256) {
                kernels::matmul_q8_g32_postnorm_res_add256_m1(
                    lw.wo_fp8.data, lw.wo_fp8.scales,
                    d_attn_out_.as<float>(), d_proj_.as<float>(),
                    lw.post_attn_norm.as<float>(), nullptr,
                    d_hidden_.as<float>(), d_res_sem, eps_, q_dim, stream);
            } else if (use_fp8_layers_ && d_assist_ == 256) {
                kernels::matmul_fp8_postnorm_res_add256_m1(
                    lw.wo_fp8.data, lw.wo_fp8.scales,
                    d_attn_out_.as<float>(), d_proj_.as<float>(),
                    lw.post_attn_norm.as<float>(), nullptr,
                    d_hidden_.as<float>(), d_res_sem, eps_, q_dim, stream);
            } else {
                if (use_fp8_layers_) {
                    kernels::matmul_fp8_rowwise_m1_anyk(lw.wo_fp8.data, lw.wo_fp8.scales,
                                                        d_attn_out_.as<float>(), d_proj_.as<float>(),
                                                        d_assist_, q_dim, stream);
                } else {
                    kernels::matmul(lw.wo.data(), lw.wo_dt,
                                    d_attn_out_.as<float>(), d_proj_.as<float>(),
                                    1, d_assist_, q_dim, ws, stream);
                }
                kernels::rms_norm_residual_add(d_proj_.as<float>(), lw.post_attn_norm.as<float>(),
                                               d_hidden_.as<float>(), nullptr, 1, d_assist_, eps_, stream);
            }

            if (use_q8_layers_ && d_assist_ == 256) {
                kernels::matmul_q8_g32_rmsnorm256_gate_up_geglu_m1(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_hidden_.as<float>(), lw.ffn_norm.as<float>(), eps_,
                    d_ffn_gate_.as<float>(), n_ff_, stream);
                kernels::matmul_q8_g32_postnorm_res_add256_m1(
                    lw.down_fp8.data, lw.down_fp8.scales,
                    d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                    lw.post_ffw_norm.as<float>(),
                    lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                    d_hidden_.as<float>(), d_res_sem, eps_, n_ff_, stream);
            } else if (use_fp8_layers_ && d_assist_ == 256) {
                kernels::matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_m1(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_hidden_.as<float>(), lw.ffn_norm.as<float>(), eps_,
                    d_ffn_gate_.as<float>(), n_ff_, stream);
                // Single-wave 32-block Fused FP8 down + post_ffw_norm + out_scale + residual_add!
                kernels::matmul_fp8_postnorm_res_add256_m1(
                    lw.down_fp8.data, lw.down_fp8.scales,
                    d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                    lw.post_ffw_norm.as<float>(),
                    lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                    d_hidden_.as<float>(), d_res_sem, eps_, n_ff_, stream);
            } else if (use_fp8_layers_) {
                kernels::rms_norm(d_hidden_.as<float>(), lw.ffn_norm.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                kernels::matmul_fp8_rowwise_gate_up_geglu_m1(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                    n_ff_, d_assist_, stream);
                kernels::matmul_fp8_rowwise_m1_anyk(lw.down_fp8.data, lw.down_fp8.scales,
                                                    d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                                                    d_assist_, n_ff_, stream);
                kernels::rms_norm_residual_add(d_proj_.as<float>(), lw.post_ffw_norm.as<float>(),
                                               d_hidden_.as<float>(),
                                               lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                                               1, d_assist_, eps_, stream);
            } else {
                kernels::rms_norm(d_hidden_.as<float>(), lw.ffn_norm.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                kernels::matmul(lw.ffn_gate.data(), lw.gate_dt,
                                d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                                1, n_ff_, d_assist_, ws, stream);
                kernels::matmul(lw.ffn_up.data(), lw.up_dt,
                                d_norm_.as<float>(), d_ffn_up_.as<float>(),
                                1, n_ff_, d_assist_, ws, stream);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), n_ff_, stream);
                kernels::matmul(lw.ffn_down.data(), lw.down_dt,
                                d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                                1, d_assist_, n_ff_, ws, stream);
                kernels::rms_norm_residual_add(d_proj_.as<float>(), lw.post_ffw_norm.as<float>(),
                                               d_hidden_.as<float>(),
                                               lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                                               1, d_assist_, eps_, stream);
            }
        }

        // 5 & 6. Single-Launch Fused Output-RMSNorm(256) + post_projection + L2-Resident Shortlist LM Head Top-2 + LSE!
        float* h_dst_step = (step + 1 < n_draft)
            ? (d_h_spine_.as<float>() + static_cast<size_t>(step) * d_backbone_)
            : nullptr;
        const bool can_fuse_post = (h_dst_step != nullptr && use_q8_layers_ && d_assist_ == 256);

        if (run_shortlist) {
            const bool post_in_lm = can_fuse_post && (shortlist_lm_mode_ == 0 || shortlist_lm_mode_ == 1);
            kernels::matmul_shortlist_lm_top2_lse_m1(
                short_lm_data_, short_lm_scales_, d_shortlist_ids_,
                shortlist_lm_mode_,
                d_hidden_.as<float>(), w_output_norm_.as<float>(), eps_, logit_softcap_,
                v_short_, d_argmax_scratch_.data(), d_lm_sem,
                d_tok_id, d_top1_pack + step, d_top2_pack + step,
                d_logp1_pack + step, d_logp2_pack + step, stream,
                post_in_lm ? w_post_proj_fp8_.data : nullptr,
                post_in_lm ? w_post_proj_fp8_.scales : nullptr,
                post_in_lm ? h_dst_step : nullptr,
                post_in_lm ? d_backbone_ : 0,
                d_rawm_pack + step);
            if (post_in_lm) h_dst_step = nullptr;
        } else if (use_q4_lm_head_ && d_assist_ == 256) {
            kernels::matmul_shortlist_lm_top2_lse_m1(
                w_tok_q4_qs_.data(), w_tok_q4_scales_.data(), nullptr,
                0,
                d_hidden_.as<float>(), w_output_norm_.as<float>(), eps_, logit_softcap_,
                n_vocab_, d_argmax_scratch_.data(), d_lm_sem,
                d_tok_id, d_top1_pack + step, d_top2_pack + step,
                d_logp1_pack + step, d_logp2_pack + step, stream,
                can_fuse_post ? w_post_proj_fp8_.data : nullptr,
                can_fuse_post ? w_post_proj_fp8_.scales : nullptr,
                can_fuse_post ? h_dst_step : nullptr,
                can_fuse_post ? d_backbone_ : 0,
                d_rawm_pack + step);
            if (can_fuse_post) h_dst_step = nullptr;
        } else if (use_fp8_lm_head_ && d_assist_ == 256) {
            kernels::matmul_shortlist_lm_top2_lse_m1(
                w_tok_embd_fp8_.data(), w_tok_embd_fp8_scales_.data(), nullptr,
                2,
                d_hidden_.as<float>(), w_output_norm_.as<float>(), eps_, logit_softcap_,
                n_vocab_, d_argmax_scratch_.data(), d_lm_sem,
                d_tok_id, d_top1_pack + step, d_top2_pack + step,
                d_logp1_pack + step, d_logp2_pack + step, stream);
        } else {
            kernels::rms_norm(d_hidden_.as<float>(), w_output_norm_.as<float>(),
                              d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
            kernels::matmul(w_tok_embd_.data(), w_tok_embd_dt_,
                            d_norm_.as<float>(), d_logits_.as<float>(),
                            1, n_vocab_, d_assist_, ws, stream);
            kernels::argmax_single_to_gpu(d_logits_.as<float>(), n_vocab_,
                                          d_argmax_scratch_.data(),
                                          d_tok_id, d_top1_pack + step, stream);
        }

        if (h_dst_step != nullptr) {
            float* h_dst = h_dst_step;
            if (use_q8_layers_ && d_assist_ == 256) {
                kernels::matmul_q8_g32_rmsnorm256_m1(
                    w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                    d_hidden_.as<float>(), w_output_norm_.as<float>(), eps_,
                    h_dst, d_backbone_, stream);
            } else if (use_fp8_layers_ && d_assist_ == 256) {
                kernels::matmul_fp8_rowwise_rmsnorm256_m1(
                    w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                    d_hidden_.as<float>(), w_output_norm_.as<float>(), eps_,
                    h_dst, d_backbone_, stream);
            } else {
                kernels::rms_norm(d_hidden_.as<float>(), w_output_norm_.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                if (use_fp8_layers_) {
                    kernels::matmul_fp8_rowwise_m1_anyk(w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                                                        d_norm_.as<float>(), h_dst,
                                                        d_backbone_, d_assist_, stream);
                } else {
                    kernels::matmul(w_post_proj_.data(), w_post_proj_dt_,
                                    d_norm_.as<float>(), h_dst,
                                    1, d_backbone_, d_assist_, ws, stream);
                }
            }
        }
    }
}

void Gemma4MtpDrafter::run_branch_steps_body(const ManagedTensor* target_tok_embd,
                                             const PagedKVCache& target_kv,
                                             int B,
                                             int n_steps,
                                             bool force_full_vocab,
                                             cudaStream_t stream) {
    const float target_embd_scale = std::sqrt(static_cast<float>(d_backbone_));
    int32_t* d_br_tok_ids = d_draft_in_.as<int32_t>() + 8;
    int32_t* d_br_pos0    = d_draft_in_.as<int32_t>() + 16;
    const bool run_shortlist = use_shortlist_ && !force_full_vocab;

    for (int step = 0; step < n_steps; ++step) {
        // 1. Gather B target token embeddings in one launch
        if (target_tok_embd->sonic_weight_fmt == static_cast<uint8_t>(SonicWeightFormat::SONIC_Q4_G32)) {
            kernels::get_rows_sonic_q4_g32(target_tok_embd->gpu_ptr,
                                           d_br_tok_ids, d_br_x_target_.as<float>(),
                                           B, static_cast<int>(target_tok_embd->meta.dims[1]),
                                           d_backbone_, target_embd_scale, stream);
        } else if (target_tok_embd->repacked && target_tok_embd->meta.dtype == DType::Q6_K) {
            kernels::get_rows_repacked_q6_k(target_tok_embd->gpu_ptr,
                                            d_br_tok_ids, d_br_x_target_.as<float>(),
                                            B, static_cast<int>(target_tok_embd->meta.dims[1]),
                                            d_backbone_, target_embd_scale, stream);
        } else {
            kernels::get_rows_f32(target_tok_embd->gpu_ptr, target_tok_embd->meta.dtype,
                                  d_br_tok_ids, d_br_x_target_.as<float>(),
                                  B, d_backbone_, target_embd_scale, stream);
        }

        // 2 & 3. Fused Concat [x, h_state] + Batched pre_projection
        if (use_q8_layers_) {
            kernels::matmul_q8_g32_concat2_batched(
                w_pre_proj_fp8_.data, w_pre_proj_fp8_.scales,
                d_br_x_target_.as<float>(), d_br_h_state_.as<float>(),
                d_br_xh_.data(), d_br_hidden_.as<float>(), B, d_assist_, d_backbone_, stream);
        } else {
            kernels::matmul_fp8_rowwise_concat2_batched(
                w_pre_proj_fp8_.data, w_pre_proj_fp8_.scales,
                d_br_x_target_.as<float>(), d_br_h_state_.as<float>(),
                d_br_hidden_.as<float>(), B, d_assist_, d_backbone_, stream);
        }

        // 4. 4 L2-pinned Q8_G32 DP4A (or FP8) assistant layers batched across all B branches
        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[il];
            const bool is_swa = is_swa_[il];
            const int hd = is_swa ? head_dim_swa_ : head_dim_global_;
            const float fbase = is_swa ? freq_base_swa_ : freq_base_global_;
            const int q_dim = n_heads_ * hd;
            const int kv_layer = is_swa ? target_swa_kv_layer_ : target_global_kv_layer_;

            if (use_q8_layers_) {
                kernels::matmul_q8_g32_rmsnorm256_batched(
                    lw.wq_fp8.data, lw.wq_fp8.scales,
                    d_br_hidden_.as<float>(), lw.attn_norm.as<float>(), eps_,
                    d_br_q_.as<float>(), B, q_dim, stream);
            } else {
                kernels::matmul_fp8_rowwise_rmsnorm256_batched(
                    lw.wq_fp8.data, lw.wq_fp8.scales,
                    d_br_hidden_.as<float>(), lw.attn_norm.as<float>(), eps_,
                    d_br_q_.as<float>(), B, q_dim, stream);
            }

            kernels::rms_norm_rope_inplace_step_offset(
                d_br_q_.as<float>(), lw.attn_q_norm.as<float>(),
                d_br_pos0, step,
                is_swa ? nullptr : w_rope_freqs_.as<float>(),
                B, n_heads_, hd, hd, eps_, fbase, stream);

            // Single-launch Shared-KV Multi-Branch Tensor Core attention on Global 128K (reads KV ONCE for ALL B branches!)
            if (!kernels::flash_decoding_mtp_shared_kv_v3(
                    d_br_q_.as<float>(), target_kv, kv_layer,
                    d_br_attn_out_.as<float>(), d_split_kv_.as<float>(),
                    d_attn_sem_.as<uint32_t>(), target_kv.d_seq_len(), B, 1.0f, stream)) {
                kernels::mtp_flash_decoding_l2(
                    d_br_q_.as<float>(), target_kv, kv_layer,
                    d_br_attn_out_.as<float>(), d_split_kv_.as<float>(),
                    d_attn_sem_.as<uint32_t>(),
                    target_kv.d_seq_len(), B, 1.0f, stream);
            }

            if (use_q8_layers_) {
                kernels::matmul_q8_g32_batched_anyk(
                    lw.wo_fp8.data, lw.wo_fp8.scales,
                    d_br_attn_out_.as<float>(), d_br_proj_.as<float>(),
                    B, d_assist_, q_dim, stream);
            } else {
                kernels::matmul_fp8_rowwise_batched_anyk(
                    lw.wo_fp8.data, lw.wo_fp8.scales,
                    d_br_attn_out_.as<float>(), d_br_proj_.as<float>(),
                    B, d_assist_, q_dim, stream);
            }
            kernels::rms_norm_residual_add(
                d_br_proj_.as<float>(), lw.post_attn_norm.as<float>(),
                d_br_hidden_.as<float>(), nullptr, B, d_assist_, eps_, stream);

            if (use_q8_layers_) {
                kernels::matmul_q8_g32_rmsnorm256_gate_up_geglu_batched(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_br_hidden_.as<float>(), lw.ffn_norm.as<float>(), eps_,
                    d_br_ffn_gate_.as<float>(), B, n_ff_, stream);
                kernels::matmul_q8_g32_batched_anyk(
                    lw.down_fp8.data, lw.down_fp8.scales,
                    d_br_ffn_gate_.as<float>(), d_br_proj_.as<float>(),
                    B, d_assist_, n_ff_, stream);
            } else {
                kernels::matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_batched(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_br_hidden_.as<float>(), lw.ffn_norm.as<float>(), eps_,
                    d_br_ffn_gate_.as<float>(), B, n_ff_, stream);
                kernels::matmul_fp8_rowwise_batched_anyk(
                    lw.down_fp8.data, lw.down_fp8.scales,
                    d_br_ffn_gate_.as<float>(), d_br_proj_.as<float>(),
                    B, d_assist_, n_ff_, stream);
            }
            kernels::rms_norm_residual_add(
                d_br_proj_.as<float>(), lw.post_ffw_norm.as<float>(),
                d_br_hidden_.as<float>(),
                lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                B, d_assist_, eps_, stream);
        }

        // 5. Fused Output-RMSNorm(256) + Batched L2-Resident Shortlist LM Head Top-1!
        if (run_shortlist) {
            kernels::matmul_shortlist_lm_top1_batched(
                short_lm_data_, short_lm_scales_, d_shortlist_ids_,
                shortlist_lm_mode_,
                d_br_hidden_.as<float>(), w_output_norm_.as<float>(), eps_,
                B, v_short_, d_argmax_scratch_.data(),
                d_br_tok_ids, d_br_out_.as<int32_t>() + step * B, stream);
        } else {
            kernels::matmul_shortlist_lm_top1_batched(
                w_tok_q4_qs_.data(), w_tok_q4_scales_.data(), nullptr,
                0,
                d_br_hidden_.as<float>(), w_output_norm_.as<float>(), eps_,
                B, n_vocab_, d_argmax_scratch_.data(),
                d_br_tok_ids, d_br_out_.as<int32_t>() + step * B, stream);
        }

        if (step + 1 < n_steps) {
            if (use_q8_layers_) {
                kernels::matmul_q8_g32_rmsnorm256_batched(
                    w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                    d_br_hidden_.as<float>(), w_output_norm_.as<float>(), eps_,
                    d_br_h_state_.as<float>(), B, d_backbone_, stream);
            } else {
                kernels::matmul_fp8_rowwise_rmsnorm256_batched(
                    w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                    d_br_hidden_.as<float>(), w_output_norm_.as<float>(), eps_,
                    d_br_h_state_.as<float>(), B, d_backbone_, stream);
            }
        }
    }
}

Status Gemma4MtpDrafter::draft_branches_batched(const ManagedTensor* target_tok_embd,
                                                const int32_t* branch_seed_toks,
                                                const int32_t* branch_spine_steps,
                                                const int32_t* branch_positions,
                                                int B,
                                                int n_steps,
                                                const PagedKVCache& target_kv,
                                                cudaStream_t stream,
                                                std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (!loaded_ || !use_fp8_layers_ || d_assist_ != 256 ||
        (!use_shortlist_ && !use_q4_lm_head_) ||
        B <= 0 || B > 8 || n_steps <= 0 || n_steps > 4) {
        return Status::Error(1, "Batched branch drafting unavailable");
    }

    // Single 64-byte pinned H2D upload for both branch_seed_toks[0..B) and branch_positions[0..B)!
    int32_t* h_in = h_draft_pinned_ + 80;
    std::memset(h_in + 8, 0, 16 * sizeof(int32_t));
    std::memcpy(h_in + 8, branch_seed_toks, static_cast<size_t>(B) * sizeof(int32_t));
    std::memcpy(h_in + 16, branch_positions, static_cast<size_t>(B) * sizeof(int32_t));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_draft_in_.as<int32_t>() + 8, h_in + 8,
                                     16 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    for (int b = 0; b < B; ++b) {
        const int sp = branch_spine_steps[b];
        SONIC_CUDA_CHECK(cudaMemcpyAsync(
            d_br_h_state_.as<float>() + static_cast<size_t>(b) * d_backbone_,
            d_h_spine_.as<float>() + static_cast<size_t>(sp) * d_backbone_,
            static_cast<size_t>(d_backbone_) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }

    if (graph_kv_ptr_ != &target_kv || graph_target_embd_ptr_ != target_tok_embd->gpu_ptr ||
        graph_br_b_ != B || graph_br_steps_ != n_steps ||
        graph_br_full_vocab_ != prompt_force_full_vocab_) {
        if (branch_graph_exec_) { cudaGraphExecDestroy(branch_graph_exec_); branch_graph_exec_ = nullptr; }
        if (branch_graph_) { cudaGraphDestroy(branch_graph_); branch_graph_ = nullptr; }
        graph_br_b_ = 0;
        graph_br_steps_ = 0;
    }
    if (!branch_graph_exec_) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        run_branch_steps_body(target_tok_embd, target_kv, B, n_steps, prompt_force_full_vocab_, stream);
        SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &branch_graph_));
        SONIC_CUDA_CHECK(cudaGraphInstantiate(&branch_graph_exec_, branch_graph_, nullptr, nullptr, 0));
        graph_kv_ptr_ = &target_kv;
        graph_target_embd_ptr_ = target_tok_embd->gpu_ptr;
        graph_br_b_ = B;
        graph_br_steps_ = n_steps;
        graph_br_full_vocab_ = prompt_force_full_vocab_;
    }

    SONIC_CUDA_CHECK(cudaGraphLaunch(branch_graph_exec_, stream));

    SONIC_CUDA_CHECK(cudaMemcpyAsync(h_draft_pinned_, d_br_out_.data(),
                                     static_cast<size_t>(B * n_steps) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    out_tokens.assign(h_draft_pinned_, h_draft_pinned_ + B * n_steps);
    return Status::Ok();
}

Status Gemma4MtpDrafter::draft_tokens_top2_lse(const ManagedTensor* target_tok_embd,
                                               int32_t seed_token,
                                               const float* d_h_nextn_target,
                                               const PagedKVCache& target_kv,
                                               int start_pos,
                                               int n_draft,
                                               cudaStream_t stream,
                                               std::vector<int32_t>& out_top1,
                                               std::vector<int32_t>& out_top2,
                                               std::vector<float>& out_logp1,
                                               std::vector<float>& out_logp2,
                                               std::vector<float>* out_raw_margins) {
    out_top1.clear();
    out_top2.clear();
    out_logp1.clear();
    out_logp2.clear();
    if (out_raw_margins) out_raw_margins->clear();
    if (!loaded_ || !target_tok_embd || !target_tok_embd->gpu_ptr || !d_h_nextn_target || n_draft <= 0) {
        return Status::Error(1, "MTP drafter not ready");
    }
    const int kv_len = target_kv.seq_len();
    if (kv_len <= 0 || n_draft > 16) return Status::Ok();

    // Pin the unified <20 MiB 4-layer + shortlist LM head pool inside Ada's 24 MiB L2 cache ONCE per stream!
    if (use_fp8_layers_ && enable_l2_persist_ && w_fp8_pool_.data() && l2_pinned_stream_ != stream) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = w_fp8_pool_.data();
        attr.accessPolicyWindow.num_bytes = w_fp8_pool_.size();
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        l2_pinned_stream_ = stream;
    }

    int32_t* h_in = h_draft_pinned_ + 80;
    h_in[0] = seed_token;
    h_in[1] = start_pos;
    h_in[2] = kv_len - 1;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_draft_in_.data(), h_in, 3 * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_h_state_.data(), d_h_nextn_target,
                                     static_cast<size_t>(d_backbone_) * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));

    if (graph_kv_ptr_ != &target_kv || graph_target_embd_ptr_ != target_tok_embd->gpu_ptr ||
        graph_n_draft_ != n_draft || graph_full_vocab_ != prompt_force_full_vocab_) {
        destroy_draft_graph();
    }
    if (!draft_graph_exec_) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        run_draft_steps_body(target_tok_embd, target_kv, n_draft, prompt_force_full_vocab_, stream);
        SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &draft_graph_));
        SONIC_CUDA_CHECK(cudaGraphInstantiate(&draft_graph_exec_, draft_graph_, nullptr, nullptr, 0));
        graph_kv_ptr_ = &target_kv;
        graph_target_embd_ptr_ = target_tok_embd->gpu_ptr;
        graph_n_draft_ = n_draft;
        graph_full_vocab_ = prompt_force_full_vocab_;
    }

    SONIC_CUDA_CHECK(cudaGraphLaunch(draft_graph_exec_, stream));

    SONIC_CUDA_CHECK(cudaMemcpyAsync(h_draft_pinned_, d_draft_pack_.data(),
                                     80 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

    out_top1.assign(h_draft_pinned_, h_draft_pinned_ + n_draft);
    out_top2.assign(h_draft_pinned_ + 16, h_draft_pinned_ + 16 + n_draft);
    const float* p1 = reinterpret_cast<const float*>(h_draft_pinned_ + 32);
    const float* p2 = reinterpret_cast<const float*>(h_draft_pinned_ + 48);
    const float* rm = reinterpret_cast<const float*>(h_draft_pinned_ + 64);
    out_logp1.assign(p1, p1 + n_draft);
    out_logp2.assign(p2, p2 + n_draft);
    if (out_raw_margins) out_raw_margins->assign(rm, rm + n_draft);
    return Status::Ok();
}

Status Gemma4MtpDrafter::draft_tokens_top2(const ManagedTensor* target_tok_embd,
                                           int32_t seed_token,
                                           const float* d_h_nextn_target,
                                           const PagedKVCache& target_kv,
                                           int start_pos,
                                           int n_draft,
                                           cudaStream_t stream,
                                           std::vector<int32_t>& out_top1,
                                           std::vector<int32_t>& out_top2,
                                           std::vector<float>& out_margins) {
    std::vector<float> logp1, logp2;
    Status st = draft_tokens_top2_lse(target_tok_embd, seed_token, d_h_nextn_target, target_kv,
                                      start_pos, n_draft, stream, out_top1, out_top2, logp1, logp2);
    if (!st) return st;
    out_margins.resize(logp1.size());
    for (size_t i = 0; i < logp1.size(); ++i) {
        out_margins[i] = logp1[i] - logp2[i];
    }
    return Status::Ok();
}

Status Gemma4MtpDrafter::draft_tokens(const ManagedTensor* target_tok_embd,
                                      int32_t seed_token,
                                      const float* d_h_nextn_target,
                                      const PagedKVCache& target_kv,
                                      int start_pos,
                                      int n_draft,
                                      cudaStream_t stream,
                                      std::vector<int32_t>& out_draft_tokens) {
    std::vector<int32_t> top2;
    std::vector<float> logp1, logp2;
    return draft_tokens_top2_lse(target_tok_embd, seed_token, d_h_nextn_target, target_kv,
                                 start_pos, n_draft, stream, out_draft_tokens, top2, logp1, logp2);
}

void Gemma4MtpDrafter::record_verification(int n_drafted, int n_accepted) {
    total_drafted_ += static_cast<uint64_t>(n_drafted);
    total_accepted_ += static_cast<uint64_t>(n_accepted);
    ++total_steps_;
}

void Gemma4MtpDrafter::reset_stats() {
    total_drafted_ = 0;
    total_accepted_ = 0;
    total_steps_ = 0;
}

double Gemma4MtpDrafter::acceptance_rate() const {
    if (total_drafted_ == 0) return 0.0;
    return static_cast<double>(total_accepted_) / static_cast<double>(total_drafted_);
}

double Gemma4MtpDrafter::estimated_speedup() const {
    if (total_steps_ == 0) return 1.0;
    return static_cast<double>(total_accepted_ + total_steps_) / static_cast<double>(total_steps_);
}

} // namespace sonic
