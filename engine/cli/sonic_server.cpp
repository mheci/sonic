#include "sonic/engine.h"
#include "sonic/http_server.h"
#include "sonic/ipc_server.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace sonic {
void set_http_spec_defaults(bool use_mtp, bool use_spec_tree, bool use_spec_hybrid);
void set_http_thinking_default(bool enable_thinking);
} // namespace sonic

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

sonic::MemoryTierMode parse_tier(const std::string& s) {
    if (s == "gpu_only" || s == "GPU_ONLY") return sonic::MemoryTierMode::GPU_ONLY;
    if (s == "gpu_ram" || s == "GPU_RAM") return sonic::MemoryTierMode::GPU_RAM;
    if (s == "gpu_nvme" || s == "GPU_NVME") return sonic::MemoryTierMode::GPU_NVME;
    if (s == "gpu_ram_nvme" || s == "GPU_RAM_NVME") return sonic::MemoryTierMode::GPU_RAM_NVME;
    return sonic::MemoryTierMode::AUTO;
}

sonic::KVCacheDType parse_kv_dtype(const std::string& s) {
    if (s == "fp8" || s == "FP8" || s == "fp8_e4m3") return sonic::KVCacheDType::FP8_E4M3;
    if (s == "q8" || s == "Q8" || s == "q8_0") return sonic::KVCacheDType::Q8_0;
    if (s == "q4" || s == "Q4" || s == "q4_0") return sonic::KVCacheDType::Q4_0;
    return sonic::KVCacheDType::F16;
}

const char* tier_name(sonic::MemoryTierMode mode) {
    switch (mode) {
        case sonic::MemoryTierMode::GPU_ONLY: return "gpu_only";
        case sonic::MemoryTierMode::GPU_RAM: return "gpu_ram";
        case sonic::MemoryTierMode::GPU_NVME: return "gpu_nvme";
        case sonic::MemoryTierMode::GPU_RAM_NVME: return "gpu_ram_nvme";
        default: return "auto";
    }
}

const char* kv_dtype_name(sonic::KVCacheDType dt) {
    switch (dt) {
        case sonic::KVCacheDType::FP8_E4M3: return "fp8";
        case sonic::KVCacheDType::Q8_0: return "q8";
        case sonic::KVCacheDType::Q4_0: return "q4";
        case sonic::KVCacheDType::BF16: return "bf16";
        default: return "f16";
    }
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

struct SamplingHint {
    const char* family = "generic";
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    int recommended_ctx_k = 16;
};

SamplingHint recommended_sampling_hint(const std::string& arch_raw, const std::string& name_raw) {
    const std::string arch = to_lower_copy(arch_raw);
    const std::string name = to_lower_copy(name_raw);
    if (arch == "gemma4" || name.find("gemma-4") != std::string::npos || name.find("gemma4") != std::string::npos) {
        return {"gemma4", 1.0f, 0.95f, 64, 128};
    }
    if (arch.find("gpt-oss") != std::string::npos || name.find("gpt-oss") != std::string::npos) {
        return {"gpt-oss", 1.0f, 1.0f, 0, 64};
    }
    if ((arch.find("qwen3") != std::string::npos || name.find("qwen3") != std::string::npos) &&
        name.find("coder") != std::string::npos) {
        return {"qwen3-coder", 0.7f, 0.8f, 20, 64};
    }
    if (arch.find("qwen3") != std::string::npos || name.find("qwen3") != std::string::npos) {
        return {"qwen3", 0.7f, 0.8f, 20, 32};
    }
    if (arch.find("qwen2") != std::string::npos || name.find("qwen2.5") != std::string::npos) {
        return {"qwen2.5", 0.7f, 0.8f, 20, 32};
    }
    if ((arch.find("deepseek") != std::string::npos || name.find("deepseek") != std::string::npos) &&
        (name.find("-r1") != std::string::npos || name.find("_r1") != std::string::npos)) {
        return {"deepseek-r1", 0.6f, 0.95f, 40, 32};
    }
    if (arch.find("deepseek") != std::string::npos || name.find("deepseek") != std::string::npos) {
        return {"deepseek-v3", 0.3f, 0.95f, 40, 32};
    }
    if (name.find("devstral") != std::string::npos) {
        return {"devstral", 0.15f, 0.95f, 0, 64};
    }
    if (arch.find("mistral") != std::string::npos || name.find("mistral") != std::string::npos) {
        return {"mistral", 0.3f, 0.95f, 0, 32};
    }
    if (arch.find("phi") != std::string::npos || name.find("phi-4") != std::string::npos || name.find("phi4") != std::string::npos) {
        return {"phi4", 0.1f, 0.7f, 40, 16};
    }
    if (arch == "llama" || name.find("llama-3") != std::string::npos || name.find("llama3") != std::string::npos) {
        return {"llama3", 0.6f, 0.9f, 40, 32};
    }
    return {};
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

uint64_t estimate_kv_vram_bytes(const sonic::ModelConfig& cfg, int ctx_tokens, sonic::KVCacheDType dt) {
    constexpr uint64_t PAGE_TOKENS = 16;
    constexpr uint64_t PAGE_ALIGN = 4096;
    const uint64_t ctx = static_cast<uint64_t>(std::max(16, ctx_tokens));
    const int n_layers = std::max(1, cfg.n_layers);
    const int n_kv_heads = std::max(1, cfg.n_kv_heads);
    uint64_t total = 0;

    for (int il = 0; il < n_layers; ++il) {
        int src = il;
        if (il < static_cast<int>(cfg.kv_source.size()) && cfg.kv_source[il] >= 0) {
            src = cfg.kv_source[il];
        }
        if (src != il) continue;

        const bool is_swa = (il < static_cast<int>(cfg.is_swa.size())) && cfg.is_swa[il];
        const uint64_t head_dim = static_cast<uint64_t>(
            std::max(64, is_swa ? cfg.head_dim_swa : cfg.head_dim));

        uint64_t max_tok = align_up_u64(ctx, PAGE_TOKENS);
        if (is_swa && cfg.swa_window > 0 && static_cast<uint64_t>(cfg.swa_window) < ctx) {
            const uint64_t swa_extra = (ctx >= 32768) ? 1536u : 3584u;
            const uint64_t ring = align_up_u64(static_cast<uint64_t>(cfg.swa_window) + swa_extra, PAGE_TOKENS);
            max_tok = std::min(ctx, ring);
        }
        const uint64_t max_pages = (max_tok + PAGE_TOKENS - 1) / PAGE_TOKENS;
        const uint64_t head_row_bytes =
            (dt == sonic::KVCacheDType::Q4_0)
                ? (head_dim / 2)
                : ((dt == sonic::KVCacheDType::FP8_E4M3 || dt == sonic::KVCacheDType::Q8_0) ? head_dim : head_dim * 2);
        const uint64_t page_bytes = align_up_u64(PAGE_TOKENS * static_cast<uint64_t>(n_kv_heads) * head_row_bytes, PAGE_ALIGN);
        total += max_pages * page_bytes * 2;

        if (dt == sonic::KVCacheDType::FP8_E4M3 || dt == sonic::KVCacheDType::Q8_0 || dt == sonic::KVCacheDType::Q4_0) {
            const uint64_t sc_elems = PAGE_TOKENS * static_cast<uint64_t>(n_kv_heads) * std::max<uint64_t>(1, head_dim / 32);
            total += max_pages * sc_elems * sizeof(float) * 2;
        }
        total += max_pages * 8;
    }
    return total;
}

uint64_t estimate_lm_head_q4_savings(sonic::DType dt, uint64_t bytes) {
    switch (dt) {
        case sonic::DType::F32: return bytes * 85 / 100;
        case sonic::DType::F16:
        case sonic::DType::BF16: return bytes * 72 / 100;
        case sonic::DType::Q8_0:
        case sonic::DType::Q8_1:
        case sonic::DType::Q8_K: return bytes * 47 / 100;
        case sonic::DType::Q6_K: return bytes * 315 / 1000;
        case sonic::DType::Q5_K:
        case sonic::DType::Q5_0:
        case sonic::DType::Q5_1: return bytes * 18 / 100;
        default: return 0;
    }
}

void run_auto_tune(sonic::LoadOptions& opts,
                   bool tier_set,
                   bool kv_set,
                   bool ctx_set,
                   bool lm_head_q4_set,
                   bool default_use_mtp) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path mp(opts.model_path);
    if (!fs::exists(mp, ec)) {
        std::fprintf(stderr, "[sonic-autotune] Skipped: model path not found (%s)\n", opts.model_path.c_str());
        return;
    }

    const sonic::GpuMemoryInfo gi = sonic::query_gpu_memory_info(0);
    const int sm = gi.sm_major * 10 + gi.sm_minor;
#ifdef _WIN32
    constexpr uint64_t OS_RESERVE = 650ULL * 1024 * 1024;
#else
    constexpr uint64_t OS_RESERVE = 350ULL * 1024 * 1024;
#endif
    const uint64_t vram_total = gi.total_bytes;
    const uint64_t vram_basis = (gi.free_bytes > 0) ? gi.free_bytes : gi.total_bytes;
    const uint64_t usable_vram = (vram_basis > OS_RESERVE) ? (vram_basis - OS_RESERVE) : (vram_basis * 70 / 100);

    sonic::ModelConfig cfg;
    uint64_t total_tensor_bytes = 0;
    uint64_t sparse_ple_bytes = 0;
    uint64_t lm_head_bytes = 0;
    sonic::DType lm_head_dtype = sonic::DType::UNKNOWN;

    const bool is_gguf = fs::is_regular_file(mp, ec) && mp.extension() == ".gguf";
    if (is_gguf) {
        sonic::GGUFFile gguf;
        sonic::Status st = gguf.open(opts.model_path);
        if (!st) {
            std::fprintf(stderr, "[sonic-autotune] Failed to inspect GGUF: %s\n", st.message.c_str());
            return;
        }
        cfg = sonic::parse_config_from_gguf(gguf);
        for (const auto& t : gguf.tensors()) {
            total_tensor_bytes += t.nbytes;
            if (t.name == "per_layer_token_embd.weight") {
                sparse_ple_bytes += t.nbytes;
            } else if (t.name == "output.weight") {
                lm_head_bytes = t.nbytes;
                lm_head_dtype = t.dtype;
            } else if (t.name == "token_embd.weight" && lm_head_bytes == 0) {
                lm_head_bytes = t.nbytes;
                lm_head_dtype = t.dtype;
            }
        }
        gguf.close();
    } else {
        sonic::SafetensorsModel st_model;
        sonic::Status st = st_model.open(opts.model_path);
        if (!st) {
            std::fprintf(stderr, "[sonic-autotune] Failed to inspect Safetensors: %s\n", st.message.c_str());
            return;
        }
        cfg = sonic::parse_config_from_safetensors(st_model);
        fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
        if (fs::exists(dir, ec)) {
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (e.is_regular_file() && e.path().extension() == ".safetensors") {
                    total_tensor_bytes += e.file_size(ec);
                }
            }
        }
        st_model.close();
    }

    const uint64_t active_compute_bytes = (total_tensor_bytes > sparse_ple_bytes)
                                              ? (total_tensor_bytes - sparse_ple_bytes)
                                              : total_tensor_bytes;

    // Companion overhead estimation
    uint64_t mmproj_bytes = 0;
    uint64_t mtp_bytes = 0;
    const bool suppress_mm = (opts.mmproj_path == "NONE");
    const bool suppress_mtp = (opts.mtp_path == "NONE");
    fs::path comp_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
    if (!suppress_mm) {
        if (!opts.mmproj_path.empty() && opts.mmproj_path != "AUTO" && fs::exists(opts.mmproj_path, ec)) {
            mmproj_bytes = fs::file_size(opts.mmproj_path, ec) + 64ULL * 1024 * 1024;
        } else if (opts.auto_discover_companions && fs::exists(comp_dir, ec)) {
            for (const auto& e : fs::directory_iterator(comp_dir, ec)) {
                if (e.is_regular_file() && e.path().extension() == ".gguf" &&
                    e.path().filename().string().find("mmproj") != std::string::npos) {
                    mmproj_bytes = e.file_size(ec) + 64ULL * 1024 * 1024;
                    break;
                }
            }
        }
    }
    if (!suppress_mtp && default_use_mtp) {
        if (!opts.mtp_path.empty() && opts.mtp_path != "AUTO" && fs::exists(opts.mtp_path, ec)) {
            mtp_bytes = fs::file_size(opts.mtp_path, ec) + 48ULL * 1024 * 1024;
        } else if (opts.auto_discover_companions && fs::exists(comp_dir, ec)) {
            for (const auto& e : fs::directory_iterator(comp_dir, ec)) {
                if (e.is_regular_file() && e.path().extension() == ".gguf" &&
                    e.path().filename().string().find("mtp") != std::string::npos) {
                    mtp_bytes = e.file_size(ec) + 48ULL * 1024 * 1024;
                    break;
                }
            }
        }
    }

    const uint64_t scratch_bytes = 320ULL * 1024 * 1024;
    const uint64_t overhead_bytes = scratch_bytes + mmproj_bytes + mtp_bytes;
    const uint64_t lm_q4_savings = estimate_lm_head_q4_savings(lm_head_dtype, lm_head_bytes);
    const SamplingHint sh = recommended_sampling_hint(cfg.arch_name, cfg.model_name);

    const int model_max_ctx = std::max(2048, cfg.max_context);
    const int target_ctx = ctx_set ? std::min(opts.max_context, model_max_ctx)
                                   : std::min(sh.recommended_ctx_k * 1024, model_max_ctx);

    std::vector<int> ctx_cands;
    ctx_cands.push_back(target_ctx);
    if (!ctx_set) {
        for (int step : {131072, 65536, 32768, 16384, 8192, 4096, 2048}) {
            if (step < target_ctx && step <= model_max_ctx) ctx_cands.push_back(step);
        }
    }

    int best_ctx = ctx_cands.back();
    sonic::KVCacheDType best_kv = kv_set ? opts.kv_dtype : sonic::KVCacheDType::Q4_0;
    bool best_lm_q4 = lm_head_q4_set ? opts.lm_head_q4 : false;
    bool all_compute_fits = false;
    bool all_weights_fit = false;

    for (int c : ctx_cands) {
        const uint64_t kv_f16 = estimate_kv_vram_bytes(cfg, c, sonic::KVCacheDType::F16);
        const uint64_t kv_fp8 = estimate_kv_vram_bytes(cfg, c, sonic::KVCacheDType::FP8_E4M3);
        const uint64_t kv_q8 = estimate_kv_vram_bytes(cfg, c, sonic::KVCacheDType::Q8_0);
        const uint64_t kv_q4 = estimate_kv_vram_bytes(cfg, c, sonic::KVCacheDType::Q4_0);
        const uint64_t base_vram = active_compute_bytes + overhead_bytes;

        const bool fits_no_q4 = (base_vram + kv_q4 <= usable_vram);
        const bool fits_with_q4 = (base_vram > lm_q4_savings ? base_vram - lm_q4_savings : 0) + kv_q4 <= usable_vram;
        if (!fits_no_q4 && !fits_with_q4) continue;

        all_compute_fits = true;
        best_ctx = c;
        const uint64_t kv_budget = (usable_vram > base_vram ? usable_vram - base_vram : 0) +
                                   (fits_no_q4 ? 0ULL : lm_q4_savings);

        if (!kv_set) {
            if (c >= 65536 && (vram_total <= 12ULL * 1024 * 1024 * 1024 || kv_fp8 > kv_budget)) {
                best_kv = sonic::KVCacheDType::Q4_0;
            } else if (c >= 16384) {
                if (sm >= 89 && kv_fp8 <= kv_budget) best_kv = sonic::KVCacheDType::FP8_E4M3;
                else if (kv_q8 <= kv_budget) best_kv = sonic::KVCacheDType::Q8_0;
                else best_kv = sonic::KVCacheDType::Q4_0;
            } else {
                if (kv_f16 <= kv_budget && (kv_budget - kv_f16) >= 512ULL * 1024 * 1024) {
                    best_kv = sonic::KVCacheDType::F16;
                } else if (sm >= 89 && kv_fp8 <= kv_budget) {
                    best_kv = sonic::KVCacheDType::FP8_E4M3;
                } else if (kv_q8 <= kv_budget) {
                    best_kv = sonic::KVCacheDType::Q8_0;
                } else {
                    best_kv = sonic::KVCacheDType::Q4_0;
                }
            }
        }

        const uint64_t kv_chosen = estimate_kv_vram_bytes(cfg, c, best_kv);
        if (!lm_head_q4_set && lm_q4_savings >= 64ULL * 1024 * 1024) {
            const uint64_t used_no_q4 = base_vram + kv_chosen;
            best_lm_q4 = (used_no_q4 > usable_vram) || ((usable_vram - used_no_q4) < 512ULL * 1024 * 1024);
        }
        const uint64_t eff_full =
            (total_tensor_bytes + overhead_bytes - (best_lm_q4 ? lm_q4_savings : 0)) + kv_chosen;
        const bool prefer_ple_ram_offload =
            (sparse_ple_bytes >= 512ULL * 1024 * 1024) &&
            (vram_total <= 12ULL * 1024 * 1024 * 1024 ||
             eff_full > usable_vram ||
             (usable_vram - eff_full) < 2ULL * 1024 * 1024 * 1024);
        all_weights_fit = (eff_full <= usable_vram) && !prefer_ple_ram_offload;
        break;
    }

    sonic::MemoryTierMode best_tier = opts.tier_mode;
    if (!tier_set) {
        if (all_weights_fit) {
            best_tier = sonic::MemoryTierMode::GPU_ONLY;
        } else if (all_compute_fits || total_tensor_bytes <= usable_vram + 20ULL * 1024 * 1024 * 1024) {
            best_tier = sonic::MemoryTierMode::GPU_RAM;
        } else {
            best_tier = sonic::MemoryTierMode::GPU_RAM_NVME;
        }
    }

    if (!tier_set) opts.tier_mode = best_tier;
    if (!kv_set) opts.kv_dtype = best_kv;
    if (!ctx_set) opts.max_context = best_ctx;
    if (!lm_head_q4_set) opts.lm_head_q4 = best_lm_q4;

    const uint64_t final_kv = estimate_kv_vram_bytes(cfg, opts.max_context, opts.kv_dtype);
    std::fprintf(
        stderr,
        "[sonic-autotune] GPU=%s (sm_%d, free=%.0f/%.0f MiB) | arch=%s layers=%d | weights=%.0f MiB (compute=%.0f, ple=%.0f) | "
        "tier=%s kv=%s (%.0f MiB) ctx=%d lm_head_q4=%d | sampling(%s): temp=%.2f top_p=%.2f top_k=%d thinking=off\n",
        gi.device_name.empty() ? "CUDA" : gi.device_name.c_str(),
        sm,
        gi.free_bytes / (1024.0 * 1024.0),
        gi.total_bytes / (1024.0 * 1024.0),
        cfg.arch_name.c_str(),
        cfg.n_layers,
        total_tensor_bytes / (1024.0 * 1024.0),
        active_compute_bytes / (1024.0 * 1024.0),
        sparse_ple_bytes / (1024.0 * 1024.0),
        tier_name(opts.tier_mode),
        kv_dtype_name(opts.kv_dtype),
        final_kv / (1024.0 * 1024.0),
        opts.max_context,
        opts.lm_head_q4 ? 1 : 0,
        sh.family,
        static_cast<double>(sh.temperature),
        static_cast<double>(sh.top_p),
        sh.top_k);
}

} // namespace

int main(int argc, char** argv) {
    sonic::LoadOptions opts;
    opts.auto_discover_companions = true;
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string pipe_name;
    bool do_warmup = true;
    bool auto_tune = false;
    bool tier_set = false;
    bool kv_set = false;
    bool ctx_set = false;
    bool lm_head_q4_set = false;
    bool default_use_mtp = true;
    bool default_use_spec_tree = true;
    bool default_use_spec_hybrid = true;
    bool default_enable_thinking = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") opts.model_path = next();
        else if (a == "--mmproj") opts.mmproj_path = next();
        else if (a == "--no-mmproj") opts.mmproj_path = "NONE";
        else if (a == "--mtp") opts.mtp_path = next();
        else if (a == "--no-mtp") opts.mtp_path = "NONE";
        else if (a == "--host") host = next();
        else if (a == "--port") port = static_cast<uint16_t>(std::stoi(next()));
        else if (a == "--pipe") pipe_name = next();
        else if (a == "--tier") { opts.tier_mode = parse_tier(next()); tier_set = true; }
        else if (a == "--kv-dtype") { opts.kv_dtype = parse_kv_dtype(next()); kv_set = true; }
        else if (a == "--lm-head-q4") { opts.lm_head_q4 = true; lm_head_q4_set = true; }
        else if (a == "--ctx") { opts.max_context = std::stoi(next()); ctx_set = true; }
        else if (a == "--auto-tune") auto_tune = true;
        else if (a == "--warmup") do_warmup = true;
        else if (a == "--no-warmup") do_warmup = false;
        else if (a == "--no-spec") {
            default_use_mtp = false;
            default_use_spec_tree = false;
            default_use_spec_hybrid = false;
        }
        else if (a == "--no-spec-tree") default_use_spec_tree = false;
        else if (a == "--no-spec-hybrid") default_use_spec_hybrid = false;
        else if (a == "--thinking" || a == "--think") default_enable_thinking = true;
        else if (a == "--no-thinking") default_enable_thinking = false;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: sonic-server [--model path] [--mmproj path|--no-mmproj] [--mtp path|--no-mtp] "
                        "[--host 127.0.0.1] [--port 11435] [--tier auto|gpu_only|gpu_ram|gpu_nvme|gpu_ram_nvme] "
                        "[--kv-dtype f16|fp8|q8|q4] [--ctx 4096] [--lm-head-q4] [--auto-tune] "
                        "[--warmup|--no-warmup] [--no-spec] [--no-spec-tree] [--no-spec-hybrid] "
                        "[--no-thinking|--thinking]\n");
            return 0;
        }
    }

    sonic::set_http_spec_defaults(default_use_mtp, default_use_spec_tree, default_use_spec_hybrid);
    sonic::set_http_thinking_default(default_enable_thinking);

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    sonic::SonicEngine engine;
    if (!opts.model_path.empty()) {
        if (auto_tune) {
            run_auto_tune(opts, tier_set, kv_set, ctx_set, lm_head_q4_set, default_use_mtp);
        }
        std::fprintf(stderr, "[sonic-server] Loading model: %s\n", opts.model_path.c_str());
        sonic::Status st = engine.load(opts);
        if (!st) {
            std::fprintf(stderr, "[sonic-server] Load failed: %s\n", st.message.c_str());
            return 1;
        }
        auto t = engine.telemetry();
        std::fprintf(stderr, "[sonic-server] Loaded %s | VRAM: %.0f/%.0f MiB | RAM cache: %.0f MiB | mmproj=%d mtp=%d\n",
                     engine.model_config().model_name.c_str(),
                     t.vram_used_bytes / (1024.0 * 1024.0),
                     t.vram_total_bytes / (1024.0 * 1024.0),
                     t.ram_cache_bytes / (1024.0 * 1024.0),
                     t.mmproj_loaded ? 1 : 0, t.mtp_loaded ? 1 : 0);

        if (do_warmup) {
            const auto wt0 = std::chrono::steady_clock::now();
            sonic::GenerateRequest wreq;
            wreq.prompt = "Hi";
            wreq.max_tokens = 2;
            wreq.sampling.temperature = 0.0f;
            wreq.use_mtp = false;
            wreq.reuse_prefix_kv = false;
            sonic::GenerateResult wres;
            (void)engine.generate(wreq, wres);

            if (t.mtp_loaded && default_use_mtp) {
                wreq.use_mtp = true;
                wreq.use_spec_tree = default_use_spec_tree;
                wreq.use_spec_hybrid = default_use_spec_hybrid;
                (void)engine.generate(wreq, wres);
            }
            engine.kv_cache().clear();
            const double wms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wt0).count();
            const auto wt = engine.telemetry();
            std::fprintf(stderr,
                         "[sonic-server] Warmup done in %.1f ms (cuda_graphs=%u | default spec: mtp=%d tree=%d hybrid=%d)\n",
                         wms, wt.cuda_graph_hits,
                         (t.mtp_loaded && default_use_mtp) ? 1 : 0,
                         (t.mtp_loaded && default_use_mtp && default_use_spec_tree) ? 1 : 0,
                         (t.mtp_loaded && default_use_mtp && default_use_spec_hybrid) ? 1 : 0);
        }
    }

    sonic::IpcServer ipc(engine);
    sonic::Status ist = ipc.start(pipe_name);
    if (!ist) {
        std::fprintf(stderr, "[sonic-server] IPC start warning: %s\n", ist.message.c_str());
    }

    sonic::HttpServer http(engine);
    sonic::Status hst = http.start(host, port);
    if (!hst) {
        std::fprintf(stderr, "[sonic-server] HTTP start failed: %s\n", hst.message.c_str());
        return 2;
    }

    std::fprintf(stderr, "[sonic-server] Listening on http://%s:%u (OpenAI/Anthropic/Sonic APIs + Binary IPC)\n",
                 host.c_str(), static_cast<unsigned>(port));

    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    http.stop();
    ipc.stop();
    engine.unload();
    return 0;
}
