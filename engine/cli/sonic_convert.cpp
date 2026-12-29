#include "sonic/engine.h"
#include "sonic/sonic_format.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::printf(
        "Sonic Native CUDA Matrix (.sonic / SNCM v1) Model Converter & Minitron FFN Calibrator\n"
        "\n"
        "Usage:\n"
        "  %s <input.gguf> <output.sonic> [--profile lossless|balanced|turbo|muse-q2|muse-hyper|muse-vq8|muse-iq] [options]\n"
        "  %s --input <in.gguf> --output <out.sonic> [--profile muse-iq] [--imatrix imat.snim] [--ffn-mid-width 16384] [--ffn-keep-edges 6]\n"
        "  %s --calibrate-ffn <model.sonic> <out_imp.bin> [--rollout-cache <rc.bin>] [--corpus <dir|file>] [--seqs 128] [--seq-len 128] [--lora <path>] [--vram-budget-mib <M>]\n"
        "  %s --calibrate-imatrix <model.gguf|model.sonic> <out.snim> [--rollout-cache <rc.bin>] [--corpus <dir|file>] [--seqs 128] [--seq-len 128] [--lora <path>] [--vram-budget-mib <M>]\n"
        "  %s --inspect <model.sonic> [--verify]\n"
        "\n"
        "Profiles:\n"
        "  lossless    Pre-packed sm_89 SuperTileQ4K/Q6K + optional SONIC_Q4_G32 LM head (zero quality loss)\n"
        "  balanced    Attention/Norms/Edge-layers SuperTileQ4K, middle FFN SONIC_Q3_G64 (3.50 bpw), Q4_G32 LM head [default]\n"
        "  turbo       All FFN + PLE gates/projs SONIC_Q3_G64 (3.50 bpw) + Q4_G32 LM head (max M=1 RTX 4060 tok/s)\n"
        "  muse-q2     All-row-major sm_89 INT8 TC SONIC_Q2_LM128 + SONIC_TQ1_256 + Q4 KV + Q3_G64 Hot-32K LM (<= 5,600 MiB VRAM)\n"
        "  muse-hyper  Sensitivity-guided SONIC_Q2_LM64 + SONIC_TQ1_256 + Neuron-Major ffn_down + Q3_G64 Hot-32K LM (<= 5,580 MiB VRAM)\n"
        "  muse-vq8    Per-tensor ELBG+ALS 8D INT8 VQ (SONIC_VQ8_256/128) + lossless RAW_IQ1_S/M + HQ-ALS Q4_G32 KV + Coding-Aware Hot-56K HQ-ALS Q3_G64 LM + WHT-64 pair fusion (<= 6,260 MiB VRAM)\n"
        "  muse-iq     Imatrix-weighted VQ8_256 + causal-leverage SONIC_VQ4_300 (3.036 bpw) on 3b attn_output & L26..51 ffn_down/up/gate + Q4_G32 super-weights + lossless RAW_IQ1_S/M\n"
        "\n"
        "Minitron FFN Compaction & Wave-13.5 MUSE_IQ Options:\n"
        "  --ffn-mid-width <W>     Compact middle FFN layers (or lower half if --ffn-upper-width set) to W neurons (multiple of 256, < n_ff; 0 = dense)\n"
        "  --ffn-upper-width <W2>  Override compacted FFN width for upper half il >= n_layers/2 (-1 = inherit --ffn-mid-width; 0 = 100%% dense upper half; >0 = W2)\n"
        "  --ffn-keep-edges <E>    Keep first E and last E layers 100%% dense (default: 6)\n"
        "  --ffn-importance <bin>  Optional SNFI activation RMS importance file from --calibrate-ffn\n"
        "  --imatrix <snim>        SNIM activation Hessian diagonal file for damped median-clamped VQ8_256 & VQ4_300\n"
        "  --hot-lm-rows <N>       Override Hot-LM head row count (default: 57344 for muse-vq8/iq, 32768 for muse-q2/hyper; multiple of 256 in [4096, n_vocab])\n"
        "  --vq4-budget-mib <M>    Optional active VRAM ceiling (MiB) for MUSE_IQ SONIC_VQ4_300 tier promotions (0 = default tiers)\n"
        "  --vq4-l26-up-gate       Also promote L26..L51 3b/4b ffn_up & ffn_gate tensors to SONIC_VQ4_300\n"
        "  --no-vq4-super-q4       Quantize Q4_K / IQ4_XS super-weights to SONIC_VQ4_300 instead of SONIC_Q4_G32\n"
        "  --vram-budget-mib <M>   Optional GPU VRAM cap (MiB) for --calibrate-imatrix / --calibrate-ffn (auto: 4400 MiB for >6 GiB raw .gguf)\n",
        argv0, argv0, argv0, argv0, argv0);
}

double bytes_to_mib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

struct FormatBreakdown {
    uint64_t active_bytes = 0;
    uint64_t sparse_bytes = 0;
    uint64_t opt_lm_bytes = 0;
    uint64_t hot_lm_bytes = 0;
    uint64_t hot_lm_rows  = 0;

    size_t c_q4k       = 0; uint64_t vram_q4k       = 0;
    size_t c_q6k       = 0; uint64_t vram_q6k       = 0;
    size_t c_q4g32     = 0; uint64_t vram_q4g32     = 0;
    size_t c_q3g64     = 0; uint64_t vram_q3g64     = 0;
    size_t c_q2_lm64   = 0; uint64_t vram_q2_lm64   = 0;
    size_t c_q2_lm128  = 0; uint64_t vram_q2_lm128  = 0;
    size_t c_tq1_256   = 0; uint64_t vram_tq1_256   = 0;
    size_t c_q2_lm64_nm  = 0; uint64_t vram_q2_lm64_nm  = 0;
    size_t c_tq1_256_nm  = 0; uint64_t vram_tq1_256_nm  = 0;
    size_t c_vq8_256     = 0; uint64_t vram_vq8_256     = 0;
    size_t c_vq8_128     = 0; uint64_t vram_vq8_128     = 0;
    size_t c_vq4_300     = 0; uint64_t vram_vq4_300     = 0;
    size_t c_raw_iq      = 0; uint64_t vram_raw_iq      = 0;
    size_t c_raw         = 0; uint64_t vram_raw         = 0;

    size_t c_hadamard64   = 0;
    size_t c_neuron_major = 0;
    size_t c_hot_lm       = 0;

    size_t qg_vq8_pairs   = 0;
    size_t qg_vq8_fused   = 0;
    size_t kv_q4_pairs    = 0;
    size_t kv_q4_fused    = 0;
    size_t ffn_q8_pairs   = 0;
    size_t ffn_q8_fused   = 0;

    size_t   compacted_ffn_layers = 0;
    size_t   ffn_keep_idx_count   = 0;
    uint64_t min_compacted_ffn_w  = 0;
    uint64_t max_compacted_ffn_w  = 0;

    bool has_hypernova_formats() const {
        return (c_q2_lm64 + c_q2_lm128 + c_tq1_256 + c_q2_lm64_nm + c_tq1_256_nm +
                c_vq8_256 + c_vq8_128 + c_vq4_300 + c_raw_iq) > 0;
    }
};

FormatBreakdown compute_format_breakdown(const sonic::SonicFormatFile& sf) {
    FormatBreakdown fb{};
    auto is_vq8_rm = [](const sonic::SonicTensorDesc* td) {
        if (!td) return false;
        const auto f = td->weight_format();
        return (f == sonic::SonicWeightFormat::SONIC_VQ8_256 ||
                f == sonic::SonicWeightFormat::SONIC_VQ8_128) &&
               ((td->flags & sonic::SONIC_TENSOR_FLAG_NEURON_MAJOR) == 0);
    };
    auto is_q8_in = [](const sonic::SonicTensorDesc* td) {
        if (!td) return false;
        switch (td->weight_format()) {
            case sonic::SonicWeightFormat::SONIC_Q4_G32:
            case sonic::SonicWeightFormat::SONIC_Q3_G64:
            case sonic::SonicWeightFormat::SONIC_Q2_LM64:
            case sonic::SonicWeightFormat::SONIC_Q2_LM128:
            case sonic::SonicWeightFormat::SONIC_TQ1_256:
            case sonic::SonicWeightFormat::SONIC_VQ8_256:
            case sonic::SonicWeightFormat::SONIC_VQ8_128:
            case sonic::SonicWeightFormat::SONIC_VQ4_300:
                return (td->flags & sonic::SONIC_TENSOR_FLAG_NEURON_MAJOR) == 0;
            default:
                return false;
        }
    };
    auto has_wht = [](const sonic::SonicTensorDesc* td) {
        return td && ((td->flags & sonic::SONIC_TENSOR_FLAG_HADAMARD_64) != 0);
    };

    const int n_layers = sf.model_config().n_layers;
    const uint64_t cfg_n_ff = static_cast<uint64_t>(std::max(0, sf.model_config().n_ff));
    for (int il = 0; il < n_layers; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const auto* wq = sf.find_tensor(pfx + "attn_q.weight");
        const auto* wg = sf.find_tensor(pfx + "attn_gate.weight");
        const auto* wk = sf.find_tensor(pfx + "attn_k.weight");
        const auto* wv = sf.find_tensor(pfx + "attn_v.weight");
        const auto* fg = sf.find_tensor(pfx + "ffn_gate.weight");
        const auto* fu = sf.find_tensor(pfx + "ffn_up.weight");
        const auto* fd = sf.find_tensor(pfx + "ffn_down.weight");
        const auto* ki = sf.find_tensor(pfx + "ffn_keep_idx");
        if (ki) ++fb.ffn_keep_idx_count;
        if (fg && fu && fd && cfg_n_ff > 0 && fg->dims[1] > 0 && fg->dims[1] < cfg_n_ff) {
            ++fb.compacted_ffn_layers;
            const uint64_t w = fg->dims[1];
            if (fb.min_compacted_ffn_w == 0 || w < fb.min_compacted_ffn_w) fb.min_compacted_ffn_w = w;
            if (w > fb.max_compacted_ffn_w) fb.max_compacted_ffn_w = w;
        }
        if (is_vq8_rm(wq) && is_vq8_rm(wg)) {
            ++fb.qg_vq8_pairs;
            if (has_wht(wq) == has_wht(wg)) ++fb.qg_vq8_fused;
        }
        if (wk && wv &&
            wk->weight_format() == sonic::SonicWeightFormat::SONIC_Q4_G32 &&
            wv->weight_format() == sonic::SonicWeightFormat::SONIC_Q4_G32) {
            ++fb.kv_q4_pairs;
            if (!has_wht(wk) && !has_wht(wv)) ++fb.kv_q4_fused;
        }
        if (is_q8_in(fg) && is_q8_in(fu)) {
            ++fb.ffn_q8_pairs;
            if (has_wht(fg) == has_wht(fu)) ++fb.ffn_q8_fused;
        }
    }
    for (const auto& td : sf.tensors()) {
        const bool is_sparse = td.is_sparse_offload();
        const bool is_opt_lm = td.is_optional_lm_head();
        const bool is_active = !is_sparse && !is_opt_lm;
        const uint64_t nb = td.data_nbytes;

        if (is_sparse) fb.sparse_bytes += nb;
        else if (is_opt_lm) fb.opt_lm_bytes += nb;
        else fb.active_bytes += nb;

        if ((td.flags & sonic::SONIC_TENSOR_FLAG_HADAMARD_64) != 0) ++fb.c_hadamard64;
        if ((td.flags & sonic::SONIC_TENSOR_FLAG_NEURON_MAJOR) != 0) ++fb.c_neuron_major;
        if ((td.flags & sonic::SONIC_TENSOR_FLAG_HOT_LM_HEAD) != 0) {
            ++fb.c_hot_lm;
            fb.hot_lm_bytes += nb;
            if (td.ndims == 1 && td.dims[0] > fb.hot_lm_rows) {
                fb.hot_lm_rows = td.dims[0];
            }
        }

        switch (td.weight_format()) {
            case sonic::SonicWeightFormat::SUPERTILE_Q4K:
                ++fb.c_q4k;
                if (is_active) fb.vram_q4k += nb;
                break;
            case sonic::SonicWeightFormat::SUPERTILE_Q6K:
                ++fb.c_q6k;
                if (is_active) fb.vram_q6k += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_Q4_G32:
                ++fb.c_q4g32;
                if (is_active) fb.vram_q4g32 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_Q3_G64:
                ++fb.c_q3g64;
                if (is_active) fb.vram_q3g64 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_Q2_LM64:
                ++fb.c_q2_lm64;
                if (is_active) fb.vram_q2_lm64 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_Q2_LM128:
                ++fb.c_q2_lm128;
                if (is_active) fb.vram_q2_lm128 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_TQ1_256:
                ++fb.c_tq1_256;
                if (is_active) fb.vram_tq1_256 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_Q2_LM64_NM:
                ++fb.c_q2_lm64_nm;
                if (is_active) fb.vram_q2_lm64_nm += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_TQ1_256_NM:
                ++fb.c_tq1_256_nm;
                if (is_active) fb.vram_tq1_256_nm += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_VQ8_256:
                ++fb.c_vq8_256;
                if (is_active) fb.vram_vq8_256 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_VQ8_128:
                ++fb.c_vq8_128;
                if (is_active) fb.vram_vq8_128 += nb;
                break;
            case sonic::SonicWeightFormat::SONIC_VQ4_300:
                ++fb.c_vq4_300;
                if (is_active) fb.vram_vq4_300 += nb;
                break;
            case sonic::SonicWeightFormat::RAW_IQ1_S:
            case sonic::SonicWeightFormat::RAW_IQ1_M:
            case sonic::SonicWeightFormat::RAW_IQ2_XXS:
                ++fb.c_raw_iq;
                if (is_active) fb.vram_raw_iq += nb;
                break;
            default:
                ++fb.c_raw;
                if (is_active) fb.vram_raw += nb;
                break;
        }
    }
    return fb;
}

void print_hypernova_vram_breakdown(const FormatBreakdown& fb, const char* indent) {
    auto print_entry = [&](const char* label, size_t cnt, uint64_t vram_b) {
        if (cnt > 0) {
            std::printf("%s%-18s %4zu tensors  (%7.2f MiB active VRAM)\n",
                        indent, label, cnt, bytes_to_mib(vram_b));
        }
    };
    print_entry("SONIC_VQ4_300:",    fb.c_vq4_300,    fb.vram_vq4_300);
    print_entry("SONIC_VQ8_128:",    fb.c_vq8_128,    fb.vram_vq8_128);
    print_entry("SONIC_VQ8_256:",    fb.c_vq8_256,    fb.vram_vq8_256);
    print_entry("RAW_IQ (lossless):",fb.c_raw_iq,     fb.vram_raw_iq);
    print_entry("SONIC_Q2_LM64:",    fb.c_q2_lm64,    fb.vram_q2_lm64);
    print_entry("SONIC_Q2_LM128:",   fb.c_q2_lm128,   fb.vram_q2_lm128);
    print_entry("SONIC_TQ1_256:",    fb.c_tq1_256,    fb.vram_tq1_256);
    print_entry("SONIC_Q2_LM64_NM:", fb.c_q2_lm64_nm, fb.vram_q2_lm64_nm);
    print_entry("SONIC_TQ1_256_NM:", fb.c_tq1_256_nm, fb.vram_tq1_256_nm);
    print_entry("SONIC_Q4_G32:",     fb.c_q4g32,      fb.vram_q4g32);
    print_entry("SONIC_Q3_G64:",     fb.c_q3g64,      fb.vram_q3g64);
    print_entry("SUPERTILE_Q4K:",    fb.c_q4k,        fb.vram_q4k);
    print_entry("SUPERTILE_Q6K:",    fb.c_q6k,        fb.vram_q6k);
    print_entry("RAW:",              fb.c_raw,        fb.vram_raw);
}

int run_inspect(const std::string& path, bool verify_all) {
    sonic::SonicFormatFile sf;
    sonic::Status st = sf.open(path, true);
    if (!st) {
        std::fprintf(stderr, "Error opening %s: %s\n", path.c_str(), st.message.c_str());
        return 1;
    }

    const auto& hdr = sf.header();
    const auto& cfg = sf.model_config();

    std::printf("=== .sonic (SNCM v%u) Model Inspection ===\n", hdr.version);
    std::printf("File:          %s (%.2f MiB)\n", path.c_str(), bytes_to_mib(sf.file_size()));
    std::printf("Model Name:    %s\n", hdr.model_name);
    std::printf("Architecture:  %s (layers=%d, embd=%d, ff=%d, heads=%d/%d, vocab=%d, ctx=%d)\n",
                cfg.arch_name.c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
                cfg.n_heads, cfg.n_kv_heads, cfg.n_vocab, cfg.max_context);
    std::printf("Profile:       %s (target sm_%u, source=%s)\n",
                sonic::sonic_profile_name(sf.profile()), hdr.target_sm, hdr.source_format);
    std::printf("Metadata SHA:  %s (VERIFIED)\n", sonic::sonic_sha256_hex(hdr.metadata_sha256).c_str());
    std::printf("Tokenizer:     %s (%.2f MiB)\n",
                sf.has_tokenizer() ? "EMBEDDED" : "NONE", bytes_to_mib(hdr.tokenizer_size));

    const FormatBreakdown fb = compute_format_breakdown(sf);
    const double rtx4060_roofline = (fb.active_bytes > 0)
        ? (272.0e9 / static_cast<double>(fb.active_bytes))
        : 0.0;

    if (fb.has_hypernova_formats()) {
        std::printf("Tensors:       %zu total (VQ4_300=%zu, VQ8_128=%zu, VQ8_256=%zu, RAW_IQ=%zu, Q2_LM64=%zu, Q2_LM128=%zu, TQ1_256=%zu, Q2_LM64_NM=%zu, TQ1_256_NM=%zu, Q4_G32=%zu, Q3_G64=%zu, Raw=%zu)\n",
                    sf.tensors().size(), fb.c_vq4_300, fb.c_vq8_128, fb.c_vq8_256, fb.c_raw_iq,
                    fb.c_q2_lm64, fb.c_q2_lm128, fb.c_tq1_256,
                    fb.c_q2_lm64_nm, fb.c_tq1_256_nm, fb.c_q4g32, fb.c_q3g64, fb.c_raw);
        std::printf("Transform Flags: WHT-64=%zu | Neuron-Major=%zu | Hot-LM=%zu\n",
                    fb.c_hadamard64, fb.c_neuron_major, fb.c_hot_lm);
        if (fb.qg_vq8_pairs > 0 || fb.kv_q4_pairs > 0 || fb.ffn_q8_pairs > 0) {
            std::printf("Kernel Fusion:   Dual-VQ8 Q/Gate=%zu/%zu | Dual-Q4 K/V=%zu/%zu | Fused FFN Gate/Up=%zu/%zu\n",
                        fb.qg_vq8_fused, fb.qg_vq8_pairs,
                        fb.kv_q4_fused,  fb.kv_q4_pairs,
                        fb.ffn_q8_fused, fb.ffn_q8_pairs);
        }
        if (fb.compacted_ffn_layers > 0) {
            if (fb.min_compacted_ffn_w == fb.max_compacted_ffn_w) {
                std::printf("FFN Compaction:  %zu/%d middle layers compacted (W=%llu vs dense %d, %zu sparse ffn_keep_idx, 0 MiB VRAM)\n",
                            fb.compacted_ffn_layers, cfg.n_layers,
                            static_cast<unsigned long long>(fb.min_compacted_ffn_w), cfg.n_ff,
                            fb.ffn_keep_idx_count);
            } else {
                std::printf("FFN Compaction:  %zu/%d middle layers compacted (W=%llu..%llu vs dense %d, %zu sparse ffn_keep_idx, 0 MiB VRAM)\n",
                            fb.compacted_ffn_layers, cfg.n_layers,
                            static_cast<unsigned long long>(fb.min_compacted_ffn_w),
                            static_cast<unsigned long long>(fb.max_compacted_ffn_w), cfg.n_ff,
                            fb.ffn_keep_idx_count);
            }
        }
        std::printf("Format Breakdown:\n");
        print_hypernova_vram_breakdown(fb, "  ");
    } else {
        std::printf("Tensors:       %zu total (SuperTileQ4K=%zu, SuperTileQ6K=%zu, SONIC_Q4_G32=%zu, SONIC_Q3_G64=%zu, Raw=%zu)\n",
                    sf.tensors().size(), fb.c_q4k, fb.c_q6k, fb.c_q4g32, fb.c_q3g64, fb.c_raw);
    }

    std::printf("Active Compute: %.2f MiB (%.3f GiB VRAM; RTX 4060 272 GB/s M=1 roofline: ~%.1f tok/s)\n",
                bytes_to_mib(fb.active_bytes), bytes_to_mib(fb.active_bytes) / 1024.0, rtx4060_roofline);
    if (fb.hot_lm_bytes > 0) {
        const unsigned long long hot_k = static_cast<unsigned long long>((fb.hot_lm_rows > 0 ? fb.hot_lm_rows : 32768u) / 1024u);
        std::printf("Hot-%lluK LM:    %.2f MiB (%llu rows, included in active VRAM; cold full LM head offloaded)\n",
                    hot_k, bytes_to_mib(fb.hot_lm_bytes), static_cast<unsigned long long>(fb.hot_lm_rows));
    }
    if (fb.sparse_bytes > 0) {
        std::printf("Sparse Offload: %.2f MiB (4 KiB page-aligned for RAM/NVMe streaming, 0 MiB VRAM)\n",
                    bytes_to_mib(fb.sparse_bytes));
    }
    if (fb.opt_lm_bytes > 0) {
        std::printf("Optional Q4 LM: %.2f MiB\n", bytes_to_mib(fb.opt_lm_bytes));
    }

    if (verify_all) {
        std::printf("Verifying all tensor CRC32 checksums...\n");
        st = sf.verify_all_tensors();
        if (!st) {
            std::fprintf(stderr, "FAILED: %s\n", st.message.c_str());
            return 2;
        }
        if (sf.has_tokenizer()) {
            sonic::Tokenizer tok;
            st = sf.load_tokenizer(tok);
            if (!st) {
                std::fprintf(stderr, "Tokenizer verification FAILED: %s\n", st.message.c_str());
                return 3;
            }
            std::printf("Tokenizer OK:  %zu tokens loaded (bos=%d, eos=%d)\n",
                        tok.vocab_size(), tok.bos_id(), tok.eos_id());
        }
        std::printf("ALL CHECKSUMS VERIFIED OK.\n");
    }

    return 0;
}

// ============================================================================
// Wave-12 Minitron FFN SwiGLU Importance Calibration (--calibrate-ffn)
// ============================================================================
std::string cal_lower_ext(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext;
}

bool cal_supported_ext(const std::filesystem::path& p) {
    const std::string ext = cal_lower_ext(p);
    return ext == ".py" || ext == ".rs" || ext == ".cpp" || ext == ".cu" ||
           ext == ".h" || ext == ".hpp" || ext == ".c" || ext == ".ts" ||
           ext == ".js" || ext == ".go" || ext == ".md" || ext == ".txt" || ext == ".json";
}

int cal_ext_family(const std::filesystem::path& p) {
    const std::string ext = cal_lower_ext(p);
    if (ext == ".py") return 0;
    if (ext == ".rs") return 1;
    if (ext == ".cpp" || ext == ".cu" || ext == ".h" || ext == ".hpp" || ext == ".c") return 2;
    if (ext == ".md" || ext == ".txt") return 3;
    return 4;
}

bool cal_ignored_dir(const std::string& name) {
    return name == ".git" || name == ".worktrees" || name == "build" ||
           name == "target" || name == "node_modules" || name == "__pycache__" ||
           name == ".cache";
}

void cal_collect_corpus_files(const std::string& input_path, std::vector<std::filesystem::path>& out_files) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(input_path);
    if (!fs::exists(p, ec)) {
        std::fprintf(stderr, "[Calibrate-FFN] Warning: corpus path does not exist: %s\n", input_path.c_str());
        return;
    }
    if (fs::is_regular_file(p, ec)) {
        out_files.push_back(p);
        return;
    }
    if (!fs::is_directory(p, ec)) return;

    fs::recursive_directory_iterator it(p, fs::directory_options::skip_permission_denied, ec);
    fs::recursive_directory_iterator end;
    while (!ec && it != end) {
        const fs::directory_entry& entry = *it;
        if (entry.is_directory(ec)) {
            if (cal_ignored_dir(entry.path().filename().string())) {
                it.disable_recursion_pending();
            }
        } else if (entry.is_regular_file(ec) && cal_supported_ext(entry.path())) {
            const auto sz = entry.file_size(ec);
            if (!ec && sz > 0 && sz <= 4ULL * 1024 * 1024) {
                out_files.push_back(entry.path());
            }
        }
        it.increment(ec);
    }
}

bool cal_read_rollout_cache(const std::string& rc_path,
                            int seq_len,
                            int max_seqs,
                            std::vector<std::vector<int32_t>>& out_seqs) {
    std::ifstream ifs(rc_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[Calibrate-FFN] Failed to open rollout cache: %s\n", rc_path.c_str());
        return false;
    }
    uint32_t magic = 0u, cnt = 0u;
    ifs.read(reinterpret_cast<char*>(&magic), 4);
    ifs.read(reinterpret_cast<char*>(&cnt), 4);
    if (!ifs || magic != 0x534E5243u || cnt == 0u) {
        std::fprintf(stderr, "[Calibrate-FFN] Invalid SNRC rollout cache file: %s\n", rc_path.c_str());
        return false;
    }

    std::vector<std::vector<int32_t>> raw(cnt);
    std::vector<int32_t> plens(cnt, 0);
    for (uint32_t i = 0; i < cnt; ++i) {
        int32_t plen = 0;
        uint32_t tlen = 0u;
        ifs.read(reinterpret_cast<char*>(&plen), 4);
        ifs.read(reinterpret_cast<char*>(&tlen), 4);
        plens[i] = plen;
        raw[i].resize(tlen);
        if (tlen > 0u) {
            ifs.read(reinterpret_cast<char*>(raw[i].data()), static_cast<std::streamsize>(tlen * sizeof(int32_t)));
        }
    }
    if (!ifs) {
        std::fprintf(stderr, "[Calibrate-FFN] Truncated SNRC rollout cache file: %s\n", rc_path.c_str());
        return false;
    }

    // Evenly stride across all cached rollouts so every prompt domain is represented
    const int n_take = std::min<int>(max_seqs, static_cast<int>(cnt));
    for (int s = 0; s < n_take; ++s) {
        const size_t idx = static_cast<size_t>(
            (static_cast<uint64_t>(s) * static_cast<uint64_t>(cnt)) / static_cast<uint64_t>(n_take));
        const auto& seq = raw[idx];
        if (seq.size() < 4u) continue;
        // Prefer window covering prompt tail + generated completion where reasoning/coding occurs
        size_t start = 0u;
        if (static_cast<int>(seq.size()) > seq_len) {
            const size_t plen_u = (plens[idx] > 0) ? static_cast<size_t>(plens[idx]) : 0u;
            const size_t desired_start = (plen_u > 32u) ? (plen_u - 32u) : 0u;
            start = std::min(desired_start, seq.size() - static_cast<size_t>(seq_len));
        }
        const size_t take = std::min<size_t>(static_cast<size_t>(seq_len), seq.size() - start);
        out_seqs.emplace_back(seq.begin() + static_cast<std::ptrdiff_t>(start),
                              seq.begin() + static_cast<std::ptrdiff_t>(start + take));
    }
    return true;
}

void cal_draw_corpus_seqs(const std::vector<std::string>& corpus_paths,
                          const sonic::Tokenizer& tok,
                          int seq_len,
                          int target_seqs,
                          std::vector<std::vector<int32_t>>& out_seqs) {
    if (corpus_paths.empty() || target_seqs <= 0) return;
    std::vector<std::filesystem::path> all_files;
    for (const auto& cp : corpus_paths) {
        cal_collect_corpus_files(cp, all_files);
    }
    std::sort(all_files.begin(), all_files.end());

    struct Bucket {
        std::vector<std::filesystem::path> files;
        size_t idx = 0;
        std::vector<int32_t> buf;
    };
    Bucket buckets[5];
    for (const auto& fp : all_files) {
        buckets[cal_ext_family(fp)].files.push_back(fp);
    }

    int drawn = 0;
    bool progress = true;
    while (drawn < target_seqs && progress) {
        progress = false;
        for (auto& b : buckets) {
            if (drawn >= target_seqs) break;
            while (static_cast<int>(b.buf.size()) < seq_len && b.idx < b.files.size()) {
                std::ifstream ifs(b.files[b.idx++], std::ios::binary);
                if (!ifs) continue;
                std::ostringstream oss;
                oss << ifs.rdbuf();
                const std::string text = oss.str();
                if (text.empty()) continue;
                auto toks = tok.encode(text, /*add_bos=*/true, /*parse_special=*/false);
                b.buf.insert(b.buf.end(), toks.begin(), toks.end());
            }
            if (static_cast<int>(b.buf.size()) >= seq_len) {
                out_seqs.emplace_back(b.buf.begin(), b.buf.begin() + seq_len);
                b.buf.erase(b.buf.begin(), b.buf.begin() + seq_len);
                ++drawn;
                progress = true;
            }
        }
    }
}

void cal_append_builtin_seed_seqs(const sonic::Tokenizer& tok,
                                  int seq_len,
                                  int target_seqs,
                                  std::vector<std::vector<int32_t>>& out_seqs) {
    static const char* kSeeds[] = {
        "def dijkstra(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:\n"
        "    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n"
        "    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18): continue\n"
        "        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, 10**18):\n"
        "                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
        "pub struct RingBuffer<T> { buf: Vec<Option<T>>, head: usize, len: usize }\n"
        "impl<T> RingBuffer<T> {\n    pub fn push(&mut self, item: T) {\n"
        "        let cap = self.buf.len();\n        let idx = (self.head + self.len) % cap;\n"
        "        self.buf[idx] = Some(item);\n        if self.len == cap { self.head = (self.head + 1) % cap; }\n"
        "        else { self.len += 1; }\n    }\n}\n",
        "template <typename T> constexpr T clamp_val(T x, T lo, T hi) noexcept {\n"
        "    return (x < lo) ? lo : ((x > hi) ? hi : x);\n}\n"
        "void matmul_tiled(const float* a, const float* b, float* c, int m, int n, int k) {\n"
        "    for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) {\n"
        "        float acc = 0.0f; for (int p = 0; p < k; ++p) acc += a[i * k + p] * b[p * n + j];\n"
        "        c[i * n + j] = acc;\n    }\n}\n",
        "Explain how grouped-query attention, rotary position embeddings, and sliding-window KV caches interact "
        "during speculative decoding with an EAGLE-3 tree drafter on a bandwidth-bound 8 GiB Ada Lovelace GPU.\n",
        "{\"schema\": \"v1\", \"tasks\": [{\"id\": 1, \"lang\": \"python\", \"status\": \"pass\"}], "
        "\"metrics\": {\"pass_at_1\": 0.85, \"tokens_per_sec\": 98.4, \"vram_mib\": 5580.0}}\n",
    };
    std::vector<int32_t> stream;
    for (const char* s : kSeeds) {
        auto t = tok.encode(s, /*add_bos=*/true, /*parse_special=*/false);
        stream.insert(stream.end(), t.begin(), t.end());
    }
    if (stream.empty()) return;
    while (static_cast<int>(out_seqs.size()) < target_seqs) {
        std::vector<int32_t> chunk;
        chunk.reserve(static_cast<size_t>(seq_len));
        const size_t offset = (out_seqs.size() * 29u) % stream.size();
        for (int i = 0; i < seq_len; ++i) {
            chunk.push_back(stream[(offset + static_cast<size_t>(i)) % stream.size()]);
        }
        out_seqs.push_back(std::move(chunk));
    }
}

size_t cal_resolve_vram_budget_bytes(const std::string& model_path, int vram_budget_mib) {
    if (vram_budget_mib > 0) {
        return static_cast<size_t>(vram_budget_mib) * 1024ULL * 1024ULL;
    }
    const std::filesystem::path p(model_path);
    if (cal_lower_ext(p) == ".gguf") {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        if (!ec && sz > 6ULL * 1024ULL * 1024ULL * 1024ULL) {
            return 4400ULL * 1024ULL * 1024ULL; // Zero WDDM thrashing when calibrating raw >6 GiB GGUF on 8 GiB GPU
        }
    }
    return 0u;
}

bool cal_prepare_token_seqs(const std::string& rollout_cache_path,
                            const std::vector<std::string>& corpus_paths,
                            const sonic::Tokenizer& tok,
                            int n_seqs,
                            int seq_len,
                            std::vector<std::vector<int32_t>>& token_seqs,
                            size_t& out_from_rc,
                            size_t& out_from_cp) {
    token_seqs.clear();
    token_seqs.reserve(static_cast<size_t>(n_seqs));
    const bool has_rc = !rollout_cache_path.empty();
    const bool has_cp = !corpus_paths.empty();

    const int rc_budget = has_rc ? (has_cp ? (n_seqs / 2) : n_seqs) : 0;
    if (has_rc) {
        if (!cal_read_rollout_cache(rollout_cache_path, seq_len, rc_budget, token_seqs)) {
            return false;
        }
    }
    out_from_rc = token_seqs.size();
    if (has_cp) {
        const int cp_budget = std::max(0, n_seqs - static_cast<int>(token_seqs.size()));
        cal_draw_corpus_seqs(corpus_paths, tok, seq_len, cp_budget, token_seqs);
    }
    out_from_cp = token_seqs.size() - out_from_rc;
    if (token_seqs.empty()) {
        cal_append_builtin_seed_seqs(tok, seq_len, n_seqs, token_seqs);
    }
    return true;
}

void cal_print_h2_stats(const char* label, const std::vector<float>& vec) {
    if (vec.empty()) return;
    double sum = 0.0;
    float max_v = 0.0f;
    size_t near_zero = 0;
    std::vector<float> sorted;
    sorted.reserve(vec.size());
    for (float v : vec) {
        sum += static_cast<double>(v);
        if (v > max_v) max_v = v;
        if (v < 1e-8f) ++near_zero;
        sorted.push_back(v);
    }
    const size_t mid = sorted.size() / 2u;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid), sorted.end());
    const float med_v = sorted[mid];
    const double ratio = (med_v > 1e-12f) ? (static_cast<double>(max_v) / static_cast<double>(med_v)) : 0.0;
    std::printf("  %-11s mean=%.5f | med=%.5f | max=%.5f | max/med=%.1fx | near-zero(<1e-8)=%zu/%zu (%.2f%%)\n",
                label,
                sum / static_cast<double>(vec.size()),
                med_v, max_v, ratio,
                near_zero, vec.size(),
                100.0 * static_cast<double>(near_zero) / static_cast<double>(vec.size()));
}

int run_calibrate_ffn(const std::string& model_path,
                      const std::string& out_imp_path,
                      const std::string& rollout_cache_path,
                      const std::vector<std::string>& corpus_paths,
                      const std::string& lora_path,
                      float lora_scale,
                      int n_seqs,
                      int seq_len,
                      int vram_budget_mib) {
    if (n_seqs <= 0 || seq_len < 4) {
        std::fprintf(stderr, "[Calibrate-FFN] Invalid --seqs (%d) or --seq-len (%d)\n", n_seqs, seq_len);
        return 1;
    }

#ifdef _WIN32
    _putenv_s("SONIC_NO_GRAPH_WARMUP", "1");
#else
    setenv("SONIC_NO_GRAPH_WARMUP", "1", 0);
#endif

    const auto t0 = std::chrono::steady_clock::now();
    sonic::SonicEngine eng;
    sonic::LoadOptions lopts;
    lopts.model_path = model_path;
    lopts.lora_path  = lora_path;
    lopts.lora_scale = lora_scale;
    lopts.eagle_path = "none";
    lopts.mmproj_path = "none";
    lopts.auto_discover_companions = false;
    lopts.kv_dtype    = sonic::KVCacheDType::Q4_0;
    lopts.max_context = std::max(256, seq_len * 2);
    lopts.vram_budget_bytes = cal_resolve_vram_budget_bytes(model_path, vram_budget_mib);

    std::printf("[Calibrate-FFN] Loading %s (max_ctx=%d, kv=Q4_0, vram_budget=%.0f MiB, eagle=none, mmproj=none)...\n",
                model_path.c_str(), lopts.max_context, bytes_to_mib(lopts.vram_budget_bytes));
    std::fflush(stdout);
    sonic::Status st = eng.load(lopts);
    if (!st) {
        std::fprintf(stderr, "[Calibrate-FFN] Failed to load model: %s\n", st.message.c_str());
        return 1;
    }
    if (!eng.raw_model()) {
        std::fprintf(stderr, "[Calibrate-FFN] Engine loaded without an active InferenceModel.\n");
        return 1;
    }

    std::vector<std::vector<int32_t>> token_seqs;
    size_t n_from_rc = 0, n_from_cp = 0;
    if (!cal_prepare_token_seqs(rollout_cache_path, corpus_paths, eng.tokenizer(),
                                n_seqs, seq_len, token_seqs, n_from_rc, n_from_cp)) {
        return 1;
    }

    size_t total_toks = 0;
    for (const auto& s : token_seqs) total_toks += s.size();
    std::printf("[Calibrate-FFN] Running SwiGLU activation RMS calibration over %zu seqs (%zu tokens; rollout=%zu, corpus=%zu)...\n",
                token_seqs.size(), total_toks, n_from_rc, n_from_cp);
    std::fflush(stdout);

    std::vector<std::vector<float>> layer_scores;
    st = eng.raw_model()->calibrate_ffn_importance(eng.kv_cache(), token_seqs, layer_scores, nullptr);
    if (!st) {
        std::fprintf(stderr, "[Calibrate-FFN] calibrate_ffn_importance failed: %s\n", st.message.c_str());
        return 1;
    }

    const auto& cfg = eng.model_config();
    st = sonic::save_ffn_importance_file(out_imp_path, cfg.n_layers, cfg.n_ff, layer_scores);
    if (!st) {
        std::fprintf(stderr, "[Calibrate-FFN] Failed writing SNFI file: %s\n", st.message.c_str());
        return 1;
    }

    // Print concise sanity summary (mean/min/max RMS across all layers)
    double sum_rms = 0.0;
    float min_rms = 1e30f;
    float max_rms = 0.0f;
    size_t near_zero = 0;
    size_t total_neurons = 0;
    for (const auto& row : layer_scores) {
        for (float v : row) {
            sum_rms += static_cast<double>(v);
            if (v < min_rms) min_rms = v;
            if (v > max_rms) max_rms = v;
            if (v < 1e-4f) ++near_zero;
            ++total_neurons;
        }
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Calibrate-FFN] Saved SNFI (%d layers x %d neurons = %.2f MiB) to %s in %.2f s\n",
                cfg.n_layers, cfg.n_ff,
                static_cast<double>(12u + total_neurons * sizeof(float)) / (1024.0 * 1024.0),
                out_imp_path.c_str(), elapsed);
    std::printf("  RMS stats: mean=%.5f | min=%.6f | max=%.5f | near-zero(<1e-4)=%zu/%zu (%.2f%%)\n",
                total_neurons > 0 ? (sum_rms / static_cast<double>(total_neurons)) : 0.0,
                total_neurons > 0 ? min_rms : 0.0f,
                max_rms, near_zero, total_neurons,
                total_neurons > 0 ? (100.0 * static_cast<double>(near_zero) / static_cast<double>(total_neurons)) : 0.0);
    return 0;
}

int run_calibrate_imatrix(const std::string& model_path,
                          const std::string& out_snim_path,
                          const std::string& rollout_cache_path,
                          const std::vector<std::string>& corpus_paths,
                          const std::string& lora_path,
                          float lora_scale,
                          int n_seqs,
                          int seq_len,
                          int vram_budget_mib) {
    if (n_seqs <= 0 || seq_len < 4) {
        std::fprintf(stderr, "[Calibrate-Imatrix] Invalid --seqs (%d) or --seq-len (%d)\n", n_seqs, seq_len);
        return 1;
    }

#ifdef _WIN32
    _putenv_s("SONIC_NO_GRAPH_WARMUP", "1");
#else
    setenv("SONIC_NO_GRAPH_WARMUP", "1", 0);
#endif

    const auto t0 = std::chrono::steady_clock::now();
    sonic::SonicEngine eng;
    sonic::LoadOptions lopts;
    lopts.model_path = model_path;
    lopts.lora_path  = lora_path;
    lopts.lora_scale = lora_scale;
    lopts.eagle_path = "none";
    lopts.mmproj_path = "none";
    lopts.auto_discover_companions = false;
    lopts.kv_dtype    = sonic::KVCacheDType::Q4_0;
    lopts.max_context = std::max(256, seq_len * 2);
    lopts.vram_budget_bytes = cal_resolve_vram_budget_bytes(model_path, vram_budget_mib);

    std::printf("[Calibrate-Imatrix] Loading %s (max_ctx=%d, kv=Q4_0, vram_budget=%.0f MiB, eagle=none, mmproj=none)...\n",
                model_path.c_str(), lopts.max_context, bytes_to_mib(lopts.vram_budget_bytes));
    std::fflush(stdout);
    sonic::Status st = eng.load(lopts);
    if (!st) {
        std::fprintf(stderr, "[Calibrate-Imatrix] Failed to load model: %s\n", st.message.c_str());
        return 1;
    }
    if (!eng.raw_model()) {
        std::fprintf(stderr, "[Calibrate-Imatrix] Engine loaded without an active InferenceModel.\n");
        return 1;
    }

    std::vector<std::vector<int32_t>> token_seqs;
    size_t n_from_rc = 0, n_from_cp = 0;
    if (!cal_prepare_token_seqs(rollout_cache_path, corpus_paths, eng.tokenizer(),
                                n_seqs, seq_len, token_seqs, n_from_rc, n_from_cp)) {
        return 1;
    }

    size_t total_toks = 0;
    for (const auto& s : token_seqs) total_toks += s.size();
    std::printf("[Calibrate-Imatrix] Capturing attn_in/ffn_in/ffn_mid E[x^2] over %zu seqs (%zu tokens; rollout=%zu, corpus=%zu)...\n",
                token_seqs.size(), total_toks, n_from_rc, n_from_cp);
    std::fflush(stdout);

    const auto& cfg = eng.model_config();
    sonic::SonicImatrixData imat{};
    imat.n_layers = cfg.n_layers;
    imat.n_embd   = cfg.n_embd;
    imat.n_ff     = cfg.n_ff;
    st = eng.raw_model()->calibrate_imatrix(eng.kv_cache(), token_seqs,
                                            imat.attn_in_h2, imat.ffn_in_h2, imat.ffn_mid_h2,
                                            nullptr);
    if (!st) {
        std::fprintf(stderr, "[Calibrate-Imatrix] calibrate_imatrix failed: %s\n", st.message.c_str());
        return 1;
    }

    st = sonic::save_imatrix_file(out_snim_path, imat);
    if (!st) {
        std::fprintf(stderr, "[Calibrate-Imatrix] Failed writing SNIM file: %s\n", st.message.c_str());
        return 1;
    }

    const size_t total_floats = imat.attn_in_h2.size() + imat.ffn_in_h2.size() + imat.ffn_mid_h2.size();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Calibrate-Imatrix] Saved SNIM (%d layers, embd=%d, ff=%d -> %.2f MiB) to %s in %.2f s\n",
                cfg.n_layers, cfg.n_embd, cfg.n_ff,
                static_cast<double>(20u + total_floats * sizeof(float)) / (1024.0 * 1024.0),
                out_snim_path.c_str(), elapsed);
    cal_print_h2_stats("attn_in_h2:", imat.attn_in_h2);
    cal_print_h2_stats("ffn_in_h2:",  imat.ffn_in_h2);
    cal_print_h2_stats("ffn_mid_h2:", imat.ffn_mid_h2);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string input_path;
    std::string output_path;
    std::string inspect_path;
    std::string cal_model_path;
    std::string cal_out_path;
    std::string cal_imat_model_path;
    std::string cal_imat_out_path;
    std::string cal_rollout_cache;
    std::vector<std::string> cal_corpus_paths;
    std::string cal_lora_path;
    float cal_lora_scale = 1.0f;
    int cal_seqs = 128;
    int cal_seq_len = 128;
    int cal_vram_budget_mib = 0;

    sonic::SonicConvertOptions opts;
    opts.profile = sonic::SonicConvertProfile::BALANCED;
    bool verify_after = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--inspect" && i + 1 < argc) {
            inspect_path = argv[++i];
        } else if (arg == "--calibrate-ffn") {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "Error: --calibrate-ffn requires <model.sonic> <out_imp.bin>\n");
                return 1;
            }
            cal_model_path = argv[++i];
            cal_out_path   = argv[++i];
        } else if (arg == "--calibrate-imatrix") {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "Error: --calibrate-imatrix requires <model.gguf|model.sonic> <out.snim>\n");
                return 1;
            }
            cal_imat_model_path = argv[++i];
            cal_imat_out_path   = argv[++i];
        } else if (arg == "--vram-budget-mib") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --vram-budget-mib requires <MiB>\n");
                return 1;
            }
            char* endp = nullptr;
            const long v = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 0) {
                std::fprintf(stderr, "Error: invalid --vram-budget-mib value '%s'\n", argv[i]);
                return 1;
            }
            cal_vram_budget_mib = static_cast<int>(v);
        } else if (arg == "--rollout-cache" && i + 1 < argc) {
            cal_rollout_cache = argv[++i];
        } else if (arg == "--corpus" && i + 1 < argc) {
            cal_corpus_paths.emplace_back(argv[++i]);
        } else if (arg == "--seqs" && i + 1 < argc) {
            cal_seqs = std::atoi(argv[++i]);
        } else if (arg == "--seq-len" && i + 1 < argc) {
            cal_seq_len = std::atoi(argv[++i]);
        } else if (arg == "--lora" && i + 1 < argc) {
            cal_lora_path = argv[++i];
        } else if (arg == "--lora-scale" && i + 1 < argc) {
            cal_lora_scale = std::strtof(argv[++i], nullptr);
        } else if (arg == "--ffn-mid-width" && i + 1 < argc) {
            opts.ffn_mid_width = std::atoi(argv[++i]);
        } else if (arg == "--ffn-upper-width") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --ffn-upper-width requires <W2>\n");
                return 1;
            }
            char* endp = nullptr;
            const long v = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < -1) {
                std::fprintf(stderr, "Error: invalid --ffn-upper-width value '%s' (expected -1, 0, or positive multiple of 256)\n", argv[i]);
                return 1;
            }
            opts.ffn_upper_width = static_cast<int>(v);
        } else if (arg == "--ffn-keep-edges" && i + 1 < argc) {
            opts.ffn_keep_edge_layers = std::atoi(argv[++i]);
        } else if (arg == "--ffn-importance" && i + 1 < argc) {
            opts.ffn_importance_path = argv[++i];
        } else if (arg == "--hot-lm-rows") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --hot-lm-rows requires <N>\n");
                return 1;
            }
            char* endp = nullptr;
            const long v = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 0) {
                std::fprintf(stderr, "Error: invalid --hot-lm-rows value '%s' (expected 0 or multiple of 256 >= 4096)\n", argv[i]);
                return 1;
            }
            opts.hot_lm_rows = static_cast<int>(v);
        } else if (arg == "--imatrix") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --imatrix requires <snim_path>\n");
                return 1;
            }
            opts.imatrix_path = argv[++i];
        } else if (arg == "--vq4-budget-mib") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: --vq4-budget-mib requires <MiB>\n");
                return 1;
            }
            char* endp = nullptr;
            const long v = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 0) {
                std::fprintf(stderr, "Error: invalid --vq4-budget-mib value '%s'\n", argv[i]);
                return 1;
            }
            opts.vq4_budget_mib = static_cast<int>(v);
        } else if (arg == "--vq4-l26-up-gate") {
            opts.vq4_l26_up_gate = true;
        } else if (arg == "--no-vq4-super-q4") {
            opts.vq4_super_q4 = false;
        } else if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            output_path = argv[++i];
        } else if ((arg == "-p" || arg == "--profile") && i + 1 < argc) {
            const std::string_view pstr(argv[++i]);
            if (!sonic::parse_sonic_profile(pstr, opts.profile)) {
                std::fprintf(stderr, "Invalid profile '%.*s' (expected lossless, balanced, turbo, muse-q2, muse-hyper, muse-vq8, or muse-iq)\n",
                             static_cast<int>(pstr.size()), pstr.data());
                return 1;
            }
        } else if (arg == "--verify") {
            verify_after = true;
        } else if (arg == "--cpu") {
            opts.use_gpu = false;
        } else if (arg == "--no-crc") {
            opts.compute_tensor_crc32 = false;
        } else if (arg == "-q" || arg == "--quiet") {
            opts.verbose = false;
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "Unknown option: %.*s\n", static_cast<int>(arg.size()), arg.data());
            return 1;
        } else if (input_path.empty()) {
            input_path = std::string(arg);
        } else if (output_path.empty()) {
            output_path = std::string(arg);
        } else {
            std::fprintf(stderr, "Unexpected positional argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 1;
        }
    }

    if (!cal_imat_model_path.empty()) {
        return run_calibrate_imatrix(cal_imat_model_path, cal_imat_out_path, cal_rollout_cache,
                                     cal_corpus_paths, cal_lora_path, cal_lora_scale,
                                     cal_seqs, cal_seq_len, cal_vram_budget_mib);
    }

    if (!cal_model_path.empty()) {
        return run_calibrate_ffn(cal_model_path, cal_out_path, cal_rollout_cache,
                                 cal_corpus_paths, cal_lora_path, cal_lora_scale,
                                 cal_seqs, cal_seq_len, cal_vram_budget_mib);
    }

    if (!inspect_path.empty()) {
        return run_inspect(inspect_path, verify_after);
    }

    if (input_path.empty()) {
        std::fprintf(stderr, "Missing input .gguf path.\n");
        print_usage(argv[0]);
        return 1;
    }

    if (output_path.empty()) {
        std::filesystem::path p(input_path);
        p.replace_extension(".sonic");
        output_path = p.string();
    }

    if (opts.verbose) {
        std::printf("Converting GGUF -> .sonic (SNCM v1)\n");
        std::printf("  Input:   %s\n", input_path.c_str());
        std::printf("  Output:  %s\n", output_path.c_str());
        std::printf("  Profile: %s\n", sonic::sonic_profile_name(opts.profile));
        if (!opts.imatrix_path.empty()) {
            std::printf("  Imatrix: %s\n", opts.imatrix_path.c_str());
        }
        if (opts.hot_lm_rows > 0) {
            std::printf("  Hot-LM:  %d rows\n", opts.hot_lm_rows);
        }
        if (opts.profile == sonic::SonicConvertProfile::MUSE_IQ) {
            std::printf("  MUSE_IQ: vq4_budget_mib=%d | vq4_l26_up_gate=%s | vq4_super_q4=%s\n",
                        opts.vq4_budget_mib,
                        opts.vq4_l26_up_gate ? "on" : "off",
                        opts.vq4_super_q4 ? "on(Q4_G32)" : "off(VQ4_300)");
        }
        if (opts.ffn_mid_width > 0 || opts.ffn_upper_width > 0) {
            const int eff_upper = (opts.ffn_upper_width < 0) ? opts.ffn_mid_width : opts.ffn_upper_width;
            if (eff_upper == opts.ffn_mid_width) {
                std::printf("  Minitron: middle FFN -> W=%d (keep edges=%d, importance=%s)\n",
                            opts.ffn_mid_width, opts.ffn_keep_edge_layers,
                            !opts.ffn_importance_path.empty()
                                ? opts.ffn_importance_path.c_str()
                                : (!opts.imatrix_path.empty() ? "derived-from-SNIM" : "weight-L2-fallback"));
            } else {
                std::printf("  Minitron: lower FFN -> W1=%d | upper FFN -> W2=%d%s (keep edges=%d, importance=%s)\n",
                            opts.ffn_mid_width, eff_upper, eff_upper == 0 ? " (dense)" : "",
                            opts.ffn_keep_edge_layers,
                            !opts.ffn_importance_path.empty()
                                ? opts.ffn_importance_path.c_str()
                                : (!opts.imatrix_path.empty() ? "derived-from-SNIM" : "weight-L2-fallback"));
            }
        }
        opts.progress_cb = [](size_t idx, size_t total, const std::string& name, sonic::SonicWeightFormat fmt) {
            if (idx == 0 || (idx + 1) == total || ((idx + 1) % 32 == 0)) {
                std::printf("  [%4zu/%4zu] %-40s -> %s\n",
                            idx + 1, total, name.c_str(), sonic::sonic_weight_format_name(fmt));
                std::fflush(stdout);
            }
        };
    }

    sonic::SonicConvertStats stats{};
    sonic::Status st = sonic::convert_gguf_to_sonic(input_path, output_path, opts, &stats);
    if (!st) {
        std::fprintf(stderr, "Conversion failed: %s\n", st.message.c_str());
        return 1;
    }

    const double saved_pct = (stats.active_compute_input_bytes > 0)
        ? 100.0 * (1.0 - static_cast<double>(stats.active_compute_output_bytes) /
                         static_cast<double>(stats.active_compute_input_bytes))
        : 0.0;
    const double rtx4060_roofline = (stats.active_compute_output_bytes > 0)
        ? (272.0e9 / static_cast<double>(stats.active_compute_output_bytes))
        : 0.0;

    std::printf("\nConversion complete in %.2f s (%s)\n",
                stats.elapsed_seconds, stats.used_gpu ? "CUDA GPU" : "CPU");
    std::printf("  File size:       %.2f MiB -> %.2f MiB\n",
                bytes_to_mib(stats.input_file_bytes), bytes_to_mib(stats.output_file_bytes));
    std::printf("  Active weights:  %.2f MiB -> %.2f MiB (%.3f GiB VRAM, %+.1f%% compression)\n",
                bytes_to_mib(stats.active_compute_input_bytes),
                bytes_to_mib(stats.active_compute_output_bytes),
                bytes_to_mib(stats.active_compute_output_bytes) / 1024.0,
                saved_pct);
    if (stats.sparse_offload_bytes > 0) {
        std::printf("  Sparse offload:  %.2f MiB (4 KiB page-aligned, 0 MiB VRAM)\n",
                    bytes_to_mib(stats.sparse_offload_bytes));
    }

    sonic::SonicFormatFile out_sf;
    if (out_sf.open(output_path, false)) {
        const FormatBreakdown fb = compute_format_breakdown(out_sf);
        if (fb.has_hypernova_formats()) {
            std::printf("  Tensor formats:  VQ4_300=%zu | VQ8_128=%zu | VQ8_256=%zu | RAW_IQ=%zu | Q2_LM64=%zu | Q2_LM128=%zu | TQ1_256=%zu | Q2_LM64_NM=%zu | TQ1_256_NM=%zu | Q4_G32=%zu | Q3_G64=%zu | Raw=%zu\n",
                        fb.c_vq4_300, fb.c_vq8_128, fb.c_vq8_256, fb.c_raw_iq,
                        fb.c_q2_lm64, fb.c_q2_lm128, fb.c_tq1_256,
                        fb.c_q2_lm64_nm, fb.c_tq1_256_nm, fb.c_q4g32, fb.c_q3g64, fb.c_raw);
            if (fb.qg_vq8_pairs > 0 || fb.kv_q4_pairs > 0 || fb.ffn_q8_pairs > 0) {
                std::printf("  Kernel fusion:   Dual-VQ8 Q/Gate=%zu/%zu | Dual-Q4 K/V=%zu/%zu | Fused FFN Gate/Up=%zu/%zu\n",
                            fb.qg_vq8_fused, fb.qg_vq8_pairs,
                            fb.kv_q4_fused,  fb.kv_q4_pairs,
                            fb.ffn_q8_fused, fb.ffn_q8_pairs);
            }
            if (fb.compacted_ffn_layers > 0) {
                if (fb.min_compacted_ffn_w == fb.max_compacted_ffn_w) {
                    std::printf("  FFN compaction:  %zu/%d middle layers -> W=%llu (%zu sparse ffn_keep_idx, 0 MiB VRAM)\n",
                                fb.compacted_ffn_layers, out_sf.model_config().n_layers,
                                static_cast<unsigned long long>(fb.min_compacted_ffn_w),
                                fb.ffn_keep_idx_count);
                } else {
                    std::printf("  FFN compaction:  %zu/%d middle layers -> W=%llu..%llu (%zu sparse ffn_keep_idx, 0 MiB VRAM)\n",
                                fb.compacted_ffn_layers, out_sf.model_config().n_layers,
                                static_cast<unsigned long long>(fb.min_compacted_ffn_w),
                                static_cast<unsigned long long>(fb.max_compacted_ffn_w),
                                fb.ffn_keep_idx_count);
                }
            }
            if (fb.hot_lm_bytes > 0) {
                const unsigned long long hot_k = static_cast<unsigned long long>((fb.hot_lm_rows > 0 ? fb.hot_lm_rows : 32768u) / 1024u);
                std::printf("  Hot-%lluK LM Head: %.2f MiB active VRAM (%llu rows, %zu tensors)\n",
                            hot_k, bytes_to_mib(fb.hot_lm_bytes),
                            static_cast<unsigned long long>(fb.hot_lm_rows), fb.c_hot_lm);
            }
            std::printf("  Active VRAM by format:\n");
            print_hypernova_vram_breakdown(fb, "    ");
        } else {
            std::printf("  Tensor formats:  SuperTileQ4K=%zu | SuperTileQ6K=%zu | SONIC_Q4_G32=%zu | SONIC_Q3_G64=%zu | Raw=%zu\n",
                        fb.c_q4k, fb.c_q6k, fb.c_q4g32, fb.c_q3g64, fb.c_raw);
        }
    } else {
        std::printf("  Tensor formats:  SuperTileQ4K=%zu | SuperTileQ6K=%zu | SONIC_Q4_G32=%zu | SONIC_Q3_G64=%zu | SONIC_VQ4_300=%zu | Raw=%zu\n",
                    stats.count_supertile_q4k, stats.count_supertile_q6k,
                    stats.count_sonic_q4_g32, stats.count_sonic_q3_g64,
                    stats.count_sonic_vq4_300, stats.count_raw);
    }
    std::printf("  RTX 4060 M=1 BW: ~%.1f tok/s theoretical roofline (272 GB/s)\n", rtx4060_roofline);

    if (verify_after) {
        return run_inspect(output_path, true);
    }
    return 0;
}
