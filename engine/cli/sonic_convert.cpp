#include "sonic/sonic_format.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* argv0) {
    std::printf(
        "Sonic Native CUDA Matrix (.sonic / SNCM v1) Model Converter\n"
        "\n"
        "Usage:\n"
        "  %s <input.gguf> <output.sonic> [--profile lossless|balanced|turbo] [--verify] [--cpu] [--quiet]\n"
        "  %s --input <in.gguf> --output <out.sonic> [--profile balanced] [--verify]\n"
        "  %s --inspect <model.sonic> [--verify]\n"
        "\n"
        "Profiles:\n"
        "  lossless  Pre-packed sm_89 SuperTileQ4K/Q6K + optional SONIC_Q4_G32 LM head (zero quality loss)\n"
        "  balanced  Attention/Norms/Edge-layers SuperTileQ4K, middle FFN SONIC_Q3_G64 (3.50 bpw), Q4_G32 LM head [default]\n"
        "  turbo     All FFN + PLE gates/projs SONIC_Q3_G64 (3.50 bpw) + Q4_G32 LM head (max M=1 RTX 4060 tok/s)\n",
        argv0, argv0, argv0);
}

double bytes_to_mib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0);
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

    uint64_t active_bytes = 0;
    uint64_t sparse_bytes = 0;
    uint64_t opt_lm_bytes = 0;
    size_t c_q4k = 0, c_q6k = 0, c_q4g32 = 0, c_q3g64 = 0, c_raw = 0;
    for (const auto& td : sf.tensors()) {
        if (td.is_sparse_offload()) sparse_bytes += td.data_nbytes;
        else if (td.is_optional_lm_head()) opt_lm_bytes += td.data_nbytes;
        else active_bytes += td.data_nbytes;

        switch (td.weight_format()) {
            case sonic::SonicWeightFormat::SUPERTILE_Q4K: ++c_q4k; break;
            case sonic::SonicWeightFormat::SUPERTILE_Q6K: ++c_q6k; break;
            case sonic::SonicWeightFormat::SONIC_Q4_G32:  ++c_q4g32; break;
            case sonic::SonicWeightFormat::SONIC_Q3_G64:  ++c_q3g64; break;
            default:                                      ++c_raw; break;
        }
    }

    const double rtx4060_roofline = (active_bytes > 0)
        ? (272.0e9 / static_cast<double>(active_bytes))
        : 0.0;

    std::printf("Tensors:       %zu total (SuperTileQ4K=%zu, SuperTileQ6K=%zu, SONIC_Q4_G32=%zu, SONIC_Q3_G64=%zu, Raw=%zu)\n",
                sf.tensors().size(), c_q4k, c_q6k, c_q4g32, c_q3g64, c_raw);
    std::printf("Active Compute: %.2f MiB (RTX 4060 272 GB/s M=1 roofline: ~%.1f tok/s)\n",
                bytes_to_mib(active_bytes), rtx4060_roofline);
    if (sparse_bytes > 0) {
        std::printf("Sparse Offload: %.2f MiB (4 KiB page-aligned for RAM/NVMe streaming)\n",
                    bytes_to_mib(sparse_bytes));
    }
    if (opt_lm_bytes > 0) {
        std::printf("Optional Q4 LM: %.2f MiB\n", bytes_to_mib(opt_lm_bytes));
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string input_path;
    std::string output_path;
    std::string inspect_path;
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
        } else if ((arg == "-i" || arg == "--input") && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            output_path = argv[++i];
        } else if ((arg == "-p" || arg == "--profile") && i + 1 < argc) {
            const std::string_view pstr(argv[++i]);
            if (!sonic::parse_sonic_profile(pstr, opts.profile)) {
                std::fprintf(stderr, "Invalid profile '%.*s' (expected lossless, balanced, or turbo)\n",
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
    std::printf("  Active weights:  %.2f MiB -> %.2f MiB (%+.1f%% compression)\n",
                bytes_to_mib(stats.active_compute_input_bytes),
                bytes_to_mib(stats.active_compute_output_bytes),
                saved_pct);
    if (stats.sparse_offload_bytes > 0) {
        std::printf("  Sparse offload:  %.2f MiB (4 KiB page-aligned)\n",
                    bytes_to_mib(stats.sparse_offload_bytes));
    }
    std::printf("  Tensor formats:  SuperTileQ4K=%zu | SuperTileQ6K=%zu | SONIC_Q4_G32=%zu | SONIC_Q3_G64=%zu | Raw=%zu\n",
                stats.count_supertile_q4k, stats.count_supertile_q6k,
                stats.count_sonic_q4_g32, stats.count_sonic_q3_g64, stats.count_raw);
    std::printf("  RTX 4060 M=1 BW: ~%.1f tok/s theoretical roofline (272 GB/s)\n", rtx4060_roofline);

    if (verify_after) {
        return run_inspect(output_path, true);
    }
    return 0;
}
