#include "sonic/engine.h"
#include "sonic/json.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

const char* tier_str(sonic::MemoryTierMode m) {
    switch (m) {
        case sonic::MemoryTierMode::AUTO: return "AUTO";
        case sonic::MemoryTierMode::GPU_ONLY: return "GPU_ONLY";
        case sonic::MemoryTierMode::GPU_RAM: return "GPU_RAM";
        case sonic::MemoryTierMode::GPU_NVME: return "GPU_NVME";
        case sonic::MemoryTierMode::GPU_RAM_NVME: return "GPU_RAM_NVME";
        default: return "UNKNOWN";
    }
}

sonic::KVCacheDType parse_kv_dtype(const std::string& s) {
    if (s == "fp8" || s == "FP8") return sonic::KVCacheDType::FP8_E4M3;
    if (s == "q8" || s == "Q8") return sonic::KVCacheDType::Q8_0;
    return sonic::KVCacheDType::F16;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mmproj_path;
    std::string mtp_path;
    std::string json_out;
    sonic::KVCacheDType kv_dtype = sonic::KVCacheDType::F16;
    int max_ctx = 4096;
    bool quick = false;
    bool all_tiers = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--json") json_out = next();
        else if (a == "--kv-dtype") kv_dtype = parse_kv_dtype(next());
        else if (a == "--ctx") max_ctx = std::stoi(next());
        else if (a == "--quick") quick = true;
        else if (a == "--no-tiers") all_tiers = false;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: sonic-bench --model <gguf> [--mmproj <gguf>] [--mtp <gguf>] "
                        "[--kv-dtype f16|fp8|q8] [--ctx 4096] [--quick] [--json <file|- >]\n");
            return 0;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        return 1;
    }

    sonic::json::Value report = sonic::json::Value::object();
    const auto gpu = sonic::query_gpu_memory_info(0);
    report["gpu_name"] = gpu.device_name;
    report["vram_total_mib"] = gpu.total_bytes / (1024.0 * 1024.0);
    report["model"] = model_path;

    std::printf("=== Sonic Benchmark Suite ===\n");
    std::printf("GPU: %s (%.0f MiB total, %.0f MiB free)\n",
                gpu.device_name.c_str(),
                gpu.total_bytes / (1024.0 * 1024.0),
                gpu.free_bytes / (1024.0 * 1024.0));

    // 1. Core Prefill / Decode / Context Scaling / MTP / Multimodal under GPU_RAM (optimal 8 GB mode)
    {
        sonic::SonicEngine engine;
        sonic::LoadOptions opts;
        opts.model_path = model_path;
        opts.mmproj_path = mmproj_path;
        opts.mtp_path = mtp_path;
        opts.auto_discover_companions = true;
        opts.tier_mode = sonic::MemoryTierMode::GPU_RAM;
        opts.kv_dtype = kv_dtype;
        opts.max_context = max_ctx;

        sonic::Status st = engine.load(opts);
        if (!st) {
            std::fprintf(stderr, "Failed to load model: %s\n", st.message.c_str());
            return 1;
        }

        const double nvme_gbps = engine.memory_manager().benchmark_nvme_bandwidth(0, 64ULL * 1024 * 1024);
        report["nvme_direct_4k_gbps"] = nvme_gbps;
        std::printf("Direct 4 KiB NVMe Read Bandwidth: %.2f GB/s\n", nvme_gbps);

        double pp512 = 0, tg128 = 0, acc = 0;
        const int tg_n = quick ? 64 : 128;
        st = engine.benchmark_tokens(512, tg_n, false, 4, pp512, tg128, acc);
        if (!st) {
            std::fprintf(stderr, "pp512/tg%d failed: %s\n", tg_n, st.message.c_str());
            return 2;
        }
        std::printf("pp512: %.2f tok/s | tg%d (CUDA Graph): %.2f tok/s | graph_hits=%u\n",
                    pp512, tg_n, tg128, engine.telemetry().cuda_graph_hits);
        report["pp512_tps"] = pp512;
        report["tg128_tps"] = tg128;

        if (!quick && max_ctx >= 2048) {
            double pp2048 = 0, tg_dummy = 0;
            st = engine.benchmark_tokens(2048, 16, false, 4, pp2048, tg_dummy, acc);
            if (st) {
                std::printf("pp2048: %.2f tok/s | tg@2048: %.2f tok/s\n", pp2048, tg_dummy);
                report["pp2048_tps"] = pp2048;
                report["tg_at_2048_tps"] = tg_dummy;
            }
        }

        // MTP Speculative Decoding Benchmark
        if (engine.mtp().is_loaded()) {
            double pp_m = 0, tg_mtp = 0, mtp_acc = 0;
            st = engine.benchmark_tokens(128, tg_n, true, 4, pp_m, tg_mtp, mtp_acc);
            if (st) {
                const double speedup = (tg128 > 0.0) ? (tg_mtp / tg128) : 1.0;
                std::printf("MTP (K=4): %.2f tok/s | accept=%.1f%% | wall speedup=%.2fx (avg=%.2f tok/step)\n",
                            tg_mtp, mtp_acc * 100.0, speedup, engine.mtp().estimated_speedup());
                report["mtp_tg_tps"] = tg_mtp;
                report["mtp_acceptance_rate"] = mtp_acc;
                report["mtp_speedup"] = speedup;
            }
        }

        // Vision & Audio Multimodal Benchmarks
        if (engine.multimodal().is_loaded()) {
            sonic::CudaStream mm_stream;
            mm_stream.create();
            if (engine.multimodal().has_vision()) {
                sonic::ImageData img;
                img.width = 224;
                img.height = 224;
                img.rgb.resize(224 * 224 * 3);
                for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = static_cast<float>(i % 256) / 255.0f;
                sonic::MultimodalEmbeddings ve;
                if (engine.multimodal().encode_image(img, mm_stream.get(), ve)) {
                    std::printf("Vision (gemma4v 224x224 -> %d tokens x %d): %.1f ms\n",
                                ve.n_tokens, ve.proj_dim, ve.encode_ms);
                    report["vision_encode_ms"] = ve.encode_ms;
                    report["vision_tokens"] = ve.n_tokens;
                }
            }
            if (engine.multimodal().has_audio()) {
                sonic::AudioData aud;
                aud.sample_rate = 16000;
                aud.samples.resize(16000);
                for (int i = 0; i < 16000; ++i) {
                    aud.samples[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
                }
                sonic::MultimodalEmbeddings ae;
                if (engine.multimodal().encode_audio(aud, mm_stream.get(), ae)) {
                    std::printf("Audio (gemma4a 1.0s 16kHz -> %d tokens x %d): %.1f ms\n",
                                ae.n_tokens, ae.proj_dim, ae.encode_ms);
                    report["audio_encode_ms"] = ae.encode_ms;
                    report["audio_tokens"] = ae.n_tokens;
                }
            }
        }

        const auto tel = engine.telemetry();
        report["vram_used_mib"] = tel.vram_used_bytes / (1024.0 * 1024.0);
        report["ram_cache_mib"] = tel.ram_cache_bytes / (1024.0 * 1024.0);
        report["kv_vram_mib"] = engine.kv_cache().vram_bytes() / (1024.0 * 1024.0);
    }

    // 2. Compare All 4 Explicit Memory Tiers (GPU_ONLY, GPU_RAM, GPU_NVME, GPU_RAM_NVME)
    if (all_tiers) {
        std::printf("\n--- 3-Tier Memory Mode Comparison (pp128 / tg32) ---\n");
        sonic::json::Value tiers_arr = sonic::json::Value::array();
        const sonic::MemoryTierMode modes[] = {
            sonic::MemoryTierMode::GPU_ONLY,
            sonic::MemoryTierMode::GPU_RAM,
            sonic::MemoryTierMode::GPU_NVME,
            sonic::MemoryTierMode::GPU_RAM_NVME
        };
        for (auto m : modes) {
            sonic::SonicEngine eng;
            sonic::LoadOptions o;
            o.model_path = model_path;
            o.tier_mode = m;
            o.kv_dtype = kv_dtype;
            o.max_context = 2048;

            sonic::json::Value row = sonic::json::Value::object();
            row["tier"] = tier_str(m);
            sonic::Status st = eng.load(o);
            if (!st) {
                std::printf("  %-13s: skipped (%s)\n", tier_str(m), st.message.c_str());
                row["status"] = "oom_or_skipped";
                row["reason"] = st.message;
                tiers_arr.push_back(std::move(row));
                continue;
            }
            double pp = 0, tg = 0, acc = 0;
            st = eng.benchmark_tokens(128, 32, false, 4, pp, tg, acc);
            const auto t = eng.telemetry();
            std::printf("  %-13s: pp128=%7.1f tok/s | tg32=%6.2f tok/s | VRAM=%5.0f MiB | RAM=%5.0f MiB | NVMe=%6.2f MiB (%.2f GB/s)\n",
                        tier_str(m), pp, tg,
                        eng.memory_manager().vram_allocated_bytes() / (1024.0 * 1024.0),
                        eng.memory_manager().ram_allocated_bytes() / (1024.0 * 1024.0),
                        t.nvme_bytes_read / (1024.0 * 1024.0),
                        t.nvme_bandwidth_gbps);
            row["status"] = "ok";
            row["pp128_tps"] = pp;
            row["tg32_tps"] = tg;
            row["weights_vram_mib"] = eng.memory_manager().vram_allocated_bytes() / (1024.0 * 1024.0);
            row["ram_cache_mib"] = eng.memory_manager().ram_allocated_bytes() / (1024.0 * 1024.0);
            row["nvme_read_mib"] = t.nvme_bytes_read / (1024.0 * 1024.0);
            row["nvme_gbps"] = t.nvme_bandwidth_gbps;
            tiers_arr.push_back(std::move(row));
        }
        report["tiers"] = std::move(tiers_arr);
    }

    if (!json_out.empty()) {
        const std::string dumped = report.dump();
        if (json_out == "-") {
            std::printf("\n%s\n", dumped.c_str());
        } else {
            std::ofstream ofs(json_out, std::ios::binary);
            ofs << dumped << "\n";
            std::printf("Wrote JSON benchmark report to %s\n", json_out.c_str());
        }
    }
    return 0;
}
