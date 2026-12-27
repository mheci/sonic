#include "sonic/engine.h"
#include "sonic/json.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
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
    std::string image_path;
    std::string audio_path;
    std::string json_out;
    sonic::KVCacheDType kv_dtype = sonic::KVCacheDType::F16;
    int max_ctx = 4352;
    bool quick = false;
    bool all_tiers = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--image") image_path = next();
        else if (a == "--audio") audio_path = next();
        else if (a == "--json-out") json_out = next();
        else if (a == "--json") {
            if (i + 1 < argc && argv[i + 1][0] != '-') json_out = argv[++i];
            else json_out = "-";
        }
        else if (a == "--kv-dtype") kv_dtype = parse_kv_dtype(next());
        else if (a == "--ctx") max_ctx = std::stoi(next());
        else if (a == "--quick") quick = true;
        else if (a == "--no-tiers") all_tiers = false;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: sonic-bench --model <gguf> [--mmproj <gguf>] [--mtp <gguf>] "
                        "[--image <path>] [--audio <path>] [--kv-dtype f16|fp8|q8] "
                        "[--ctx 4352] [--quick] [--no-tiers] [--json-out <file>] [--json [file|-]]\n");
            return 0;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        return 1;
    }

    // Auto-discover companion mmproj / mtp in model directory if omitted
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path dir = fs::path(model_path).parent_path();
        if (fs::exists(dir, ec)) {
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (!e.is_regular_file() || e.path().extension() != ".gguf") continue;
                const std::string fn = e.path().filename().string();
                if (mmproj_path.empty() && fn.find("mmproj") != std::string::npos) {
                    mmproj_path = e.path().string();
                }
                if (mtp_path.empty() && fn.find("mtp") != std::string::npos) {
                    mtp_path = e.path().string();
                }
            }
        }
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

    // 1. Core LLM Prefill / Decode / Context Scaling / MTP / KV Persistence under GPU_RAM
    //    (Does NOT load 946 MiB mmproj during text benchmarks -> zero WDDM VRAM paging, matching llama-bench!)
    {
        sonic::SonicEngine engine;
        sonic::LoadOptions opts;
        opts.model_path = model_path;
        opts.mtp_path = mtp_path;
        opts.auto_discover_companions = false;
        opts.tier_mode = sonic::MemoryTierMode::GPU_RAM;
        opts.kv_dtype = kv_dtype;
        opts.max_context = max_ctx;

        sonic::Status st = engine.load(opts);
        if (!st) {
            std::fprintf(stderr, "Failed to load model: %s\n", st.message.c_str());
            return 1;
        }

        const double nvme_gbps = engine.memory_manager().benchmark_nvme_bandwidth(0, 128ULL * 1024 * 1024);
        report["nvme_direct_4k_gbps"] = nvme_gbps;
        std::printf("Direct 4 KiB Overlapped NVMe Read Bandwidth (QD=8): %.2f GB/s\n", nvme_gbps);

        double pp512 = 0, tg128 = 0, acc = 0;
        const int tg_n = quick ? 64 : 128;
        // Apples-to-apples with llama-bench: pp512 and tg128 (d=0) measured separately (best of 2 reps to filter WDDM spikes)
        for (int rep = 0; rep < (quick ? 1 : 2); ++rep) {
            double p = 0, g = 0;
            st = engine.benchmark_tokens(512, 0, false, 4, p, g, acc);
            if (!st) {
                std::fprintf(stderr, "pp512 failed: %s\n", st.message.c_str());
                return 2;
            }
            if (p > pp512) pp512 = p;
        }
        for (int rep = 0; rep < (quick ? 1 : 2); ++rep) {
            double p = 0, g = 0;
            st = engine.benchmark_tokens(0, tg_n, false, 4, p, g, acc);
            if (!st) {
                std::fprintf(stderr, "tg%d failed: %s\n", tg_n, st.message.c_str());
                return 2;
            }
            if (g > tg128) tg128 = g;
        }
        std::printf("pp512: %.2f tok/s | tg%d (CUDA Graph, d=0): %.2f tok/s | graph_hits=%u\n",
                    pp512, tg_n, tg128, engine.telemetry().cuda_graph_hits);
        report["pp512_tps"] = pp512;
        report["pp512_tok_per_s"] = pp512;
        report["tg128_tps"] = tg128;
        report["tg128_tok_per_s"] = tg128;

        if (!quick) {
            double pp_d = 0, tg256 = 0;
            if (engine.benchmark_tokens(0, 256, false, 4, pp_d, tg256, acc)) {
                std::printf("tg256 (CUDA Graph, d=0): %.2f tok/s\n", tg256);
                report["tg256_tps"] = tg256;
                report["tg256_tok_per_s"] = tg256;
            }
        }

        if (!quick && max_ctx >= 2048) {
            double pp2048 = 0, tg_2048 = 0;
            st = engine.benchmark_tokens(2048, 64, false, 4, pp2048, tg_2048, acc);
            if (st) {
                std::printf("pp2048: %.2f tok/s | tg@2048: %.2f tok/s\n", pp2048, tg_2048);
                report["pp2048_tps"] = pp2048;
                report["pp2048_tok_per_s"] = pp2048;
                report["tg_at_2048_tps"] = tg_2048;
                report["tg_at_2048_tok_per_s"] = tg_2048;
            }
        }

        if (!quick && max_ctx >= 4160) {
            double pp4096 = 0, tg_4096 = 0;
            st = engine.benchmark_tokens(4096, 64, false, 4, pp4096, tg_4096, acc);
            if (st) {
                std::printf("pp4096: %.2f tok/s | tg@4096: %.2f tok/s\n", pp4096, tg_4096);
                report["pp4096_tok_per_s"] = pp4096;
                report["tg_at_4096_tok_per_s"] = tg_4096;
            }
        }

        // KV Prefix Save / Load NVMe Persistence Benchmark
        {
            const std::string kv_tmp = (std::filesystem::temp_directory_path() / "sonic_bench_kv.bin").string();
            const auto ts0 = std::chrono::steady_clock::now();
            sonic::Status sv = engine.save_kv_prefix(kv_tmp);
            const auto ts1 = std::chrono::steady_clock::now();
            if (sv) {
                const auto tl0 = std::chrono::steady_clock::now();
                sonic::Status lv = engine.load_kv_prefix(kv_tmp);
                const auto tl1 = std::chrono::steady_clock::now();
                const double save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                const double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
                const auto sz = std::filesystem::file_size(kv_tmp);
                std::printf("KV Prefix NVMe Persistence (%.1f MiB): save=%.1f ms | restore=%.1f ms\n",
                            sz / (1024.0 * 1024.0), save_ms, load_ms);
                report["kv_nvme_save_ms"] = save_ms;
                report["kv_nvme_load_ms"] = load_ms;
                report["kv_nvme_mib"] = sz / (1024.0 * 1024.0);
                std::error_code ec;
                std::filesystem::remove(kv_tmp, ec);
            }
        }

        // MTP Speculative Decoding Benchmark (on realistic reasoning + coding prompts matching llama-cpp-cuda!)
        if (engine.mtp().is_loaded()) {
            sonic::GenerateRequest r1;
            r1.messages = {{"user",
                "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
                "How much does the ball cost? Show the algebra briefly and state the final answer."}};
            r1.max_tokens = tg_n;
            r1.use_mtp = true;
            r1.mtp_draft_tokens = 4;
            r1.sampling.temperature = 0.0f;
            r1.reset_kv = true;
            sonic::GenerateResult g1;
            // Warmup 1 step so draft & verify CUDA graphs are captured before timing!
            {
                sonic::GenerateRequest w = r1;
                w.max_tokens = 16;
                sonic::GenerateResult wg;
                engine.generate(w, wg);
            }
            if (engine.generate(r1, g1)) {
                const double speedup = (tg128 > 0.0) ? (g1.decode_tok_per_sec / tg128) : 1.0;
                std::printf("MTP (K=4, reasoning): %.2f tok/s | accept=%.1f%% | wall speedup=%.2fx (avg=%.2f tok/step)\n",
                            g1.decode_tok_per_sec, g1.mtp_acceptance_rate * 100.0, speedup, g1.mtp_speedup);
                report["mtp_tg_tps"] = g1.decode_tok_per_sec;
                report["mtp_tok_per_s"] = g1.decode_tok_per_sec;
                report["mtp_acceptance_rate"] = g1.mtp_acceptance_rate;
                report["mtp_speedup"] = speedup;
            }
            if (!quick) {
                sonic::GenerateRequest r2;
                r2.messages = {{"user",
                    "Write a C++20 function named popcount_u64 that counts the set bits in a uint64_t "
                    "using Brian Kernighan's bit-clearing loop (no <bit> header or compiler intrinsics), "
                    "and state its time complexity in one sentence."}};
                r2.max_tokens = 192;
                r2.use_mtp = true;
                r2.mtp_draft_tokens = 4;
                r2.sampling.temperature = 0.0f;
                r2.reset_kv = true;
                sonic::GenerateResult g2;
                if (engine.generate(r2, g2)) {
                    std::printf("MTP (K=4, coding):    %.2f tok/s | accept=%.1f%% | avg=%.2f tok/step\n",
                                g2.decode_tok_per_sec, g2.mtp_acceptance_rate * 100.0, g2.mtp_speedup);
                    report["mtp_coding_tok_per_s"] = g2.decode_tok_per_sec;
                    report["mtp_coding_acceptance_rate"] = g2.mtp_acceptance_rate;
                }
            }
        }

        const auto tel = engine.telemetry();
        report["vram_used_mib"] = tel.vram_used_bytes / (1024.0 * 1024.0);
        report["ram_cache_mib"] = tel.ram_cache_bytes / (1024.0 * 1024.0);
        report["kv_vram_mib"] = engine.kv_cache().vram_bytes() / (1024.0 * 1024.0);
    }

    // 2. Vision & Audio Multimodal Encoder Benchmarks (clean GPU cache for mmproj!)
    if (!mmproj_path.empty() && std::filesystem::exists(mmproj_path)) {
        sonic::Gemma4Multimodal mm;
        if (mm.load(mmproj_path)) {
            sonic::CudaStream mm_stream;
            mm_stream.create();
            if (mm.has_vision()) {
                sonic::MultimodalEmbeddings ve;
                // Warmup + measure
                if (!image_path.empty() && std::filesystem::exists(image_path)) {
                    mm.encode_image_file(image_path, mm_stream.get(), ve);
                    ve = sonic::MultimodalEmbeddings{};
                    if (mm.encode_image_file(image_path, mm_stream.get(), ve)) {
                        std::printf("Vision (gemma4v %s -> %d tokens x %d): %.1f ms\n",
                                    std::filesystem::path(image_path).filename().string().c_str(),
                                    ve.n_tokens, ve.proj_dim, ve.encode_ms);
                        report["vision_encode_ms"] = ve.encode_ms;
                        report["vision_tokens"] = ve.n_tokens;
                    }
                } else {
                    sonic::ImageData img;
                    img.width = 224;
                    img.height = 224;
                    img.rgb.resize(224 * 224 * 3);
                    for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = static_cast<float>(i % 256) / 255.0f;
                    mm.encode_image(img, mm_stream.get(), ve);
                    ve = sonic::MultimodalEmbeddings{};
                    if (mm.encode_image(img, mm_stream.get(), ve)) {
                        std::printf("Vision (gemma4v 224x224 -> %d tokens x %d): %.1f ms\n",
                                    ve.n_tokens, ve.proj_dim, ve.encode_ms);
                        report["vision_encode_ms"] = ve.encode_ms;
                        report["vision_tokens"] = ve.n_tokens;
                    }
                }
            }
            if (mm.has_audio()) {
                sonic::MultimodalEmbeddings ae;
                if (!audio_path.empty() && std::filesystem::exists(audio_path)) {
                    mm.encode_audio_file(audio_path, mm_stream.get(), ae);
                    ae = sonic::MultimodalEmbeddings{};
                    if (mm.encode_audio_file(audio_path, mm_stream.get(), ae)) {
                        std::printf("Audio (gemma4a %s -> %d tokens x %d): %.1f ms\n",
                                    std::filesystem::path(audio_path).filename().string().c_str(),
                                    ae.n_tokens, ae.proj_dim, ae.encode_ms);
                        report["audio_encode_ms"] = ae.encode_ms;
                        report["audio_tokens"] = ae.n_tokens;
                    }
                } else {
                    sonic::AudioData aud;
                    aud.sample_rate = 16000;
                    aud.samples.resize(32000); // 2.0s 16 kHz matching reference fixture
                    for (int i = 0; i < 32000; ++i) {
                        aud.samples[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
                    }
                    mm.encode_audio(aud, mm_stream.get(), ae);
                    ae = sonic::MultimodalEmbeddings{};
                    if (mm.encode_audio(aud, mm_stream.get(), ae)) {
                        std::printf("Audio (gemma4a 2.0s 16kHz -> %d tokens x %d): %.1f ms\n",
                                    ae.n_tokens, ae.proj_dim, ae.encode_ms);
                        report["audio_encode_ms"] = ae.encode_ms;
                        report["audio_tokens"] = ae.n_tokens;
                    }
                }
            }
        }
    }

    // 3. Compare All 4 Explicit Memory Tiers (GPU_ONLY, GPU_RAM, GPU_NVME, GPU_RAM_NVME)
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
