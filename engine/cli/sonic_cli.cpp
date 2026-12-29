#include "sonic/engine.h"

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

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

} // namespace

int main(int argc, char** argv) {
    sonic::LoadOptions load_opts;
    sonic::GenerateRequest gen_req;
    gen_req.max_tokens = 128;
    gen_req.sampling.temperature = 0.0f;

    std::string system_prompt;
    std::string user_prompt;
    bool raw_mode = false;
    bool want_mtp = false;
    bool no_spec_explicit = false;
    bool do_warmup = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") load_opts.model_path = next();
        else if (a == "--lora") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                load_opts.lora_path = argv[++i];
            } else {
                load_opts.lora_path = "AUTO";
            }
        }
        else if (a == "--no-lora") load_opts.lora_path = "NONE";
        else if (a == "--lora-scale") load_opts.lora_scale = std::stof(next());
        else if (a == "--eagle") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                load_opts.eagle_path = argv[++i];
            } else {
                load_opts.eagle_path = "AUTO";
            }
        }
        else if (a == "--no-eagle") load_opts.eagle_path = "NONE";
        else if (a == "--mmproj") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                load_opts.mmproj_path = argv[++i];
            } else {
                load_opts.mmproj_path = "AUTO";
            }
        }
        else if (a == "--no-mmproj") load_opts.mmproj_path = "NONE";
        else if (a == "--mtp") {
            want_mtp = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                load_opts.mtp_path = argv[++i];
            } else {
                // Only auto-discover MTP companion (don't waste 1 GB VRAM on mmproj unless --image/--audio!)
                load_opts.mtp_path = "AUTO";
            }
        }
        else if (a == "--mtp-k") gen_req.mtp_draft_tokens = std::stoi(next());
        else if (a == "--spec-self") {
            want_mtp = true;
            gen_req.use_spec_hybrid = true;
        }
        else if (a == "--spec-tree") gen_req.use_spec_tree = true;
        else if (a == "--spec-hybrid") gen_req.use_spec_hybrid = true;
        else if (a == "--no-spec") {
            no_spec_explicit = true;
            want_mtp = false;
            gen_req.use_spec_tree = false;
            gen_req.use_spec_hybrid = false;
        }
        else if (a == "--no-spec-tree") gen_req.use_spec_tree = false;
        else if (a == "--no-spec-hybrid") gen_req.use_spec_hybrid = false;
        else if (a == "--warmup") do_warmup = true;
        else if (a == "--no-warmup") do_warmup = false;
        else if (a == "--prompt" || a == "-p") user_prompt = next();
        else if (a == "--system") system_prompt = next();
        else if (a == "--image") {
            gen_req.image_paths.push_back(next());
            load_opts.auto_discover_companions = true;
        }
        else if (a == "--audio") {
            gen_req.audio_paths.push_back(next());
            load_opts.auto_discover_companions = true;
        }
        else if (a == "--max-tokens" || a == "-n") gen_req.max_tokens = std::stoi(next());
        else if (a == "--temp") gen_req.sampling.temperature = std::stof(next());
        else if (a == "--top-k") gen_req.sampling.top_k = std::stoi(next());
        else if (a == "--top-p") gen_req.sampling.top_p = std::stof(next());
        else if (a == "--min-p") gen_req.sampling.min_p = std::stof(next());
        else if (a == "--repeat-penalty") gen_req.sampling.repeat_penalty = std::stof(next());
        else if (a == "--seed") gen_req.sampling.seed = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--tier") load_opts.tier_mode = parse_tier(next());
        else if (a == "--kv-dtype") load_opts.kv_dtype = parse_kv_dtype(next());
        else if (a == "--lm-head-q4") load_opts.lm_head_q4 = true;
        else if (a == "--ctx") load_opts.max_context = std::stoi(next());
        else if (a == "--think" || a == "--thinking") gen_req.enable_thinking = true;
        else if (a == "--no-thinking") gen_req.enable_thinking = false;
        else if (a == "--raw") raw_mode = true;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: sonic-cli --model <gguf|sonic|safetensors> --prompt <text> "
                        "[--lora <path|auto>] [--lora-scale <float>] [--eagle <path|auto|none>] "
                        "[--mmproj [path|auto]|--no-mmproj] [--image <path>] [--audio <wav>] "
                        "[--mtp [path]] [--spec-self] [--spec-tree] [--spec-hybrid] "
                        "[--no-spec] [--warmup] [--tier auto|gpu_only|gpu_ram|gpu_nvme|gpu_ram_nvme] "
                        "[--kv-dtype f16|fp8|q8|q4] [--ctx 4096] [--lm-head-q4] [--max-tokens 128] "
                        "[--temp 0.0] [--repeat-penalty 1.0] [--no-thinking|--thinking]\n");
            return 0;
        }
    }

    if (load_opts.model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        return 1;
    }

    sonic::SonicEngine engine;
    sonic::Status st = engine.load(load_opts);
    if (!st) {
        std::fprintf(stderr, "Error loading model: %s\n", st.message.c_str());
        return 1;
    }

    // Default-on SonicMuseEagle speculation when an EAGLE drafter is loaded and --no-spec was not passed!
    if (engine.muse_eagle().is_loaded() && !no_spec_explicit &&
        !want_mtp && !gen_req.use_spec_tree && !gen_req.use_spec_hybrid) {
        want_mtp = true;
        gen_req.use_spec_tree = true;
        gen_req.use_spec_hybrid = true;
    }

    gen_req.use_mtp = want_mtp;
    if (do_warmup) {
        const bool warmup_spec =
            (want_mtp || gen_req.use_spec_tree || gen_req.use_spec_hybrid) &&
            (engine.mtp().is_loaded() || engine.muse_eagle().is_loaded() ||
             engine.model_config().arch == sonic::ModelArch::MUSE_GLIMMER);
        sonic::GenerateRequest wreq;
        wreq.prompt = "Hi";
        wreq.sampling = gen_req.sampling;
        wreq.reuse_prefix_kv = false;
        sonic::GenerateResult wres;
        if (warmup_spec) {
            wreq.use_mtp = want_mtp;
            wreq.use_spec_tree = gen_req.use_spec_tree;
            wreq.use_spec_hybrid = gen_req.use_spec_hybrid;
            wreq.max_tokens = 8;
            (void)engine.generate(wreq, wres);
        } else {
            wreq.use_mtp = false;
            wreq.max_tokens = 2;
            (void)engine.generate(wreq, wres);
        }
        engine.kv_cache().clear();
    }
    if (raw_mode) {
        gen_req.prompt = user_prompt;
    } else {
        if (!system_prompt.empty()) {
            gen_req.messages.push_back({"system", system_prompt, "", "", 0, 0});
        }
        sonic::ChatMessage um;
        um.role = "user";
        um.content = user_prompt.empty() ? "Hello! Introduce yourself in one sentence." : user_prompt;
        um.num_images = static_cast<int>(gen_req.image_paths.size());
        um.num_audios = static_cast<int>(gen_req.audio_paths.size());
        gen_req.messages.push_back(std::move(um));
    }

    sonic::GenerateResult res;
    st = engine.generate(gen_req, res, [](const sonic::TokenDelta& d) {
        if (!d.is_eos) {
            std::fwrite(d.text.data(), 1, d.text.size(), stdout);
            std::fflush(stdout);
        }
        return true;
    });
    std::printf("\n");

    if (!st) {
        std::fprintf(stderr, "Generation error: %s\n", st.message.c_str());
        return 2;
    }

    const auto tel = engine.telemetry();
    std::fprintf(stderr,
        "\n[sonic-cli] prompt=%d tok (cached=%d) | prefill=%.1f tok/s (%.1f ms) | "
        "gen=%d tok | decode=%.2f tok/s (%.1f ms) | VRAM=%.0f/%.0f MiB | RAM=%.0f MiB | "
        "NVMe=%.2f MiB (%.2f GB/s) | graphs=%u",
        res.prompt_tokens, res.prefix_cached_tokens,
        res.prefill_tok_per_sec, res.prefill_ms,
        res.completion_tokens, res.decode_tok_per_sec, res.decode_ms,
        tel.vram_used_bytes / (1024.0 * 1024.0), tel.vram_total_bytes / (1024.0 * 1024.0),
        tel.ram_cache_bytes / (1024.0 * 1024.0),
        tel.nvme_bytes_read / (1024.0 * 1024.0), tel.nvme_bandwidth_gbps,
        tel.cuda_graph_hits);
    const auto& resolved_opts = engine.load_options();
    if (!resolved_opts.lora_path.empty()) {
        std::fprintf(stderr, " | LoRA=%s (scale=%.2f)",
                     std::filesystem::path(resolved_opts.lora_path).filename().string().c_str(),
                     static_cast<double>(resolved_opts.lora_scale));
    } else if (!load_opts.lora_path.empty() && load_opts.lora_path != "NONE") {
        std::fprintf(stderr, " | LoRA=none");
    }
    if (engine.muse_eagle().is_loaded() && !resolved_opts.eagle_path.empty()) {
        std::fprintf(stderr, " | EAGLE=%s",
                     std::filesystem::path(resolved_opts.eagle_path).filename().string().c_str());
    }
    if (engine.multimodal().is_loaded() && !resolved_opts.mmproj_path.empty()) {
        std::fprintf(stderr, " | mmproj=%s%s",
                     std::filesystem::path(resolved_opts.mmproj_path).filename().string().c_str(),
                     engine.multimodal().zero_vram_streaming() ? " (0-VRAM)" : "");
    }
    if (want_mtp && tel.mtp_loaded) {
        std::fprintf(stderr, " | MTP accept=%.1f%% speedup=%.2fx",
                     res.mtp_acceptance_rate * 100.0, res.mtp_speedup);
    } else if ((want_mtp || gen_req.use_spec_tree || gen_req.use_spec_hybrid) &&
               engine.mtp().total_drafted() > 0) {
        std::fprintf(stderr, " | %s accept=%.1f%% tau=%.2fx",
                     engine.muse_eagle().is_loaded() ? "EAGLE" : "Spec",
                     res.mtp_acceptance_rate * 100.0, res.mtp_speedup);
    }
    if (res.vision_encode_ms > 0.0) {
        std::fprintf(stderr, " | vision=%.1f ms", res.vision_encode_ms);
    }
    if (res.audio_encode_ms > 0.0) {
        std::fprintf(stderr, " | audio=%.1f ms", res.audio_encode_ms);
    }
    std::fprintf(stderr, "\n");
    return 0;
}
