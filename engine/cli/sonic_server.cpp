#include "sonic/engine.h"
#include "sonic/http_server.h"
#include "sonic/ipc_server.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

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

} // namespace

int main(int argc, char** argv) {
    sonic::LoadOptions opts;
    opts.auto_discover_companions = true;
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string pipe_name;
    bool do_warmup = true;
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
        else if (a == "--tier") opts.tier_mode = parse_tier(next());
        else if (a == "--kv-dtype") opts.kv_dtype = parse_kv_dtype(next());
        else if (a == "--lm-head-q4") opts.lm_head_q4 = true;
        else if (a == "--ctx") opts.max_context = std::stoi(next());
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
                        "[--kv-dtype f16|fp8|q8|q4] [--ctx 4096] [--lm-head-q4] "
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
