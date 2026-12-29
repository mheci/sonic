#include "sonic/engine.h"
#include "sonic/json.h"

#include <cublasLt.h>
#include <cuda_fp16.h>

#include <algorithm>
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

sonic::MemoryTierMode parse_tier_bench(const std::string& s) {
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
    if (s == "k8v4" || s == "K8V4") return sonic::KV_DTYPE_K8V4;
    return sonic::KVCacheDType::F16;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string lora_path;
    float lora_scale = 1.0f;
    std::string eagle_path;
    std::string mmproj_path;
    std::string mtp_path;
    std::string image_path;
    std::string audio_path;
    std::string json_out;
    std::string custom_prompt;
    bool mmproj_explicit = false;
    bool mtp_explicit = false;
    bool spec_self = false;
    sonic::KVCacheDType kv_dtype = sonic::KVCacheDType::F16;
    sonic::MemoryTierMode tier_mode = sonic::MemoryTierMode::GPU_RAM;
    int max_ctx = 4352;
    bool quick = false;
    bool all_tiers = true;
    bool run_profile = false;
    bool lm_head_q4 = false;
    bool bench_128k = false;
    int gen_tokens_128k = 64;
    int custom_gen_tokens = 0;
    std::vector<int> depths_128k = {0, 16384, 32768, 65536, 120000};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--lora") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                lora_path = argv[++i];
            } else {
                lora_path = "AUTO";
            }
        }
        else if (a == "--no-lora") lora_path = "NONE";
        else if (a == "--lora-scale") lora_scale = std::stof(next());
        else if (a == "--eagle") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                eagle_path = argv[++i];
            } else {
                eagle_path = "AUTO";
            }
        }
        else if (a == "--no-eagle") eagle_path = "NONE";
        else if (a == "--spec-self") spec_self = true;
        else if (a == "--prompt" || a == "-p") custom_prompt = next();
        else if (a == "--max-tokens" || a == "-n") custom_gen_tokens = std::stoi(next());
        else if (a == "--mmproj") { mmproj_path = next(); mmproj_explicit = true; }
        else if (a == "--mtp") { mtp_path = next(); mtp_explicit = true; }
        else if (a == "--image") image_path = next();
        else if (a == "--audio") audio_path = next();
        else if (a == "--json-out") json_out = next();
        else if (a == "--json") {
            if (i + 1 < argc && argv[i + 1][0] != '-') json_out = argv[++i];
            else json_out = "-";
        }
        else if (a == "--tier") tier_mode = parse_tier_bench(next());
        else if (a == "--kv-dtype") kv_dtype = parse_kv_dtype(next());
        else if (a == "--lm-head-q4") lm_head_q4 = true;
        else if (a == "--no-thinking") { /* already default in bench_128k */ }
        else if (a == "--ctx") max_ctx = std::stoi(next());
        else if (a == "--quick") quick = true;
        else if (a == "--no-tiers") all_tiers = false;
        else if (a == "--profile") run_profile = true;
        else if (a == "--bench-128k") {
            bench_128k = true;
            if (max_ctx < 131072) max_ctx = 131072;
        }
        else if (a == "--gen-tokens") gen_tokens_128k = std::stoi(next());
        else if (a == "--depths") {
            depths_128k.clear();
            std::string ds = next();
            size_t pos = 0;
            while (pos < ds.size()) {
                size_t comma = ds.find(',', pos);
                std::string tok = (comma == std::string::npos) ? ds.substr(pos) : ds.substr(pos, comma - pos);
                if (!tok.empty()) depths_128k.push_back(std::stoi(tok));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: sonic-bench --model <gguf|sonic> [--lora <path|auto>] [--lora-scale <float>] "
                        "[--eagle <path|auto|none>] [--spec-self] [--prompt <text>] [--max-tokens <n>] "
                        "[--mmproj <gguf>] [--mtp <gguf>] [--image <path>] [--audio <path>] "
                        "[--tier auto|gpu_only|gpu_ram|gpu_nvme|gpu_ram_nvme] "
                        "[--kv-dtype f16|fp8|q8|q4|k8v4] [--ctx 4352] [--quick] [--no-tiers] [--profile] "
                        "[--bench-128k] [--depths 0,16384,32768,65536,120000] [--gen-tokens 64] [--no-thinking] "
                        "[--json-out <file>] [--json [file|-]]\n");
            return 0;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        return 1;
    }

    // Companion mmproj / mtp auto-discovery: SonicEngine::load safely gates mtp="AUTO" to Gemma 4;
    // keep candidate sibling mmproj_path separately and only invoke Gemma4Multimodal if arch == GEMMA4!
    std::string discovered_mmproj_path;
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path dir = fs::path(model_path).parent_path();
        if (fs::exists(dir, ec)) {
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (!e.is_regular_file() || e.path().extension() != ".gguf") continue;
                const std::string fn = e.path().filename().string();
                if (mmproj_path.empty() && discovered_mmproj_path.empty() && fn.find("mmproj") != std::string::npos) {
                    discovered_mmproj_path = e.path().string();
                }
                if (mtp_path.empty() && fn.find("mtp") != std::string::npos) {
                    mtp_path = "AUTO";
                }
            }
        }
    }
    sonic::ModelArch loaded_arch = sonic::ModelArch::UNKNOWN;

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

    if (run_profile) {
        std::printf("\n=== Kernel Microbenchmark Profiler (RTX 4060 sm_89) ===\n");
        sonic::CudaStream stream;
        stream.create();
        sonic::CublasHandle cublas;
        cublas.create(stream.get());

        auto time_ms = [&](int iters, auto&& fn) {
            for (int i = 0; i < 3; ++i) fn();
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            cudaEventRecord(ev0, stream.get());
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(ev1, stream.get());
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return static_cast<double>(ms) / iters;
        };

        // Allocate workspace + representative Gemma 4 weight tensors
        sonic::CudaBuffer d_w_q4k(10240ULL * (2560 / 256) * 144);
        sonic::CudaBuffer d_w_q4k_b(10240ULL * (2560 / 256) * 144);
        sonic::CudaBuffer d_w_q6k_down(2560ULL * (10240 / 256) * 210);
        sonic::CudaBuffer d_w_q6k_lm(262144ULL * (2560 / 256) * 210);
        sonic::CudaBuffer d_w_bf16_ple(10752ULL * 2560 * 2);
        sonic::CudaBuffer d_x(512ULL * 10240 * sizeof(float));
        sonic::CudaBuffer d_y(512ULL * 262144 * sizeof(float));
        sonic::CudaBuffer d_q8(512ULL * (10240 / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_fw(64ULL * 1024 * 1024);
        sonic::CudaBuffer d_fx(24ULL * 1024 * 1024);
        sonic::CudaBuffer d_fy(24ULL * 1024 * 1024);
        d_w_q4k.zero(); d_w_q4k_b.zero(); d_w_q6k_down.zero(); d_w_q6k_lm.zero();
        d_w_bf16_ple.zero(); d_x.zero(); d_q8.zero();

        sonic::kernels::MatmulWorkspace ws{};
        ws.cublas = cublas.get();
        ws.f16_weight_scratch = d_fw.data();
        ws.f16_weight_scratch_bytes = d_fw.size();
        ws.f16_input_scratch = d_fx.data();
        ws.f16_input_scratch_bytes = d_fx.size();
        ws.f16_output_scratch = d_fy.data();
        ws.f16_output_scratch_bytes = d_fy.size();
        ws.q8_1_scratch = d_q8.as<sonic::kernels::BlockQ8_1>();
        ws.q8_1_scratch_blocks = d_q8.size() / sizeof(sonic::kernels::BlockQ8_1);

        auto report_gemm = [&](const char* name, int M, int N, int K, size_t w_bytes, auto&& fn) {
            const double ms = time_ms(M >= 128 ? 10 : 30, fn);
            const double gbps = (static_cast<double>(w_bytes) / 1e9) / (ms / 1e3);
            const double tflops = (2.0 * M * N * K / 1e12) / (ms / 1e3);
            std::printf("  %-34s M=%4d N=%6d K=%5d | %6.3f ms | %6.1f GB/s | %6.2f TFLOP/s\n",
                        name, M, N, K, ms, gbps, tflops);
        };

        for (int M : {1, 5, 8}) {
            report_gemm("Q4_K DP4A ffn_gate", M, 10240, 2560, d_w_q4k.size(), [&]() {
                sonic::kernels::matmul_q8_1(d_w_q4k.data(), sonic::DType::Q4_K, ws.q8_1_scratch, d_y.as<float>(), M, 10240, 2560, stream.get());
            });
            report_gemm("Q4_K DP4A Gate+Up+GeGLU", M, 10240, 2560, d_w_q4k.size() * 2, [&]() {
                sonic::kernels::matmul_gate_up_geglu_q4_k_q8_1(d_w_q4k.data(), d_w_q4k_b.data(), ws.q8_1_scratch, d_y.as<float>(), M, 10240, 2560, stream.get());
            });
            report_gemm("Q6_K DP4A ffn_down", M, 2560, 10240, d_w_q6k_down.size(), [&]() {
                sonic::kernels::matmul_q8_1(d_w_q6k_down.data(), sonic::DType::Q6_K, ws.q8_1_scratch, d_y.as<float>(), M, 2560, 10240, stream.get());
            });
            report_gemm("Q6_K DP4A LM Head 262k", M, 262144, 2560, d_w_q6k_lm.size(), [&]() {
                sonic::kernels::matmul_q8_1(d_w_q6k_lm.data(), sonic::DType::Q6_K, ws.q8_1_scratch, d_y.as<float>(), M, 262144, 2560, stream.get());
            });
        }
        report_gemm("BF16 M=1 per_layer_model_proj", 1, 10752, 2560, d_w_bf16_ple.size(), [&]() {
            sonic::kernels::matmul(d_w_bf16_ple.data(), sonic::DType::BF16, d_x.as<float>(), d_y.as<float>(), 1, 10752, 2560, ws, stream.get());
        });
        report_gemm("Q4_K dequant->F16 + cuBLAS", 512, 10240, 2560, d_w_q4k.size(), [&]() {
            sonic::kernels::matmul_f16_prefill(d_w_q4k.data(), sonic::DType::Q4_K, d_fx.data(), d_fy.data(), true, 512, 10240, 2560, ws, stream.get());
        });
        report_gemm("Q6_K dequant->F16 + cuBLAS", 512, 2560, 10240, d_w_q6k_down.size(), [&]() {
            sonic::kernels::matmul_f16_prefill(d_w_q6k_down.data(), sonic::DType::Q6_K, d_fx.data(), d_fy.data(), true, 512, 2560, 10240, ws, stream.get());
        });
        report_gemm("Pure cuBLAS FP16 (no dequant)", 512, 10240, 2560, 10240ULL * 2560 * 2, [&]() {
            sonic::kernels::matmul_f16_prefill(d_fw.data(), sonic::DType::F16, d_fx.data(), d_fy.data(), true, 512, 10240, 2560, ws, stream.get());
        });
        report_gemm("Q4_K dequant_to_f16 only", 512, 10240, 2560, d_w_q4k.size(), [&]() {
            sonic::kernels::dequantize_to_f16(d_w_q4k.data(), sonic::DType::Q4_K, d_fw.data(), 10240, 2560, stream.get());
        });
        report_gemm("Q6_K dequant_to_f16 only", 512, 2560, 10240, d_w_q6k_down.size(), [&]() {
            sonic::kernels::dequantize_to_f16(d_w_q6k_down.data(), sonic::DType::Q6_K, d_fw.data(), 2560, 10240, stream.get());
        });

        // Profile NEW RepackedQ4K (242 TOPS INT8 TC) & RepackedQ6K (121 TFLOPS FP16 TC)!
        std::printf("\n--- NEW RepackedQ4K & RepackedQ6K Tensor Core / GEMV Kernels ---\n");
        sonic::CudaBuffer d_rep_q4k(sonic::kernels::repacked_q4_k_bytes(10240, 2560));
        sonic::CudaBuffer d_rep_q4k_b(sonic::kernels::repacked_q4_k_bytes(10240, 2560));
        sonic::CudaBuffer d_rep_q6k_down(sonic::kernels::repacked_q6_k_bytes(2560, 10240));
        sonic::CudaBuffer d_rep_q6k_lm(sonic::kernels::repacked_q6_k_bytes(262144, 2560));
        sonic::CudaBuffer d_fp8_sc_q4(sizeof(float));
        sonic::CudaBuffer d_fp8_sc_q6(sizeof(float));
        sonic::kernels::repack_q4_k(d_w_q4k.data(), d_rep_q4k.data(), 10240, 2560, stream.get(), d_fp8_sc_q4.as<float>());
        sonic::kernels::repack_q4_k(d_w_q4k_b.data(), d_rep_q4k_b.data(), 10240, 2560, stream.get());
        sonic::kernels::repack_q6_k(d_w_q6k_down.data(), d_rep_q6k_down.data(), 2560, 10240, stream.get(), d_fp8_sc_q6.as<float>());
        sonic::kernels::repack_q6_k(d_w_q6k_lm.data(), d_rep_q6k_lm.data(), 262144, 2560, stream.get());
        stream.synchronize();

        sonic::CudaBuffer d_q8k(1024ULL * (10240 / 256) * sizeof(sonic::kernels::BlockQ8_K));
        d_q8k.zero();
        sonic::CudaBuffer d_lt_ws(32ULL * 1024 * 1024);

        sonic::CudaBuffer d_argmax_ids(32 * sizeof(int32_t));
        sonic::CudaBuffer d_argmax_sc(64ULL * 1024);
        for (int M : {1, 5, 8, 16, 24, 32, 512}) {
            if (M == 512) {
                report_gemm("RepackedQ4K Q8_K TC ffn_gate", M, 10240, 2560, d_rep_q4k.size(), [&]() {
                    sonic::kernels::matmul_repacked_q4_k_q8_k(d_rep_q4k.data(), d_q8k.as<sonic::kernels::BlockQ8_K>(), d_fy.data(), true, M, 10240, 2560, stream.get());
                });
                report_gemm("Q4_K->FP8 + cublasLt FP8 TC", M, 10240, 2560, d_w_q4k.size(), [&]() {
                    sonic::kernels::dequant_q4_k_to_fp8_per_tensor(d_w_q4k.data(), d_fw.data(), nullptr, 10240, 2560, stream.get());
                    sonic::kernels::matmul_fp8_cublaslt_bench(d_fw.data(), d_fx.data(), d_fy.data(), M, 10240, 2560, d_lt_ws.data(), d_lt_ws.size(), stream.get());
                });
                report_gemm("Pure cublasLt FP8 TC (no dq)", M, 10240, 2560, 10240ULL * 2560, [&]() {
                    sonic::kernels::matmul_fp8_cublaslt_bench(d_fw.data(), d_fx.data(), d_fy.data(), M, 10240, 2560, d_lt_ws.data(), d_lt_ws.size(), stream.get());
                });
                report_gemm("RepackedQ4K Q8_K TC (M=1024)", 1024, 10240, 2560, d_rep_q4k.size(), [&]() {
                    sonic::kernels::matmul_repacked_q4_k_q8_k(d_rep_q4k.data(), d_q8k.as<sonic::kernels::BlockQ8_K>(), d_fy.data(), true, 1024, 10240, 2560, stream.get());
                });
                report_gemm("Q4_K->FP8 + cublasLt (M=1024)", 1024, 10240, 2560, d_w_q4k.size(), [&]() {
                    sonic::kernels::dequant_q4_k_to_fp8_per_tensor(d_w_q4k.data(), d_fw.data(), nullptr, 10240, 2560, stream.get());
                    sonic::kernels::matmul_fp8_cublaslt_bench(d_fw.data(), d_fx.data(), d_fy.data(), 1024, 10240, 2560, d_lt_ws.data(), d_lt_ws.size(), stream.get());
                });
            } else {
                report_gemm("RepackedQ4K TC/GEMV ffn_gate", M, 10240, 2560, d_rep_q4k.size(), [&]() {
                    sonic::kernels::matmul_repacked_q4_k_q8_1(d_rep_q4k.data(), ws.q8_1_scratch, d_y.data(), false, M, 10240, 2560, stream.get());
                });
            }
            if (M <= 32) {
                report_gemm("RepackedQ4K Gate+Up+GeGLU", M, 10240, 2560, d_rep_q4k.size() * 2, [&]() {
                    sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_q8_1(d_rep_q4k.data(), d_rep_q4k_b.data(), ws.q8_1_scratch, d_y.as<float>(), nullptr, M, 10240, 2560, stream.get());
                });
            }
            if (M == 1) {
                report_gemm("RepackedQ6K DP4A ffn_down", 1, 2560, 10240, d_rep_q6k_down.size(), [&]() {
                    sonic::kernels::matmul_repacked_q6_k_q8_1_m1(d_rep_q6k_down.data(), ws.q8_1_scratch, d_y.as<float>(), 2560, 10240, 0.0f, stream.get());
                });
                report_gemm("RepackedQ6K LM Head + argmax", 1, 262144, 2560, d_rep_q6k_lm.size(), [&]() {
                    sonic::kernels::matmul_repacked_q6_k_q8_1_m1(d_rep_q6k_lm.data(), ws.q8_1_scratch, d_y.as<float>(), 262144, 2560, 30.0f, stream.get());
                    sonic::kernels::argmax_batch_gpu(d_y.as<float>(), 1, 262144, d_argmax_ids.as<int32_t>(), d_argmax_sc.data(), stream.get());
                });
                report_gemm("RepackedQ6K FUSED ZeroLogit Argmax", 1, 262144, 2560, d_rep_q6k_lm.size(), [&]() {
                    sonic::kernels::matmul_repacked_q6_k_q8_1_m1_argmax(d_rep_q6k_lm.data(), ws.q8_1_scratch, d_argmax_ids.as<int32_t>(), d_argmax_sc.data(), 262144, 2560, stream.get());
                });
            } else {
                report_gemm("RepackedQ6K TC ffn_down", M, 2560, 10240, d_rep_q6k_down.size(), [&]() {
                    sonic::kernels::matmul_repacked_q6_k_f16(d_rep_q6k_down.data(), d_fx.data(), d_y.data(), false, M, 2560, 10240, 0.0f, stream.get());
                });
                if (M <= 32) {
                    report_gemm("RepackedQ6K LM Head + argmax", M, 262144, 2560, d_rep_q6k_lm.size(), [&]() {
                        sonic::kernels::matmul_repacked_q6_k_f16(d_rep_q6k_lm.data(), d_fx.data(), d_y.data(), false, M, 262144, 2560, 30.0f, stream.get());
                        sonic::kernels::argmax_batch_gpu(d_y.as<float>(), M, 262144, d_argmax_ids.as<int32_t>(), d_argmax_sc.data(), stream.get());
                    });
                    report_gemm("RepackedQ6K FUSED ZeroLogit Argmax", M, 262144, 2560, d_rep_q6k_lm.size(), [&]() {
                        sonic::kernels::matmul_repacked_q6_k_f16_argmax(d_rep_q6k_lm.data(), d_fx.data(), d_argmax_ids.as<int32_t>(), d_argmax_sc.data(), M, 262144, 2560, stream.get());
                    });
                }
            }
        }

        // --- Sprint Roofline Microbenchmarks ---
        std::printf("\n--- Roofline Microbenchmarks (FP8 Dequant, FlashAttn, L2 Top-2 LM Head, cublasLt INT8) ---\n");
        sonic::json::Value prof = sonic::json::Value::object();

        // 1. Repacked SuperTile -> FP8 Dequant Alone (read + write effective bandwidth!)
        {
            const size_t q4_rw_bytes = d_rep_q4k.size() + 10240ULL * 2560;
            const double dq4_ms = time_ms(50, [&]() {
                sonic::kernels::dequant_repacked_q4_k_to_fp8(
                    d_rep_q4k.data(), d_fw.data(), d_fp8_sc_q4.as<float>(), 10240, 2560, stream.get());
            });
            const double dq4_rw_gbps = (static_cast<double>(q4_rw_bytes) / 1e9) / (dq4_ms / 1e3);
            std::printf("  %-34s N=%6d K=%5d | %6.3f ms | %6.1f GB/s (R+W)\n",
                        "dequant_repacked_q4_k_to_fp8", 10240, 2560, dq4_ms, dq4_rw_gbps);
            prof["dequant_repacked_q4_k_to_fp8_ms"] = dq4_ms;
            prof["dequant_repacked_q4_k_to_fp8_rw_gbps"] = dq4_rw_gbps;

            const size_t q6_rw_bytes = d_rep_q6k_down.size() + 2560ULL * 10240;
            const double dq6_ms = time_ms(50, [&]() {
                sonic::kernels::dequant_repacked_q6_k_to_fp8(
                    d_rep_q6k_down.data(), d_fw.data(), d_fp8_sc_q6.as<float>(), 2560, 10240, stream.get());
            });
            const double dq6_rw_gbps = (static_cast<double>(q6_rw_bytes) / 1e9) / (dq6_ms / 1e3);
            std::printf("  %-34s N=%6d K=%5d | %6.3f ms | %6.1f GB/s (R+W)\n",
                        "dequant_repacked_q6_k_to_fp8", 2560, 10240, dq6_ms, dq6_rw_gbps);
            prof["dequant_repacked_q6_k_to_fp8_ms"] = dq6_ms;
            prof["dequant_repacked_q6_k_to_fp8_rw_gbps"] = dq6_rw_gbps;
        }

        // 2. FlashAttention Prefill (M=512, SWA hd=256 & Global hd=512) & FlashDecoding (d=512 SWA & d=2048 Global)
        {
            constexpr int N_Q_HEADS = 8;
            constexpr int N_KV_HEADS = 2;
            sonic::KVCacheConfig kv_cfg;
            kv_cfg.n_layers = 2;
            kv_cfg.n_kv_heads = N_KV_HEADS;
            kv_cfg.head_dim_swa = 256;
            kv_cfg.head_dim_global = 512;
            kv_cfg.swa_window = 512;
            kv_cfg.max_context = 2560;
            kv_cfg.page_tokens = 16;
            kv_cfg.dtype = sonic::KVCacheDType::F16;
            kv_cfg.is_swa = {true, false};
            kv_cfg.kv_source = {0, 1};

            sonic::PagedKVCache kv_prof;
            if (kv_prof.init(kv_cfg)) {
                sonic::CudaBuffer d_q_attn(512ULL * N_Q_HEADS * 512 * sizeof(float));
                sonic::CudaBuffer d_kv_init(2048ULL * N_KV_HEADS * 512 * sizeof(float));
                sonic::CudaBuffer d_o_attn(512ULL * N_Q_HEADS * 512 * sizeof(float));
                sonic::CudaBuffer d_split_attn(N_Q_HEADS * 8 * (512 + 2) * sizeof(float));
                d_q_attn.zero();
                d_kv_init.zero();
                d_o_attn.zero();

                kv_prof.append_kv(0, d_kv_init.as<float>(), d_kv_init.as<float>(), 0, 512, stream.get());
                kv_prof.append_kv(1, d_kv_init.as<float>(), d_kv_init.as<float>(), 0, 512, stream.get());
                kv_prof.set_seq_len(512, stream.get());
                stream.synchronize();

                const double fa_swa_ms = time_ms(30, [&]() {
                    sonic::kernels::flash_attention_prefill(
                        d_q_attn.as<float>(), kv_prof, 0, d_o_attn.as<float>(),
                        0, 512, N_Q_HEADS, 1.0f, stream.get(), &ws);
                });
                const double fa_glb_ms = time_ms(30, [&]() {
                    sonic::kernels::flash_attention_prefill(
                        d_q_attn.as<float>(), kv_prof, 1, d_o_attn.as<float>(),
                        0, 512, N_Q_HEADS, 1.0f, stream.get(), &ws);
                });
                const double fa_42l_ms = 35.0 * fa_swa_ms + 7.0 * fa_glb_ms;
                std::printf("  %-34s M= 512 hd=256 (SWA) | %6.3f ms/layer | 35L=%5.2f ms\n",
                            "flash_attention_prefill (SWA)", fa_swa_ms, 35.0 * fa_swa_ms);
                std::printf("  %-34s M= 512 hd=512 (Glb) | %6.3f ms/layer |  7L=%5.2f ms (42L=%5.2f ms)\n",
                            "flash_attention_prefill (Global)", fa_glb_ms, 7.0 * fa_glb_ms, fa_42l_ms);
                prof["flash_attn_prefill_m512_swa_hd256_ms"] = fa_swa_ms;
                prof["flash_attn_prefill_m512_global_hd512_ms"] = fa_glb_ms;
                prof["flash_attn_prefill_m512_42l_total_ms"] = fa_42l_ms;

                // FlashDecoding at d=512 (SWA hd=256)
                kv_prof.set_seq_len(512, stream.get());
                stream.synchronize();
                const double fd_swa_ms = time_ms(80, [&]() {
                    sonic::kernels::flash_decoding_step(
                        d_q_attn.as<float>(), kv_prof, 0, d_o_attn.as<float>(),
                        d_split_attn.as<float>(), kv_prof.d_seq_len(), N_Q_HEADS, 1.0f, stream.get());
                });
                const size_t swa_kv_logical_bytes = 2ULL * 512 * N_KV_HEADS * 256 * sizeof(__half);
                const double fd_swa_gbps = (static_cast<double>(swa_kv_logical_bytes) / 1e9) / (fd_swa_ms / 1e3);

                // FlashDecoding at d=2048 (Global hd=512)
                kv_prof.append_kv(1, d_kv_init.as<float>(), d_kv_init.as<float>(), 512, 1536, stream.get());
                kv_prof.set_seq_len(2048, stream.get());
                stream.synchronize();
                const double fd_glb_ms = time_ms(80, [&]() {
                    sonic::kernels::flash_decoding_step(
                        d_q_attn.as<float>(), kv_prof, 1, d_o_attn.as<float>(),
                        d_split_attn.as<float>(), kv_prof.d_seq_len(), N_Q_HEADS, 1.0f, stream.get());
                });
                const size_t glb_kv_logical_bytes = 2ULL * 2048 * N_KV_HEADS * 512 * sizeof(__half);
                const double fd_glb_gbps = (static_cast<double>(glb_kv_logical_bytes) / 1e9) / (fd_glb_ms / 1e3);
                const double fd_42l_ms = 35.0 * fd_swa_ms + 7.0 * fd_glb_ms;

                std::printf("  %-34s d= 512 hd=256 (SWA) | %6.3f ms (%5.1f us) | %6.1f GB/s logical KV\n",
                            "flash_decoding_step (SWA)", fd_swa_ms, fd_swa_ms * 1e3, fd_swa_gbps);
                std::printf("  %-34s d=2048 hd=512 (Glb) | %6.3f ms (%5.1f us) | %6.1f GB/s logical KV | 42L=%5.2f ms\n",
                            "flash_decoding_step (Global)", fd_glb_ms, fd_glb_ms * 1e3, fd_glb_gbps, fd_42l_ms);
                prof["flash_decoding_d512_swa_ms"] = fd_swa_ms;
                prof["flash_decoding_d2048_global_ms"] = fd_glb_ms;
                prof["flash_decoding_42l_total_ms"] = fd_42l_ms;
            }
        }

        // 3. Assistant LM Head L2 Roofline Check: N=262144, K=256 (37.75 MB -> GDDR6) vs N=49152, K=256 (7.08 MB -> 24 MiB L2!)
        {
            sonic::CudaBuffer d_q4_qs(262144ULL * (256 / 32) * 16);
            sonic::CudaBuffer d_q4_sc(262144ULL * (256 / 32) * sizeof(uint16_t));
            sonic::CudaBuffer d_top2_sc(64ULL * 1024);
            sonic::CudaBuffer d_top2_ids(16 * sizeof(int32_t));
            sonic::CudaBuffer d_top2_mrg(4 * sizeof(float));
            d_q4_qs.zero();
            d_q4_sc.zero();

            const size_t full_bytes = 262144ULL * (256 / 32) * (16 + sizeof(uint16_t));
            const size_t short_bytes = 49152ULL * (256 / 32) * (16 + sizeof(uint16_t));
            int32_t* p_ids = d_top2_ids.as<int32_t>();

            const double top2_262k_ms = time_ms(80, [&]() {
                sonic::kernels::matmul_q4_g32_lm_top2_m1(
                    d_q4_qs.data(), d_q4_sc.data(), d_x.as<float>(), 262144, 256,
                    d_top2_sc.data(), p_ids, p_ids + 1, p_ids + 2, d_top2_mrg.as<float>(), stream.get());
            });
            const double top2_49k_ms = time_ms(200, [&]() {
                sonic::kernels::matmul_q4_g32_lm_top2_m1(
                    d_q4_qs.data(), d_q4_sc.data(), d_x.as<float>(), 49152, 256,
                    d_top2_sc.data(), p_ids, p_ids + 1, p_ids + 2, d_top2_mrg.as<float>(), stream.get());
            });
            const double gbps_262k = (static_cast<double>(full_bytes) / 1e9) / (top2_262k_ms / 1e3);
            const double gbps_49k  = (static_cast<double>(short_bytes) / 1e9) / (top2_49k_ms / 1e3);
            std::printf("  %-34s N=262144 K=256 (37.7MB GDDR6) | %6.3f ms | %6.1f GB/s | K=10: %5.2f ms\n",
                        "matmul_q4_g32_lm_top2_m1 (Full)", top2_262k_ms, gbps_262k, 10.0 * top2_262k_ms);
            std::printf("  %-34s N= 49152 K=256 ( 7.1MB L2!)   | %6.3f ms | %6.1f GB/s | K=10: %5.2f ms (%.2fx!)\n",
                        "matmul_q4_g32_lm_top2_m1 (L2)", top2_49k_ms, gbps_49k, 10.0 * top2_49k_ms,
                        (top2_49k_ms > 0.0) ? (top2_262k_ms / top2_49k_ms) : 0.0);
            prof["lm_top2_q4g32_262k_ms"] = top2_262k_ms;
            prof["lm_top2_q4g32_262k_gbps"] = gbps_262k;
            prof["lm_top2_q4g32_49k_l2_ms"] = top2_49k_ms;
            prof["lm_top2_q4g32_49k_l2_gbps"] = gbps_49k;
        }

        // 4. Pure cublasLt INT8 Tensor Core Roofline (CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I)
        //    vs Pure cublasLt FP8 Tensor Core at M=512 (and M=1024), N=10240, K=2560!
        {
            sonic::CudaBuffer d_i8_w(10240ULL * 2560);
            sonic::CudaBuffer d_i8_x(1024ULL * 2560);
            sonic::CudaBuffer d_i32_y(1024ULL * 10240 * sizeof(int32_t));
            d_i8_w.zero();
            d_i8_x.zero();
            d_i32_y.zero();

            const double fp8_m512_ms = time_ms(20, [&]() {
                sonic::kernels::matmul_fp8_cublaslt_bench(
                    d_fw.data(), d_fx.data(), d_fy.data(), 512, 10240, 2560, d_lt_ws.data(), d_lt_ws.size(), stream.get());
            });
            const double fp8_m512_tflops = (2.0 * 512.0 * 10240.0 * 2560.0 / 1e12) / (fp8_m512_ms / 1e3);
            prof["cublaslt_fp8_m512_tflops"] = fp8_m512_tflops;

            cublasLtHandle_t lt_i8 = nullptr;
            if (cublasLtCreate(&lt_i8) == CUBLAS_STATUS_SUCCESS && lt_i8 != nullptr) {
                for (int M_i8 : {512, 1024}) {
                    constexpr int N_i8 = 10240;
                    constexpr int K_i8 = 2560;
                    cublasLtMatmulDesc_t op_desc = nullptr;
                    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
                    cublasLtMatmulPreference_t pref = nullptr;

                    cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
                    cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
                    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
                    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

                    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, K_i8, N_i8, K_i8);
                    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, K_i8, M_i8, K_i8);
                    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, N_i8, M_i8, N_i8);

                    const size_t ws_cap = d_lt_ws.size();
                    cublasLtMatmulPreferenceCreate(&pref);
                    cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));

                    cublasLtMatmulHeuristicResult_t heurs[16]{};
                    int returned = 0;
                    cublasLtMatmulAlgoGetHeuristic(
                        lt_i8, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 16, heurs, &returned);

                    const int32_t alpha = 1, beta = 0;
                    int best_idx = -1;
                    double best_ms = 1e30;
                    for (int h = 0; h < returned; ++h) {
                        if (heurs[h].workspaceSize > ws_cap) continue;
                        cublasStatus_t tst = cublasLtMatmul(
                            lt_i8, op_desc, &alpha,
                            d_i8_w.data(), a_desc, d_i8_x.data(), b_desc,
                            &beta, d_i32_y.data(), c_desc, d_i32_y.data(), c_desc,
                            &heurs[h].algo, d_lt_ws.data(), ws_cap, stream.get());
                        if (tst != CUBLAS_STATUS_SUCCESS) continue;
                        const double h_ms = time_ms(6, [&]() {
                            cublasLtMatmul(
                                lt_i8, op_desc, &alpha,
                                d_i8_w.data(), a_desc, d_i8_x.data(), b_desc,
                                &beta, d_i32_y.data(), c_desc, d_i32_y.data(), c_desc,
                                &heurs[h].algo, d_lt_ws.data(), ws_cap, stream.get());
                        });
                        if (h_ms < best_ms) {
                            best_ms = h_ms;
                            best_idx = h;
                        }
                    }

                    if (best_idx >= 0) {
                        const cublasLtMatmulAlgo_t best_algo = heurs[best_idx].algo;
                        const double i8_ms = time_ms(30, [&]() {
                            cublasLtMatmul(
                                lt_i8, op_desc, &alpha,
                                d_i8_w.data(), a_desc, d_i8_x.data(), b_desc,
                                &beta, d_i32_y.data(), c_desc, d_i32_y.data(), c_desc,
                                &best_algo, d_lt_ws.data(), ws_cap, stream.get());
                        });
                        const double i8_tops = (2.0 * M_i8 * N_i8 * K_i8 / 1e12) / (i8_ms / 1e3);
                        const double vs_fp8 = (fp8_m512_tflops > 0.0) ? (i8_tops / fp8_m512_tflops) : 0.0;
                        std::printf("  %-34s M=%4d N=%6d K=%5d | %6.3f ms | %6.2f TOPS (%.2fx vs FP8 %.1f TFLOP/s, algos=%d)\n",
                                    "Pure cublasLt INT8 TC (R_32I)", M_i8, N_i8, K_i8,
                                    i8_ms, i8_tops, vs_fp8, fp8_m512_tflops, returned);
                        if (M_i8 == 512) {
                            prof["cublaslt_int8_m512_ms"] = i8_ms;
                            prof["cublaslt_int8_m512_tops"] = i8_tops;
                            prof["cublaslt_int8_vs_fp8_ratio"] = vs_fp8;
                        } else {
                            prof["cublaslt_int8_m1024_ms"] = i8_ms;
                            prof["cublaslt_int8_m1024_tops"] = i8_tops;
                        }
                    } else {
                        std::printf("  Pure cublasLt INT8 TC (M=%d): no valid heuristic returned (returned=%d)\n",
                                    M_i8, returned);
                    }

                    cublasLtMatmulPreferenceDestroy(pref);
                    cublasLtMatrixLayoutDestroy(c_desc);
                    cublasLtMatrixLayoutDestroy(b_desc);
                    cublasLtMatrixLayoutDestroy(a_desc);
                    cublasLtMatmulDescDestroy(op_desc);
                }
                cublasLtDestroy(lt_i8);
            }
        }

        report["profile"] = std::move(prof);
        if (!json_out.empty()) {
            const std::string dumped = report.dump();
            if (json_out == "-") {
                std::printf("\n%s\n", dumped.c_str());
            } else {
                std::ofstream ofs(json_out, std::ios::binary);
                ofs << dumped << "\n";
                std::printf("Wrote JSON profile report to %s\n", json_out.c_str());
            }
        }
        return 0;
    }

    if (bench_128k) {
        sonic::SonicEngine engine;
        sonic::LoadOptions opts;
        opts.model_path = model_path;
        opts.lora_path = lora_path;
        opts.lora_scale = lora_scale;
        opts.eagle_path = eagle_path;
        opts.mtp_path = mtp_explicit ? mtp_path : (mtp_path.empty() ? "" : "AUTO");
        opts.auto_discover_companions = false;
        opts.tier_mode = tier_mode;
        opts.kv_dtype = kv_dtype;
        opts.lm_head_q4 = lm_head_q4;
        opts.max_context = max_ctx;

        const auto t_load0 = std::chrono::steady_clock::now();
        sonic::Status st = engine.load(opts);
        const auto t_load1 = std::chrono::steady_clock::now();
        if (!st) {
            std::fprintf(stderr, "Failed to load model for 128K bench: %s\n", st.message.c_str());
            return 1;
        }
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const auto tel0 = engine.telemetry();
        const double weights_mib = engine.memory_manager().vram_allocated_bytes() / (1024.0 * 1024.0);
        const double kv_mib = engine.kv_cache().vram_bytes() / (1024.0 * 1024.0);
        const double mtp_mib = engine.mtp().vram_bytes() / (1024.0 * 1024.0);
        const double vram_used_mib = tel0.vram_used_bytes / (1024.0 * 1024.0);
        const double ram_mib = tel0.ram_cache_bytes / (1024.0 * 1024.0);
        std::printf("\n=== Sonic 128K Context Depth Sweep (ctx=%d, tier=%s, kv=%d) ===\n",
                    max_ctx, tier_str(tier_mode), static_cast<int>(kv_dtype));
        std::printf("Load=%.1f ms | Weights=%.1f MiB | KV=%.1f MiB | MTP=%.1f MiB | TotalVRAM=%.0f/%.0f MiB | RAM=%.0f MiB\n",
                    load_ms, weights_mib, kv_mib, mtp_mib, vram_used_mib,
                    tel0.vram_total_bytes / (1024.0 * 1024.0), ram_mib);

        // Warmup CUDA graphs on a tiny prompt before timing!
        {
            sonic::GenerateRequest w;
            w.messages = {{"user", "Hello"}};
            w.max_tokens = 12;
            w.sampling.temperature = 0.0f;
            w.enable_thinking = false;
            w.reset_kv = true;
            w.use_mtp = false;
            sonic::GenerateResult wr;
            engine.generate(w, wr);
            if (engine.mtp().is_loaded()) {
                w.use_mtp = true;
                w.use_spec_tree = true;
                engine.generate(w, wr);
                w.use_spec_hybrid = true;
                engine.generate(w, wr);
            }
            engine.kv_cache().clear();
        }

        // Build deterministic varied technical haystack prefix (with unique embedded passkey needle!)
        static const char* const kParaTemplates[8] = {
            "Log %05d [paged-kv]: Compacted 4 KiB-aligned page tables across 24 Ada SMs; measured %d active slots at %.1f GB/s.\n",
            "Log %05d [flash-tc]: Executed shared-KV multi-query Tensor Core split-KV attention over %d windows with %.1f us sync.\n",
            "Log %05d [supertile]: Repacked Q4_K and Q6_K weight tiles into 64B-aligned cache lines across %d groups (%.1f TFLOP/s).\n",
            "Log %05d [mtp-tree]: Drafted adaptive spine-and-sibling speculative candidates over %d steps with %.1f%% acceptance.\n",
            "Log %05d [nvme-iocp]: Streamed overlapped 4 KiB direct I/O blocks through pinned host staging (%d queues, %.1f GB/s).\n",
            "Log %05d [cuda-graph]: Replayed zero-sync full-layer decode graph with %d captured nodes and %.1f us launch overhead.\n",
            "Log %05d [sandbox]: Verified AppContainer token confinement and SHA-256 audit chain across %d events (%.1f ms).\n",
            "Log %05d [swa-ring]: Rotated sliding-window ring buffers across 35 local layers covering %d tokens at %.1f%% L2 hit.\n",
        };
        std::string haystack_prefix;
        haystack_prefix.reserve(static_cast<size_t>(max_ctx) * 5);
        int cur_est_tokens = 0;
        int sec_id = 0;
        const std::string needle_line =
            "CRITICAL ARCHIVE RECORD: The unique Sonic 128K verification passkey is NOVA-8472-QUARTZ.\n";
        bool needle_inserted = false;
        const int para_tok_est = std::max(1, static_cast<int>(
            engine.tokenizer().encode(
                "Log 00001 [paged-kv]: Compacted 4 KiB-aligned page tables across 24 Ada SMs; measured 512 active slots at 241.5 GB/s.\n",
                false, false).size()));

        auto ensure_prefix_tokens = [&](int target_depth) {
            if (target_depth <= 0) return;
            char buf[512];
            while (cur_est_tokens + para_tok_est <= target_depth) {
                if (!needle_inserted && cur_est_tokens >= 12000) {
                    haystack_prefix.append(needle_line);
                    cur_est_tokens += 24;
                    needle_inserted = true;
                }
                const int tmpl = sec_id & 7;
                std::snprintf(buf, sizeof(buf), kParaTemplates[tmpl],
                              sec_id, 64 + ((sec_id * 37) % 960), 12.5 + ((sec_id * 19) % 240));
                ++sec_id;
                haystack_prefix.append(buf);
                cur_est_tokens += para_tok_est;
            }
            cur_est_tokens = static_cast<int>(engine.tokenizer().encode(haystack_prefix, false, false).size());
        };

        const std::string question =
            "\nFirst state the exact Sonic 128K verification passkey from the archive above on line 1, "
            "then write a concise C++20 function named popcount_u64 that counts set bits in a uint64_t "
            "using Brian Kernighan's loop.";

        sonic::json::Value sweep_arr = sonic::json::Value::array();
        bool first_depth = true;
        for (int depth : depths_128k) {
            if (depth >= max_ctx - gen_tokens_128k - 128) continue;
            ensure_prefix_tokens(depth);

            std::string full_user_msg;
            if (depth > 0) {
                full_user_msg.reserve(haystack_prefix.size() + question.size() + 32);
                full_user_msg.append(haystack_prefix);
                full_user_msg.append(question);
            } else {
                full_user_msg =
                    "Write a concise C++20 function named popcount_u64 that counts set bits in a uint64_t "
                    "using Brian Kernighan's loop, and state its time complexity in one sentence.";
            }

            // 0. Prime the prefix KV cache cleanly (delta-only prefill!) so tg, tree, and hybrid
            //    all start from the exact same cached prefix state for strict lossless parity!
            sonic::GenerateRequest r_prime;
            r_prime.messages = {{"user", full_user_msg}};
            r_prime.max_tokens = 1;
            r_prime.sampling.temperature = 0.0f;
            r_prime.enable_thinking = false;
            r_prime.use_mtp = false;
            r_prime.reset_kv = first_depth;
            r_prime.reuse_prefix_kv = !first_depth;
            first_depth = false;
            sonic::GenerateResult res_prime;
            st = engine.generate(r_prime, res_prime);
            if (!st) {
                std::fprintf(stderr, "128K bench prime failed at d=%d: %s\n", depth, st.message.c_str());
                return 2;
            }

            // 1. Single-token baseline decode (from exact cached prefix!)
            sonic::GenerateRequest r_tg = r_prime;
            r_tg.max_tokens = gen_tokens_128k;
            r_tg.reset_kv = false;
            r_tg.reuse_prefix_kv = true;

            sonic::GenerateResult res_tg;
            st = engine.generate(r_tg, res_tg);
            if (!st) {
                std::fprintf(stderr, "128K bench tg failed at d=%d: %s\n", depth, st.message.c_str());
                return 2;
            }
            res_tg.prefill_tok_per_sec = res_prime.prefill_tok_per_sec;
            res_tg.prefix_cached_tokens = res_prime.prefix_cached_tokens;

            // 2. MTP-Tree M=16 (reuses 100% of depth KV cache!)
            sonic::GenerateResult res_tree;
            bool tree_exact = false;
            if (engine.mtp().is_loaded()) {
                sonic::GenerateRequest r_tree = r_tg;
                r_tree.use_mtp = true;
                r_tree.use_spec_tree = true;
                r_tree.reset_kv = false;
                r_tree.reuse_prefix_kv = true;
                if (engine.generate(r_tree, res_tree)) {
                    tree_exact = (res_tree.generated_tokens == res_tg.generated_tokens);
                }
            }

            // 3. Hybrid Suffix+Tree (reuses 100% of depth KV cache!)
            sonic::GenerateResult res_hyb;
            bool hyb_exact = false;
            if (engine.mtp().is_loaded()) {
                sonic::GenerateRequest r_hyb = r_tg;
                r_hyb.use_mtp = true;
                r_hyb.use_spec_tree = true;
                r_hyb.use_spec_hybrid = true;
                r_hyb.reset_kv = false;
                r_hyb.reuse_prefix_kv = true;
                if (engine.generate(r_hyb, res_hyb)) {
                    hyb_exact = (res_hyb.generated_tokens == res_tg.generated_tokens);
                }
            }

            // 4. Stochastic Leviathan MTP (temp=0.7, top_p=0.95, top_k=64 — exact rejection sampling!)
            sonic::GenerateResult res_stoch;
            if (engine.mtp().is_loaded()) {
                sonic::GenerateRequest r_st = r_tg;
                r_st.use_mtp = true;
                r_st.use_spec_tree = true;
                r_st.mtp_draft_tokens = 8;
                r_st.sampling.temperature = 0.7f;
                r_st.sampling.top_p = 0.95f;
                r_st.sampling.top_k = 64;
                r_st.sampling.seed = 42;
                r_st.reset_kv = false;
                r_st.reuse_prefix_kv = true;
                engine.generate(r_st, res_stoch);
            }

            const bool has_needle = (depth >= 16384) && (res_tg.text.find("NOVA-8472-QUARTZ") != std::string::npos);
            const auto tel = engine.telemetry();
            std::printf("d=%6d (ptok=%6d, cached=%6d) | pp=%7.1f | tg=%6.2f | tree=%6.2f (%.2fx, exact=%s) | hyb=%6.2f (%.2fx, exact=%s) | stoch=%6.2f (%.2fx) | VRAM=%.0f MiB%s\n",
                        depth, res_tg.prompt_tokens, res_tg.prefix_cached_tokens,
                        res_tg.prefill_tok_per_sec,
                        res_tg.decode_tok_per_sec,
                        res_tree.decode_tok_per_sec, res_tree.mtp_speedup, tree_exact ? "YES" : "NO",
                        res_hyb.decode_tok_per_sec, res_hyb.mtp_speedup, hyb_exact ? "YES" : "NO",
                        res_stoch.decode_tok_per_sec, res_stoch.mtp_speedup,
                        tel.vram_used_bytes / (1024.0 * 1024.0),
                        (depth >= 16384) ? (has_needle ? " | NIAH=PASS" : " | NIAH=MISS") : "");
            if (depth >= 16384 && !has_needle) {
                std::string snip = res_tg.text.substr(0, 140);
                for (char& ch : snip) if (ch == '\n' || ch == '\r') ch = ' ';
                std::printf("   [NIAH_MISS_OUT d=%d]: %s\n", depth, snip.c_str());
            }
            auto debug_exact_enabled = []() -> bool {
#ifdef _WIN32
                char* buf = nullptr;
                size_t len = 0;
                const bool on = (_dupenv_s(&buf, &len, "SONIC_DEBUG_EXACT") == 0 && buf != nullptr && buf[0] != '\0');
                if (buf) std::free(buf);
                return on;
#else
                const char* v = std::getenv("SONIC_DEBUG_EXACT");
                return v != nullptr && v[0] != '\0';
#endif
            };
            if (debug_exact_enabled() && !tree_exact && !res_tree.generated_tokens.empty()) {
                size_t diff_i = 0;
                const size_t min_n = std::min(res_tg.generated_tokens.size(), res_tree.generated_tokens.size());
                while (diff_i < min_n && res_tg.generated_tokens[diff_i] == res_tree.generated_tokens[diff_i]) ++diff_i;
                std::printf("   [EXACT_DIFF d=%d] first_diff=%zu/%zu (tg=%d vs tree=%d)\n",
                            depth, diff_i, min_n,
                            (diff_i < res_tg.generated_tokens.size()) ? res_tg.generated_tokens[diff_i] : -1,
                            (diff_i < res_tree.generated_tokens.size()) ? res_tree.generated_tokens[diff_i] : -1);
            }
            std::fflush(stdout);

            sonic::json::Value row = sonic::json::Value::object();
            row["target_depth"] = depth;
            row["prompt_tokens"] = res_tg.prompt_tokens;
            row["cached_tokens"] = res_tg.prefix_cached_tokens;
            row["prefill_tps"] = res_tg.prefill_tok_per_sec;
            row["tg_tps"] = res_tg.decode_tok_per_sec;
            row["tree_tps"] = res_tree.decode_tok_per_sec;
            row["tree_avg_tok_per_step"] = res_tree.mtp_speedup;
            row["tree_exact"] = tree_exact;
            row["hybrid_tps"] = res_hyb.decode_tok_per_sec;
            row["hybrid_avg_tok_per_step"] = res_hyb.mtp_speedup;
            row["hybrid_exact"] = hyb_exact;
            row["vram_used_mib"] = tel.vram_used_bytes / (1024.0 * 1024.0);
            row["niah_pass"] = has_needle;
            sweep_arr.push_back(std::move(row));
        }

        report["bench_128k"] = std::move(sweep_arr);
        report["weights_vram_mib"] = weights_mib;
        report["kv_vram_mib"] = kv_mib;
        report["mtp_vram_mib"] = mtp_mib;
        report["vram_used_mib"] = vram_used_mib;
        report["ram_cache_mib"] = ram_mib;
        if (!json_out.empty()) {
            const std::string dumped = report.dump();
            if (json_out == "-") {
                std::printf("\n%s\n", dumped.c_str());
            } else {
                std::ofstream ofs(json_out, std::ios::binary);
                ofs << dumped << "\n";
            }
        }
        return 0;
    }

    // 1. Core LLM Prefill / Decode / Context Scaling / MTP / KV Persistence under requested tier
    //    (Does NOT load 946 MiB mmproj during text benchmarks -> zero WDDM VRAM paging, matching llama-bench!)
    {
        sonic::SonicEngine engine;
        sonic::LoadOptions opts;
        opts.model_path = model_path;
        opts.lora_path = lora_path;
        opts.lora_scale = lora_scale;
        opts.eagle_path = eagle_path;
        opts.mtp_path = mtp_explicit ? mtp_path : (mtp_path.empty() ? "" : "AUTO");
        opts.auto_discover_companions = false;
        opts.tier_mode = tier_mode;
        opts.kv_dtype = kv_dtype;
        opts.lm_head_q4 = lm_head_q4;
        opts.max_context = max_ctx;

        const auto t_load0 = std::chrono::steady_clock::now();
        sonic::Status st = engine.load(opts);
        const auto t_load1 = std::chrono::steady_clock::now();
        if (!st) {
            std::fprintf(stderr, "Failed to load model: %s\n", st.message.c_str());
            return 1;
        }
        loaded_arch = engine.model_config().arch;
        const double cold_load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        report["load_ms"] = cold_load_ms;
        report["arch"] = engine.model_config().arch_name;
        report["model_name"] = engine.model_config().model_name;
        const auto& resolved_opts = engine.load_options();
        report["lora_path"] = resolved_opts.lora_path;
        report["lora_scale"] = resolved_opts.lora_scale;
        report["eagle_path"] = resolved_opts.eagle_path;
        report["eagle_loaded"] = engine.muse_eagle().is_loaded();
        std::printf("Model: %s (arch=%s, layers=%d, vocab=%d) | Cold Load: %.1f ms",
                    engine.model_config().model_name.c_str(),
                    engine.model_config().arch_name.c_str(),
                    engine.model_config().n_layers,
                    engine.model_config().n_vocab,
                    cold_load_ms);
        if (!resolved_opts.lora_path.empty()) {
            std::printf(" | LoRA: %s (scale=%.2f)",
                        std::filesystem::path(resolved_opts.lora_path).filename().string().c_str(),
                        static_cast<double>(resolved_opts.lora_scale));
        }
        if (engine.muse_eagle().is_loaded() && !resolved_opts.eagle_path.empty()) {
            std::printf(" | EAGLE: %s",
                        std::filesystem::path(resolved_opts.eagle_path).filename().string().c_str());
        }
        std::printf("\n");

        const double nvme_gbps = engine.memory_manager().benchmark_nvme_bandwidth(0, 128ULL * 1024 * 1024);
        report["nvme_direct_4k_gbps"] = nvme_gbps;
        std::printf("Direct 4 KiB Overlapped NVMe Read Bandwidth (QD=8): %.2f GB/s\n", nvme_gbps);

        double pp53 = 0, pp64 = 0, pp512 = 0, tg128 = 0, acc = 0;
        const int tg_n = quick ? 64 : 128;
        for (int rep = 0; rep < (quick ? 1 : 2); ++rep) {
            double p53 = 0, p64 = 0, g = 0;
            if (engine.benchmark_tokens(53, 0, false, 4, p53, g, acc) && p53 > pp53) pp53 = p53;
            if (engine.benchmark_tokens(64, 0, false, 4, p64, g, acc) && p64 > pp64) pp64 = p64;
        }
        const double pp53_ms = (pp53 > 0.0) ? (53000.0 / pp53) : 0.0;
        const double pp64_ms = (pp64 > 0.0) ? (64000.0 / pp64) : 0.0;
        std::printf("pp53 (short chat): %.2f tok/s (%.2f ms) | pp64: %.2f tok/s (%.2f ms)\n",
                    pp53, pp53_ms, pp64, pp64_ms);
        report["pp53_tps"] = pp53;
        report["pp53_tok_per_s"] = pp53;
        report["pp53_ms"] = pp53_ms;
        report["pp64_tps"] = pp64;
        report["pp64_tok_per_s"] = pp64;
        report["pp64_ms"] = pp64_ms;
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

                // Deep Linear MTP K=8 (L2-pinned FP8 4L assistant + 37.7 MB Q4_G32 LM head!)
                {
                    sonic::GenerateRequest r8 = r1;
                    r8.mtp_draft_tokens = 8;
                    sonic::GenerateRequest w8 = r8; w8.max_tokens = 16; sonic::GenerateResult wg;
                    engine.generate(w8, wg);
                    sonic::GenerateResult g8;
                    if (engine.generate(r8, g8)) {
                        std::printf("MTP (K=8, reasoning): %.2f tok/s | accept=%.1f%% | avg=%.2f tok/step\n",
                                    g8.decode_tok_per_sec, g8.mtp_acceptance_rate * 100.0, g8.mtp_speedup);
                        report["mtp_k8_reasoning_tok_per_s"] = g8.decode_tok_per_sec;
                    }
                    sonic::GenerateRequest r8c = r2;
                    r8c.mtp_draft_tokens = 8;
                    sonic::GenerateResult g8c;
                    if (engine.generate(r8c, g8c)) {
                        std::printf("MTP (K=8, coding):    %.2f tok/s | accept=%.1f%% | avg=%.2f tok/step\n",
                                    g8c.decode_tok_per_sec, g8c.mtp_acceptance_rate * 100.0, g8c.mtp_speedup);
                        report["mtp_k8_coding_tok_per_s"] = g8c.decode_tok_per_sec;
                    }
                }

                // 16-Node Spine+Sibling Tree Speculation (1 root + 8 spine + 7 top-2 siblings in ONE M=16 pass!)
                {
                    sonic::GenerateRequest rt = r1;
                    rt.use_spec_tree = true;
                    sonic::GenerateRequest wt = rt; wt.max_tokens = 16; sonic::GenerateResult wg;
                    engine.generate(wt, wg);
                    sonic::GenerateResult gt;
                    if (engine.generate(rt, gt)) {
                        std::printf("MTP-Tree (M=16, reasoning): %.2f tok/s | accept=%.1f%% | avg=%.2f tok/step | exact=%s\n",
                                    gt.decode_tok_per_sec, gt.mtp_acceptance_rate * 100.0, gt.mtp_speedup,
                                    (gt.text == g1.text) ? "YES" : "NO");
                        report["mtp_tree_reasoning_tok_per_s"] = gt.decode_tok_per_sec;
                    }
                    sonic::GenerateRequest rtc = r2;
                    rtc.use_spec_tree = true;
                    sonic::GenerateResult gtc;
                    if (engine.generate(rtc, gtc)) {
                        std::printf("MTP-Tree (M=16, coding):    %.2f tok/s | accept=%.1f%% | avg=%.2f tok/step | exact=%s\n",
                                    gtc.decode_tok_per_sec, gtc.mtp_acceptance_rate * 100.0, gtc.mtp_speedup,
                                    (gtc.text == g2.text) ? "YES" : "NO");
                        report["mtp_tree_coding_tok_per_s"] = gtc.decode_tok_per_sec;
                    }
                }

                // Lossless Hybrid Suffix-Automaton + MTP-Tree across realistic agent workloads!
                {
                    auto run_hybrid_case = [&](const char* label, const char* key, const std::string& prompt, int max_tok) {
                        sonic::GenerateRequest req_ref;
                        req_ref.messages = {{"user", prompt}};
                        req_ref.max_tokens = max_tok;
                        req_ref.sampling.temperature = 0.0f;
                        req_ref.reset_kv = true;
                        sonic::GenerateResult res_ref;
                        engine.generate(req_ref, res_ref);

                        sonic::GenerateRequest req_hyb = req_ref;
                        req_hyb.use_mtp = true;
                        req_hyb.use_spec_tree = true;
                        req_hyb.use_spec_hybrid = true;
                        sonic::GenerateResult res_hyb;
                        if (engine.generate(req_hyb, res_hyb)) {
                            std::printf("Hybrid Suffix+Tree (%-11s): %.2f tok/s | avg=%.2f tok/step | exact=%s\n",
                                        label, res_hyb.decode_tok_per_sec, res_hyb.mtp_speedup,
                                        (res_hyb.text == res_ref.text) ? "YES" : "NO");
                            report[key] = res_hyb.decode_tok_per_sec;
                        }
                    };
                    run_hybrid_case("code-edit", "hybrid_code_edit_tok_per_s",
                        "Refactor the following C++20 struct so `resize` returns `bool` instead of `void` "
                        "and checks `new_cap <= max_cap`, keeping all other comments, names, and methods verbatim:\n"
                        "```cpp\n"
                        "struct RingBuffer {\n"
                        "    std::vector<uint8_t> data;\n"
                        "    size_t head = 0;\n"
                        "    size_t tail = 0;\n"
                        "    size_t max_cap = 65536;\n"
                        "    // Reset read and write cursors without freeing memory\n"
                        "    void clear() { head = 0; tail = 0; }\n"
                        "    // Resize backing storage to new_cap bytes\n"
                        "    void resize(size_t new_cap) { data.resize(new_cap); clear(); }\n"
                        "    // Return current byte capacity\n"
                        "    size_t capacity() const { return data.size(); }\n"
                        "};\n"
                        "```", 200);
                    run_hybrid_case("json-schema", "hybrid_json_tok_per_s",
                        "Convert these 4 service entries into a compact JSON array preserving every field name and value verbatim:\n"
                        "1. name=sonic-engine, port=11434, tier=GPU_RAM_NVME, status=healthy, kv_dtype=FP8_E4M3\n"
                        "2. name=sonic-daemon, port=11435, tier=GPU_RAM, status=healthy, kv_dtype=F16\n"
                        "3. name=sonic-studio, port=11436, tier=GPU_ONLY, status=healthy, kv_dtype=F16\n"
                        "4. name=sonic-worker, port=11437, tier=GPU_RAM_NVME, status=healthy, kv_dtype=FP8_E4M3", 200);
                    run_hybrid_case("long-summ", "hybrid_summary_tok_per_s",
                        "Summarize the following technical release notes into 4 concise bullet points reusing exact component names and metrics:\n"
                        "- Sonic Engine v2 introduces load-time repacked SuperTileQ4K and SuperTileQ6K Tensor Core layouts on NVIDIA sm_89 Ada Lovelace GPUs, eliminating intermediate FP16 dequantization scratch buffers during batched verification and continuous batching.\n"
                        "- Native sm_89 FP8_E4M3 cublasLtMatmul prefill with dynamic per-tensor scaling and fused GeGLU-to-FP8 kernels accelerates 512-token and 2048-token prompt ingestion beyond 6,900 tok/s while preserving 100% lossless greedy parity on short prompts.\n"
                        "- The 4-layer gemma4-assistant MTP drafter is quantized into a 10.9 MiB contiguous FP8 pool pinned inside Ada's 24 MiB L2 cache paired with a 37.7 MiB Group-32 INT4 fused Top-2 LM head, enabling 16-node confidence-targeted tree verification and lossless O(1) suffix-lookup hybrid speculation.\n"
                        "- Continuous batched multi-agent decode supports up to 16 independent paged KV sequences concurrently inside a single CUDA Graph for parallel agent worktrees.", 160);
                }
            }
        }

        // Muse-Glimmer & Self-Speculative / Custom Prompt Generation Benchmark
        if (loaded_arch == sonic::ModelArch::MUSE_GLIMMER || spec_self || !custom_prompt.empty()) {
            const int eval_tokens = (custom_gen_tokens > 0) ? custom_gen_tokens : tg_n;
            const std::string eval_prompt = !custom_prompt.empty()
                ? custom_prompt
                : "Write a concise C++20 struct RingBuffer with push, pop, clear, and size methods "
                  "backed by a fixed-capacity std::vector<uint8_t>, and state the time complexity of each method.";

            const auto tel_pre = engine.telemetry();
            const double w_vram_mib = engine.memory_manager().vram_allocated_bytes() / (1024.0 * 1024.0);
            const double kv_vram_mib = engine.kv_cache().vram_bytes() / (1024.0 * 1024.0);
            const double tot_vram_mib = tel_pre.vram_used_bytes / (1024.0 * 1024.0);
            const double cap_vram_mib = tel_pre.vram_total_bytes / (1024.0 * 1024.0);
            const double ram_mib = tel_pre.ram_cache_bytes / (1024.0 * 1024.0);

            std::printf("\n--- %s Benchmark (M=1 vs Self/Hybrid Speculation) ---\n",
                        (loaded_arch == sonic::ModelArch::MUSE_GLIMMER) ? "Muse-Glimmer" : "Prompt & Self-Speculation");
            std::printf("VRAM Footprint : Weights=%.1f MiB | KV=%.1f MiB | Total=%.0f/%.0f MiB | PinnedRAM=%.0f MiB\n",
                        w_vram_mib, kv_vram_mib, tot_vram_mib, cap_vram_mib, ram_mib);
            if (!resolved_opts.lora_path.empty()) {
                std::printf("LoRA Adapter   : %s (scale=%.2f)\n",
                            std::filesystem::path(resolved_opts.lora_path).filename().string().c_str(),
                            static_cast<double>(resolved_opts.lora_scale));
            } else {
                std::printf("LoRA Adapter   : none\n");
            }
            if (engine.muse_eagle().is_loaded() && !resolved_opts.eagle_path.empty()) {
                std::printf("EAGLE Drafter  : %s (L2-resident 16-node EAGLE-2)\n",
                            std::filesystem::path(resolved_opts.eagle_path).filename().string().c_str());
            } else {
                std::printf("EAGLE Drafter  : none (self-spec + suffix/lookahead fallback)\n");
            }

            // 1. Warmup M=1 and Speculative CUDA Graphs cleanly before timing
            {
                sonic::GenerateRequest w;
                w.messages = {{"user", "Hi"}};
                w.max_tokens = 4;
                w.sampling.temperature = 0.0f;
                w.enable_thinking = false;
                w.use_mtp = false;
                w.use_spec_hybrid = false;
                w.reset_kv = true;
                sonic::GenerateResult wr;
                (void)engine.generate(w, wr);

                w.use_mtp = true;
                w.use_spec_tree = true;
                w.use_spec_hybrid = true;
                w.max_tokens = 8;
                (void)engine.generate(w, wr);
                engine.kv_cache().clear();
            }

            // 2. Timed M=1 Baseline Generation
            sonic::GenerateRequest req_m1;
            req_m1.messages = {{"user", eval_prompt}};
            req_m1.max_tokens = eval_tokens;
            req_m1.sampling.temperature = 0.0f;
            req_m1.enable_thinking = false;
            req_m1.use_mtp = false;
            req_m1.use_spec_tree = false;
            req_m1.use_spec_hybrid = false;
            req_m1.reset_kv = true;
            req_m1.reuse_prefix_kv = false;

            sonic::GenerateResult res_m1;
            sonic::Status st_m1 = engine.generate(req_m1, res_m1);
            if (!st_m1) {
                std::fprintf(stderr, "M=1 generation failed: %s\n", st_m1.message.c_str());
                return 2;
            }

            // 3. Timed Speculative Generation (Self-Spec + Hybrid Suffix-Trie)
            sonic::GenerateRequest req_spec = req_m1;
            req_spec.use_mtp = true;
            req_spec.use_spec_tree = true;
            req_spec.use_spec_hybrid = true;
            req_spec.mtp_draft_tokens = 4;

            sonic::GenerateResult res_spec;
            sonic::Status st_sp = engine.generate(req_spec, res_spec);
            if (!st_sp) {
                std::fprintf(stderr, "Speculative generation failed: %s\n", st_sp.message.c_str());
                return 2;
            }

            const double wall_speedup = (res_m1.decode_tok_per_sec > 0.0)
                ? (res_spec.decode_tok_per_sec / res_m1.decode_tok_per_sec)
                : 1.0;
            const bool exact_match = (res_spec.generated_tokens == res_m1.generated_tokens);

            std::string preview = res_m1.text;
            for (char& ch : preview) {
                if (ch == '\r' || ch == '\n' || ch == '\t') ch = ' ';
            }
            if (preview.size() > 180) {
                preview = preview.substr(0, 180) + "...";
            }

            std::printf("Prompt         : %d tok | Prefill=%.1f tok/s (%.1f ms)\n",
                        res_m1.prompt_tokens, res_m1.prefill_tok_per_sec, res_m1.prefill_ms);
            std::printf("M=1 Baseline   : %6.2f tok/s (%d tok in %.1f ms)\n",
                        res_m1.decode_tok_per_sec, res_m1.completion_tokens, res_m1.decode_ms);
            std::printf("Spec (Self+Hyb): %6.2f tok/s (%6.2fx vs M=1) | accept=%5.1f%% | tau=%.2f tok/step | exact=%s\n",
                        res_spec.decode_tok_per_sec, wall_speedup,
                        res_spec.mtp_acceptance_rate * 100.0, res_spec.mtp_speedup,
                        exact_match ? "YES" : "NO");
            std::printf("Output Preview : \"%s\"\n", preview.c_str());

            report["weights_vram_mib"] = w_vram_mib;
            report["m1_decode_tok_per_s"] = res_m1.decode_tok_per_sec;
            report["spec_decode_tok_per_s"] = res_spec.decode_tok_per_sec;
            report["spec_speedup_vs_m1"] = wall_speedup;
            report["spec_acceptance_rate"] = res_spec.mtp_acceptance_rate;
            report["spec_tau"] = res_spec.mtp_speedup;
            report["spec_exact_match"] = exact_match;
            report["output_preview"] = preview;

            // Synthetic benchmark_tokens speculative check
            double syn_pp = 0.0, syn_spec_tg = 0.0, syn_spec_acc = 0.0;
            if (engine.benchmark_tokens(128, tg_n, true, 4, syn_pp, syn_spec_tg, syn_spec_acc)) {
                std::printf("Synthetic Spec : %6.2f tok/s (tg%d @ pp128) | accept=%5.1f%% | tau=%.2f tok/step\n",
                            syn_spec_tg, tg_n, syn_spec_acc * 100.0, engine.telemetry().mtp_speedup);
                report["synthetic_spec_tg_tok_per_s"] = syn_spec_tg;
                report["synthetic_spec_acceptance_rate"] = syn_spec_acc;
            }

            // Agentic Code-Edit Hybrid Workload (when running full suite without custom prompt)
            if (!quick && custom_prompt.empty() && loaded_arch == sonic::ModelArch::MUSE_GLIMMER) {
                sonic::GenerateRequest req_ed_m1;
                req_ed_m1.messages = {{"user",
                    "Refactor the following C++20 struct so `resize` returns `bool` instead of `void` "
                    "and checks `new_cap <= max_cap`, keeping all other comments, names, and methods verbatim:\n"
                    "```cpp\n"
                    "struct RingBuffer {\n"
                    "    std::vector<uint8_t> data;\n"
                    "    size_t head = 0;\n"
                    "    size_t tail = 0;\n"
                    "    size_t max_cap = 65536;\n"
                    "    // Reset read and write cursors without freeing memory\n"
                    "    void clear() { head = 0; tail = 0; }\n"
                    "    // Resize backing storage to new_cap bytes\n"
                    "    void resize(size_t new_cap) { data.resize(new_cap); clear(); }\n"
                    "    // Return current byte capacity\n"
                    "    size_t capacity() const { return data.size(); }\n"
                    "};\n"
                    "```"}};
                req_ed_m1.max_tokens = 160;
                req_ed_m1.sampling.temperature = 0.0f;
                req_ed_m1.enable_thinking = false;
                req_ed_m1.reset_kv = true;
                sonic::GenerateResult res_ed_m1;
                if (engine.generate(req_ed_m1, res_ed_m1)) {
                    sonic::GenerateRequest req_ed_sp = req_ed_m1;
                    req_ed_sp.use_mtp = true;
                    req_ed_sp.use_spec_tree = true;
                    req_ed_sp.use_spec_hybrid = true;
                    sonic::GenerateResult res_ed_sp;
                    if (engine.generate(req_ed_sp, res_ed_sp)) {
                        const double ed_sp = (res_ed_m1.decode_tok_per_sec > 0.0)
                            ? (res_ed_sp.decode_tok_per_sec / res_ed_m1.decode_tok_per_sec)
                            : 1.0;
                        std::printf("Code-Edit Spec : %6.2f tok/s (%6.2fx vs M=1 %.2f tok/s) | accept=%5.1f%% | tau=%.2f tok/step | exact=%s\n",
                                    res_ed_sp.decode_tok_per_sec, ed_sp, res_ed_m1.decode_tok_per_sec,
                                    res_ed_sp.mtp_acceptance_rate * 100.0, res_ed_sp.mtp_speedup,
                                    (res_ed_sp.generated_tokens == res_ed_m1.generated_tokens) ? "YES" : "NO");
                        report["code_edit_m1_tok_per_s"] = res_ed_m1.decode_tok_per_sec;
                        report["code_edit_spec_tok_per_s"] = res_ed_sp.decode_tok_per_sec;
                    }
                }
            }
        }

        // Continuous Batched Multi-Agent Decode Throughput (B = 1, 4, 8, 16, 32, 64, 128 independent KV sequences!)
        if (!quick) {
            std::printf("--- Continuous Batched Multi-Agent Decode (B = 1, 4, 8, 16, 32, 64, 128) ---\n");
            for (int bs : {1, 4, 8, 16, 32, 64, 128}) {
                double agg = 0.0, per_seq = 0.0;
                bool exact = false;
                if (engine.benchmark_batched_decode(bs, 64, agg, per_seq, exact)) {
                    std::printf("Batched Multi-Agent (B=%3d, 64 steps): %7.2f agg tok/s (%5.2f tok/s/seq) | seq0_exact=%s\n",
                                bs, agg, per_seq, exact ? "YES" : "NO");
                    report[std::string("batch_") + std::to_string(bs) + "_agg_tok_per_s"] = agg;
                }
            }
        }

        const auto tel = engine.telemetry();
        report["vram_used_mib"] = tel.vram_used_bytes / (1024.0 * 1024.0);
        report["ram_cache_mib"] = tel.ram_cache_bytes / (1024.0 * 1024.0);
        report["kv_vram_mib"] = engine.kv_cache().vram_bytes() / (1024.0 * 1024.0);
    }

    // 2. Vision & Audio Multimodal Encoder Benchmarks (Gemma 4 mmproj only!)
    if (!mmproj_explicit && loaded_arch == sonic::ModelArch::GEMMA4 && mmproj_path.empty()) {
        mmproj_path = discovered_mmproj_path;
    }
    if ((mmproj_explicit || loaded_arch == sonic::ModelArch::GEMMA4) &&
        !mmproj_path.empty() && std::filesystem::exists(mmproj_path)) {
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
            o.lora_path = lora_path;
            o.lora_scale = lora_scale;
            o.eagle_path = eagle_path;
            o.tier_mode = m;
            o.kv_dtype = kv_dtype;
            o.max_context = 2048;

            sonic::json::Value row = sonic::json::Value::object();
            row["tier"] = tier_str(m);
            const auto tl0 = std::chrono::steady_clock::now();
            sonic::Status st = eng.load(o);
            const auto tl1 = std::chrono::steady_clock::now();
            const double tier_load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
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
            std::printf("  %-13s: load=%5.0f ms | pp128=%7.1f tok/s | tg32=%6.2f tok/s | VRAM=%5.0f MiB | RAM=%5.0f MiB | NVMe=%6.2f MiB (%.2f GB/s)\n",
                        tier_str(m), tier_load_ms, pp, tg,
                        eng.memory_manager().vram_allocated_bytes() / (1024.0 * 1024.0),
                        eng.memory_manager().ram_allocated_bytes() / (1024.0 * 1024.0),
                        t.nvme_bytes_read / (1024.0 * 1024.0),
                        t.nvme_bandwidth_gbps);
            row["status"] = "ok";
            row["load_ms"] = tier_load_ms;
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
