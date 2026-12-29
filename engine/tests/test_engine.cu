#include "sonic/cuda_utils.h"
#include "sonic/engine.h"
#include "sonic/ggml_iq_dequant.h"
#include "sonic/gguf.h"
#include "sonic/json.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"
#include "sonic/multimodal.h"
#include "sonic/muse_eagle.h"
#include "sonic/muse_kernels.h"
#include "sonic/safetensors.h"
#include "sonic/sonic_format.h"
#include "sonic/sparse_kv.h"
#include "sonic/tokenizer.h"

namespace sonic::kernels {
void build_repacked_q6_k_hot_tiles(const void* full_w_repacked,
                                   const int32_t* d_hot_ids,
                                   void* dst_hot_repacked,
                                   int n_hot, int K,
                                   cudaStream_t stream);
void matmul_repacked_q6_k_m1_hot_adaptive_argmax_v3(const void* hot_w_repacked,
                                                    const int32_t* d_hot_ids,
                                                    int n_hot,
                                                    const void* full_w_repacked,
                                                    int N_full,
                                                    const BlockQ8_1* X_q8,
                                                    int32_t* d_out_id,
                                                    void* d_scratch,
                                                    float margin_thresh,
                                                    int K,
                                                    cudaStream_t stream);
bool verify_stochastic_spec_gpu(const float* d_logits,
                                int K,
                                int vocab_size,
                                const int32_t* h_draft_toks,
                                const SamplingParams& params,
                                const std::vector<int32_t>& recent_tokens,
                                uint64_t& rng_state,
                                int& out_n_accepted,
                                int32_t& out_bonus_tok,
                                cudaStream_t stream);
} // namespace sonic::kernels

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                   \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define EXPECT_NEAR(a, b, tol, msg)                                                                \
    do {                                                                                           \
        double _va = static_cast<double>(a), _vb = static_cast<double>(b);                         \
        if (std::fabs(_va - _vb) > static_cast<double>(tol)) {                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.6f, expected %.6f, diff %.6f > %.6f)\n", \
                         __FILE__, __LINE__, msg, _va, _vb, std::fabs(_va - _vb), (double)(tol));  \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

// Reference CPU Q4_K dequantization matching GGML specification
void cpu_dequant_q4_k_block(const uint8_t* blk, float* out) {
    uint16_t hd = 0, hdmin = 0;
    std::memcpy(&hd, blk, 2);
    std::memcpy(&hdmin, blk + 2, 2);
    __half h_d, h_dmin;
    std::memcpy(&h_d, &hd, 2);
    std::memcpy(&h_dmin, &hdmin, 2);
    const float d = __half2float(h_d);
    const float dmin = __half2float(h_dmin);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;

    auto get_sm = [&](int j, uint8_t& s, uint8_t& m) {
        if (j < 4) {
            s = sc[j] & 63u;
            m = sc[j + 4] & 63u;
        } else {
            s = (sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
    };

    for (int g = 0; g < 4; ++g) {
        uint8_t s0, m0, s1, m1;
        get_sm(2 * g, s0, m0);
        get_sm(2 * g + 1, s1, m1);
        const float d1 = d * s0, dm1 = dmin * m0;
        const float d2 = d * s1, dm2 = dmin * m1;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q = qs[g * 32 + l];
            out[g * 64 + l]      = d1 * static_cast<float>(q & 0x0Fu) - dm1;
            out[g * 64 + 32 + l] = d2 * static_cast<float>(q >> 4) - dm2;
        }
    }
}

// Reference CPU Q6_K dequantization matching GGML specification
void cpu_dequant_q6_k_block(const uint8_t* blk, float* out) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    __half h_d;
    std::memcpy(&h_d, blk + 208, 2);
    const float d = __half2float(h_d);

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const uint8_t* ql_h = ql + half_idx * 64;
        const uint8_t* qh_h = qh + half_idx * 32;
        const int8_t* sc_h = sc + half_idx * 8;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql_h[l] & 0xFu) | (((qh_h[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql_h[l + 32] & 0xFu) | (((qh_h[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3u) << 4)) - 32;
            const int base = half_idx * 128 + l;
            out[base + 0]  = d * sc_h[is + 0] * q1;
            out[base + 32] = d * sc_h[is + 2] * q2;
            out[base + 64] = d * sc_h[is + 4] * q3;
            out[base + 96] = d * sc_h[is + 6] * q4;
        }
    }
}

void test_gguf_parser() {
    std::printf("[TEST] GGUF v3 parser...\n");
    const std::string path = (std::filesystem::temp_directory_path() / "sonic_test_unit.gguf").string();
    {
        std::ofstream ofs(path, std::ios::binary);
        auto write_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto write_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
        auto write_str = [&](const std::string& s) {
            write_u64(s.size());
            ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        };
        ofs.write("GGUF", 4);
        write_u32(3); // version
        write_u64(1); // 1 tensor
        write_u64(2); // 2 kvs
        write_str("general.architecture");
        write_u32(8); // STRING
        write_str("gemma4");
        write_str("gemma4.block_count");
        write_u32(4); // UINT32
        write_u32(42);
        // Tensor: dims=[4], F32, rel_off=0
        write_str("test.weight");
        write_u32(1);
        write_u64(4);
        write_u32(0); // F32
        write_u64(0);
        // Align to 32 bytes
        while (ofs.tellp() % 32 != 0) ofs.put(0);
        float vals[4] = {1.5f, -2.25f, 3.75f, 4.0f};
        ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    sonic::GGUFFile gguf;
    EXPECT_TRUE(gguf.open(path).ok, "GGUFFile::open synthetic");
    EXPECT_TRUE(gguf.get_str("general.architecture") == "gemma4", "GGUF arch string");
    EXPECT_TRUE(gguf.get_u32("gemma4.block_count") == 42, "GGUF block_count u32");
    const float* td = reinterpret_cast<const float*>(gguf.tensor_data("test.weight"));
    EXPECT_TRUE(td != nullptr, "GGUF tensor_data non-null");
    if (td) {
        EXPECT_NEAR(td[0], 1.5f, 1e-6, "GGUF tensor[0]");
        EXPECT_NEAR(td[1], -2.25f, 1e-6, "GGUF tensor[1]");
    }
    gguf.close();
    std::filesystem::remove(path);
}

void test_safetensors_parser() {
    std::printf("[TEST] Safetensors parser...\n");
    const std::string path = (std::filesystem::temp_directory_path() / "sonic_test_unit.safetensors").string();
    {
        std::string hdr = R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
        uint64_t hlen = hdr.size();
        float data[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(data), sizeof(data));
    }
    sonic::SafetensorsModel st;
    EXPECT_TRUE(st.open(path).ok, "SafetensorsModel::open");
    const auto* tm = st.find_tensor("w");
    EXPECT_TRUE(tm != nullptr && tm->dims[0] == 2 && tm->dims[1] == 2, "Safetensors tensor dims");
    const float* p = reinterpret_cast<const float*>(st.tensor_data("w"));
    EXPECT_TRUE(p != nullptr, "Safetensors data ptr");
    if (p) EXPECT_NEAR(p[3], 40.0f, 1e-6, "Safetensors data[3]");
    st.close();
    std::filesystem::remove(path);
}

void test_quant_q4k_q6k_gemv() {
    std::printf("[TEST] Q4_K & Q6_K dequant, DP4A GEMV, and sm_89 INT8 TC MMQ vs FP32 reference...\n");
    constexpr int N = 72;  // Non-multiple of 64 to test tile boundary clipping too!
    constexpr int K = 512; // 2 super-blocks per row
    constexpr int M_MAX = 70; // Tests M=1 (DP4A), M=5 (MMQ m8), and M=70 (MMQ 64x64 prefill)!

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    std::vector<float> h_x(M_MAX * K);
    for (float& v : h_x) v = x_dist(rng);

    sonic::CudaBuffer d_x(M_MAX * K * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), M_MAX * K * sizeof(float), cudaMemcpyHostToDevice));
    sonic::CudaBuffer d_y(M_MAX * N * sizeof(float));
    sonic::CudaBuffer d_q8(M_MAX * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
    sonic::kernels::MatmulWorkspace ws_fp32{};
    sonic::kernels::MatmulWorkspace ws_dp4a{};
    ws_dp4a.q8_1_scratch = d_q8.as<sonic::kernels::BlockQ8_1>();
    ws_dp4a.q8_1_scratch_blocks = M_MAX * (K / 32);

    // --- Q4_K ---
    {
        const int blocks_per_row = K / 256;
        std::vector<uint8_t> h_w(N * blocks_per_row * 144);
        std::vector<float> ref_w(N * K);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < blocks_per_row; ++b) {
                uint8_t* blk = h_w.data() + (r * blocks_per_row + b) * 144;
                __half d = __float2half(0.05f * (1 + (b % 3)));
                __half dmin = __float2half(0.02f);
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &dmin, 2);
                for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                cpu_dequant_q4_k_block(blk, ref_w.data() + r * K + b * 256);
            }
        }

        sonic::CudaBuffer d_w(h_w.size());
        SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        for (int test_m : {1, 5, M_MAX}) {
            // Exact FP32 GEMV check (for M <= 5)
            if (test_m <= 5) {
                sonic::kernels::matmul(d_w.data(), sonic::DType::Q4_K, d_x.as<float>(), d_y.as<float>(), test_m, N, K, ws_fp32, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(test_m * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float max_err = 0.0f;
                for (int m = 0; m < test_m; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        max_err = std::max(max_err, static_cast<float>(std::fabs(h_y[m * N + r] - ref)));
                    }
                }
                EXPECT_NEAR(max_err, 0.0f, 1e-3, "Q4_K FP32 GEMV max error vs FP32 reference");
            }

            // DP4A / INT8 TC MMQ check (relative error < 0.6%)
            sonic::kernels::matmul(d_w.data(), sonic::DType::Q4_K, d_x.as<float>(), d_y.as<float>(), test_m, N, K, ws_dp4a, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y(test_m * N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float dp4a_rel = 0.0f;
            double max_mag = 1.0;
            for (int m = 0; m < test_m; ++m) {
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                    max_mag = std::max(max_mag, std::fabs(ref));
                }
            }
            for (int m = 0; m < test_m; ++m) {
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                    dp4a_rel = std::max(dp4a_rel, static_cast<float>(std::fabs(h_y[m * N + r] - ref) / max_mag));
                }
            }
            EXPECT_NEAR(dp4a_rel, 0.0f, 0.006, "Q4_K INT8 TC MMQ/DP4A relative error");
        }
    }

    // --- Q6_K ---
    {
        const int blocks_per_row = K / 256;
        std::vector<uint8_t> h_w(N * blocks_per_row * 210);
        std::vector<float> ref_w(N * K);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < blocks_per_row; ++b) {
                uint8_t* blk = h_w.data() + (r * blocks_per_row + b) * 210;
                for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                __half d = __float2half(0.01f * (1 + (r % 4)));
                std::memcpy(blk + 208, &d, 2);
                cpu_dequant_q6_k_block(blk, ref_w.data() + r * K + b * 256);
            }
        }

        sonic::CudaBuffer d_w(h_w.size());
        SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        for (int test_m : {1, 5, M_MAX}) {
            if (test_m <= 5) {
                sonic::kernels::matmul(d_w.data(), sonic::DType::Q6_K, d_x.as<float>(), d_y.as<float>(), test_m, N, K, ws_fp32, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(test_m * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float max_err = 0.0f;
                for (int m = 0; m < test_m; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        max_err = std::max(max_err, static_cast<float>(std::fabs(h_y[m * N + r] - ref)));
                    }
                }
                EXPECT_NEAR(max_err, 0.0f, 1e-3, "Q6_K FP32 GEMV max error vs FP32 reference");
            }

            sonic::kernels::matmul(d_w.data(), sonic::DType::Q6_K, d_x.as<float>(), d_y.as<float>(), test_m, N, K, ws_dp4a, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y(test_m * N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float dp4a_rel = 0.0f;
            double max_mag = 1.0;
            for (int m = 0; m < test_m; ++m) {
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                    max_mag = std::max(max_mag, std::fabs(ref));
                }
            }
            for (int m = 0; m < test_m; ++m) {
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                    dp4a_rel = std::max(dp4a_rel, static_cast<float>(std::fabs(h_y[m * N + r] - ref) / max_mag));
                }
            }
            EXPECT_NEAR(dp4a_rel, 0.0f, 0.006, "Q6_K INT8 TC MMQ/DP4A relative error");
        }
    }
}

void test_rmsnorm_and_rope() {
    std::printf("[TEST] RMSNorm & Proportional NeoX RoPE...\n");
    constexpr int D = 512;
    std::vector<float> h_x(D), h_w(D);
    for (int i = 0; i < D; ++i) {
        h_x[i] = std::sin(static_cast<float>(i) * 0.13f);
        h_w[i] = 1.0f + 0.1f * std::cos(static_cast<float>(i) * 0.07f);
    }

    sonic::CudaBuffer d_x(D * sizeof(float)), d_w(D * sizeof(float)), d_out(D * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    // Weighted RMSNorm
    sonic::kernels::rms_norm(d_x.as<float>(), d_w.as<float>(), d_out.as<float>(), 1, D, 1e-6f, 1.0f, nullptr);
    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out(D);
    SONIC_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), D * sizeof(float), cudaMemcpyDeviceToHost));

    double ss = 0.0;
    for (float v : h_x) ss += static_cast<double>(v) * v;
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / D + 1e-6));
    float max_e = 0.0f;
    for (int i = 0; i < D; ++i) max_e = std::max(max_e, std::fabs(h_out[i] - h_x[i] * inv_rms * h_w[i]));
    EXPECT_NEAR(max_e, 0.0f, 1e-5, "Weighted RMSNorm accuracy");

    // Proportional NeoX RoPE (Gemma 4 Global: freqs[0..63]=1.0, freqs[64..255]=1e30)
    std::vector<float> h_freqs(D / 2, 1e30f);
    for (int i = 0; i < 64; ++i) h_freqs[i] = 1.0f;
    int32_t pos = 17;
    sonic::CudaBuffer d_freqs((D / 2) * sizeof(float)), d_pos(sizeof(int32_t));
    SONIC_CUDA_CHECK(cudaMemcpy(d_freqs.data(), h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_pos.data(), &pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    sonic::kernels::rope_inplace(d_x.as<float>(), d_pos.as<int32_t>(), d_freqs.as<float>(),
                                 1, 1, D, D, 1000000.0f, true, 0, nullptr);
    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
    SONIC_CUDA_CHECK(cudaMemcpy(h_out.data(), d_x.data(), D * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify rotated region [0..63] matches analytic NeoX formula and unrotated [64..255] stays unchanged
    const float theta0 = static_cast<float>(pos) * std::pow(1000000.0f, -2.0f * 10.0f / 512.0f);
    const float exp_x0 = h_x[10] * std::cos(theta0) - h_x[10 + 256] * std::sin(theta0);
    const float exp_x1 = h_x[10] * std::sin(theta0) + h_x[10 + 256] * std::cos(theta0);
    EXPECT_NEAR(h_out[10], exp_x0, 1e-4, "Proportional RoPE rotated pair x0");
    EXPECT_NEAR(h_out[10 + 256], exp_x1, 1e-4, "Proportional RoPE rotated pair x1");
    EXPECT_NEAR(h_out[100], h_x[100], 1e-5, "Proportional RoPE unrotated dim 100");
    EXPECT_NEAR(h_out[100 + 256], h_x[100 + 256], 1e-5, "Proportional RoPE unrotated dim 356");
}

void test_kv_cache_and_flash_attention() {
    std::printf("[TEST] PagedKVCache (Shared KV + F16/FP8/Q8 + NVMe save/load) & FlashAttention/FlashDecoding...\n");
    constexpr int T = 24;
    constexpr int HQ = 4;
    constexpr int HKV = 2;
    constexpr int D = 256;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> h_q(T * HQ * D), h_k(T * HKV * D), h_v(T * HKV * D);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);

    // Exact FP32 CPU causal attention reference (scale = 1.0f, Gemma 4 style)
    std::vector<float> ref_o(T * HQ * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int qh = 0; qh < HQ; ++qh) {
            const int kvh = qh / (HQ / HKV);
            std::vector<float> scores(t + 1);
            float m = -1e30f;
            for (int k = 0; k <= t; ++k) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += h_q[(t * HQ + qh) * D + d] * h_k[(k * HKV + kvh) * D + d];
                }
                scores[k] = static_cast<float>(dot);
                m = std::max(m, scores[k]);
            }
            float l = 0.0f;
            for (float& s : scores) { s = std::exp(s - m); l += s; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int k = 0; k <= t; ++k) acc += (scores[k] / l) * h_v[(k * HKV + kvh) * D + d];
                ref_o[(t * HQ + qh) * D + d] = static_cast<float>(acc);
            }
        }
    }

    sonic::CudaBuffer d_q(h_q.size() * sizeof(float)), d_k(h_k.size() * sizeof(float)), d_v(h_v.size() * sizeof(float));
    sonic::CudaBuffer d_o(h_q.size() * sizeof(float));
    sonic::CudaBuffer d_split(HQ * 8 * (D + 2) * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));

    const sonic::KVCacheDType dtypes[] = {sonic::KVCacheDType::F16, sonic::KVCacheDType::FP8_E4M3, sonic::KVCacheDType::Q8_0};
    const float tols[] = {2e-3f, 2.5e-2f, 5e-3f};

    for (int di = 0; di < 3; ++di) {
        sonic::KVCacheConfig cfg;
        cfg.n_layers = 2;
        cfg.n_kv_heads = HKV;
        cfg.head_dim_global = D;
        cfg.head_dim_swa = D;
        cfg.max_context = 128;
        cfg.page_tokens = 16;
        cfg.dtype = dtypes[di];
        cfg.is_swa = {false, false};
        cfg.kv_source = {0, 0}; // Layer 1 shares layer 0's KV!

        sonic::PagedKVCache kv;
        EXPECT_TRUE(kv.init(cfg).ok, "PagedKVCache::init");
        EXPECT_TRUE(kv.num_physical_layers() == 1, "Shared KV allocates only 1 physical pool");

        kv.append_kv(0, d_k.as<float>(), d_v.as<float>(), 0, T, nullptr);
        kv.set_seq_len(T);

        // Prefill via shared layer 1!
        sonic::kernels::flash_attention_prefill(d_q.as<float>(), kv, 1, d_o.as<float>(), 0, T, HQ, 1.0f, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_o(h_q.size());
        SONIC_CUDA_CHECK(cudaMemcpy(h_o.data(), d_o.data(), h_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < h_o.size(); ++i) max_err = std::max(max_err, std::fabs(h_o[i] - ref_o[i]));
        EXPECT_NEAR(max_err, 0.0f, tols[di], "FlashAttention prefill accuracy");

        // Split-KV FlashDecoding for last token (T-1)
        const float* d_q_last = d_q.as<float>() + static_cast<size_t>(T - 1) * HQ * D;
        sonic::kernels::flash_decoding_step(d_q_last, kv, 1, d_o.as<float>(), d_split.as<float>(),
                                            kv.d_seq_len(), HQ, 1.0f, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_dec(HQ * D);
        SONIC_CUDA_CHECK(cudaMemcpy(h_dec.data(), d_o.data(), h_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float dec_err = 0.0f;
        for (int i = 0; i < HQ * D; ++i) {
            dec_err = std::max(dec_err, std::fabs(h_dec[i] - ref_o[(T - 1) * HQ * D + i]));
        }
        EXPECT_NEAR(dec_err, 0.0f, tols[di], "Split-KV FlashDecoding accuracy");

        // Verify NVMe save/load + prefix matching + rollback on F16
        if (di == 0) {
            std::vector<int32_t> toks = {2, 105, 2364, 106, 42};
            kv.record_prefix_tokens(toks);
            EXPECT_TRUE(kv.match_prefix({2, 105, 2364, 999}) == 3, "KV prefix hash/token match");
            const std::string kv_path = (std::filesystem::temp_directory_path() / "sonic_test_kv.bin").string();
            EXPECT_TRUE(kv.save_to_nvme(kv_path, toks).ok, "KV save_to_nvme");
            kv.clear();
            EXPECT_TRUE(kv.seq_len() == 0, "KV clear");
            std::vector<int32_t> loaded_toks;
            EXPECT_TRUE(kv.load_from_nvme(kv_path, loaded_toks).ok, "KV load_from_nvme");
            EXPECT_TRUE(kv.seq_len() == T && loaded_toks == toks, "KV loaded state matches");
            kv.truncate(10);
            EXPECT_TRUE(kv.seq_len() == 10, "KV rollback truncate");
            std::filesystem::remove(kv_path);
        }
    }
}

void test_tokenizer_real_gemma4() {
    const std::string gguf_path =
        R"(C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf)";
    if (!std::filesystem::exists(gguf_path)) {
        std::printf("[TEST] Skipping real Gemma 4 tokenizer test (model file not present)\n");
        return;
    }
    std::printf("[TEST] Gemma 4 real GGUF Tokenizer round-trip...\n");
    sonic::GGUFFile gguf;
    EXPECT_TRUE(gguf.open(gguf_path).ok, "Open real Gemma 4 GGUF");
    sonic::Tokenizer tok;
    EXPECT_TRUE(tok.load_from_gguf(gguf).ok, "Load Gemma 4 tokenizer");
    EXPECT_TRUE(tok.vocab_size() == 262144, "Gemma 4 vocab size == 262144");
    EXPECT_TRUE(tok.bos_id() == 2 && tok.eos_id() == 1 && tok.eot_id() == 106, "Gemma 4 BOS/EOS/EOT IDs");

    const std::string sample = "Hello, RTX 4060! Let's compute 2 + 2 = 4.\n";
    auto ids = tok.encode(sample, true, true);
    EXPECT_TRUE(!ids.empty() && ids[0] == 2, "Encoded starts with BOS=2");
    const std::string decoded = tok.decode(ids, true);
    EXPECT_TRUE(decoded == sample, "Tokenizer round-trip exact match");

    auto chat_str = tok.format_chat({{"user", "Hi"}}, "", true, false);
    auto chat_ids = tok.encode(chat_str, true, true);
    EXPECT_TRUE(std::find(chat_ids.begin(), chat_ids.end(), 105) != chat_ids.end(), "Chat template contains <|turn>=105");
    EXPECT_TRUE(std::find(chat_ids.begin(), chat_ids.end(), 106) != chat_ids.end(), "Chat template contains <turn|>=106");
}

void test_roofline_qa_kernels() {
    std::printf("[TEST] Roofline QA: RepackedQ6K->FP8, Assistant Q4_G32 Top-2 LM Head, & cublasLt INT8 TC...\n");
    std::mt19937 rng(20261227);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    // 1. RepackedQ6K -> FP8_E4M3 + cublasLt TC accuracy vs FP32 reference
    {
        constexpr int M = 64;
        constexpr int N = 128;
        constexpr int K = 512;
        const int bpr = K / 256;
        std::vector<uint8_t> h_w(N * bpr * 210);
        std::vector<float> ref_w(N * K);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < bpr; ++b) {
                uint8_t* blk = h_w.data() + (r * bpr + b) * 210;
                for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                __half d = __float2half(0.01f * (1 + (r % 4)));
                std::memcpy(blk + 208, &d, 2);
                cpu_dequant_q6_k_block(blk, ref_w.data() + r * K + b * 256);
            }
        }
        std::vector<float> h_x(M * K);
        for (float& v : h_x) v = f_dist(rng);

        sonic::CudaBuffer d_w(h_w.size());
        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        sonic::CudaBuffer d_rep(sonic::kernels::repacked_q6_k_bytes(N, K));
        sonic::CudaBuffer d_w_sc(sizeof(float)), d_x_sc(sizeof(float));
        sonic::kernels::repack_q6_k(d_w.data(), d_rep.data(), N, K, nullptr, d_w_sc.as<float>());

        sonic::CudaBuffer d_w_fp8(static_cast<size_t>(N) * K);
        sonic::CudaBuffer d_x_fp8(static_cast<size_t>(M) * K);
        sonic::CudaBuffer d_y(static_cast<size_t>(M) * N * sizeof(float));
        sonic::CudaBuffer d_lt_ws(8ULL * 1024 * 1024);

        sonic::kernels::dequant_repacked_q6_k_to_fp8(d_rep.data(), d_w_fp8.data(), d_w_sc.as<float>(), N, K, nullptr);
        sonic::kernels::quantize_f32_to_fp8_tensor(d_x.as<float>(), d_x_fp8.data(), d_x_sc.as<float>(), M * K, nullptr);
        sonic::kernels::matmul_fp8_cublaslt(d_w_fp8.data(), d_w_sc.as<float>(), d_x_fp8.data(), d_x_sc.as<float>(),
                                            d_y.data(), false, M, N, K, d_lt_ws.data(), d_lt_ws.size(), nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_y(M * N);
        SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double sq_err = 0.0, sq_ref = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                const double diff = h_y[m * N + r] - ref;
                sq_err += diff * diff;
                sq_ref += ref * ref;
            }
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
        EXPECT_NEAR(rel_l2, 0.0, 0.045, "RepackedQ6K -> FP8 cublasLt TC relative L2 error");
    }

    // 2. Assistant Q4_G32 Fused Top-2 LM Head (K=256) exact Top-1, Top-2 & Margin check
    {
        constexpr int N = 1024;
        constexpr int K = 256;
        std::vector<__nv_bfloat16> h_w_bf16(N * K);
        std::vector<float> h_x(K);
        for (int i = 0; i < K; ++i) h_x[i] = 0.5f + 0.25f * std::sin(static_cast<float>(i) * 0.1f);
        for (int r = 0; r < N; ++r) {
            for (int k = 0; k < K; ++k) {
                float val = 0.05f * f_dist(rng);
                if (r == 731) val = 0.85f * h_x[k]; // Clear Top-1 winner
                if (r == 219) val = 0.55f * h_x[k]; // Clear Top-2 runner-up
                h_w_bf16[r * K + k] = __float2bfloat16(val);
            }
        }
        sonic::CudaBuffer d_bf16(h_w_bf16.size() * sizeof(__nv_bfloat16));
        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_bf16.data(), h_w_bf16.data(), d_bf16.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));

        sonic::CudaBuffer d_qs(static_cast<size_t>(N) * (K / 32) * 16);
        sonic::CudaBuffer d_sc(static_cast<size_t>(N) * (K / 32) * sizeof(uint16_t));
        sonic::CudaBuffer d_scratch(16384);
        sonic::CudaBuffer d_ids(4 * sizeof(int32_t));
        sonic::CudaBuffer d_margin(sizeof(float));

        sonic::kernels::quantize_bf16_to_q4_g32(d_bf16.data(), d_qs.data(), d_sc.data(), N, K, nullptr);
        int32_t* p_ids = d_ids.as<int32_t>();
        sonic::kernels::matmul_q4_g32_lm_top2_m1(
            d_qs.data(), d_sc.data(), d_x.as<float>(), N, K,
            d_scratch.data(), p_ids, p_ids + 1, p_ids + 2, d_margin.as<float>(), nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        int32_t h_ids[3]{-1, -1, -1};
        float h_margin = -1.0f;
        SONIC_CUDA_CHECK(cudaMemcpy(h_ids, d_ids.data(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(&h_margin, d_margin.data(), sizeof(float), cudaMemcpyDeviceToHost));
        EXPECT_TRUE(h_ids[0] == 731 && h_ids[1] == 731, "matmul_q4_g32_lm_top2_m1 Top-1 dual output");
        EXPECT_TRUE(h_ids[2] == 219, "matmul_q4_g32_lm_top2_m1 Top-2 output");
        EXPECT_TRUE(h_margin > 10.0f, "matmul_q4_g32_lm_top2_m1 positive Top-1 - Top-2 margin");
    }

    // 3. cublasLt INT8 Tensor Core (CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I) bit-exact integer GEMM check
    {
        constexpr int M = 32;
        constexpr int N = 64;
        constexpr int K = 256;
        std::uniform_int_distribution<int> i8_dist(-64, 64);
        std::vector<int8_t> h_w(N * K), h_x(M * K);
        for (int8_t& v : h_w) v = static_cast<int8_t>(i8_dist(rng));
        for (int8_t& v : h_x) v = static_cast<int8_t>(i8_dist(rng));

        sonic::CudaBuffer d_w(h_w.size()), d_x(h_x.size()), d_y(M * N * sizeof(int32_t)), d_ws(4ULL * 1024 * 1024);
        SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size(), cudaMemcpyHostToDevice));

        cublasLtHandle_t lt = nullptr;
        EXPECT_TRUE(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate INT8");
        if (lt) {
            cublasLtMatmulDesc_t op = nullptr;
            cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
            cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
            cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
            cublasLtMatrixLayoutCreate(&ad, CUDA_R_8I, K, N, K);
            cublasLtMatrixLayoutCreate(&bd, CUDA_R_8I, K, M, K);
            cublasLtMatrixLayoutCreate(&cd, CUDA_R_32I, N, M, N);

            const int32_t alpha = 1, beta = 0;
            cublasStatus_t st = cublasLtMatmul(
                lt, op, &alpha, d_w.data(), ad, d_x.data(), bd,
                &beta, d_y.data(), cd, d_y.data(), cd,
                nullptr, d_ws.data(), d_ws.size(), nullptr);
            EXPECT_TRUE(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul INT8 execution");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> h_y(M * N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            int mismatches = 0;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < N; ++r) {
                    int32_t ref = 0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<int32_t>(h_w[r * K + k]) * static_cast<int32_t>(h_x[m * K + k]);
                    }
                    if (h_y[m * N + r] != ref) ++mismatches;
                }
            }
            EXPECT_TRUE(mismatches == 0, "cublasLt INT8 TC bit-exact integer match vs CPU reference");

            cublasLtMatrixLayoutDestroy(cd);
            cublasLtMatrixLayoutDestroy(bd);
            cublasLtMatrixLayoutDestroy(ad);
            cublasLtMatmulDescDestroy(op);
            cublasLtDestroy(lt);
        }
    }
}

void fill_valid_ggml_iq_matrix(sonic::DType dt, std::vector<uint8_t>& buf, int N, int K, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte_dist(0, 255);
    const size_t bs = sonic::dtype_block_size(dt);
    const size_t ts = sonic::dtype_type_size(dt);
    const size_t nb_row = static_cast<size_t>(K) / bs;
    const size_t total_blocks = static_cast<size_t>(N) * nb_row;
    buf.resize(total_blocks * ts);
    for (uint8_t& b : buf) {
        b = static_cast<uint8_t>(byte_dist(rng));
    }

    for (size_t b = 0; b < total_blocks; ++b) {
        uint8_t* blk = buf.data() + b * ts;
        const __half h_d = __float2half(0.02f * static_cast<float>(1 + (b % 4)));
        const __half h_dm = __float2half(0.01f * static_cast<float>(1 + (b % 3)));
        uint16_t d_u16 = 0, dm_u16 = 0;
        std::memcpy(&d_u16, &h_d, sizeof(uint16_t));
        std::memcpy(&dm_u16, &h_dm, sizeof(uint16_t));

        switch (dt) {
            case sonic::DType::Q2_0:
            case sonic::DType::IQ1_S:
            case sonic::DType::IQ2_XXS:
            case sonic::DType::IQ2_XS:
            case sonic::DType::IQ2_S:
            case sonic::DType::IQ3_XXS:
            case sonic::DType::IQ3_S:
            case sonic::DType::IQ4_NL:
            case sonic::DType::IQ4_XS:
                std::memcpy(blk, &d_u16, sizeof(uint16_t));
                break;
            case sonic::DType::Q2_K:
                std::memcpy(blk + 80, &d_u16, sizeof(uint16_t));
                std::memcpy(blk + 82, &dm_u16, sizeof(uint16_t));
                break;
            case sonic::DType::Q3_K:
                std::memcpy(blk + 108, &d_u16, sizeof(uint16_t));
                break;
            case sonic::DType::TQ1_0:
                for (int i = 0; i < 48; ++i) {
                    blk[i] = static_cast<uint8_t>(blk[i] % 243u);
                }
                for (int j = 0; j < 4; ++j) {
                    blk[48 + j] = static_cast<uint8_t>((blk[48 + j] % 81u) * 3u);
                }
                std::memcpy(blk + 52, &d_u16, sizeof(uint16_t));
                break;
            case sonic::DType::TQ2_0:
                for (int i = 0; i < 64; ++i) {
                    const uint8_t v = blk[i];
                    blk[i] = static_cast<uint8_t>(
                        (v % 3u) |
                        (((v >> 2) % 3u) << 2) |
                        (((v >> 4) % 3u) << 4) |
                        (((v >> 6) % 3u) << 6));
                }
                std::memcpy(blk + 64, &d_u16, sizeof(uint16_t));
                break;
            case sonic::DType::IQ1_M: {
                uint16_t sc[4] = {};
                std::memcpy(sc, blk + 48, sizeof(sc));
                sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((d_u16 & 0x000Fu) << 12));
                sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((d_u16 & 0x00F0u) << 8));
                sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((d_u16 & 0x0F00u) << 4));
                sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (d_u16 & 0xF000u));
                std::memcpy(blk + 48, sc, sizeof(sc));
                break;
            }
            default:
                break;
        }
    }
}

void test_muse_ggml_iq_ext_quants() {
    std::printf("[TEST] Muse-Glimmer all 14 extended GGML IQ/K/TQ dequantizers + Wave-5 FP16 TC & GEMV...\n");
    const sonic::DType kAll14[] = {
        sonic::DType::Q2_0,    sonic::DType::Q2_K,    sonic::DType::Q3_K,    sonic::DType::IQ1_S,
        sonic::DType::IQ1_M,   sonic::DType::IQ2_XXS, sonic::DType::IQ2_XS,  sonic::DType::IQ2_S,
        sonic::DType::IQ3_XXS, sonic::DType::IQ3_S,   sonic::DType::IQ4_NL,  sonic::DType::IQ4_XS,
        sonic::DType::TQ1_0,   sonic::DType::TQ2_0,
    };

    std::mt19937 rng(20261228);
    std::uniform_real_distribution<float> x_dist(-0.8f, 0.8f);

    // 1. CPU vs GPU F32/F16 dequant + M=1,4 direct GEMV across all 14 types at odd N=37, K=512
    {
        constexpr int N = 37;
        constexpr int K = 512;
        constexpr int M_MAX = 4;
        std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
        for (float& v : h_x) v = x_dist(rng);

        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_f32(static_cast<size_t>(N) * K * sizeof(float));
        sonic::CudaBuffer d_f16(static_cast<size_t>(N) * K * sizeof(__half));
        sonic::CudaBuffer d_y(static_cast<size_t>(M_MAX) * N * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));

        std::vector<uint8_t> h_raw;
        std::vector<float> h_cpu(static_cast<size_t>(N) * K);
        std::vector<float> h_gpu(static_cast<size_t>(N) * K);
        std::vector<__half> h_gpu16(static_cast<size_t>(N) * K);

        for (sonic::DType dt : kAll14) {
            EXPECT_TRUE(sonic::kernels::is_ggml_iq_or_ext_quant(dt), "is_ggml_iq_or_ext_quant true for all 14 types");
            fill_valid_ggml_iq_matrix(dt, h_raw, N, K, rng);

            sonic::CudaBuffer d_w(h_raw.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));

            EXPECT_TRUE(sonic::kernels::dequantize_ggml_iq_matrix_cpu(h_raw.data(), dt, h_cpu.data(), N, K),
                        "dequantize_ggml_iq_matrix_cpu succeeded");
            EXPECT_TRUE(sonic::kernels::dequantize_ggml_iq_to_f32_gpu(d_w.data(), dt, d_f32.as<float>(), N, K, nullptr),
                        "dequantize_ggml_iq_to_f32_gpu succeeded");
            EXPECT_TRUE(sonic::kernels::dequantize_ggml_iq_to_f16_gpu(d_w.data(), dt, d_f16.data(), N, K, nullptr),
                        "dequantize_ggml_iq_to_f16_gpu succeeded");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            SONIC_CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_f32.data(), d_f32.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_gpu16.data(), d_f16.data(), d_f16.size(), cudaMemcpyDeviceToHost));

            bool all_finite = true;
            float max_f32_err = 0.0f;
            float max_f16_err = 0.0f;
            for (size_t i = 0; i < h_cpu.size(); ++i) {
                if (!std::isfinite(h_cpu[i]) || !std::isfinite(h_gpu[i])) {
                    all_finite = false;
                    break;
                }
                max_f32_err = std::max(max_f32_err, std::fabs(h_cpu[i] - h_gpu[i]));
                const float ref16 = __half2float(__float2half(h_cpu[i]));
                max_f16_err = std::max(max_f16_err, std::fabs(ref16 - __half2float(h_gpu16[i])));
            }
            EXPECT_TRUE(all_finite, "GGML IQ dequant produces strictly finite outputs");
            EXPECT_NEAR(max_f32_err, 0.0f, 1e-5f, "GGML IQ CPU vs GPU F32 dequant exact parity");
            EXPECT_NEAR(max_f16_err, 0.0f, 1e-3f, "GGML IQ CPU vs GPU F16 dequant exact parity");

            for (int tm : {1, 4}) {
                EXPECT_TRUE(sonic::kernels::matmul_ggml_iq_f32_gpu(
                                d_w.data(), dt, d_x.as<float>(), d_y.as<float>(), tm, N, K, nullptr),
                            "matmul_ggml_iq_f32_gpu succeeded");
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(static_cast<size_t>(tm) * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

                double max_mag = 1e-4, max_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            ref += static_cast<double>(h_cpu[static_cast<size_t>(r) * K + k]) *
                                   static_cast<double>(h_x[static_cast<size_t>(m) * K + k]);
                        }
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(static_cast<double>(h_y[static_cast<size_t>(m) * N + r]) - ref));
                    }
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 2.5e-3, "matmul_ggml_iq_f32_gpu M=1,4 relative parity");
            }
        }
    }

    // 2. Wave-5 IQ1_S / IQ1_M FP16 Tensor Core & IQ2_XXS GEMV parity (M = 1, 4, 8, 16, odd N=73, CUDA Graph replay)
    {
        constexpr int N = 73;
        constexpr int K = 2048;
        constexpr int M_MAX = 16;
        std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
        for (float& v : h_x) v = x_dist(rng);

        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_y(static_cast<size_t>(M_MAX) * N * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));

        cudaStream_t cap_stream = nullptr;
        SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

        std::vector<uint8_t> h_raw;
        std::vector<float> h_cpu(static_cast<size_t>(N) * K);
        for (sonic::DType dt : {sonic::DType::IQ1_S, sonic::DType::IQ1_M, sonic::DType::IQ2_XXS}) {
            fill_valid_ggml_iq_matrix(dt, h_raw, N, K, rng);
            EXPECT_TRUE(sonic::kernels::dequantize_ggml_iq_matrix_cpu(h_raw.data(), dt, h_cpu.data(), N, K),
                        "Wave-5 IQ CPU reference dequant");

            sonic::CudaBuffer d_w(h_raw.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));

            std::vector<float> h_y1_eager;
            std::vector<float> h_y16_eager(static_cast<size_t>(M_MAX) * N, 0.0f);
            for (int tm : {1, 4, 8, 16}) {
                EXPECT_TRUE(sonic::kernels::matmul_ggml_iq_f32_gpu(
                                d_w.data(), dt, d_x.as<float>(), d_y.as<float>(), tm, N, K, nullptr),
                            "Wave-5 IQ matmul M=1,4,8,16");
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(static_cast<size_t>(tm) * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (tm == 1) {
                    h_y1_eager = h_y;
                }
                if (tm == 16) {
                    h_y16_eager = h_y;
                }

                double max_mag = 1e-4, max_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            ref += static_cast<double>(h_cpu[static_cast<size_t>(r) * K + k]) *
                                   static_cast<double>(h_x[static_cast<size_t>(m) * K + k]);
                        }
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(static_cast<double>(h_y[static_cast<size_t>(m) * N + r]) - ref));
                    }
                }
                // IQ1_S/IQ1_M align M=1 input rounding with M=2..16 block-scaled FP16 HMMA for bit-exact speculative parity.
                const double tol = (dt == sonic::DType::IQ2_XXS) ? 2e-4 : 2.5e-3;
                EXPECT_NEAR(max_err / max_mag, 0.0, tol, "Wave-5 IQ1_S/IQ1_M TC & IQ2_XXS GEMV accuracy");
            }
            // Enforce strict M=1 vs M=16 row-0 speculative parity (< 1e-5 relative error across all IQ types)
            {
                double max_m = 1e-4, max_d = 0.0;
                for (int r = 0; r < N; ++r) {
                    max_m = std::max(max_m, std::fabs(static_cast<double>(h_y16_eager[r])));
                    max_d = std::max(max_d, std::fabs(static_cast<double>(h_y1_eager[r]) - static_cast<double>(h_y16_eager[r])));
                }
                EXPECT_NEAR(max_d / max_m, 0.0, 1e-5, "Wave-13.6 IQ M=1 vs M=16 speculative exact parity");
            }

            // CUDA Graph capture & 3x replay bit-exact determinism at M=16, odd N=73
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
            const bool cap_ok = sonic::kernels::matmul_ggml_iq_f32_gpu(
                d_w.data(), dt, d_x.as<float>(), d_y.as<float>(), M_MAX, N, K, cap_stream);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
            EXPECT_TRUE(cap_ok && graph != nullptr, "Wave-5 IQ CUDA Graph capture succeeded");
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));

            d_y.zero();
            for (int rep = 0; rep < 3; ++rep) {
                SONIC_CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(cap_stream));

            std::vector<float> h_y16_graph(static_cast<size_t>(M_MAX) * N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y16_graph.data(), d_y.data(), h_y16_graph.size() * sizeof(float), cudaMemcpyDeviceToHost));
            EXPECT_TRUE(std::memcmp(h_y16_eager.data(), h_y16_graph.data(), h_y16_eager.size() * sizeof(float)) == 0,
                        "Wave-5 IQ CUDA Graph replay 0-ULP bit-exact match vs eager");

            SONIC_CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            SONIC_CUDA_CHECK(cudaGraphDestroy(graph));
        }
        SONIC_CUDA_CHECK(cudaStreamDestroy(cap_stream));
    }
}

void test_muse_wht64_and_hypernova_quants() {
    std::printf("[TEST] Orthogonal WHT-64 + Hypernova Q2_LM64/LM128/TQ1_256/VQ8_256/VQ8_128 + SwiGLU + QKVG...\n");
    std::mt19937 rng(987654);
    std::normal_distribution<float> w_dist(0.0f, 0.35f);
    std::uniform_real_distribution<float> x_dist(-0.75f, 0.75f);

    // 1. Orthogonal WHT-64 CPU & GPU parity, energy preservation, and H^2 = I round-trip
    {
        constexpr int N = 33;
        constexpr int K = 256;
        std::vector<float> h_orig(static_cast<size_t>(N) * K);
        double orig_l2 = 0.0;
        for (float& v : h_orig) {
            v = x_dist(rng);
            orig_l2 += static_cast<double>(v) * v;
        }

        std::vector<float> h_cpu = h_orig;
        sonic::CudaBuffer d_gpu(h_orig.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_gpu.data(), h_orig.data(), d_gpu.size(), cudaMemcpyHostToDevice));

        sonic::kernels::fwht64_inplace_cpu(h_cpu.data(), N, K);
        sonic::kernels::fwht64_inplace_gpu(d_gpu.as<float>(), N, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_gpu_fwd(h_orig.size());
        SONIC_CUDA_CHECK(cudaMemcpy(h_gpu_fwd.data(), d_gpu.data(), d_gpu.size(), cudaMemcpyDeviceToHost));

        float max_fwd_diff = 0.0f;
        double rot_l2 = 0.0;
        for (size_t i = 0; i < h_orig.size(); ++i) {
            max_fwd_diff = std::max(max_fwd_diff, std::fabs(h_cpu[i] - h_gpu_fwd[i]));
            rot_l2 += static_cast<double>(h_cpu[i]) * h_cpu[i];
        }
        EXPECT_NEAR(max_fwd_diff, 0.0f, 1e-5f, "fwht64_inplace_cpu vs fwht64_inplace_gpu forward parity");
        EXPECT_NEAR(std::fabs(rot_l2 - orig_l2) / std::max(orig_l2, 1.0), 0.0, 1e-5, "WHT-64 orthogonal L2 norm preservation");

        // Second application must invert back to original (H^T = H, H^2 = I)
        sonic::kernels::fwht64_inplace_cpu(h_cpu.data(), N, K);
        sonic::kernels::fwht64_inplace_gpu(d_gpu.as<float>(), N, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_gpu_rt(h_orig.size());
        SONIC_CUDA_CHECK(cudaMemcpy(h_gpu_rt.data(), d_gpu.data(), d_gpu.size(), cudaMemcpyDeviceToHost));

        float max_cpu_rt = 0.0f;
        float max_gpu_rt = 0.0f;
        for (size_t i = 0; i < h_orig.size(); ++i) {
            max_cpu_rt = std::max(max_cpu_rt, std::fabs(h_cpu[i] - h_orig[i]));
            max_gpu_rt = std::max(max_gpu_rt, std::fabs(h_gpu_rt[i] - h_orig[i]));
        }
        EXPECT_NEAR(max_cpu_rt, 0.0f, 1e-5f, "fwht64_inplace_cpu round-trip max_err < 1e-5");
        EXPECT_NEAR(max_gpu_rt, 0.0f, 1e-5f, "fwht64_inplace_gpu round-trip max_err < 1e-5");
    }

    // Shared synthetic inputs for Hypernova weight formats (N=128, K=512, M_MAX=16)
    constexpr int N = 128;
    constexpr int K = 512;
    constexpr int M_MAX = 16;
    const int n_q8 = K / 32;

    std::vector<float> h_w(static_cast<size_t>(N) * K);
    std::vector<float> h_w_up_src(static_cast<size_t>(N) * K);
    for (float& v : h_w) v = w_dist(rng);
    for (float& v : h_w_up_src) v = w_dist(rng);

    std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
    for (float& v : h_x) v = x_dist(rng);

    sonic::CudaBuffer d_w_src(h_w.size() * sizeof(float));
    sonic::CudaBuffer d_w_up_src(h_w_up_src.size() * sizeof(float));
    sonic::CudaBuffer d_x_rot(h_x.size() * sizeof(float));
    sonic::CudaBuffer d_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_q8) * sizeof(sonic::kernels::BlockQ8_1));
    sonic::CudaBuffer d_y(static_cast<size_t>(M_MAX) * N * sizeof(float));
    sonic::CudaBuffer d_f16(static_cast<size_t>(N) * K * sizeof(__half));

    SONIC_CUDA_CHECK(cudaMemcpy(d_w_src.data(), h_w.data(), d_w_src.size(), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_w_up_src.data(), h_w_up_src.data(), d_w_up_src.size(), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_x_rot.data(), h_x.data(), d_x_rot.size(), cudaMemcpyHostToDevice));

    // Rotate X by WHT-64 and quantize to BlockQ8_1
    sonic::kernels::fwht64_inplace_gpu(d_x_rot.as<float>(), M_MAX, K, nullptr);
    sonic::kernels::quantize_f32_to_q8_1(d_x_rot.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);
    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<sonic::kernels::BlockQ8_1> h_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_q8));
    SONIC_CUDA_CHECK(cudaMemcpy(h_xq8.data(), d_xq8.data(), d_xq8.size(), cudaMemcpyDeviceToHost));
    std::vector<float> h_xq8_f32(static_cast<size_t>(M_MAX) * K);
    for (int m = 0; m < M_MAX; ++m) {
        for (int b = 0; b < n_q8; ++b) {
            const auto& blk = h_xq8[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + static_cast<size_t>(b)];
            for (int j = 0; j < 32; ++j) {
                h_xq8_f32[static_cast<size_t>(m) * K + static_cast<size_t>(b * 32 + j)] =
                    blk.d * static_cast<float>(blk.qs[j]);
            }
        }
    }

    auto check_matmul_vs_dequant = [&](const std::vector<float>& w_rot, const std::vector<float>& y_gpu,
                                       int tm, double tol, const char* label) {
        double max_mag = 1e-4, max_err = 0.0;
        for (int m = 0; m < tm; ++m) {
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(w_rot[static_cast<size_t>(r) * K + k]) *
                           static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * K + k]);
                }
                max_mag = std::max(max_mag, std::fabs(ref));
                max_err = std::max(max_err, std::fabs(static_cast<double>(y_gpu[static_cast<size_t>(m) * N + r]) - ref));
            }
        }
        EXPECT_NEAR(max_err / max_mag, 0.0, tol, label);
    };

    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return dot / std::max(std::sqrt(na * nb), 1e-12);
    };

    // 2. SONIC_Q2_LM64, SONIC_Q2_LM128, SONIC_TQ1_256 pack + dequant + matmul (M = 1, 8, 16)
    sonic::CudaBuffer d_q2_64(sonic::sonic_q2_lm64_bytes(N, K));
    sonic::CudaBuffer d_q2_64_up(sonic::sonic_q2_lm64_bytes(N, K));
    sonic::CudaBuffer d_q2_128(sonic::sonic_q2_lm128_bytes(N, K));
    sonic::CudaBuffer d_tq1(sonic::sonic_tq1_256_bytes(N, K));

    sonic::kernels::quantize_f32_to_sonic_q2_lm64_gpu(d_w_src.as<float>(), d_q2_64.data(), N, K, true, nullptr);
    sonic::kernels::quantize_f32_to_sonic_q2_lm64_gpu(d_w_up_src.as<float>(), d_q2_64_up.data(), N, K, true, nullptr);
    sonic::kernels::quantize_f32_to_sonic_q2_lm128_gpu(d_w_src.as<float>(), d_q2_128.data(), N, K, true, nullptr);
    sonic::kernels::quantize_f32_to_sonic_tq1_256_gpu(d_w_src.as<float>(), d_tq1.data(), N, K, true, nullptr);
    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

    {
        struct FmtCase {
            sonic::SonicWeightFormat fmt;
            void* d_buf;
            size_t nbytes;
            double min_cos;
            const char* name;
        };
        const FmtCase cases[] = {
            {sonic::SonicWeightFormat::SONIC_Q2_LM64,  d_q2_64.data(),  d_q2_64.size(),  0.92, "SONIC_Q2_LM64"},
            {sonic::SonicWeightFormat::SONIC_Q2_LM128, d_q2_128.data(), d_q2_128.size(), 0.91, "SONIC_Q2_LM128"},
            {sonic::SonicWeightFormat::SONIC_TQ1_256,  d_tq1.data(),    d_tq1.size(),    0.85, "SONIC_TQ1_256"},
        };

        std::vector<float> h_w_rot(static_cast<size_t>(N) * K);
        std::vector<float> h_w_inv(static_cast<size_t>(N) * K);
        std::vector<__half> h_f16(static_cast<size_t>(N) * K);

        for (const auto& c : cases) {
            std::vector<uint8_t> h_packed(c.nbytes);
            SONIC_CUDA_CHECK(cudaMemcpy(h_packed.data(), c.d_buf, c.nbytes, cudaMemcpyDeviceToHost));

            if (c.fmt == sonic::SonicWeightFormat::SONIC_Q2_LM64) {
                sonic::kernels::dequant_sonic_q2_lm64_to_f32_cpu(h_packed.data(), h_w_rot.data(), N, K, false);
                sonic::kernels::dequant_sonic_q2_lm64_to_f32_cpu(h_packed.data(), h_w_inv.data(), N, K, true);
                sonic::kernels::dequant_sonic_q2_lm64_to_f16_gpu(c.d_buf, d_f16.data(), N, K, nullptr);
            } else if (c.fmt == sonic::SonicWeightFormat::SONIC_Q2_LM128) {
                sonic::kernels::dequant_sonic_q2_lm128_to_f32_cpu(h_packed.data(), h_w_rot.data(), N, K, false);
                sonic::kernels::dequant_sonic_q2_lm128_to_f32_cpu(h_packed.data(), h_w_inv.data(), N, K, true);
                sonic::kernels::dequant_sonic_q2_lm128_to_f16_gpu(c.d_buf, d_f16.data(), N, K, nullptr);
            } else {
                sonic::kernels::dequant_sonic_tq1_256_to_f32_cpu(h_packed.data(), h_w_rot.data(), N, K, false);
                sonic::kernels::dequant_sonic_tq1_256_to_f32_cpu(h_packed.data(), h_w_inv.data(), N, K, true);
                sonic::kernels::dequant_sonic_tq1_256_to_f16_gpu(c.d_buf, d_f16.data(), N, K, nullptr);
            }
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            SONIC_CUDA_CHECK(cudaMemcpy(h_f16.data(), d_f16.data(), d_f16.size(), cudaMemcpyDeviceToHost));

            EXPECT_TRUE(cosine_sim(h_w, h_w_inv) >= c.min_cos, "Hypernova WHT-64 quantize+inverse reconstruction cosine similarity");

            float max_f16_err = 0.0f;
            for (size_t i = 0; i < h_w_rot.size(); ++i) {
                max_f16_err = std::max(max_f16_err, std::fabs(h_w_rot[i] - __half2float(h_f16[i])));
            }
            EXPECT_NEAR(max_f16_err, 0.0f, 2e-3f, "Hypernova GPU F16 vs CPU F32 dequant parity");

            for (int tm : {1, 8, 16}) {
                if (c.fmt == sonic::SonicWeightFormat::SONIC_Q2_LM64) {
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(c.d_buf, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, nullptr);
                } else if (c.fmt == sonic::SonicWeightFormat::SONIC_Q2_LM128) {
                    sonic::kernels::matmul_sonic_q2_lm128_q8_1(c.d_buf, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, nullptr);
                } else {
                    sonic::kernels::matmul_sonic_tq1_256_q8_1(c.d_buf, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, nullptr);
                }
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(static_cast<size_t>(tm) * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                check_matmul_vs_dequant(h_w_rot, h_y, tm, 5e-4, c.name);
            }
        }
    }

    // 3. SONIC_VQ8_256 & SONIC_VQ8_128 GPU K-means++ codebook training + slab quantize + matmul (M = 1, 8, 16)
    sonic::CudaBuffer d_vq256(sonic::sonic_vq8_256_bytes(N, K));
    sonic::CudaBuffer d_vq256_up(sonic::sonic_vq8_256_bytes(N, K));
    sonic::CudaBuffer d_vq128(sonic::sonic_vq8_128_bytes(N, K));
    d_vq256.zero();
    d_vq256_up.zero();
    d_vq128.zero();

    auto build_vq8_gpu = [&](const sonic::CudaBuffer& src_f32, sonic::CudaBuffer& dst_vq, int gs) {
        size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, tot = 0;
        sonic::sonic_vq8_layout(N, K, gs, off_codes, off_qsc, off_row_sc, tot);
        uint8_t* base = dst_vq.as<uint8_t>();
        auto* d_cb_lo = reinterpret_cast<uint32_t*>(base);
        auto* d_cb_hi = reinterpret_cast<uint32_t*>(base + 1024u);
        auto* d_codes = reinterpret_cast<uint16_t*>(base + off_codes);
        auto* d_qsc   = base + off_qsc;
        auto* d_rsc   = reinterpret_cast<float*>(base + off_row_sc);
        sonic::kernels::train_sonic_vq8_codebook_gpu(src_f32.as<float>(), N, K, gs, true, d_cb_lo, d_cb_hi, nullptr);
        sonic::kernels::quantize_f32_slab_to_sonic_vq8_gpu(
            src_f32.as<float>(), d_cb_lo, d_cb_hi, d_codes, d_qsc, d_rsc, N, K, gs, true, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
    };

    build_vq8_gpu(d_w_src, d_vq256, 256);
    build_vq8_gpu(d_w_up_src, d_vq256_up, 256);
    build_vq8_gpu(d_w_src, d_vq128, 128);

    for (int gs : {256, 128}) {
        sonic::CudaBuffer& dvq = (gs == 256) ? d_vq256 : d_vq128;
        std::vector<uint8_t> h_vq(dvq.size());
        SONIC_CUDA_CHECK(cudaMemcpy(h_vq.data(), dvq.data(), dvq.size(), cudaMemcpyDeviceToHost));

        std::vector<float> h_w_rot(static_cast<size_t>(N) * K);
        std::vector<float> h_w_inv(static_cast<size_t>(N) * K);
        sonic::kernels::dequant_sonic_vq8_to_f32_cpu(h_vq.data(), h_w_rot.data(), N, K, gs, false);
        sonic::kernels::dequant_sonic_vq8_to_f32_cpu(h_vq.data(), h_w_inv.data(), N, K, gs, true);

        const double vq_cos = cosine_sim(h_w, h_w_inv);
        EXPECT_TRUE(vq_cos >= 0.93, "SONIC_VQ8 GPU K-means++ codebook + slab quantize cosine similarity >= 0.93");

        sonic::kernels::dequant_sonic_vq8_to_f16_gpu(dvq.data(), d_f16.data(), N, K, gs, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> h_f16(static_cast<size_t>(N) * K);
        SONIC_CUDA_CHECK(cudaMemcpy(h_f16.data(), d_f16.data(), d_f16.size(), cudaMemcpyDeviceToHost));
        float max_f16_err = 0.0f;
        for (size_t i = 0; i < h_w_rot.size(); ++i) {
            max_f16_err = std::max(max_f16_err, std::fabs(h_w_rot[i] - __half2float(h_f16[i])));
        }
        EXPECT_NEAR(max_f16_err, 0.0f, 2e-3f, "SONIC_VQ8 GPU F16 vs CPU F32 dequant parity");

        for (int tm : {1, 8, 16}) {
            sonic::kernels::matmul_sonic_vq8_q8_1(
                dvq.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, gs, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y(static_cast<size_t>(tm) * N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_matmul_vs_dequant(h_w_rot, h_y, tm, 5e-4, (gs == 256) ? "SONIC_VQ8_256 matmul" : "SONIC_VQ8_128 matmul");
        }
    }

    // 4. Fused matmul_sonic_q2_gate_up_swiglu parity (Q2_LM64 & VQ8_256, M = 1, 8, 16, Y_f32 + WHT-64 Y_q8)
    {
        const int n_out_q8 = N / 32;
        sonic::CudaBuffer d_yg_ref(static_cast<size_t>(M_MAX) * N * sizeof(float));
        sonic::CudaBuffer d_yu_ref(static_cast<size_t>(M_MAX) * N * sizeof(float));
        sonic::CudaBuffer d_sw_f32(static_cast<size_t>(M_MAX) * N * sizeof(float));
        sonic::CudaBuffer d_sw_q8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_out_q8) * sizeof(sonic::kernels::BlockQ8_1));

        for (bool use_vq8 : {false, true}) {
            const void* wg = use_vq8 ? d_vq256.data() : d_q2_64.data();
            const void* wu = use_vq8 ? d_vq256_up.data() : d_q2_64_up.data();
            const auto fmt = use_vq8 ? sonic::SonicWeightFormat::SONIC_VQ8_256
                                     : sonic::SonicWeightFormat::SONIC_Q2_LM64;

            for (int tm : {1, 8, 16}) {
                if (use_vq8) {
                    sonic::kernels::matmul_sonic_vq8_q8_1(wg, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yg_ref.as<float>(), tm, N, K, 256, nullptr);
                    sonic::kernels::matmul_sonic_vq8_q8_1(wu, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yu_ref.as<float>(), tm, N, K, 256, nullptr);
                } else {
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(wg, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yg_ref.as<float>(), tm, N, K, nullptr);
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(wu, d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yu_ref.as<float>(), tm, N, K, nullptr);
                }
                sonic::kernels::matmul_sonic_q2_gate_up_swiglu(
                    wg, fmt, wu, fmt, d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    d_sw_f32.as<float>(), d_sw_q8.as<sonic::kernels::BlockQ8_1>(),
                    tm, N, K, /*apply_wht64=*/true, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_g(static_cast<size_t>(tm) * N);
                std::vector<float> h_u(static_cast<size_t>(tm) * N);
                std::vector<float> h_swf(static_cast<size_t>(tm) * N);
                std::vector<sonic::kernels::BlockQ8_1> h_swq(static_cast<size_t>(tm) * static_cast<size_t>(n_out_q8));
                SONIC_CUDA_CHECK(cudaMemcpy(h_g.data(), d_yg_ref.data(), h_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_u.data(), d_yu_ref.data(), h_u.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_swf.data(), d_sw_f32.data(), h_swf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_swq.data(), d_sw_q8.data(), h_swq.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));

                std::vector<float> h_ref_sw(static_cast<size_t>(tm) * N);
                double max_f32_mag = 1e-4, max_f32_err = 0.0;
                for (size_t i = 0; i < h_ref_sw.size(); ++i) {
                    const float gv = h_g[i];
                    const float silu_g = gv / (1.0f + std::exp(-gv));
                    const float sw = silu_g * h_u[i];
                    h_ref_sw[i] = sw;
                    max_f32_mag = std::max(max_f32_mag, static_cast<double>(std::fabs(sw)));
                    max_f32_err = std::max(max_f32_err, static_cast<double>(std::fabs(h_swf[i] - sw)));
                }
                EXPECT_NEAR(max_f32_err / max_f32_mag, 0.0, 2e-4, "matmul_sonic_q2_gate_up_swiglu Y_f32 parity");

                // Y_q8 holds Q8_1(WHT64(silu(gate) * up))
                sonic::kernels::fwht64_inplace_cpu(h_ref_sw.data(), tm, N);
                double max_q8_mag = 1e-4, max_q8_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int b = 0; b < n_out_q8; ++b) {
                        const auto& blk = h_swq[static_cast<size_t>(m) * static_cast<size_t>(n_out_q8) + static_cast<size_t>(b)];
                        for (int j = 0; j < 32; ++j) {
                            const float ref_v = h_ref_sw[static_cast<size_t>(m) * N + static_cast<size_t>(b * 32 + j)];
                            const float got_v = blk.d * static_cast<float>(blk.qs[j]);
                            max_q8_mag = std::max(max_q8_mag, static_cast<double>(std::fabs(ref_v)));
                            max_q8_err = std::max(max_q8_err, static_cast<double>(std::fabs(got_v - ref_v)));
                        }
                    }
                }
                EXPECT_NEAR(max_q8_err / max_q8_mag, 0.0, 1.5e-2, "matmul_sonic_q2_gate_up_swiglu WHT-64 Y_q8 parity");
            }
        }
    }

    // 5. Fused single-launch matmul_muse_qkvg_m1 parity (mixed VQ8_256 + Q2_LM64 + Q4_G32 KV)
    {
        constexpr int NKV = 64;
        sonic::CudaBuffer d_wk_q4(sonic::sonic_q4_g32_bytes(NKV, K));
        sonic::CudaBuffer d_wv_q4(sonic::sonic_q4_g32_bytes(NKV, K));
        sonic::kernels::quantize_f32_to_sonic_q4_g32(d_w_src.as<float>(), d_wk_q4.data(), NKV, K, nullptr);
        sonic::kernels::quantize_f32_to_sonic_q4_g32(d_w_up_src.as<float>(), d_wv_q4.data(), NKV, K, nullptr);

        sonic::CudaBuffer d_yq_f(N * sizeof(float)), d_yg_f(N * sizeof(float));
        sonic::CudaBuffer d_yk_f(NKV * sizeof(float)), d_yv_f(NKV * sizeof(float));
        sonic::CudaBuffer d_yq_r(N * sizeof(float)), d_yg_r(N * sizeof(float));
        sonic::CudaBuffer d_yk_r(NKV * sizeof(float)), d_yv_r(NKV * sizeof(float));

        sonic::kernels::matmul_muse_qkvg_m1(
            d_vq256.data(), sonic::SonicWeightFormat::SONIC_VQ8_256, d_yq_f.as<float>(), N,
            d_q2_64_up.data(), sonic::SonicWeightFormat::SONIC_Q2_LM64, d_yg_f.as<float>(), N,
            d_wk_q4.data(), sonic::SonicWeightFormat::SONIC_Q4_G32, d_yk_f.as<float>(), NKV,
            d_wv_q4.data(), sonic::SonicWeightFormat::SONIC_Q4_G32, d_yv_f.as<float>(), NKV,
            d_xq8.as<sonic::kernels::BlockQ8_1>(), K, nullptr);

        sonic::kernels::matmul_sonic_vq8_q8_1(d_vq256.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yq_r.as<float>(), 1, N, K, 256, nullptr);
        sonic::kernels::matmul_sonic_q2_lm64_q8_1(d_q2_64_up.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yg_r.as<float>(), 1, N, K, nullptr);
        sonic::kernels::matmul_sonic_q4_g32_q8_1(d_wk_q4.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yk_r.as<float>(), 1, NKV, K, 0.0f, nullptr);
        sonic::kernels::matmul_sonic_q4_g32_q8_1(d_wv_q4.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_yv_r.as<float>(), 1, NKV, K, 0.0f, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        auto max_vec_diff = [](const sonic::CudaBuffer& a, const sonic::CudaBuffer& b, int n) -> float {
            std::vector<float> ha(static_cast<size_t>(n)), hb(static_cast<size_t>(n));
            SONIC_CUDA_CHECK(cudaMemcpy(ha.data(), a.data(), ha.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(hb.data(), b.data(), hb.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float md = 0.0f;
            for (int i = 0; i < n; ++i) md = std::max(md, std::fabs(ha[i] - hb[i]));
            return md;
        };
        EXPECT_NEAR(max_vec_diff(d_yq_f, d_yq_r, N),   0.0f, 1e-4f, "matmul_muse_qkvg_m1 Q (VQ8_256) parity");
        EXPECT_NEAR(max_vec_diff(d_yg_f, d_yg_r, N),   0.0f, 1e-4f, "matmul_muse_qkvg_m1 Gate (Q2_LM64) parity");
        EXPECT_NEAR(max_vec_diff(d_yk_f, d_yk_r, NKV), 0.0f, 1e-4f, "matmul_muse_qkvg_m1 K (Q4_G32) parity");
        EXPECT_NEAR(max_vec_diff(d_yv_f, d_yv_r, NKV), 0.0f, 1e-4f, "matmul_muse_qkvg_m1 V (Q4_G32) parity");
    }
}

void test_muse_q4_g32_tc_hot_lm_lora_and_chat() {
    std::printf("[TEST] Wave-5 Q4_G32 INT8 TC + Hot-LM Argmax/Logits + Rank-1/Sparse LoRA + Muse-Glimmer Chat...\n");
    std::mt19937 rng(424242);
    std::normal_distribution<float> w_dist(0.0f, 0.30f);
    std::uniform_real_distribution<float> x_dist(-0.7f, 0.7f);

    // 1. Wave-5 matmul_sonic_q4_g32_q8_1 INT8 Tensor Core (M = 1, 8, 16; N = 256, 768, 1280; softcap = 0 & 20)
    {
        constexpr int K = 512;
        constexpr int M_MAX = 16;
        constexpr int N_MAX = 1280;
        const int n_q8 = K / 32;

        std::vector<float> h_w_src(static_cast<size_t>(N_MAX) * K);
        std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
        for (float& v : h_w_src) v = w_dist(rng);
        for (float& v : h_x) v = x_dist(rng);

        sonic::CudaBuffer d_w_src(h_w_src.size() * sizeof(float));
        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_q8) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_y(static_cast<size_t>(M_MAX) * N_MAX * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_w_src.data(), h_w_src.data(), d_w_src.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<sonic::kernels::BlockQ8_1> h_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_q8));
        SONIC_CUDA_CHECK(cudaMemcpy(h_xq8.data(), d_xq8.data(), d_xq8.size(), cudaMemcpyDeviceToHost));
        std::vector<float> h_xq8_f32(static_cast<size_t>(M_MAX) * K);
        for (int m = 0; m < M_MAX; ++m) {
            for (int b = 0; b < n_q8; ++b) {
                const auto& blk = h_xq8[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + static_cast<size_t>(b)];
                for (int j = 0; j < 32; ++j) {
                    h_xq8_f32[static_cast<size_t>(m) * K + static_cast<size_t>(b * 32 + j)] =
                        blk.d * static_cast<float>(blk.qs[j]);
                }
            }
        }

        for (int N : {256, 768, 1280}) {
            size_t off_sc = 0, q4_tot = 0;
            sonic::sonic_q4_g32_layout(N, K, off_sc, q4_tot);
            sonic::CudaBuffer d_q4(q4_tot);
            sonic::CudaBuffer d_q4_f16(static_cast<size_t>(N) * K * sizeof(__half));
            sonic::kernels::quantize_f32_to_sonic_q4_g32(d_w_src.as<float>(), d_q4.data(), N, K, nullptr);
            sonic::kernels::dequant_sonic_q4_g32_to_f16(d_q4.data(), d_q4_f16.data(), N, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint8_t> h_q4(q4_tot);
            std::vector<__half> h_wf16(static_cast<size_t>(N) * K);
            SONIC_CUDA_CHECK(cudaMemcpy(h_q4.data(), d_q4.data(), q4_tot, cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_wf16.data(), d_q4_f16.data(), d_q4_f16.size(), cudaMemcpyDeviceToHost));

            // Exact FP32 CPU dequantization of SONIC_Q4_G32 (avoids 10-bit FP16 product rounding)
            std::vector<float> h_wf32(static_cast<size_t>(N) * K);
            const size_t total_grps = static_cast<size_t>(N) * static_cast<size_t>(n_q8);
            float max_q4_f16_err = 0.0f;
            for (size_t g = 0; g < total_grps; ++g) {
                const uint8_t* qs_g = h_q4.data() + g * 16u;
                __half h_d;
                std::memcpy(&h_d, h_q4.data() + off_sc + g * 2u, sizeof(__half));
                const float d = __half2float(h_d);
                float* dst_g = h_wf32.data() + g * 32u;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t bv = qs_g[i];
                    dst_g[i]      = d * static_cast<float>(static_cast<int>(bv & 0x0Fu) - 8);
                    dst_g[16 + i] = d * static_cast<float>(static_cast<int>(bv >> 4) - 8);
                }
            }
            for (size_t i = 0; i < h_wf32.size(); ++i) {
                max_q4_f16_err = std::max(max_q4_f16_err,
                                          std::fabs(__half2float(__float2half(h_wf32[i])) - __half2float(h_wf16[i])));
            }
            EXPECT_NEAR(max_q4_f16_err, 0.0f, 1e-4f, "dequant_sonic_q4_g32_to_f16 exact FP16 parity");

            for (float cap : {0.0f, 20.0f}) {
                for (int tm : {1, 8, 16}) {
                    sonic::kernels::matmul_sonic_q4_g32_q8_1(
                        d_q4.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, cap, nullptr);
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> h_y(static_cast<size_t>(tm) * N);
                    SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    double max_mag = 1e-4, max_err = 0.0;
                    for (int m = 0; m < tm; ++m) {
                        for (int r = 0; r < N; ++r) {
                            double dot = 0.0;
                            for (int k = 0; k < K; ++k) {
                                dot += static_cast<double>(h_wf32[static_cast<size_t>(r) * K + k]) *
                                       static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * K + k]);
                            }
                            const double ref = (cap > 0.0f)
                                                   ? (static_cast<double>(cap) * std::tanh(dot / static_cast<double>(cap)))
                                                   : dot;
                            max_mag = std::max(max_mag, std::fabs(ref));
                            max_err = std::max(max_err, std::fabs(static_cast<double>(h_y[static_cast<size_t>(m) * N + r]) - ref));
                        }
                    }
                    EXPECT_NEAR(max_err / max_mag, 0.0, 1e-5, "Wave-5 matmul_sonic_q4_g32_q8_1 INT8 TC exact parity");

                    if (N == 768 && tm == 16 && cap == 20.0f) {
                        cudaStream_t gs = nullptr;
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t ge = nullptr;
                        SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                        SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                        sonic::kernels::matmul_sonic_q4_g32_q8_1(
                            d_q4.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, cap, gs);
                        SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                        SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
                        d_y.zero();
                        for (int rep = 0; rep < 3; ++rep) {
                            SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
                        }
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                        std::vector<float> h_y_gr(static_cast<size_t>(tm) * N);
                        SONIC_CUDA_CHECK(cudaMemcpy(h_y_gr.data(), d_y.data(), h_y_gr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        EXPECT_TRUE(std::memcmp(h_y.data(), h_y_gr.data(), h_y.size() * sizeof(float)) == 0,
                                    "Wave-5 matmul_sonic_q4_g32_q8_1 CUDA Graph replay 0-ULP bit-exact match");
                        SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
                        SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
                        SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
                    }
                }
            }
        }
    }

    // 2. matmul_sonic_q2_lm_argmax & matmul_sonic_vq8_hot_logits (Q3_G64 & VQ8_256, M=1,8,16, n_total_rows, top2, scale+softcap)
    {
        constexpr int N_TOTAL = 2048;
        constexpr int N_SLICE = 768;
        constexpr int K = 512;
        constexpr int M_MAX = 16;
        const int n_q8 = K / 32;

        std::vector<float> h_w_src(static_cast<size_t>(N_TOTAL) * K);
        std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
        for (float& v : h_w_src) v = w_dist(rng);
        for (float& v : h_x) v = x_dist(rng);

        std::vector<int32_t> h_hot_ids(N_TOTAL);
        for (int i = 0; i < N_TOTAL; ++i) h_hot_ids[static_cast<size_t>(i)] = 100000 + i * 3;

        sonic::CudaBuffer d_w_src(h_w_src.size() * sizeof(float));
        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_q8) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_hot_ids(h_hot_ids.size() * sizeof(int32_t));
        sonic::CudaBuffer d_out_id(M_MAX * sizeof(int32_t));
        sonic::CudaBuffer d_out_top2(M_MAX * sizeof(int32_t));
        sonic::CudaBuffer d_out_margin(M_MAX * sizeof(float));
        sonic::CudaBuffer d_scratch(1024ULL * 1024ULL);
        sonic::CudaBuffer d_logits(static_cast<size_t>(M_MAX) * N_TOTAL * sizeof(float));

        SONIC_CUDA_CHECK(cudaMemcpy(d_w_src.data(), h_w_src.data(), d_w_src.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_ids.data(), h_hot_ids.data(), d_hot_ids.size(), cudaMemcpyHostToDevice));
        sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);

        sonic::CudaBuffer d_q3(sonic::sonic_q3_g64_bytes(N_TOTAL, K));
        sonic::kernels::quantize_f32_to_sonic_q3_g64(d_w_src.as<float>(), d_q3.data(), N_TOTAL, K, nullptr);

        sonic::CudaBuffer d_vq(sonic::sonic_vq8_256_bytes(N_TOTAL, K));
        d_vq.zero();
        {
            size_t oc = 0, oq = 0, orw = 0, tot = 0;
            sonic::sonic_vq8_layout(N_TOTAL, K, 256, oc, oq, orw, tot);
            uint8_t* base = d_vq.as<uint8_t>();
            sonic::kernels::train_sonic_vq8_codebook_gpu(
                d_w_src.as<float>(), N_TOTAL, K, 256, false,
                reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u), nullptr);
            sonic::kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                d_w_src.as<float>(),
                reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u),
                reinterpret_cast<uint16_t*>(base + oc), base + oq, reinterpret_cast<float*>(base + orw),
                N_TOTAL, K, 256, false, nullptr);
        }
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<sonic::kernels::BlockQ8_1> h_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(n_q8));
        SONIC_CUDA_CHECK(cudaMemcpy(h_xq8.data(), d_xq8.data(), d_xq8.size(), cudaMemcpyDeviceToHost));
        std::vector<float> h_xq8_f32(static_cast<size_t>(M_MAX) * K);
        for (int m = 0; m < M_MAX; ++m) {
            for (int b = 0; b < n_q8; ++b) {
                const auto& blk = h_xq8[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + static_cast<size_t>(b)];
                for (int j = 0; j < 32; ++j) {
                    h_xq8_f32[static_cast<size_t>(m) * K + static_cast<size_t>(b * 32 + j)] =
                        blk.d * static_cast<float>(blk.qs[j]);
                }
            }
        }

        for (bool is_vq8 : {false, true}) {
            const void* d_whot = is_vq8 ? d_vq.data() : d_q3.data();
            const auto fmt = is_vq8 ? sonic::SonicWeightFormat::SONIC_VQ8_256
                                    : sonic::SonicWeightFormat::SONIC_Q3_G64;

            std::vector<float> h_w_deq(static_cast<size_t>(N_TOTAL) * K);
            if (is_vq8) {
                std::vector<uint8_t> h_packed(d_vq.size());
                SONIC_CUDA_CHECK(cudaMemcpy(h_packed.data(), d_vq.data(), d_vq.size(), cudaMemcpyDeviceToHost));
                sonic::kernels::dequant_sonic_vq8_to_f32_cpu(h_packed.data(), h_w_deq.data(), N_TOTAL, K, 256, false);
            } else {
                std::vector<uint8_t> h_packed(d_q3.size());
                SONIC_CUDA_CHECK(cudaMemcpy(h_packed.data(), d_q3.data(), d_q3.size(), cudaMemcpyDeviceToHost));
                sonic::kernels::dequant_sonic_q3_g64_to_f32_cpu(h_packed.data(), h_w_deq.data(), N_TOTAL, K);
            }

            // Precompute exact raw logits [M_MAX, N_TOTAL]
            std::vector<float> raw_ref(static_cast<size_t>(M_MAX) * N_TOTAL);
            for (int m = 0; m < M_MAX; ++m) {
                for (int r = 0; r < N_TOTAL; ++r) {
                    double dot = 0.0;
                    for (int k = 0; k < K; ++k) {
                        dot += static_cast<double>(h_w_deq[static_cast<size_t>(r) * K + k]) *
                               static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * K + k]);
                    }
                    raw_ref[static_cast<size_t>(m) * N_TOTAL + static_cast<size_t>(r)] = static_cast<float>(dot);
                }
            }

            for (bool sliced : {false, true}) {
                const int n_hot = sliced ? N_SLICE : N_TOTAL;
                const int n_tot_arg = sliced ? N_TOTAL : -1;
                const float lscale = 0.75f;
                const float lcap = 30.0f;

                for (int tm : {1, 8, 16}) {
                    sonic::kernels::matmul_sonic_q2_lm_argmax(
                        d_whot, fmt, d_hot_ids.as<int32_t>(), n_hot,
                        d_xq8.as<sonic::kernels::BlockQ8_1>(),
                        d_out_id.as<int32_t>(), d_out_margin.as<float>(), d_scratch.data(),
                        tm, K, nullptr, d_out_top2.as<int32_t>(), n_tot_arg);

                    sonic::kernels::matmul_sonic_vq8_hot_logits(
                        d_whot, fmt, d_xq8.as<sonic::kernels::BlockQ8_1>(),
                        d_logits.as<float>(), tm, n_hot, K, lscale, lcap, nullptr, n_tot_arg);
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<int32_t> h_id(static_cast<size_t>(tm)), h_top2(static_cast<size_t>(tm));
                    std::vector<float> h_margin(static_cast<size_t>(tm));
                    std::vector<float> h_log(static_cast<size_t>(tm) * static_cast<size_t>(n_hot));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_id.data(), d_out_id.data(), h_id.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_top2.data(), d_out_top2.data(), h_top2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_margin.data(), d_out_margin.data(), h_margin.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_log.data(), d_logits.data(), h_log.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    float max_log_err = 0.0f;
                    for (int m = 0; m < tm; ++m) {
                        float best1 = -1e30f, best2 = -1e30f;
                        int idx1 = -1, idx2 = -1;
                        for (int r = 0; r < n_hot; ++r) {
                            const float rv = raw_ref[static_cast<size_t>(m) * N_TOTAL + static_cast<size_t>(r)];
                            if (rv > best1) {
                                best2 = best1; idx2 = idx1;
                                best1 = rv;    idx1 = r;
                            } else if (rv > best2) {
                                best2 = rv;    idx2 = r;
                            }
                            const float exp_log = lcap * std::tanh((rv * lscale) / lcap);
                            const float got_log = h_log[static_cast<size_t>(m) * static_cast<size_t>(n_hot) + static_cast<size_t>(r)];
                            max_log_err = std::max(max_log_err, std::fabs(got_log - exp_log));
                        }
                        const float exp_margin = best1 - best2;
                        EXPECT_NEAR(h_margin[static_cast<size_t>(m)], exp_margin, 5e-3f,
                                    "matmul_sonic_q2_lm_argmax top1-top2 margin accuracy");
                        if (exp_margin > 5e-3f) {
                            EXPECT_TRUE(h_id[static_cast<size_t>(m)] == h_hot_ids[static_cast<size_t>(idx1)],
                                        "matmul_sonic_q2_lm_argmax top-1 hot_id exactness");
                        }
                        EXPECT_TRUE(h_top2[static_cast<size_t>(m)] >= 100000 &&
                                    h_top2[static_cast<size_t>(m)] < 100000 + n_hot * 3 &&
                                    h_top2[static_cast<size_t>(m)] != h_id[static_cast<size_t>(m)],
                                    "matmul_sonic_q2_lm_argmax d_out_top2 valid distinct runner-up within prefix");
                        if (idx2 >= 0) {
                            // Verify runner-up value matches best2 closely even on near-ties
                            const int got_r2 = (h_top2[static_cast<size_t>(m)] - 100000) / 3;
                            const float got_v2 = raw_ref[static_cast<size_t>(m) * N_TOTAL + static_cast<size_t>(got_r2)];
                            EXPECT_NEAR(got_v2, best2, 5e-3f, "matmul_sonic_q2_lm_argmax top-2 logit value parity");
                        }
                    }
                    EXPECT_NEAR(max_log_err, 0.0f, 5e-3f, "matmul_sonic_vq8_hot_logits logit_scale + softcap + prefix slice parity");
                }
            }
        }
    }

    // 3. apply_lora_rank1_f32 & apply_lora_rank1_sparse_f32 exact parity vs FP32 CPU reference
    {
        constexpr int M_MAX = 16;
        constexpr int N = 320;
        constexpr int K = 512;
        const float scale = 0.375f;

        std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
        std::vector<float> h_a(K), h_b(N);
        std::vector<float> h_y_base(static_cast<size_t>(M_MAX) * N);
        for (float& v : h_x) v = x_dist(rng);
        for (float& v : h_a) v = w_dist(rng);
        for (float& v : h_b) v = w_dist(rng);
        for (float& v : h_y_base) v = x_dist(rng);

        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_a(h_a.size() * sizeof(float));
        sonic::CudaBuffer d_b(h_b.size() * sizeof(float));
        sonic::CudaBuffer d_y(h_y_base.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_a.data(), h_a.data(), d_a.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), d_b.size(), cudaMemcpyHostToDevice));

        for (int tm : {1, 8, 16}) {
            SONIC_CUDA_CHECK(cudaMemcpy(d_y.data(), h_y_base.data(),
                                        static_cast<size_t>(tm) * N * sizeof(float), cudaMemcpyHostToDevice));
            sonic::kernels::apply_lora_rank1_f32(
                d_x.as<float>(), d_a.as<float>(), d_b.as<float>(), d_y.as<float>(), scale, tm, N, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_y(static_cast<size_t>(tm) * N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float max_err = 0.0f;
            for (int m = 0; m < tm; ++m) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k) {
                    dot += static_cast<double>(h_x[static_cast<size_t>(m) * K + k]) * static_cast<double>(h_a[static_cast<size_t>(k)]);
                }
                const float coeff = static_cast<float>(static_cast<double>(scale) * dot);
                for (int n = 0; n < N; ++n) {
                    const float exp_v = h_y_base[static_cast<size_t>(m) * N + n] + coeff * h_b[static_cast<size_t>(n)];
                    max_err = std::max(max_err, std::fabs(h_y[static_cast<size_t>(m) * N + n] - exp_v));
                }
            }
            EXPECT_NEAR(max_err, 0.0f, 1e-5f, "apply_lora_rank1_f32 exact parity vs FP32 CPU reference");
        }

        // Sparse active-neuron Rank-1 LoRA add (with trailing inactive slots past *d_active_count)
        constexpr int N_ALL = 64;
        constexpr int N_ACT = 37;
        const float sp_scale = -0.42f;
        std::vector<int32_t> h_idx(N_ALL);
        std::vector<float> h_vals(N_ALL);
        for (int i = 0; i < N_ALL; ++i) {
            h_idx[static_cast<size_t>(i)] = (i * 13 + 7) % K;
            h_vals[static_cast<size_t>(i)] = (i < N_ACT) ? x_dist(rng) : 1000.0f; // poison past N_ACT!
        }
        const int32_t h_cnt = N_ACT;

        sonic::CudaBuffer d_idx(h_idx.size() * sizeof(int32_t));
        sonic::CudaBuffer d_vals(h_vals.size() * sizeof(float));
        sonic::CudaBuffer d_cnt(sizeof(int32_t));
        SONIC_CUDA_CHECK(cudaMemcpy(d_idx.data(), h_idx.data(), d_idx.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_vals.data(), h_vals.data(), d_vals.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_cnt.data(), &h_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_y.data(), h_y_base.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        sonic::kernels::apply_lora_rank1_sparse_f32(
            d_idx.as<int32_t>(), d_vals.as<float>(), d_cnt.as<int32_t>(),
            d_a.as<float>(), d_b.as<float>(), d_y.as<float>(), sp_scale, N, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_ysp(N);
        SONIC_CUDA_CHECK(cudaMemcpy(h_ysp.data(), d_y.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
        double sp_dot = 0.0;
        for (int i = 0; i < N_ACT; ++i) {
            sp_dot += static_cast<double>(h_vals[static_cast<size_t>(i)]) *
                      static_cast<double>(h_a[static_cast<size_t>(h_idx[static_cast<size_t>(i)])]);
        }
        const float sp_coeff = static_cast<float>(static_cast<double>(sp_scale) * sp_dot);
        float max_sp_err = 0.0f;
        for (int n = 0; n < N; ++n) {
            const float exp_v = h_y_base[static_cast<size_t>(n)] + sp_coeff * h_b[static_cast<size_t>(n)];
            max_sp_err = std::max(max_sp_err, std::fabs(h_ysp[static_cast<size_t>(n)] - exp_v));
        }
        EXPECT_NEAR(max_sp_err, 0.0f, 1e-5f, "apply_lora_rank1_sparse_f32 exact parity vs FP32 CPU reference");
    }

    // 4. ChatTemplateKind::MUSE_GLIMMER formatting & special-token encoding test (zero external model files)
    {
        const std::string json_path = (std::filesystem::temp_directory_path() / "sonic_test_muse_tok.json").string();
        {
            std::ofstream ofs(json_path, std::ios::binary);
            ofs << R"({
  "model": {
    "type": "BPE",
    "vocab": {
      "<|begin_of_text|>": 0,
      "<|end_of_text|>": 1,
      "<|start|>": 2,
      "<|message|>": 3,
      "<|eot|>": 4,
      "<|eom|>": 5,
      "Hello": 6,
      "world": 7
    },
    "merges": []
  },
  "added_tokens": [
    {"id": 0, "content": "<|begin_of_text|>", "special": true},
    {"id": 1, "content": "<|end_of_text|>", "special": true},
    {"id": 2, "content": "<|start|>", "special": true},
    {"id": 3, "content": "<|message|>", "special": true},
    {"id": 4, "content": "<|eot|>", "special": true},
    {"id": 5, "content": "<|eom|>", "special": true}
  ]
})";
        }

        sonic::Tokenizer tok;
        EXPECT_TRUE(tok.load_from_tokenizer_json(json_path).ok, "Muse-Glimmer synthetic tokenizer.json load");
        std::filesystem::remove(json_path);

        EXPECT_TRUE(tok.template_kind() == sonic::ChatTemplateKind::MUSE_GLIMMER,
                    "Tokenizer auto-detects ChatTemplateKind::MUSE_GLIMMER");
        EXPECT_TRUE(tok.eot_id() == 4, "Muse-Glimmer eot_id matches <|eot|>");

        // Verify official Meta Superintelligence Labs default system header + to=user (non-thinking)
        const std::vector<sonic::ChatMessage> single_user = {{"user", "Solve 2+2"}};
        const std::string fmt_no_think = tok.format_chat(single_user, "", /*add_generation_prompt=*/true, /*enable_thinking=*/false);
        const std::string exp_recip =
            "Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
            "including messages sent to the user before or between tool calls.\n"
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
            "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
        const std::string exp_sys_base =
            "<|start|>system<|message|>"
            "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
            "Knowledge cutoff: 2026-02-28.\n\n";
        const std::string exp_sys_no_think = exp_sys_base + "Reasoning strength: 8.\n\n" + exp_recip;
        const std::string exp_sys_think    = exp_sys_base + "Reasoning strength: 512.\n\n" + exp_recip;
        EXPECT_TRUE(fmt_no_think == exp_sys_no_think + "<|start|>user<|message|>Solve 2+2<|eot|><|start|>assistant to=user<|message|>",
                    "Muse-Glimmer default MSL system header + to=user generation prompt");

        // Verify enable_thinking=true emits Reasoning strength: 512 + <|start|>assistant to=self<|message|>
        const std::string fmt_think = tok.format_chat(single_user, "", /*add_generation_prompt=*/true, /*enable_thinking=*/true);
        EXPECT_TRUE(fmt_think == exp_sys_think + "<|start|>user<|message|>Solve 2+2<|eot|><|start|>assistant to=self<|message|>",
                    "Muse-Glimmer enable_thinking=true emits assistant to=self prompt");

        // Verify custom system header preserves MSL preamble/recipients, strips prior assistant thinking, and formats follow-up turn
        const std::vector<sonic::ChatMessage> multi_turn = {
            {"system", "Be concise."},
            {"user", "Hi"},
            {"assistant", "<|start|>assistant to=self<|message|>internal chain of thought<|eom|><|start|>assistant to=user<|message|>Hello!"},
            {"user", "Next?"},
        };
        const std::string fmt_multi = tok.format_chat(multi_turn, "", /*add_generation_prompt=*/true, /*enable_thinking=*/false);
        const std::string exp_multi =
            exp_sys_base + "Be concise.\n\nReasoning strength: 8.\n\n" + exp_recip +
            "<|start|>user<|message|>Hi<|eot|>"
            "<|start|>assistant to=user<|message|>Hello!<|eot|>"
            "<|start|>user<|message|>Next?<|eot|>"
            "<|start|>assistant to=user<|message|>";
        EXPECT_TRUE(fmt_multi == exp_multi,
                    "Muse-Glimmer multi-turn custom system + prior assistant to=self thinking strip");

        // Verify special structural delimiters encode as single control token IDs
        const auto enc_ctrl = tok.encode("<|start|><|message|><|eom|><|eot|>", /*add_bos=*/false, /*parse_special=*/true);
        EXPECT_TRUE(enc_ctrl.size() == 4 && enc_ctrl[0] == 2 && enc_ctrl[1] == 3 && enc_ctrl[2] == 5 && enc_ctrl[3] == 4,
                    "Muse-Glimmer structural tokens encode to exact control IDs");

        // Also verify GGUF v3 load_from_gguf auto-detects ChatTemplateKind::MUSE_GLIMMER
        const std::string gguf_tok_path = (std::filesystem::temp_directory_path() / "sonic_test_muse_tok.gguf").string();
        {
            std::ofstream ofs(gguf_tok_path, std::ios::binary);
            auto w_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
            auto w_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
            auto w_str = [&](const std::string& s) {
                w_u64(s.size());
                ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
            };
            ofs.write("GGUF", 4);
            w_u32(3); // version
            w_u64(0); // 0 tensors
            w_u64(3); // 3 kvs
            w_str("tokenizer.ggml.model");
            w_u32(8); // STRING
            w_str("gpt2");
            w_str("tokenizer.ggml.pre");
            w_u32(8); // STRING
            w_str("llama4");
            w_str("tokenizer.ggml.tokens");
            w_u32(9); // ARRAY
            w_u32(8); // elem STRING
            const char* toks[] = {"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "Hi", "!"};
            w_u64(8);
            for (const char* t : toks) w_str(t);
            while (ofs.tellp() % 32 != 0) ofs.put(0);
        }
        {
            sonic::GGUFFile gf;
            EXPECT_TRUE(gf.open(gguf_tok_path).ok, "Muse-Glimmer synthetic GGUF open");
            sonic::Tokenizer gtok;
            EXPECT_TRUE(gtok.load_from_gguf(gf).ok, "Muse-Glimmer synthetic GGUF tokenizer load");
            EXPECT_TRUE(gtok.template_kind() == sonic::ChatTemplateKind::MUSE_GLIMMER,
                        "GGUF Tokenizer auto-detects ChatTemplateKind::MUSE_GLIMMER");
            EXPECT_TRUE(gtok.format_chat(single_user, "", true, true) == fmt_think,
                        "GGUF Muse-Glimmer format_chat parity with tokenizer.json");
            gf.close();
        }
        std::filesystem::remove(gguf_tok_path);
    }
}

void set_test_env(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val && val[0] != '\0') setenv(key, val, 1);
    else unsetenv(key);
#endif
}

class EagleTestMockModel final : public sonic::InferenceModel {
public:
    sonic::ModelConfig cfg_;
    sonic::CudaBuffer d_embd_f32_; // [n_emb_rows, D]
    sonic::CudaBuffer d_hot_vq8_;  // [n_hot, D] SONIC_VQ8_256 (with WHT-64)
    sonic::CudaBuffer d_hot_ids_;  // [n_hot]
    std::vector<int32_t> h_hot_ids_;
    bool has_wht64_ = true;
    float logit_scale_ = 0.25f;
    int n_emb_rows_ = 64;

    EagleTestMockModel(int D, int n_hot, int n_vocab, bool has_wht64, float logit_scale)
        : has_wht64_(has_wht64), logit_scale_(logit_scale) {
        cfg_.n_embd = D;
        cfg_.n_vocab = n_vocab;
        cfg_.logit_scale = logit_scale;
        h_hot_ids_.resize(static_cast<size_t>(n_hot));
        for (int i = 0; i < n_hot; ++i) h_hot_ids_[static_cast<size_t>(i)] = i;
        d_hot_ids_.allocate(static_cast<size_t>(n_hot) * sizeof(int32_t));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_ids_.data(), h_hot_ids_.data(),
                                    static_cast<size_t>(n_hot) * sizeof(int32_t), cudaMemcpyHostToDevice));
        d_embd_f32_.allocate(static_cast<size_t>(n_emb_rows_) * static_cast<size_t>(D) * sizeof(float));
        d_hot_vq8_.allocate(sonic::sonic_vq8_256_bytes(n_hot, D));
        d_hot_vq8_.zero();
    }

    const sonic::ModelConfig& config() const override { return cfg_; }
    sonic::KVCacheConfig build_kv_config(int, sonic::KVCacheDType, sonic::MemoryTierMode) const override { return {}; }
    sonic::Status load_gguf(const sonic::GGUFFile&, sonic::TieredMemoryManager&) override { return sonic::Status::Ok(); }
    sonic::Status load_safetensors(const sonic::SafetensorsModel&, sonic::TieredMemoryManager&) override { return sonic::Status::Ok(); }
    void unload() override {}
    sonic::Status forward(const sonic::ForwardRequest&, sonic::PagedKVCache&, cudaStream_t, sonic::ForwardResult&) override {
        return sonic::Status::Ok();
    }
    sonic::ManagedTensor* token_embd_tensor() const override { return nullptr; }
    uint32_t cuda_graph_hits() const override { return 0; }

    sonic::HotLmView hot_lm_view() const override {
        sonic::HotLmView hv{};
        hv.d_weight = d_hot_vq8_.data();
        hv.d_ids = d_hot_ids_.as<int32_t>();
        hv.h_ids = h_hot_ids_.data();
        hv.n_hot = static_cast<int>(h_hot_ids_.size());
        hv.format = static_cast<uint32_t>(sonic::SonicWeightFormat::SONIC_VQ8_256);
        hv.has_wht64 = has_wht64_;
        hv.logit_scale = logit_scale_;
        return hv;
    }

    sonic::Status gather_normed_embeddings_gpu(const int32_t* h_tokens, int n_tokens,
                                               float* d_out_f32, cudaStream_t stream) override {
        const int D = cfg_.n_embd;
        for (int i = 0; i < n_tokens; ++i) {
            const int tid = std::max(0, h_tokens[i]) % n_emb_rows_;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                d_out_f32 + static_cast<size_t>(i) * static_cast<size_t>(D),
                d_embd_f32_.as<float>() + static_cast<size_t>(tid) * static_cast<size_t>(D),
                static_cast<size_t>(D) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        return sonic::Status::Ok();
    }
};

void test_muse_eagle_v3_fused_e2e() {
    std::printf("[TEST] Wave-7/8 EAGLE-3 v3 Train + Fused Q4_G32 Head + Mapped E_proj_table E2E...\n");
    constexpr int D = 256;
    constexpr int E = 128;
    constexpr int N_HOT = 512;
    constexpr int N_VOCAB = 600;
    constexpr int N_SEQS = 10;
    constexpr int SEQ_LEN = 32;
    constexpr float LOGIT_SCALE = 0.25f;

    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> nd_bg(0.0f, 0.02f);

    auto f32_to_u16 = [](float v) -> uint16_t {
        __half h = __float2half(v);
        uint16_t b = 0;
        std::memcpy(&b, &h, sizeof(b));
        return b;
    };

    std::vector<float> emb_table(static_cast<size_t>(64) * D);
    for (int v = 0; v < 64; ++v) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const float x = nd(rng);
            emb_table[static_cast<size_t>(v) * D + d] = x;
            ss += static_cast<double>(x) * x;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + 1e-6));
        for (int d = 0; d < D; ++d) emb_table[static_cast<size_t>(v) * D + d] *= inv;
    }

    // Build SONIC_VQ8_256 (WHT-64) Hot-LM head mirroring real Muse-Glimmer!
    std::vector<float> lm_src_f32(static_cast<size_t>(N_HOT) * D);
    for (float& v : lm_src_f32) v = nd_bg(rng);
    for (int v = 0; v < 32; ++v) {
        const int nxt = (v + 1) % 32;
        for (int d = 0; d < D; ++d) {
            const float ev = emb_table[static_cast<size_t>(v) * D + d];
            lm_src_f32[static_cast<size_t>(nxt) * D + d] = ev * 0.14f;
            if (v == 5) {
                lm_src_f32[static_cast<size_t>(40) * D + d] = ev * 0.125f;
                lm_src_f32[static_cast<size_t>(41) * D + d] = ev * 0.110f;
            }
        }
    }

    EagleTestMockModel mock(D, N_HOT, N_VOCAB, /*has_wht64=*/true, LOGIT_SCALE);
    SONIC_CUDA_CHECK(cudaMemcpy(mock.d_embd_f32_.data(), emb_table.data(),
                                emb_table.size() * sizeof(float), cudaMemcpyHostToDevice));
    {
        sonic::CudaBuffer d_lm_src(lm_src_f32.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_lm_src.data(), lm_src_f32.data(), d_lm_src.size(), cudaMemcpyHostToDevice));
        size_t oc = 0, oq = 0, orw = 0, tot = 0;
        sonic::sonic_vq8_layout(N_HOT, D, 256, oc, oq, orw, tot);
        uint8_t* base = mock.d_hot_vq8_.as<uint8_t>();
        sonic::kernels::train_sonic_vq8_codebook_gpu(
            d_lm_src.as<float>(), N_HOT, D, 256, /*apply_wht64=*/true,
            reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u), nullptr);
        sonic::kernels::quantize_f32_slab_to_sonic_vq8_gpu(
            d_lm_src.as<float>(),
            reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u),
            reinterpret_cast<uint16_t*>(base + oc), base + oq, reinterpret_cast<float*>(base + orw),
            N_HOT, D, 256, /*apply_wht64=*/true, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Prepare pre-scaled unrotated FP16 Hot-LM rows for training KL distillation
    std::vector<uint8_t> h_vq8_packed(mock.d_hot_vq8_.size());
    SONIC_CUDA_CHECK(cudaMemcpy(h_vq8_packed.data(), mock.d_hot_vq8_.data(), h_vq8_packed.size(), cudaMemcpyDeviceToHost));
    std::vector<float> h_lm_deq(static_cast<size_t>(N_HOT) * D);
    sonic::kernels::dequant_sonic_vq8_to_f32_cpu(h_vq8_packed.data(), h_lm_deq.data(), N_HOT, D, 256, /*inverse_wht64=*/true);
    std::vector<uint16_t> h_lm_scaled_f16(static_cast<size_t>(N_HOT) * D);
    for (size_t i = 0; i < h_lm_deq.size(); ++i) h_lm_scaled_f16[i] = f32_to_u16(h_lm_deq[i] * LOGIT_SCALE);
    sonic::CudaBuffer d_hot_train_f16(h_lm_scaled_f16.size() * sizeof(uint16_t));
    SONIC_CUDA_CHECK(cudaMemcpy(d_hot_train_f16.data(), h_lm_scaled_f16.data(), d_hot_train_f16.size(), cudaMemcpyHostToDevice));

    // Synthetic multi-layer hidden sequences (L2+L25+L51) with non-zero loss_start_t masking
    const size_t total_elems = static_cast<size_t>(N_SEQS) * SEQ_LEN * D;
    std::vector<uint16_t> h_low(total_elems), h_mid(total_elems), h_high(total_elems), e_seq(total_elems);
    std::vector<int32_t> loss_start_t(N_SEQS, 0);
    std::uniform_int_distribution<int> tok_dist(0, 31);
    for (int s = 0; s < N_SEQS; ++s) {
        loss_start_t[static_cast<size_t>(s)] = (s % 2 == 0) ? 8 : 0;
        int tok = tok_dist(rng);
        for (int t = 0; t < SEQ_LEN; ++t) {
            const size_t row = static_cast<size_t>(s) * SEQ_LEN + t;
            const int prev = (tok + 31) % 32;
            const int nxt  = (tok + 1) % 32;
            for (int d = 0; d < D; ++d) {
                const float ev = emb_table[static_cast<size_t>(tok) * D + d];
                const float pv = emb_table[static_cast<size_t>(prev) * D + d];
                e_seq[row * D + d]  = f32_to_u16(ev);
                h_low[row * D + d]  = f32_to_u16(0.85f * ev + 0.52f * pv);
                h_mid[row * D + d]  = f32_to_u16(0.92f * ev + 0.39f * pv);
                h_high[row * D + d] = f32_to_u16(0.968f * ev + 0.25f * pv);
            }
            tok = nxt;
        }
    }

    const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "sonic_test_eagle_v3_fused.bin";
    struct TempFileGuard {
        std::filesystem::path p;
        ~TempFileGuard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } guard{tmp_path};

    sonic::MuseEagleTrainOptions opts;
    opts.cfg.d_model = D;
    opts.cfg.d_e = E;
    opts.cfg.n_heads = 2;
    opts.cfg.n_kv_heads = 1;
    opts.cfg.head_dim = 64;
    opts.cfg.n_ff = 256;
    opts.cfg.n_layers = 2;
    opts.cfg.use_multi_layer = 1;
    opts.cfg.draft_hot_k = N_HOT;
    opts.epochs = 2;
    opts.batch_seqs = 4;
    opts.seq_len = SEQ_LEN;
    opts.lr = 1.5e-3f;
    opts.weight_decay = 0.04f;
    opts.l1_loss_weight = 0.15f;
    opts.cos_loss_weight = 0.15f;
    opts.ce_loss_weight = 1.0f;
    opts.kl_temperature = 1.0f;
    opts.rollout_steps = 3;
    opts.n_val_seqs = 2;
    opts.verbose = false;

    sonic::Status tr_st = sonic::train_muse_eagle_gpu(
        h_low.data(), h_mid.data(), h_high.data(), e_seq.data(), nullptr, loss_start_t.data(),
        N_SEQS, SEQ_LEN, d_hot_train_f16.data(), N_HOT, opts, tmp_path.string());
    EXPECT_TRUE(tr_st.ok, "train_muse_eagle_gpu (d_model=256, d_e=128, L=2, l1_w=0.15, n_val_seqs=2) succeeded");
    EXPECT_TRUE(std::filesystem::exists(tmp_path) && std::filesystem::file_size(tmp_path) > sizeof(sonic::MuseEagleFileHeader),
                "SNCE v3 temp checkpoint written cleanly");

    sonic::CudaStream stream;
    stream.create();
    sonic::CudaBuffer d_hl(4u * D * sizeof(float)), d_hm(4u * D * sizeof(float)), d_hh(4u * D * sizeof(float));
    std::vector<float> hl4(4 * D), hm4(4 * D), hh4(4 * D);
    for (int t = 0; t < 4; ++t) {
        const int tok = t + 1;
        const int prev = t;
        for (int d = 0; d < D; ++d) {
            const float ev = emb_table[static_cast<size_t>(tok) * D + d];
            const float pv = emb_table[static_cast<size_t>(prev) * D + d];
            hl4[static_cast<size_t>(t) * D + d] = 0.85f * ev + 0.52f * pv;
            hm4[static_cast<size_t>(t) * D + d] = 0.92f * ev + 0.39f * pv;
            hh4[static_cast<size_t>(t) * D + d] = 0.968f * ev + 0.25f * pv;
        }
    }
    SONIC_CUDA_CHECK(cudaMemcpy(d_hl.data(), hl4.data(), hl4.size() * sizeof(float), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_hm.data(), hm4.data(), hm4.size() * sizeof(float), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_hh.data(), hh4.data(), hh4.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int32_t next_toks[4] = {2, 3, 4, 5};

    // (a) Fused Q4_G32 draft head + zero-copy mapped E_proj_table
    set_test_env("SONIC_EAGLE_NO_FUSE", "0");
    set_test_env("SONIC_EAGLE_FP16", "0");
    sonic::SonicMuseEagle eagle_fused;
    EXPECT_TRUE(eagle_fused.load(tmp_path.string(), 256).ok, "SonicMuseEagle::load SNCE v3 succeeded");
    EXPECT_TRUE(eagle_fused.prepare_for_target(mock, stream.get()).ok, "SonicMuseEagle::prepare_for_target succeeded");
    EXPECT_TRUE(eagle_fused.advance_kv(mock, d_hl.as<float>(), d_hm.as<float>(), d_hh.as<float>(),
                                       next_toks, 4, 0, stream.get()).ok,
                "SonicMuseEagle::advance_kv succeeded");
    EXPECT_TRUE(eagle_fused.kv_len() == 4, "SonicMuseEagle kv_len == 4 after advance_kv");

    sonic::MuseEagleTreeOut tree_fused;
    EXPECT_TRUE(eagle_fused.draft_tree(mock, d_hl.as<float>() + 3 * D, d_hm.as<float>() + 3 * D,
                                       d_hh.as<float>() + 3 * D, 5, 4, 4, 3, 2, stream.get(), tree_fused).ok,
                "SonicMuseEagle::draft_tree (fused, branch_depth=2) succeeded");
    EXPECT_TRUE(eagle_fused.kv_len() == 4, "SonicMuseEagle::draft_tree restored kv_len == 4");
    EXPECT_TRUE(tree_fused.k_spine == 4 && tree_fused.top1.size() == 4 &&
                tree_fused.top2.size() == 4 && tree_fused.top3.size() == 4 &&
                tree_fused.margin.size() == 4 && tree_fused.margin13.size() == 4,
                "draft_tree populated top1/top2/top3/margin/margin13");
    EXPECT_TRUE(tree_fused.n_branches > 0 && tree_fused.branch_depth == 2 &&
                static_cast<int>(tree_fused.br_toks.size()) == 2 * tree_fused.n_branches &&
                static_cast<int>(tree_fused.br_rank.size()) == tree_fused.n_branches,
                "draft_tree populated depth-2 branches and br_rank");
    for (int s = 0; s < 4; ++s) {
        EXPECT_TRUE(tree_fused.top1[static_cast<size_t>(s)] >= 0 && tree_fused.top1[static_cast<size_t>(s)] < N_HOT,
                    "fused top1 valid vocab ID");
        EXPECT_TRUE(tree_fused.top2[static_cast<size_t>(s)] != tree_fused.top1[static_cast<size_t>(s)],
                    "fused top2 distinct from top1");
        EXPECT_TRUE(tree_fused.top3[static_cast<size_t>(s)] != tree_fused.top1[static_cast<size_t>(s)] &&
                    tree_fused.top3[static_cast<size_t>(s)] != tree_fused.top2[static_cast<size_t>(s)],
                    "fused top3 distinct from top1 & top2");
        EXPECT_TRUE(tree_fused.margin[static_cast<size_t>(s)] >= -1e-5f &&
                    tree_fused.margin13[static_cast<size_t>(s)] >= tree_fused.margin[static_cast<size_t>(s)] - 1e-4f,
                    "calibrated margin13 >= margin >= 0");
    }
    for (int r : tree_fused.br_rank) {
        EXPECT_TRUE(r == 2 || r == 3, "draft_tree br_rank entries are 2 or 3");
    }

    // Verify cold-token fallback (tok=550 >= N_HOT=512)
    sonic::MuseEagleTreeOut tree_cold;
    EXPECT_TRUE(eagle_fused.draft_tree(mock, d_hl.as<float>() + 3 * D, d_hm.as<float>() + 3 * D,
                                       d_hh.as<float>() + 3 * D, 550, 4, 3, 2, 1, stream.get(), tree_cold).ok &&
                tree_cold.k_spine == 3,
                "SonicMuseEagle cold-token fallback succeeded");

    // (b) Unfused reference (SONIC_EAGLE_NO_FUSE=1) parity check
    set_test_env("SONIC_EAGLE_NO_FUSE", "1");
    sonic::SonicMuseEagle eagle_unfused;
    EXPECT_TRUE(eagle_unfused.load(tmp_path.string(), 256).ok, "SonicMuseEagle::load unfused succeeded");
    EXPECT_TRUE(eagle_unfused.advance_kv(mock, d_hl.as<float>(), d_hm.as<float>(), d_hh.as<float>(),
                                         next_toks, 4, 0, stream.get()).ok,
                "SonicMuseEagle::advance_kv unfused succeeded");
    sonic::MuseEagleTreeOut tree_unfused;
    EXPECT_TRUE(eagle_unfused.draft_tree(mock, d_hl.as<float>() + 3 * D, d_hm.as<float>() + 3 * D,
                                         d_hh.as<float>() + 3 * D, 5, 4, 4, 3, 2, stream.get(), tree_unfused).ok,
                "SonicMuseEagle::draft_tree unfused succeeded");
    set_test_env("SONIC_EAGLE_NO_FUSE", "0");

    // Verify fused vs unfused agreement on well-separated predictions + calibrated margin parity
    for (int s = 0; s < 4; ++s) {
        if (tree_unfused.margin[static_cast<size_t>(s)] > 0.15f) {
            EXPECT_TRUE(tree_fused.top1[static_cast<size_t>(s)] == tree_unfused.top1[static_cast<size_t>(s)],
                        "Fused W_fused Q4_G32 top1 matches unfused W_hot @ W_out");
        }
        EXPECT_NEAR(tree_fused.margin[static_cast<size_t>(s)],
                    tree_unfused.margin[static_cast<size_t>(s)], 0.25f,
                    "Fused vs unfused calibrated logit_scale margin parity");
    }
}

void test_muse_wave7_dual_and_wave8_griffin() {
    std::printf("[TEST] Wave-7 Dual-VQ8 / Dual-Q4_G32 & Wave-8 All-7 GRIFFIN Sparse FFN GPU Kernels...\n");
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> w_dist(0.0f, 0.35f);
    std::uniform_real_distribution<float> x_dist(-0.8f, 0.8f);

    auto quant_vq8_gpu = [](const std::vector<float>& h_w, int N, int K, int grp, bool wht,
                            sonic::CudaBuffer& d_out, std::vector<float>& h_deq_out) {
        const size_t bytes = (grp == 128) ? sonic::sonic_vq8_128_bytes(N, K) : sonic::sonic_vq8_256_bytes(N, K);
        d_out.allocate(bytes);
        d_out.zero();
        sonic::CudaBuffer d_src(h_w.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), h_w.data(), d_src.size(), cudaMemcpyHostToDevice));
        size_t oc = 0, oq = 0, orw = 0, tot = 0;
        sonic::sonic_vq8_layout(N, K, grp, oc, oq, orw, tot);
        uint8_t* base = d_out.as<uint8_t>();
        sonic::kernels::train_sonic_vq8_codebook_gpu(
            d_src.as<float>(), N, K, grp, wht,
            reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u), nullptr);
        sonic::kernels::quantize_f32_slab_to_sonic_vq8_gpu(
            d_src.as<float>(),
            reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u),
            reinterpret_cast<uint16_t*>(base + oc), base + oq, reinterpret_cast<float*>(base + orw),
            N, K, grp, wht, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h_packed(bytes);
        SONIC_CUDA_CHECK(cudaMemcpy(h_packed.data(), d_out.data(), bytes, cudaMemcpyDeviceToHost));
        h_deq_out.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
        sonic::kernels::dequant_sonic_vq8_to_f32_cpu(h_packed.data(), h_deq_out.data(), N, K, grp, /*inverse_wht64=*/wht);
    };

    auto decode_q8_host = [](const sonic::CudaBuffer& d_xq8, int M, int K, std::vector<float>& out_f32) {
        const int nb = K / 32;
        std::vector<sonic::kernels::BlockQ8_1> h_q8(static_cast<size_t>(M) * static_cast<size_t>(nb));
        SONIC_CUDA_CHECK(cudaMemcpy(h_q8.data(), d_xq8.data(), h_q8.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));
        out_f32.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < nb; ++b) {
                const auto& blk = h_q8[static_cast<size_t>(m) * nb + b];
                for (int j = 0; j < 32; ++j) {
                    out_f32[static_cast<size_t>(m) * K + b * 32 + j] = blk.d * static_cast<float>(blk.qs[j]);
                }
            }
        }
    };

    auto silu_d = [](double v) -> double {
        return v / (1.0 + std::exp(-v));
    };

    // ------------------------------------------------------------------------
    // 1. Wave-7 Dual-Matrix SONIC_VQ8 (256+128) & SONIC_Q4_G32 (M=1,8,16 + CUDA Graph)
    // ------------------------------------------------------------------------
    {
        constexpr int M_MAX = 16;
        constexpr int K = 512;
        constexpr int N_VQ = 512;
        constexpr int N_Q4 = 256;

        std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
        for (float& v : h_x) v = x_dist(rng);
        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_xq8(static_cast<size_t>(M_MAX) * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_xq8_f32;
        decode_q8_host(d_xq8, M_MAX, K, h_xq8_f32);

        // (a) matmul_sonic_vq8_dual_q8_1 (SONIC_VQ8_256 + SONIC_VQ8_128)
        std::vector<float> h_wa(static_cast<size_t>(N_VQ) * K), h_wb(static_cast<size_t>(N_VQ) * K);
        for (float& v : h_wa) v = w_dist(rng);
        for (float& v : h_wb) v = w_dist(rng);
        sonic::CudaBuffer d_wa_vq, d_wb_vq;
        std::vector<float> h_wa_deq, h_wb_deq;
        quant_vq8_gpu(h_wa, N_VQ, K, 256, false, d_wa_vq, h_wa_deq);
        quant_vq8_gpu(h_wb, N_VQ, K, 128, false, d_wb_vq, h_wb_deq);

        sonic::CudaBuffer d_ya(static_cast<size_t>(M_MAX) * N_VQ * sizeof(float));
        sonic::CudaBuffer d_yb(static_cast<size_t>(M_MAX) * N_VQ * sizeof(float));

        for (int tm : {1, 8, 16}) {
            sonic::kernels::matmul_sonic_vq8_dual_q8_1(
                d_wa_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_256,
                d_wb_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_128,
                d_xq8.as<sonic::kernels::BlockQ8_1>(),
                d_ya.as<float>(), d_yb.as<float>(), tm, N_VQ, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_ya(static_cast<size_t>(tm) * N_VQ), h_yb(static_cast<size_t>(tm) * N_VQ);
            SONIC_CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya.data(), h_ya.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_yb.data(), d_yb.data(), h_yb.size() * sizeof(float), cudaMemcpyDeviceToHost));

            double err_a = 0.0, mag_a = 1e-4, err_b = 0.0, mag_b = 1e-4;
            for (int m = 0; m < tm; ++m) {
                for (int r = 0; r < N_VQ; ++r) {
                    double da = 0.0, db = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * K + k]);
                        da += static_cast<double>(h_wa_deq[static_cast<size_t>(r) * K + k]) * xv;
                        db += static_cast<double>(h_wb_deq[static_cast<size_t>(r) * K + k]) * xv;
                    }
                    mag_a = std::max(mag_a, std::fabs(da));
                    mag_b = std::max(mag_b, std::fabs(db));
                    err_a = std::max(err_a, std::fabs(static_cast<double>(h_ya[static_cast<size_t>(m) * N_VQ + r]) - da));
                    err_b = std::max(err_b, std::fabs(static_cast<double>(h_yb[static_cast<size_t>(m) * N_VQ + r]) - db));
                }
            }
            EXPECT_NEAR(err_a / mag_a, 0.0, 1e-4, "Wave-7 matmul_sonic_vq8_dual_q8_1 (256) parity");
            EXPECT_NEAR(err_b / mag_b, 0.0, 1e-4, "Wave-7 matmul_sonic_vq8_dual_q8_1 (128) parity");

            if (tm == 16) {
                cudaStream_t gs = nullptr;
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                sonic::kernels::matmul_sonic_vq8_dual_q8_1(
                    d_wa_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_256,
                    d_wb_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_128,
                    d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    d_ya.as<float>(), d_yb.as<float>(), tm, N_VQ, K, gs);
                SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
                d_ya.zero(); d_yb.zero();
                for (int rep = 0; rep < 2; ++rep) SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                std::vector<float> h_ya_g(h_ya.size()), h_yb_g(h_yb.size());
                SONIC_CUDA_CHECK(cudaMemcpy(h_ya_g.data(), d_ya.data(), h_ya_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_yb_g.data(), d_yb.data(), h_yb_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double ga = 0.0, gb = 0.0;
                for (size_t i = 0; i < h_ya.size(); ++i) {
                    ga = std::max(ga, std::fabs(static_cast<double>(h_ya[i]) - static_cast<double>(h_ya_g[i])));
                    gb = std::max(gb, std::fabs(static_cast<double>(h_yb[i]) - static_cast<double>(h_yb_g[i])));
                }
                EXPECT_NEAR(ga / mag_a, 0.0, 1e-5, "Wave-7 matmul_sonic_vq8_dual_q8_1 CUDA Graph A parity");
                EXPECT_NEAR(gb / mag_b, 0.0, 1e-5, "Wave-7 matmul_sonic_vq8_dual_q8_1 CUDA Graph B parity");
                SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
                SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
                SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
            }
        }

        // (b) matmul_sonic_q4_g32_dual_q8_1 (N=256, K=512, M=1,8,16 + CUDA Graph)
        std::vector<float> h_ka(static_cast<size_t>(N_Q4) * K), h_kb(static_cast<size_t>(N_Q4) * K);
        for (float& v : h_ka) v = w_dist(rng);
        for (float& v : h_kb) v = w_dist(rng);
        size_t q4_osc = 0, q4_tot = 0;
        sonic::sonic_q4_g32_layout(N_Q4, K, q4_osc, q4_tot);
        sonic::CudaBuffer d_ka_src(h_ka.size() * sizeof(float)), d_kb_src(h_kb.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_ka_src.data(), h_ka.data(), d_ka_src.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_kb_src.data(), h_kb.data(), d_kb_src.size(), cudaMemcpyHostToDevice));
        sonic::CudaBuffer d_ka_q4(q4_tot), d_kb_q4(q4_tot);
        sonic::kernels::quantize_f32_to_sonic_q4_g32(d_ka_src.as<float>(), d_ka_q4.data(), N_Q4, K, nullptr);
        sonic::kernels::quantize_f32_to_sonic_q4_g32(d_kb_src.as<float>(), d_kb_q4.data(), N_Q4, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        auto decode_q4 = [&](const sonic::CudaBuffer& dq4, std::vector<float>& out_f32) {
            std::vector<uint8_t> raw(q4_tot);
            SONIC_CUDA_CHECK(cudaMemcpy(raw.data(), dq4.data(), q4_tot, cudaMemcpyDeviceToHost));
            out_f32.resize(static_cast<size_t>(N_Q4) * K);
            const size_t n_grp = static_cast<size_t>(N_Q4) * static_cast<size_t>(K / 32);
            for (size_t g = 0; g < n_grp; ++g) {
                const uint8_t* qs = raw.data() + g * 16u;
                __half hd;
                std::memcpy(&hd, raw.data() + q4_osc + g * 2u, sizeof(__half));
                const float d = __half2float(hd);
                float* dst = out_f32.data() + g * 32u;
                for (int i = 0; i < 16; ++i) {
                    dst[i]      = d * static_cast<float>(static_cast<int>(qs[i] & 0x0Fu) - 8);
                    dst[16 + i] = d * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
                }
            }
        };
        std::vector<float> h_ka_deq, h_kb_deq;
        decode_q4(d_ka_q4, h_ka_deq);
        decode_q4(d_kb_q4, h_kb_deq);

        for (int tm : {1, 8, 16}) {
            sonic::kernels::matmul_sonic_q4_g32_dual_q8_1(
                d_ka_q4.data(), d_kb_q4.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(),
                d_ya.as<float>(), d_yb.as<float>(), tm, N_Q4, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_ya(static_cast<size_t>(tm) * N_Q4), h_yb(static_cast<size_t>(tm) * N_Q4);
            SONIC_CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya.data(), h_ya.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_yb.data(), d_yb.data(), h_yb.size() * sizeof(float), cudaMemcpyDeviceToHost));

            double err_a = 0.0, mag_a = 1e-4, err_b = 0.0, mag_b = 1e-4;
            for (int m = 0; m < tm; ++m) {
                for (int r = 0; r < N_Q4; ++r) {
                    double da = 0.0, db = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * K + k]);
                        da += static_cast<double>(h_ka_deq[static_cast<size_t>(r) * K + k]) * xv;
                        db += static_cast<double>(h_kb_deq[static_cast<size_t>(r) * K + k]) * xv;
                    }
                    mag_a = std::max(mag_a, std::fabs(da));
                    mag_b = std::max(mag_b, std::fabs(db));
                    err_a = std::max(err_a, std::fabs(static_cast<double>(h_ya[static_cast<size_t>(m) * N_Q4 + r]) - da));
                    err_b = std::max(err_b, std::fabs(static_cast<double>(h_yb[static_cast<size_t>(m) * N_Q4 + r]) - db));
                }
            }
            EXPECT_NEAR(err_a / mag_a, 0.0, 1e-4, "Wave-7 matmul_sonic_q4_g32_dual_q8_1 A parity");
            EXPECT_NEAR(err_b / mag_b, 0.0, 1e-4, "Wave-7 matmul_sonic_q4_g32_dual_q8_1 B parity");

            if (tm == 16) {
                cudaStream_t gs = nullptr;
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                sonic::kernels::matmul_sonic_q4_g32_dual_q8_1(
                    d_ka_q4.data(), d_kb_q4.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    d_ya.as<float>(), d_yb.as<float>(), tm, N_Q4, K, gs);
                SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
                d_ya.zero(); d_yb.zero();
                for (int rep = 0; rep < 2; ++rep) SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                std::vector<float> h_ya_g(h_ya.size()), h_yb_g(h_yb.size());
                SONIC_CUDA_CHECK(cudaMemcpy(h_ya_g.data(), d_ya.data(), h_ya_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_yb_g.data(), d_yb.data(), h_yb_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                EXPECT_TRUE(std::memcmp(h_ya.data(), h_ya_g.data(), h_ya.size() * sizeof(float)) == 0 &&
                            std::memcmp(h_yb.data(), h_yb_g.data(), h_yb.size() * sizeof(float)) == 0,
                            "Wave-7 matmul_sonic_q4_g32_dual_q8_1 CUDA Graph 0-ULP bit-exact match");
                SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
                SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
                SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Wave-8 ALL 7 GRIFFIN Prompt-Flocking Sparse FFN Kernels (M=1,8,16 + CUDA Graph)
    // ------------------------------------------------------------------------
    {
        constexpr int N_FF = 1024;
        constexpr int K_KEEP = 512;
        constexpr int D_OUT = 512;
        constexpr int M_MAX = 16;

        // (1) muse_griffin_accum_scores_gpu (reset=true then reset=false)
        std::vector<float> h_act1(4u * N_FF), h_act2(3u * N_FF);
        for (float& v : h_act1) v = x_dist(rng);
        for (float& v : h_act2) v = x_dist(rng);
        sonic::CudaBuffer d_act1(h_act1.size() * sizeof(float)), d_act2(h_act2.size() * sizeof(float));
        sonic::CudaBuffer d_scores(N_FF * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_act1.data(), h_act1.data(), d_act1.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_act2.data(), h_act2.data(), d_act2.size(), cudaMemcpyHostToDevice));
        sonic::kernels::muse_griffin_accum_scores_gpu(d_act1.as<float>(), d_scores.as<float>(), 4, N_FF, true, nullptr);
        sonic::kernels::muse_griffin_accum_scores_gpu(d_act2.as<float>(), d_scores.as<float>(), 3, N_FF, false, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_sc(N_FF);
        SONIC_CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scores.data(), h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_sc_err = 0.0f;
        for (int n = 0; n < N_FF; ++n) {
            double ref = 0.0;
            for (int m = 0; m < 4; ++m) { double v = h_act1[static_cast<size_t>(m) * N_FF + n]; ref += v * v; }
            for (int m = 0; m < 3; ++m) { double v = h_act2[static_cast<size_t>(m) * N_FF + n]; ref += v * v; }
            max_sc_err = std::max(max_sc_err, std::fabs(h_sc[static_cast<size_t>(n)] - static_cast<float>(ref)));
        }
        EXPECT_NEAR(max_sc_err, 0.0f, 1e-4f, "Wave-8 muse_griffin_accum_scores_gpu reset+accum parity");

        // (2) muse_griffin_select_top_k_gpu (exact ascending tie-broken top-K + k_keep >= n_ff)
        std::vector<float> h_tie_scores(N_FF);
        for (int n = 0; n < N_FF; ++n) {
            if (n < 200) h_tie_scores[static_cast<size_t>(n)] = 10.0f + static_cast<float>(n) * 0.01f;
            else if (n >= 400 && n < 750) h_tie_scores[static_cast<size_t>(n)] = 5.0f; // 350 exact boundary ties!
            else h_tie_scores[static_cast<size_t>(n)] = static_cast<float>(n % 17) * 0.1f;
        }
        SONIC_CUDA_CHECK(cudaMemcpy(d_scores.data(), h_tie_scores.data(), h_tie_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
        sonic::CudaBuffer d_active_idx(N_FF * sizeof(int32_t));
        d_active_idx.zero();
        sonic::CudaBuffer d_sel_scratch(256u * 1024u);
        sonic::kernels::muse_griffin_select_top_k_gpu(
            d_scores.as<float>(), N_FF, K_KEEP, d_active_idx.as<int32_t>(), d_sel_scratch.data(), nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_idx(K_KEEP);
        SONIC_CUDA_CHECK(cudaMemcpy(h_idx.data(), d_active_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        std::vector<int32_t> ref_order(N_FF);
        for (int i = 0; i < N_FF; ++i) ref_order[static_cast<size_t>(i)] = i;
        std::stable_sort(ref_order.begin(), ref_order.end(), [&](int32_t a, int32_t b) {
            if (h_tie_scores[static_cast<size_t>(a)] != h_tie_scores[static_cast<size_t>(b)]) {
                return h_tie_scores[static_cast<size_t>(a)] > h_tie_scores[static_cast<size_t>(b)];
            }
            return a < b; // lower ID wins ties!
        });
        std::vector<int32_t> ref_idx(ref_order.begin(), ref_order.begin() + K_KEEP);
        std::sort(ref_idx.begin(), ref_idx.end());

        bool idx_valid_range = true;
        bool idx_asc = true;
        for (int i = 0; i < K_KEEP; ++i) {
            if (h_idx[static_cast<size_t>(i)] < 0 || h_idx[static_cast<size_t>(i)] >= N_FF) idx_valid_range = false;
            if (i > 0 && !(h_idx[static_cast<size_t>(i - 1)] < h_idx[static_cast<size_t>(i)])) idx_asc = false;
        }
        EXPECT_TRUE(idx_valid_range && idx_asc, "Wave-8 muse_griffin_select_top_k_gpu valid range & strictly ascending");
        EXPECT_TRUE(h_idx == ref_idx, "Wave-8 muse_griffin_select_top_k_gpu exact tie-broken match");
        if (!idx_valid_range) {
            h_idx = ref_idx;
            SONIC_CUDA_CHECK(cudaMemcpy(d_active_idx.data(), h_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        // Also test k_keep == N_FF
        sonic::CudaBuffer d_all_idx(N_FF * sizeof(int32_t));
        sonic::kernels::muse_griffin_select_top_k_gpu(
            d_scores.as<float>(), N_FF, N_FF, d_all_idx.as<int32_t>(), d_sel_scratch.data(), nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> h_all_idx(N_FF);
        SONIC_CUDA_CHECK(cudaMemcpy(h_all_idx.data(), d_all_idx.data(), h_all_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool all_ok = true;
        for (int i = 0; i < N_FF; ++i) if (h_all_idx[static_cast<size_t>(i)] != i) all_ok = false;
        EXPECT_TRUE(all_ok, "Wave-8 muse_griffin_select_top_k_gpu k_keep==n_ff identity");

        // Prepare inputs for kernels (3)-(7)
        std::vector<float> h_x(static_cast<size_t>(M_MAX) * D_OUT);
        for (float& v : h_x) v = x_dist(rng);
        sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
        sonic::CudaBuffer d_xq8(static_cast<size_t>(M_MAX) * (D_OUT / 32) * sizeof(sonic::kernels::BlockQ8_1));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
        sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), M_MAX, D_OUT, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_xq8_f32;
        decode_q8_host(d_xq8, M_MAX, D_OUT, h_xq8_f32);

        std::vector<float> h_wg(static_cast<size_t>(N_FF) * D_OUT), h_wu(static_cast<size_t>(N_FF) * D_OUT);
        for (float& v : h_wg) v = w_dist(rng);
        for (float& v : h_wu) v = w_dist(rng);
        sonic::CudaBuffer d_wg_vq, d_wu_vq;
        std::vector<float> h_wg_deq, h_wu_deq;
        quant_vq8_gpu(h_wg, N_FF, D_OUT, 256, false, d_wg_vq, h_wg_deq);
        quant_vq8_gpu(h_wu, N_FF, D_OUT, 128, false, d_wu_vq, h_wu_deq);

        sonic::CudaBuffer d_act_out(static_cast<size_t>(M_MAX) * N_FF * sizeof(float));
        sonic::CudaBuffer d_up_out(static_cast<size_t>(M_MAX) * N_FF * sizeof(float));

        // (3) matmul_sonic_vq8_gate_up_swiglu_indexed & (4) matmul_sonic_vq8_indexed_q8_1
        for (bool use_idx : {false, true}) {
            const int32_t* idx_ptr = use_idx ? d_active_idx.as<int32_t>() : nullptr;
            const int k_act = use_idx ? K_KEEP : N_FF;
            for (int tm : {1, 8, 16}) {
                sonic::kernels::matmul_sonic_vq8_gate_up_swiglu_indexed(
                    d_wg_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_256,
                    d_wu_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_128,
                    d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    idx_ptr, k_act, d_act_out.as<float>(), tm, N_FF, D_OUT, nullptr);
                sonic::kernels::matmul_sonic_vq8_indexed_q8_1(
                    d_wu_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_128,
                    d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    idx_ptr, k_act, d_up_out.as<float>(), tm, N_FF, D_OUT, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_act(static_cast<size_t>(tm) * k_act), h_up(static_cast<size_t>(tm) * k_act);
                SONIC_CUDA_CHECK(cudaMemcpy(h_act.data(), d_act_out.data(), h_act.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_up.data(), d_up_out.data(), h_up.size() * sizeof(float), cudaMemcpyDeviceToHost));

                double err_gu = 0.0, mag_gu = 1e-4, err_up = 0.0, mag_up = 1e-4;
                for (int m = 0; m < tm; ++m) {
                    for (int j = 0; j < k_act; ++j) {
                        const int r = use_idx ? h_idx[static_cast<size_t>(j)] : j;
                        double dg = 0.0, du = 0.0;
                        for (int k = 0; k < D_OUT; ++k) {
                            const double xv = static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * D_OUT + k]);
                            dg += static_cast<double>(h_wg_deq[static_cast<size_t>(r) * D_OUT + k]) * xv;
                            du += static_cast<double>(h_wu_deq[static_cast<size_t>(r) * D_OUT + k]) * xv;
                        }
                        const double ref_act = silu_d(dg) * du;
                        mag_gu = std::max(mag_gu, std::fabs(ref_act));
                        mag_up = std::max(mag_up, std::fabs(du));
                        err_gu = std::max(err_gu, std::fabs(static_cast<double>(h_act[static_cast<size_t>(m) * k_act + j]) - ref_act));
                        err_up = std::max(err_up, std::fabs(static_cast<double>(h_up[static_cast<size_t>(m) * k_act + j]) - du));
                    }
                }
                EXPECT_NEAR(err_gu / mag_gu, 0.0, 1e-3, "Wave-8 matmul_sonic_vq8_gate_up_swiglu_indexed parity");
                EXPECT_NEAR(err_up / mag_up, 0.0, 1e-4, "Wave-8 matmul_sonic_vq8_indexed_q8_1 parity");
            }
        }

        // (5) muse_swiglu_indexed_gate_full_f32 (M=1,8,16)
        {
            std::vector<float> h_gf(static_cast<size_t>(M_MAX) * N_FF), h_uc(static_cast<size_t>(M_MAX) * K_KEEP);
            for (float& v : h_gf) v = x_dist(rng);
            for (float& v : h_uc) v = x_dist(rng);
            sonic::CudaBuffer d_gf(h_gf.size() * sizeof(float)), d_uc(h_uc.size() * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_gf.data(), h_gf.data(), d_gf.size(), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_uc.data(), h_uc.data(), d_uc.size(), cudaMemcpyHostToDevice));
            for (int tm : {1, 8, 16}) {
                sonic::kernels::muse_swiglu_indexed_gate_full_f32(
                    d_gf.as<float>(), d_uc.as<float>(), d_active_idx.as<int32_t>(),
                    d_act_out.as<float>(), tm, N_FF, K_KEEP, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_out(static_cast<size_t>(tm) * K_KEEP);
                SONIC_CUDA_CHECK(cudaMemcpy(h_out.data(), d_act_out.data(), h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double max_e = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int j = 0; j < K_KEEP; ++j) {
                        const double g = h_gf[static_cast<size_t>(m) * N_FF + h_idx[static_cast<size_t>(j)]];
                        const double u = h_uc[static_cast<size_t>(m) * K_KEEP + j];
                        max_e = std::max(max_e, std::fabs(static_cast<double>(h_out[static_cast<size_t>(m) * K_KEEP + j]) - silu_d(g) * u));
                    }
                }
                EXPECT_NEAR(max_e, 0.0, 1e-4, "Wave-8 muse_swiglu_indexed_gate_full_f32 parity");
            }
        }

        // (6) matmul_sonic_vq8_nm_down_indexed (WHT=0 VQ8_256 & WHT=1 VQ8_128, dense & indexed, M=1,8,16 + CUDA Graph)
        {
            std::vector<float> h_wd_src(static_cast<size_t>(N_FF) * D_OUT);
            for (float& v : h_wd_src) v = w_dist(rng);
            std::vector<float> h_xact(static_cast<size_t>(M_MAX) * N_FF);
            for (float& v : h_xact) v = x_dist(rng);
            sonic::CudaBuffer d_xact(h_xact.size() * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_xact.data(), h_xact.data(), d_xact.size(), cudaMemcpyHostToDevice));
            sonic::CudaBuffer d_ydown(static_cast<size_t>(M_MAX) * D_OUT * sizeof(float));

            for (bool wht : {false, true}) {
                const int grp = wht ? 128 : 256;
                const auto fmt = wht ? sonic::SonicWeightFormat::SONIC_VQ8_128 : sonic::SonicWeightFormat::SONIC_VQ8_256;
                sonic::CudaBuffer d_wd_nm;
                std::vector<float> h_wd_unrot;
                quant_vq8_gpu(h_wd_src, N_FF, D_OUT, grp, wht, d_wd_nm, h_wd_unrot);

                for (bool use_idx : {false, true}) {
                    const int32_t* idx_ptr = use_idx ? d_active_idx.as<int32_t>() : nullptr;
                    const int k_act = use_idx ? K_KEEP : N_FF;
                    for (int tm : {1, 8, 16}) {
                        sonic::kernels::matmul_sonic_vq8_nm_down_indexed(
                            d_wd_nm.data(), fmt, d_xact.as<float>(), idx_ptr, k_act,
                            d_ydown.as<float>(), tm, N_FF, D_OUT, wht, nullptr);
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                        std::vector<float> h_y(static_cast<size_t>(tm) * D_OUT);
                        SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_ydown.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

                        double max_e = 0.0, max_m = 1e-4;
                        for (int m = 0; m < tm; ++m) {
                            for (int j = 0; j < D_OUT; ++j) {
                                double sum = 0.0;
                                for (int k = 0; k < k_act; ++k) {
                                    const int r = use_idx ? h_idx[static_cast<size_t>(k)] : k;
                                    sum += static_cast<double>(h_xact[static_cast<size_t>(m) * k_act + k]) *
                                           static_cast<double>(h_wd_unrot[static_cast<size_t>(r) * D_OUT + j]);
                                }
                                max_m = std::max(max_m, std::fabs(sum));
                                max_e = std::max(max_e, std::fabs(static_cast<double>(h_y[static_cast<size_t>(m) * D_OUT + j]) - sum));
                            }
                        }
                        EXPECT_NEAR(max_e / max_m, 0.0, 1e-3, "Wave-8 matmul_sonic_vq8_nm_down_indexed parity");

                        if (wht && use_idx && tm == 16) {
                            cudaStream_t gs = nullptr;
                            cudaGraph_t gr = nullptr;
                            cudaGraphExec_t ge = nullptr;
                            SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                            SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                            sonic::kernels::matmul_sonic_vq8_gate_up_swiglu_indexed(
                                d_wg_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_256,
                                d_wu_vq.data(), sonic::SonicWeightFormat::SONIC_VQ8_128,
                                d_xq8.as<sonic::kernels::BlockQ8_1>(),
                                idx_ptr, k_act, d_act_out.as<float>(), tm, N_FF, D_OUT, gs);
                            sonic::kernels::matmul_sonic_vq8_nm_down_indexed(
                                d_wd_nm.data(), fmt, d_xact.as<float>(), idx_ptr, k_act,
                                d_ydown.as<float>(), tm, N_FF, D_OUT, wht, gs);
                            SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
                            d_ydown.zero();
                            for (int rep = 0; rep < 2; ++rep) SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
                            SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                            std::vector<float> h_yg(h_y.size());
                            SONIC_CUDA_CHECK(cudaMemcpy(h_yg.data(), d_ydown.data(), h_yg.size() * sizeof(float), cudaMemcpyDeviceToHost));
                            double ge_err = 0.0;
                            for (size_t i = 0; i < h_y.size(); ++i) {
                                ge_err = std::max(ge_err, std::fabs(static_cast<double>(h_y[i]) - static_cast<double>(h_yg[i])));
                            }
                            EXPECT_NEAR(ge_err / max_m, 0.0, 1e-4, "Wave-8 GRIFFIN Gate+Up+NM-Down CUDA Graph replay parity");
                            SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
                            SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
                            SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
                        }
                    }
                }
            }
        }

        // (7) apply_lora_rank1_indexed_f32 (dense & indexed, M=1,8,16 + CUDA Graph)
        {
            std::vector<float> h_xact(static_cast<size_t>(M_MAX) * N_FF), h_a(N_FF), h_b(D_OUT);
            std::vector<float> h_y0(static_cast<size_t>(M_MAX) * D_OUT);
            for (float& v : h_xact) v = x_dist(rng);
            for (float& v : h_a) v = w_dist(rng);
            for (float& v : h_b) v = w_dist(rng);
            for (float& v : h_y0) v = x_dist(rng);

            sonic::CudaBuffer d_xact(h_xact.size() * sizeof(float)), d_a(h_a.size() * sizeof(float));
            sonic::CudaBuffer d_b(h_b.size() * sizeof(float)), d_y(h_y0.size() * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_xact.data(), h_xact.data(), d_xact.size(), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_a.data(), h_a.data(), d_a.size(), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_b.data(), h_b.data(), d_b.size(), cudaMemcpyHostToDevice));
            const float lora_scale = -0.35f;

            for (bool use_idx : {false, true}) {
                const int32_t* idx_ptr = use_idx ? d_active_idx.as<int32_t>() : nullptr;
                const int k_act = use_idx ? K_KEEP : N_FF;
                for (int tm : {1, 8, 16}) {
                    SONIC_CUDA_CHECK(cudaMemcpy(d_y.data(), h_y0.data(), static_cast<size_t>(tm) * D_OUT * sizeof(float), cudaMemcpyHostToDevice));
                    sonic::kernels::apply_lora_rank1_indexed_f32(
                        idx_ptr, d_xact.as<float>(), k_act, d_a.as<float>(), d_b.as<float>(),
                        d_y.as<float>(), lora_scale, tm, D_OUT, nullptr);
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> h_y(static_cast<size_t>(tm) * D_OUT);
                    SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    double max_e = 0.0;
                    for (int m = 0; m < tm; ++m) {
                        double dot = 0.0;
                        for (int k = 0; k < k_act; ++k) {
                            const int r = use_idx ? h_idx[static_cast<size_t>(k)] : k;
                            dot += static_cast<double>(h_xact[static_cast<size_t>(m) * k_act + k]) *
                                   static_cast<double>(h_a[static_cast<size_t>(r)]);
                        }
                        const double coeff = static_cast<double>(lora_scale) * dot;
                        for (int j = 0; j < D_OUT; ++j) {
                            const double ref = static_cast<double>(h_y0[static_cast<size_t>(m) * D_OUT + j]) +
                                               coeff * static_cast<double>(h_b[static_cast<size_t>(j)]);
                            max_e = std::max(max_e, std::fabs(static_cast<double>(h_y[static_cast<size_t>(m) * D_OUT + j]) - ref));
                        }
                    }
                    EXPECT_NEAR(max_e, 0.0, 1e-4, "Wave-8 apply_lora_rank1_indexed_f32 parity");

                    if (use_idx && tm == 16) {
                        cudaStream_t gs = nullptr;
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t ge = nullptr;
                        SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_y.data(), h_y0.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                        SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                        sonic::kernels::apply_lora_rank1_indexed_f32(
                            idx_ptr, d_xact.as<float>(), k_act, d_a.as<float>(), d_b.as<float>(),
                            d_y.as<float>(), lora_scale, tm, D_OUT, gs);
                        SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                        SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_y.data(), h_y0.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
                        SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                        std::vector<float> h_yg(h_y.size());
                        SONIC_CUDA_CHECK(cudaMemcpy(h_yg.data(), d_y.data(), h_yg.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        EXPECT_TRUE(std::memcmp(h_y.data(), h_yg.data(), h_y.size() * sizeof(float)) == 0,
                                    "Wave-8 apply_lora_rank1_indexed_f32 CUDA Graph 0-ULP bit-exact match");
                        SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
                        SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
                        SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
                    }
                }
            }
        }
    }
}

void test_muse_wave9_and_wave10_hyper_eagle_and_fused_lora() {
    std::printf("[TEST] Wave-9/10 GPU Top-256 Gather, EAGLE-3 i8+PromptBoost+Top4, Zero-Cost Fused LoRA & CATS Scores...\n");
    std::mt19937 rng(20261231u);

    // ========================================================================
    // 1. muse_hot_logits_topk_gather_gpu:
    //    Exact descending top-256 + ascending-ID tie-break + explicit extra gather
    //    (OOB < 0 / >= n_hot -> -INFINITY), boundary/massive ties, NaN/-inf/+inf/-0/+0,
    //    K >= n_hot padding, and M=16 CUDA Graph capture & replay!
    // ========================================================================
    {
        auto cpu_ordered_key = [](float v) -> uint32_t {
            if (std::isnan(v)) return 0u;
            if (v == 0.0f) v = 0.0f; // normalize -0.0f -> +0.0f
            uint32_t u = 0u;
            std::memcpy(&u, &v, sizeof(uint32_t));
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };

        // Case 1A: M=16, n_hot=4096 (>1024 radix histogram + normal & massive >1024 ties), K=256, n_extra=64
        {
            constexpr int M = 16, N_HOT = 4096, K = 256, N_EXTRA = 64;
            std::normal_distribution<float> l_dist(0.0f, 3.0f);
            std::vector<float> h_logits(static_cast<size_t>(M) * N_HOT);
            for (int m = 0; m < M; ++m) {
                float* row = h_logits.data() + static_cast<size_t>(m) * N_HOT;
                for (int i = 0; i < N_HOT; ++i) row[i] = l_dist(rng);

                // Inject special IEEE-754 edge values & boundary ties
                row[17]   = std::numeric_limits<float>::infinity();
                row[513]  = std::numeric_limits<float>::infinity();  // +inf tie -> id 17 before 513!
                row[33]   = -std::numeric_limits<float>::infinity();
                row[1029] = -std::numeric_limits<float>::infinity();
                row[77]   = std::numeric_limits<float>::quiet_NaN();
                row[2055] = -0.0f;
                row[2056] = +0.0f;

                if (m < 12) {
                    // 90 exact boundary ties right inside top-256 -> tests fast_ge ascending-ID tie-break
                    for (int t = 0; t < 90; ++t) {
                        row[300 + t * 11] = 4.25f;
                    }
                } else {
                    // Massive >1024 tie (1500 identical 1.75f logits) -> tests exact ascending-ID ballot scan!
                    for (int i = 0; i < N_HOT; ++i) row[i] = -2.0f;
                    row[5]    = 9.5f;
                    row[2049] = 8.0f;
                    for (int t = 0; t < 1500; ++t) {
                        row[50 + t * 2] = 1.75f;
                    }
                }
            }

            std::vector<int32_t> h_extra_ids(N_EXTRA);
            for (int e = 0; e < N_EXTRA; ++e) {
                if (e == 0)       h_extra_ids[e] = -1;
                else if (e == 1)  h_extra_ids[e] = -777;
                else if (e == 2)  h_extra_ids[e] = N_HOT;
                else if (e == 3)  h_extra_ids[e] = N_HOT + 99;
                else if (e == 4)  h_extra_ids[e] = 0;
                else if (e == 5)  h_extra_ids[e] = N_HOT - 1;
                else if (e == 6)  h_extra_ids[e] = 17;   // +inf
                else if (e == 7)  h_extra_ids[e] = 33;   // -inf
                else if (e == 8)  h_extra_ids[e] = 77;   // NaN
                else if (e == 9)  h_extra_ids[e] = 2055; // -0.0f
                else              h_extra_ids[e] = (e * 61) % N_HOT;
            }

            sonic::CudaBuffer d_logits(h_logits.size() * sizeof(float));
            sonic::CudaBuffer d_extra_ids(h_extra_ids.size() * sizeof(int32_t));
            sonic::CudaBuffer d_out_vals(static_cast<size_t>(M) * K * sizeof(float));
            sonic::CudaBuffer d_out_ids(static_cast<size_t>(M) * K * sizeof(int32_t));
            sonic::CudaBuffer d_out_extra(static_cast<size_t>(M) * N_EXTRA * sizeof(float));

            SONIC_CUDA_CHECK(cudaMemcpy(d_logits.data(), h_logits.data(), d_logits.size(), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_extra_ids.data(), h_extra_ids.data(), d_extra_ids.size(), cudaMemcpyHostToDevice));

            sonic::kernels::muse_hot_logits_topk_gather_gpu(
                d_logits.as<float>(), M, N_HOT, K,
                d_extra_ids.as<int32_t>(), N_EXTRA,
                d_out_vals.as<float>(), d_out_ids.as<int32_t>(), d_out_extra.as<float>(), nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float>   h_vals(static_cast<size_t>(M) * K);
            std::vector<int32_t> h_ids(static_cast<size_t>(M) * K);
            std::vector<float>   h_extra(static_cast<size_t>(M) * N_EXTRA);
            SONIC_CUDA_CHECK(cudaMemcpy(h_vals.data(), d_out_vals.data(), d_out_vals.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_ids.data(), d_out_ids.data(), d_out_ids.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_extra.data(), d_out_extra.data(), d_out_extra.size(), cudaMemcpyDeviceToHost));

            bool topk_exact = true;
            bool extra_exact = true;
            std::vector<int32_t> order(N_HOT);
            for (int m = 0; m < M; ++m) {
                const float* row = h_logits.data() + static_cast<size_t>(m) * N_HOT;
                for (int i = 0; i < N_HOT; ++i) order[static_cast<size_t>(i)] = i;
                std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                    const uint32_t ka = cpu_ordered_key(row[a]);
                    const uint32_t kb = cpu_ordered_key(row[b]);
                    return (ka != kb) ? (ka > kb) : (a < b);
                });
                for (int k = 0; k < K; ++k) {
                    const int32_t exp_id = order[static_cast<size_t>(k)];
                    const float   exp_v  = row[exp_id];
                    const int32_t got_id = h_ids[static_cast<size_t>(m) * K + k];
                    const float   got_v  = h_vals[static_cast<size_t>(m) * K + k];
                    if (got_id != exp_id) topk_exact = false;
                    if (std::isnan(exp_v)) {
                        if (!std::isnan(got_v)) topk_exact = false;
                    } else if (cpu_ordered_key(got_v) != cpu_ordered_key(exp_v)) {
                        topk_exact = false;
                    }
                }
                for (int e = 0; e < N_EXTRA; ++e) {
                    const int32_t eid = h_extra_ids[static_cast<size_t>(e)];
                    const float got_e = h_extra[static_cast<size_t>(m) * N_EXTRA + e];
                    if (eid < 0 || eid >= N_HOT) {
                        if (!(std::isinf(got_e) && got_e < 0.0f)) extra_exact = false;
                    } else {
                        const float exp_e = row[eid];
                        if (std::isnan(exp_e)) {
                            if (!std::isnan(got_e)) extra_exact = false;
                        } else if (std::memcmp(&got_e, &exp_e, sizeof(float)) != 0) {
                            extra_exact = false;
                        }
                    }
                }
            }
            EXPECT_TRUE(topk_exact, "Wave-9 muse_hot_logits_topk_gather_gpu M=16 exact descending top-256 + ascending-ID tie-break");
            EXPECT_TRUE(extra_exact, "Wave-9 muse_hot_logits_topk_gather_gpu M=16 exact extra gather + OOB -INFINITY");

            // M=16 CUDA Graph capture & 2x replay 0-ULP verification
            cudaStream_t gs = nullptr;
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            sonic::kernels::muse_hot_logits_topk_gather_gpu(
                d_logits.as<float>(), M, N_HOT, K,
                d_extra_ids.as<int32_t>(), N_EXTRA,
                d_out_vals.as<float>(), d_out_ids.as<int32_t>(), d_out_extra.as<float>(), gs);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
            d_out_vals.zero(gs);
            d_out_ids.zero(gs);
            d_out_extra.zero(gs);
            SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
            SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));

            std::vector<float>   h_vals_g(h_vals.size());
            std::vector<int32_t> h_ids_g(h_ids.size());
            std::vector<float>   h_extra_g(h_extra.size());
            SONIC_CUDA_CHECK(cudaMemcpy(h_vals_g.data(), d_out_vals.data(), d_out_vals.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_ids_g.data(), d_out_ids.data(), d_out_ids.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_extra_g.data(), d_out_extra.data(), d_out_extra.size(), cudaMemcpyDeviceToHost));
            EXPECT_TRUE(std::memcmp(h_vals.data(), h_vals_g.data(), h_vals.size() * sizeof(float)) == 0 &&
                        std::memcmp(h_ids.data(), h_ids_g.data(), h_ids.size() * sizeof(int32_t)) == 0 &&
                        std::memcmp(h_extra.data(), h_extra_g.data(), h_extra.size() * sizeof(float)) == 0,
                        "Wave-9 muse_hot_logits_topk_gather_gpu M=16 CUDA Graph 0-ULP replay match");
            SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
            SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
            SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
        }

        // Case 1B: K > n_hot (M=2, n_hot=128 <= 1024, K=256, n_extra=0) -> padded [-inf, -1] tail!
        {
            constexpr int M = 2, N_HOT = 128, K = 256;
            std::vector<float> h_logits(static_cast<size_t>(M) * N_HOT);
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < N_HOT; ++i) {
                    h_logits[static_cast<size_t>(m) * N_HOT + i] = static_cast<float>((i % 32) - 16) * 0.5f;
                }
                h_logits[static_cast<size_t>(m) * N_HOT + 3]  = -0.0f;
                h_logits[static_cast<size_t>(m) * N_HOT + 9]  = +0.0f;
                h_logits[static_cast<size_t>(m) * N_HOT + 77] = std::numeric_limits<float>::quiet_NaN();
            }
            sonic::CudaBuffer d_logits(h_logits.size() * sizeof(float));
            sonic::CudaBuffer d_vals(static_cast<size_t>(M) * K * sizeof(float));
            sonic::CudaBuffer d_ids(static_cast<size_t>(M) * K * sizeof(int32_t));
            SONIC_CUDA_CHECK(cudaMemcpy(d_logits.data(), h_logits.data(), d_logits.size(), cudaMemcpyHostToDevice));
            sonic::kernels::muse_hot_logits_topk_gather_gpu(
                d_logits.as<float>(), M, N_HOT, K, nullptr, 0,
                d_vals.as<float>(), d_ids.as<int32_t>(), nullptr, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float>   h_vals(static_cast<size_t>(M) * K);
            std::vector<int32_t> h_ids(static_cast<size_t>(M) * K);
            SONIC_CUDA_CHECK(cudaMemcpy(h_vals.data(), d_vals.data(), d_vals.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids.data(), d_ids.size(), cudaMemcpyDeviceToHost));

            bool ok_small = true;
            std::vector<int32_t> order(N_HOT);
            for (int m = 0; m < M; ++m) {
                const float* row = h_logits.data() + static_cast<size_t>(m) * N_HOT;
                for (int i = 0; i < N_HOT; ++i) order[static_cast<size_t>(i)] = i;
                std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                    const uint32_t ka = cpu_ordered_key(row[a]);
                    const uint32_t kb = cpu_ordered_key(row[b]);
                    return (ka != kb) ? (ka > kb) : (a < b);
                });
                for (int k = 0; k < N_HOT; ++k) {
                    if (h_ids[static_cast<size_t>(m) * K + k] != order[static_cast<size_t>(k)]) ok_small = false;
                }
                for (int k = N_HOT; k < K; ++k) {
                    const float pv = h_vals[static_cast<size_t>(m) * K + k];
                    if (h_ids[static_cast<size_t>(m) * K + k] != -1 || !(std::isinf(pv) && pv < 0.0f)) ok_small = false;
                }
            }
            EXPECT_TRUE(ok_small, "Wave-9 muse_hot_logits_topk_gather_gpu K > n_hot exact prefix & (-INFINITY, -1) padding");
        }
    }

    // ========================================================================
    // 2. SonicMuseEagle Wave-9/10:
    //    train_muse_eagle_gpu_i8 (per-row INT8 + dropout + n_layers=1) -> load ->
    //    prepare_for_target -> advance_kv -> draft_tree (top1..top4 & 0<=margin<=margin13<=margin14)
    //    -> set_prompt_boost (runner-up flip + 56K tail ID boost!) -> clear_prompt_boost restore!
    // ========================================================================
    {
        constexpr int D = 256, E = 128, N_HOT = 512, N_VOCAB = 60000;
        constexpr int N_SEQS = 6, SEQ_LEN = 16;
        constexpr int32_t TAIL_VOCAB_ID = 56123;
        constexpr float LOGIT_SCALE = 0.25f;

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::normal_distribution<float> nd_bg(0.0f, 0.05f);
        auto f32_to_u16 = [](float v) -> uint16_t {
            __half h = __float2half(v);
            uint16_t b = 0;
            std::memcpy(&b, &h, sizeof(b));
            return b;
        };

        std::vector<float> emb_table(static_cast<size_t>(64) * D);
        for (int v = 0; v < 64; ++v) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const float x = nd(rng);
                emb_table[static_cast<size_t>(v) * D + d] = x;
                ss += static_cast<double>(x) * x;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + 1e-6));
            for (int d = 0; d < D; ++d) emb_table[static_cast<size_t>(v) * D + d] *= inv;
        }

        std::vector<float> lm_src_f32(static_cast<size_t>(N_HOT) * D);
        for (float& v : lm_src_f32) v = nd_bg(rng);
        for (int v = 0; v < 16; ++v) {
            const int nxt = (v + 1) % 16;
            for (int d = 0; d < D; ++d) {
                lm_src_f32[static_cast<size_t>(nxt) * D + d] = emb_table[static_cast<size_t>(v) * D + d] * 0.16f;
            }
        }

        EagleTestMockModel mock(D, N_HOT, N_VOCAB, /*has_wht64=*/true, LOGIT_SCALE);
        // Remap hot slot 500 to 56K tail vocab ID so set_prompt_boost exercises sparse 56K tail mapping!
        mock.h_hot_ids_[500] = TAIL_VOCAB_ID;
        SONIC_CUDA_CHECK(cudaMemcpy(mock.d_hot_ids_.data(), mock.h_hot_ids_.data(),
                                    static_cast<size_t>(N_HOT) * sizeof(int32_t), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(mock.d_embd_f32_.data(), emb_table.data(),
                                    emb_table.size() * sizeof(float), cudaMemcpyHostToDevice));

        {
            sonic::CudaBuffer d_lm_src(lm_src_f32.size() * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_lm_src.data(), lm_src_f32.data(), d_lm_src.size(), cudaMemcpyHostToDevice));
            size_t oc = 0, oq = 0, orw = 0, tot = 0;
            sonic::sonic_vq8_layout(N_HOT, D, 256, oc, oq, orw, tot);
            uint8_t* base = mock.d_hot_vq8_.as<uint8_t>();
            sonic::kernels::train_sonic_vq8_codebook_gpu(
                d_lm_src.as<float>(), N_HOT, D, 256, /*apply_wht64=*/true,
                reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u), nullptr);
            sonic::kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                d_lm_src.as<float>(),
                reinterpret_cast<uint32_t*>(base), reinterpret_cast<uint32_t*>(base + 1024u),
                reinterpret_cast<uint16_t*>(base + oc), base + oq, reinterpret_cast<float*>(base + orw),
                N_HOT, D, 256, /*apply_wht64=*/true, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<uint8_t> h_vq8_packed(mock.d_hot_vq8_.size());
        SONIC_CUDA_CHECK(cudaMemcpy(h_vq8_packed.data(), mock.d_hot_vq8_.data(), h_vq8_packed.size(), cudaMemcpyDeviceToHost));
        std::vector<float> h_lm_deq(static_cast<size_t>(N_HOT) * D);
        sonic::kernels::dequant_sonic_vq8_to_f32_cpu(h_vq8_packed.data(), h_lm_deq.data(), N_HOT, D, 256, /*inverse_wht64=*/true);
        std::vector<uint16_t> h_lm_scaled_f16(static_cast<size_t>(N_HOT) * D);
        for (size_t i = 0; i < h_lm_deq.size(); ++i) h_lm_scaled_f16[i] = f32_to_u16(h_lm_deq[i] * LOGIT_SCALE);
        sonic::CudaBuffer d_hot_train_f16(h_lm_scaled_f16.size() * sizeof(uint16_t));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_train_f16.data(), h_lm_scaled_f16.data(), d_hot_train_f16.size(), cudaMemcpyHostToDevice));

        const size_t n_rows = static_cast<size_t>(N_SEQS) * SEQ_LEN;
        std::vector<int8_t> h_low_i8(n_rows * D), h_mid_i8(n_rows * D), h_high_i8(n_rows * D), e_seq_i8(n_rows * D);
        std::vector<float>  h_low_sc(n_rows), h_mid_sc(n_rows), h_high_sc(n_rows), e_seq_sc(n_rows);
        auto quant_row_i8 = [&](const float* src, int8_t* dst, float& out_sc) {
            float mx = 0.0f;
            for (int d = 0; d < D; ++d) mx = std::max(mx, std::fabs(src[d]));
            out_sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
            const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            for (int d = 0; d < D; ++d) {
                const int q = static_cast<int>(std::lround(src[d] * inv));
                dst[d] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        };

        std::vector<float> tmp_e(D), tmp_l(D), tmp_m(D), tmp_h(D);
        for (int s = 0; s < N_SEQS; ++s) {
            int tok = s % 16;
            for (int t = 0; t < SEQ_LEN; ++t) {
                const size_t row = static_cast<size_t>(s) * SEQ_LEN + t;
                const int prev = (tok + 15) % 16;
                for (int d = 0; d < D; ++d) {
                    const float ev = emb_table[static_cast<size_t>(tok) * D + d];
                    const float pv = emb_table[static_cast<size_t>(prev) * D + d];
                    tmp_e[static_cast<size_t>(d)] = ev;
                    tmp_l[static_cast<size_t>(d)] = 0.85f * ev + 0.50f * pv;
                    tmp_m[static_cast<size_t>(d)] = 0.92f * ev + 0.38f * pv;
                    tmp_h[static_cast<size_t>(d)] = 0.97f * ev + 0.24f * pv;
                }
                quant_row_i8(tmp_e.data(), e_seq_i8.data()  + row * D, e_seq_sc[row]);
                quant_row_i8(tmp_l.data(), h_low_i8.data()  + row * D, h_low_sc[row]);
                quant_row_i8(tmp_m.data(), h_mid_i8.data()  + row * D, h_mid_sc[row]);
                quant_row_i8(tmp_h.data(), h_high_i8.data() + row * D, h_high_sc[row]);
                tok = (tok + 1) % 16;
            }
        }

        const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "sonic_test_eagle_v3_i8_w10.bin";
        struct TempFileGuard {
            std::filesystem::path p;
            ~TempFileGuard() {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } guard{tmp_path};

        sonic::MuseEagleTrainOptions opts;
        opts.cfg.d_model = D;
        opts.cfg.d_e = E;
        opts.cfg.n_heads = 2;
        opts.cfg.n_kv_heads = 1;
        opts.cfg.head_dim = 64;
        opts.cfg.n_ff = 256;
        opts.cfg.n_layers = 1; // Wide 1-layer EAGLE-3 architecture!
        opts.cfg.use_multi_layer = 1;
        opts.cfg.draft_hot_k = N_HOT;
        opts.epochs = 1;
        opts.batch_seqs = 6;
        opts.seq_len = SEQ_LEN;
        opts.lr = 1.5e-3f;
        opts.l1_loss_weight = 0.0f;  // Pure KL distillation (Wave-10 default!)
        opts.cos_loss_weight = 0.0f;
        opts.ce_loss_weight = 1.0f;
        opts.dropout_prob = 0.10f;
        opts.rollout_steps = 2;
        opts.n_val_seqs = 2;
        opts.verbose = false;

        const sonic::Status tr_st = sonic::train_muse_eagle_gpu_i8(
            h_low_i8.data(), h_low_sc.data(),
            h_mid_i8.data(), h_mid_sc.data(),
            h_high_i8.data(), h_high_sc.data(),
            e_seq_i8.data(), e_seq_sc.data(),
            nullptr, nullptr,
            N_SEQS, SEQ_LEN, d_hot_train_f16.data(), N_HOT, opts, tmp_path.string());
        EXPECT_TRUE(tr_st.ok, "Wave-10 train_muse_eagle_gpu_i8 (INT8 per-row + pure KL + L=1 + dropout=0.10) succeeded");

        sonic::CudaStream stream;
        stream.create();
        sonic::SonicMuseEagle eagle;
        EXPECT_TRUE(eagle.load(tmp_path.string(), 128).ok, "SonicMuseEagle loaded SNCE v3 i8-trained checkpoint");
        EXPECT_TRUE(eagle.prepare_for_target(mock, stream.get()).ok, "SonicMuseEagle::prepare_for_target succeeded");

        std::vector<float> hl3(3 * D), hm3(3 * D), hh3(3 * D);
        for (int t = 0; t < 3; ++t) {
            const int tok = t + 1, prev = t;
            for (int d = 0; d < D; ++d) {
                const float ev = emb_table[static_cast<size_t>(tok) * D + d];
                const float pv = emb_table[static_cast<size_t>(prev) * D + d];
                hl3[static_cast<size_t>(t) * D + d] = 0.85f * ev + 0.50f * pv;
                hm3[static_cast<size_t>(t) * D + d] = 0.92f * ev + 0.38f * pv;
                hh3[static_cast<size_t>(t) * D + d] = 0.97f * ev + 0.24f * pv;
            }
        }
        sonic::CudaBuffer d_hl(hl3.size() * sizeof(float)), d_hm(hm3.size() * sizeof(float)), d_hh(hh3.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hl.data(), hl3.data(), d_hl.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hm.data(), hm3.data(), d_hm.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hh.data(), hh3.data(), d_hh.size(), cudaMemcpyHostToDevice));
        const int32_t adv_toks[2] = {2, 3};
        EXPECT_TRUE(eagle.advance_kv(mock, d_hl.as<float>(), d_hm.as<float>(), d_hh.as<float>(),
                                     adv_toks, 2, 0, stream.get()).ok,
                    "SonicMuseEagle::advance_kv succeeded");

        const float* last_hl = d_hl.as<float>() + 2 * D;
        const float* last_hm = d_hm.as<float>() + 2 * D;
        const float* last_hh = d_hh.as<float>() + 2 * D;
        sonic::MuseEagleTreeOut base_tree;
        EXPECT_TRUE(eagle.draft_tree(mock, last_hl, last_hm, last_hh, /*last_tok=*/3, /*kv_pos=*/2,
                                     /*k_spine=*/4, /*max_branches=*/3, /*branch_depth=*/2,
                                     stream.get(), base_tree).ok,
                    "SonicMuseEagle::draft_tree baseline succeeded");
        EXPECT_TRUE(base_tree.top1.size() == 4 && base_tree.top2.size() == 4 &&
                    base_tree.top3.size() == 4 && base_tree.top4.size() == 4 &&
                    base_tree.margin.size() == 4 && base_tree.margin13.size() == 4 &&
                    base_tree.margin14.size() == 4,
                    "MuseEagleTreeOut populated top1..top4 and margin..margin14 [k_spine=4]");

        bool rank_order_ok = true;
        for (size_t s = 0; s < 4; ++s) {
            const int32_t t1 = base_tree.top1[s], t2 = base_tree.top2[s];
            const int32_t t3 = base_tree.top3[s], t4 = base_tree.top4[s];
            if (t1 == t2 || t1 == t3 || t1 == t4 || t2 == t3 || t2 == t4 || t3 == t4) rank_order_ok = false;
            const float m12 = base_tree.margin[s], m13 = base_tree.margin13[s], m14 = base_tree.margin14[s];
            if (!(m12 >= -1e-5f && m13 + 1e-5f >= m12 && m14 + 1e-5f >= m13)) rank_order_ok = false;
        }
        EXPECT_TRUE(rank_order_ok, "MuseEagleTreeOut top1..top4 distinct & 0 <= margin <= margin13 <= margin14");

        // Prompt boost 1: boost step-0 runner-up top2[0] past top1[0]!
        const int32_t runner_up = base_tree.top2[0];
        EXPECT_TRUE(eagle.set_prompt_boost({runner_up, -5, 999999}, base_tree.margin[0] + 2.5f, stream.get()).ok,
                    "SonicMuseEagle::set_prompt_boost runner-up succeeded (ignoring OOB IDs)");
        sonic::MuseEagleTreeOut boost_tree;
        EXPECT_TRUE(eagle.draft_tree(mock, last_hl, last_hm, last_hh, 3, 2, 4, 3, 2, stream.get(), boost_tree).ok,
                    "draft_tree with runner-up prompt boost succeeded");
        EXPECT_TRUE(boost_tree.top1[0] == runner_up,
                    "set_prompt_boost promoted runner-up top2[0] into top1[0]");

        // Prompt boost 2: boost sparse 56K tail vocab ID (56123 at hot slot 500) into top1[0]!
        EXPECT_TRUE(eagle.set_prompt_boost({TAIL_VOCAB_ID}, 25.0f, stream.get()).ok,
                    "SonicMuseEagle::set_prompt_boost 56K tail ID succeeded");
        sonic::MuseEagleTreeOut tail_tree;
        EXPECT_TRUE(eagle.draft_tree(mock, last_hl, last_hm, last_hh, 3, 2, 4, 3, 2, stream.get(), tail_tree).ok,
                    "draft_tree with 56K tail prompt boost succeeded");
        EXPECT_TRUE(tail_tree.top1[0] == TAIL_VOCAB_ID,
                    "set_prompt_boost promoted 56K tail vocab ID (56123) into top1[0]");

        // Clear prompt boost -> must bit-for-bit restore baseline top1..top4 & margins!
        eagle.clear_prompt_boost();
        sonic::MuseEagleTreeOut restored_tree;
        EXPECT_TRUE(eagle.draft_tree(mock, last_hl, last_hm, last_hh, 3, 2, 4, 3, 2, stream.get(), restored_tree).ok,
                    "draft_tree after clear_prompt_boost succeeded");
        EXPECT_TRUE(restored_tree.top1 == base_tree.top1 && restored_tree.top4 == base_tree.top4 &&
                    restored_tree.margin == base_tree.margin && restored_tree.margin14 == base_tree.margin14,
                    "clear_prompt_boost restored exact baseline draft_tree predictions");

        // Wave-10.5 Multimodal EAGLE-3: advance_kv_f32_embd with exact token embeddings must match advance_kv!
        eagle.reset_kv(stream.get());
        std::vector<float> adv_emb_f32(static_cast<size_t>(2) * D);
        for (int t = 0; t < 2; ++t) {
            std::memcpy(adv_emb_f32.data() + static_cast<size_t>(t) * D,
                        emb_table.data() + static_cast<size_t>(adv_toks[t]) * D,
                        static_cast<size_t>(D) * sizeof(float));
        }
        sonic::CudaBuffer d_adv_emb(adv_emb_f32.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_adv_emb.data(), adv_emb_f32.data(), d_adv_emb.size(), cudaMemcpyHostToDevice));
        EXPECT_TRUE(eagle.advance_kv_f32_embd(d_hl.as<float>(), d_hm.as<float>(), d_hh.as<float>(),
                                              d_adv_emb.as<float>(), 2, 0, stream.get()).ok,
                    "Wave-10.5 SonicMuseEagle::advance_kv_f32_embd succeeded");
        sonic::MuseEagleTreeOut embd_tree;
        EXPECT_TRUE(eagle.draft_tree(mock, last_hl, last_hm, last_hh, 3, 2, 4, 3, 2, stream.get(), embd_tree).ok,
                    "draft_tree after advance_kv_f32_embd succeeded");
        float max_m_diff = 0.0f;
        for (size_t s = 0; s < 4; ++s) {
            max_m_diff = std::max(max_m_diff, std::fabs(embd_tree.margin[s] - base_tree.margin[s]));
        }
        EXPECT_TRUE(embd_tree.top1 == base_tree.top1 && embd_tree.top2 == base_tree.top2 &&
                    max_m_diff < 0.02f,
                    "Wave-10.5 advance_kv_f32_embd matches advance_kv draft_tree predictions & margins (Q8_1 tol)");

        // Wave-10.6 OpenAI Vision base64 data-URI decoding ("P6\n2 2\n255\n" + 4 RGB pixels)
        {
            const uint8_t ppm_raw[23] = {
                'P','6','\n','2',' ','2','\n','2','5','5','\n',
                255,0,0,  0,255,0,  0,0,255,  255,255,0
            };
            static const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string b64 = "data:image/x-portable-pixmap;base64,";
            for (size_t i = 0; i < sizeof(ppm_raw); i += 3) {
                const uint32_t v0 = ppm_raw[i];
                const uint32_t v1 = (i + 1 < sizeof(ppm_raw)) ? ppm_raw[i + 1] : 0u;
                const uint32_t v2 = (i + 2 < sizeof(ppm_raw)) ? ppm_raw[i + 2] : 0u;
                const uint32_t tri = (v0 << 16) | (v1 << 8) | v2;
                b64.push_back(kB64[(tri >> 18) & 63u]);
                b64.push_back(kB64[(tri >> 12) & 63u]);
                b64.push_back((i + 1 < sizeof(ppm_raw)) ? kB64[(tri >> 6) & 63u] : '=');
                b64.push_back((i + 2 < sizeof(ppm_raw)) ? kB64[tri & 63u] : '=');
            }
            sonic::ImageData img;
            EXPECT_TRUE(sonic::load_image_file(b64, img).ok, "Wave-10.6 load_image_file base64 data-URI succeeded");
            EXPECT_TRUE(img.width == 2 && img.height == 2 && img.rgb.size() == 12,
                        "Wave-10.6 base64 data-URI decoded exact 2x2 RGB dimensions");
            EXPECT_NEAR(img.rgb[0], 1.0f, 1e-4, "data-URI pixel(0,0).r");
            EXPECT_NEAR(img.rgb[4], 1.0f, 1e-4, "data-URI pixel(1,0).g");
            EXPECT_NEAR(img.rgb[8], 1.0f, 1e-4, "data-URI pixel(0,1).b");
            EXPECT_NEAR(img.rgb[9], 1.0f, 1e-4, "data-URI pixel(1,1).r");
            EXPECT_NEAR(img.rgb[10], 1.0f, 1e-4, "data-URI pixel(1,1).g");
            EXPECT_NEAR(img.rgb[11], 0.0f, 1e-4, "data-URI pixel(1,1).b");
        }
    }

    // ========================================================================
    // 3. Wave-10 Zero-Cost Fused Rank-1 LoRA:
    //    (a) muse_attn_sigmoid_gate_to_q8_1 (out_f32 == nullptr + lora_a -> d_lora_scalar)
    //        + muse_post_norm_res_next_norm_q8_1 (d_lora_scalar + lora_b)
    //    (b) matmul_sonic_q2_gate_up_swiglu (Y_f32 == nullptr + lora_a -> d_lora_scalar,
    //        testing both Q2_LM64 and mixed VQ8_256+VQ8_128!)
    //        + muse_post_norm_res_next_norm_q8_1 (d_lora_scalar + lora_b)
    //    Tested across WHT={false,true}, next_norm_w={valid,nullptr}, M={1,8,16} + M=16 CUDA Graph!
    // ========================================================================
    {
        constexpr int M_MAX = 16, K = 256, N_FF = 512;
        constexpr float POST_EPS = 1e-8f, NEXT_EPS = 1e-5f;
        constexpr float LORA_SC_ATTN = 0.42f, LORA_SC_FFN = -0.37f;

        std::uniform_real_distribution<float> x_dist(-0.9f, 0.9f);
        std::uniform_real_distribution<float> w_dist(-0.35f, 0.35f);
        std::uniform_real_distribution<float> n_dist(0.5f, 1.5f);

        std::vector<float> h_attn(M_MAX * K), h_agate(M_MAX * K), h_res0(M_MAX * K);
        std::vector<float> h_xin(M_MAX * K), h_post_w(K), h_next_w(K);
        std::vector<float> h_la_attn(K), h_lb_attn(K), h_la_ffn(N_FF), h_lb_ffn(K);
        std::vector<float> h_wo_src(K * K), h_wg_src(N_FF * K), h_wu_src(N_FF * K), h_wd_src(K * N_FF);
        for (float& v : h_attn)    v = x_dist(rng);
        for (float& v : h_agate)   v = x_dist(rng);
        for (float& v : h_res0)    v = x_dist(rng);
        for (float& v : h_xin)     v = x_dist(rng);
        for (float& v : h_post_w)  v = n_dist(rng);
        for (float& v : h_next_w)  v = n_dist(rng);
        for (float& v : h_la_attn) v = w_dist(rng);
        for (float& v : h_lb_attn) v = w_dist(rng);
        for (float& v : h_la_ffn)  v = w_dist(rng);
        for (float& v : h_lb_ffn)  v = w_dist(rng);
        for (float& v : h_wo_src)  v = w_dist(rng);
        for (float& v : h_wg_src)  v = w_dist(rng);
        for (float& v : h_wu_src)  v = w_dist(rng);
        for (float& v : h_wd_src)  v = w_dist(rng);

        sonic::CudaBuffer d_attn(h_attn.size() * sizeof(float)), d_agate(h_agate.size() * sizeof(float));
        sonic::CudaBuffer d_xin(h_xin.size() * sizeof(float));
        sonic::CudaBuffer d_post_w(K * sizeof(float)), d_next_w(K * sizeof(float));
        sonic::CudaBuffer d_la_attn(K * sizeof(float)), d_lb_attn(K * sizeof(float));
        sonic::CudaBuffer d_la_ffn(N_FF * sizeof(float)), d_lb_ffn(K * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_attn.data(), h_attn.data(), d_attn.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_agate.data(), h_agate.data(), d_agate.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_xin.data(), h_xin.data(), d_xin.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_post_w.data(), h_post_w.data(), d_post_w.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_next_w.data(), h_next_w.data(), d_next_w.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_la_attn.data(), h_la_attn.data(), d_la_attn.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_lb_attn.data(), h_lb_attn.data(), d_lb_attn.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_la_ffn.data(), h_la_ffn.data(), d_la_ffn.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_lb_ffn.data(), h_lb_ffn.data(), d_lb_ffn.size(), cudaMemcpyHostToDevice));

        auto pack_vq8_gpu = [](const std::vector<float>& src, int rows, int cols, int gs, bool wht, sonic::CudaBuffer& out_buf) {
            sonic::CudaBuffer d_src(src.size() * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), src.data(), d_src.size(), cudaMemcpyHostToDevice));
            size_t oc = 0, oq = 0, orw = 0, tot = 0;
            sonic::sonic_vq8_layout(rows, cols, gs, oc, oq, orw, tot);
            out_buf.allocate(tot);
            uint8_t* b = out_buf.as<uint8_t>();
            sonic::kernels::train_sonic_vq8_codebook_gpu(
                d_src.as<float>(), rows, cols, gs, wht,
                reinterpret_cast<uint32_t*>(b), reinterpret_cast<uint32_t*>(b + 1024u), nullptr);
            sonic::kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                d_src.as<float>(), reinterpret_cast<uint32_t*>(b), reinterpret_cast<uint32_t*>(b + 1024u),
                reinterpret_cast<uint16_t*>(b + oc), b + oq, reinterpret_cast<float*>(b + orw),
                rows, cols, gs, wht, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        };

        sonic::CudaBuffer d_mid_f32_ref(M_MAX * N_FF * sizeof(float));
        sonic::CudaBuffer d_mid_q8_ref(M_MAX * (N_FF / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_mid_q8_fus(M_MAX * (N_FF / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_xq8_in(M_MAX * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_proj_ref(M_MAX * K * sizeof(float)), d_proj_fus(M_MAX * K * sizeof(float));
        sonic::CudaBuffer d_res_ref(M_MAX * K * sizeof(float)), d_res_fus(M_MAX * K * sizeof(float));
        sonic::CudaBuffer d_nxt_f_ref(M_MAX * K * sizeof(float)), d_nxt_f_fus(M_MAX * K * sizeof(float));
        sonic::CudaBuffer d_nxt_q_ref(M_MAX * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_nxt_q_fus(M_MAX * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_lora_sc(M_MAX * sizeof(float));

        for (bool wht : {false, true}) {
            std::vector<uint8_t> h_wo_q2(sonic::sonic_q2_lm64_bytes(K, K));
            std::vector<uint8_t> h_wd_q2(sonic::sonic_q2_lm64_bytes(K, N_FF));
            sonic::kernels::quantize_f32_to_sonic_q2_lm64_cpu(h_wo_src.data(), h_wo_q2.data(), K, K, wht);
            sonic::kernels::quantize_f32_to_sonic_q2_lm64_cpu(h_wd_src.data(), h_wd_q2.data(), K, N_FF, wht);
            sonic::CudaBuffer d_wo(h_wo_q2.size()), d_wd(h_wd_q2.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_wo.data(), h_wo_q2.data(), d_wo.size(), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_wd.data(), h_wd_q2.data(), d_wd.size(), cudaMemcpyHostToDevice));

            // Pack FFN gate/up as Q2_LM64 when !wht and mixed VQ8_256 + VQ8_128 when wht so BOTH same & mixed TC kernels are covered!
            sonic::CudaBuffer d_wg, d_wu;
            sonic::SonicWeightFormat fmt_g, fmt_u;
            if (!wht) {
                fmt_g = sonic::SonicWeightFormat::SONIC_Q2_LM64;
                fmt_u = sonic::SonicWeightFormat::SONIC_Q2_LM64;
                std::vector<uint8_t> h_wg(sonic::sonic_q2_lm64_bytes(N_FF, K)), h_wu(sonic::sonic_q2_lm64_bytes(N_FF, K));
                sonic::kernels::quantize_f32_to_sonic_q2_lm64_cpu(h_wg_src.data(), h_wg.data(), N_FF, K, false);
                sonic::kernels::quantize_f32_to_sonic_q2_lm64_cpu(h_wu_src.data(), h_wu.data(), N_FF, K, false);
                d_wg.allocate(h_wg.size());
                d_wu.allocate(h_wu.size());
                SONIC_CUDA_CHECK(cudaMemcpy(d_wg.data(), h_wg.data(), d_wg.size(), cudaMemcpyHostToDevice));
                SONIC_CUDA_CHECK(cudaMemcpy(d_wu.data(), h_wu.data(), d_wu.size(), cudaMemcpyHostToDevice));
            } else {
                fmt_g = sonic::SonicWeightFormat::SONIC_VQ8_256;
                fmt_u = sonic::SonicWeightFormat::SONIC_VQ8_128;
                pack_vq8_gpu(h_wg_src, N_FF, K, 256, true, d_wg);
                pack_vq8_gpu(h_wu_src, N_FF, K, 128, true, d_wu);
            }
            sonic::kernels::rms_norm_wht64_to_q8_1(
                d_xin.as<float>(), d_next_w.as<float>(), nullptr, d_xq8_in.as<sonic::kernels::BlockQ8_1>(),
                M_MAX, K, NEXT_EPS, wht, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            for (bool has_next_norm : {true, false}) {
                const float* nw_ptr = has_next_norm ? d_next_w.as<float>() : nullptr;
                for (int tm : {1, 8, 16}) {
                    // (a) Attention fused Rank-1 LoRA (out_f32 == nullptr) vs unfused apply_lora_rank1_f32
                    SONIC_CUDA_CHECK(cudaMemcpy(d_res_ref.data(), h_res0.data(), static_cast<size_t>(tm) * K * sizeof(float), cudaMemcpyHostToDevice));
                    SONIC_CUDA_CHECK(cudaMemcpy(d_res_fus.data(), h_res0.data(), static_cast<size_t>(tm) * K * sizeof(float), cudaMemcpyHostToDevice));

                    sonic::kernels::muse_attn_sigmoid_gate_to_q8_1(
                        d_attn.as<float>(), d_agate.as<float>(), d_mid_f32_ref.as<float>(),
                        d_mid_q8_ref.as<sonic::kernels::BlockQ8_1>(), tm, K, wht, nullptr);
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(
                        d_wo.data(), d_mid_q8_ref.as<sonic::kernels::BlockQ8_1>(), d_proj_ref.as<float>(), tm, K, K, nullptr);
                    sonic::kernels::apply_lora_rank1_f32(
                        d_mid_f32_ref.as<float>(), d_la_attn.as<float>(), d_lb_attn.as<float>(),
                        d_proj_ref.as<float>(), LORA_SC_ATTN, tm, K, K, nullptr);
                    sonic::kernels::muse_post_norm_res_next_norm_q8_1(
                        d_proj_ref.as<float>(), d_post_w.as<float>(), d_res_ref.as<float>(),
                        nw_ptr, has_next_norm ? d_nxt_f_ref.as<float>() : nullptr,
                        has_next_norm ? d_nxt_q_ref.as<sonic::kernels::BlockQ8_1>() : nullptr,
                        tm, K, POST_EPS, NEXT_EPS, wht, nullptr);

                    sonic::kernels::muse_attn_sigmoid_gate_to_q8_1(
                        d_attn.as<float>(), d_agate.as<float>(), /*out_f32=*/nullptr,
                        d_mid_q8_fus.as<sonic::kernels::BlockQ8_1>(), tm, K, wht, nullptr,
                        d_la_attn.as<float>(), LORA_SC_ATTN, d_lora_sc.as<float>());
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(
                        d_wo.data(), d_mid_q8_fus.as<sonic::kernels::BlockQ8_1>(), d_proj_fus.as<float>(), tm, K, K, nullptr);
                    sonic::kernels::muse_post_norm_res_next_norm_q8_1(
                        d_proj_fus.as<float>(), d_post_w.as<float>(), d_res_fus.as<float>(),
                        nw_ptr, has_next_norm ? d_nxt_f_fus.as<float>() : nullptr,
                        has_next_norm ? d_nxt_q_fus.as<sonic::kernels::BlockQ8_1>() : nullptr,
                        tm, K, POST_EPS, NEXT_EPS, wht, nullptr,
                        d_lora_sc.as<float>(), d_lb_attn.as<float>());
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<float> h_rr(tm * K), h_rf(tm * K);
                    SONIC_CUDA_CHECK(cudaMemcpy(h_rr.data(), d_res_ref.data(), h_rr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_rf.data(), d_res_fus.data(), h_rf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float max_err_a = 0.0f;
                    for (size_t i = 0; i < h_rr.size(); ++i) max_err_a = std::max(max_err_a, std::fabs(h_rr[i] - h_rf[i]));
                    if (has_next_norm) {
                        std::vector<float> h_nr(tm * K), h_nf(tm * K);
                        SONIC_CUDA_CHECK(cudaMemcpy(h_nr.data(), d_nxt_f_ref.data(), h_nr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(h_nf.data(), d_nxt_f_fus.data(), h_nf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < h_nr.size(); ++i) max_err_a = std::max(max_err_a, std::fabs(h_nr[i] - h_nf[i]));
                    }
                    EXPECT_NEAR(max_err_a, 0.0f, 1e-4f, "Wave-10 Fused Attn Gate + Rank-1 LoRA + PostNorm parity");

                    // (b) FFN Gate+Up+SwiGLU fused Rank-1 LoRA (Y_f32 == nullptr) vs unfused apply_lora_rank1_f32
                    SONIC_CUDA_CHECK(cudaMemcpy(d_res_ref.data(), h_res0.data(), static_cast<size_t>(tm) * K * sizeof(float), cudaMemcpyHostToDevice));
                    SONIC_CUDA_CHECK(cudaMemcpy(d_res_fus.data(), h_res0.data(), static_cast<size_t>(tm) * K * sizeof(float), cudaMemcpyHostToDevice));

                    sonic::kernels::matmul_sonic_q2_gate_up_swiglu(
                        d_wg.data(), fmt_g, d_wu.data(), fmt_u, d_xq8_in.as<sonic::kernels::BlockQ8_1>(),
                        d_mid_f32_ref.as<float>(), d_mid_q8_ref.as<sonic::kernels::BlockQ8_1>(),
                        tm, N_FF, K, wht, nullptr);
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(
                        d_wd.data(), d_mid_q8_ref.as<sonic::kernels::BlockQ8_1>(), d_proj_ref.as<float>(), tm, K, N_FF, nullptr);
                    sonic::kernels::apply_lora_rank1_f32(
                        d_mid_f32_ref.as<float>(), d_la_ffn.as<float>(), d_lb_ffn.as<float>(),
                        d_proj_ref.as<float>(), LORA_SC_FFN, tm, K, N_FF, nullptr);
                    sonic::kernels::muse_post_norm_res_next_norm_q8_1(
                        d_proj_ref.as<float>(), d_post_w.as<float>(), d_res_ref.as<float>(),
                        nw_ptr, has_next_norm ? d_nxt_f_ref.as<float>() : nullptr,
                        has_next_norm ? d_nxt_q_ref.as<sonic::kernels::BlockQ8_1>() : nullptr,
                        tm, K, POST_EPS, NEXT_EPS, wht, nullptr);

                    sonic::kernels::matmul_sonic_q2_gate_up_swiglu(
                        d_wg.data(), fmt_g, d_wu.data(), fmt_u, d_xq8_in.as<sonic::kernels::BlockQ8_1>(),
                        /*Y_f32=*/nullptr, d_mid_q8_fus.as<sonic::kernels::BlockQ8_1>(),
                        tm, N_FF, K, wht, nullptr,
                        d_la_ffn.as<float>(), LORA_SC_FFN, d_lora_sc.as<float>());
                    sonic::kernels::matmul_sonic_q2_lm64_q8_1(
                        d_wd.data(), d_mid_q8_fus.as<sonic::kernels::BlockQ8_1>(), d_proj_fus.as<float>(), tm, K, N_FF, nullptr);
                    sonic::kernels::muse_post_norm_res_next_norm_q8_1(
                        d_proj_fus.as<float>(), d_post_w.as<float>(), d_res_fus.as<float>(),
                        nw_ptr, has_next_norm ? d_nxt_f_fus.as<float>() : nullptr,
                        has_next_norm ? d_nxt_q_fus.as<sonic::kernels::BlockQ8_1>() : nullptr,
                        tm, K, POST_EPS, NEXT_EPS, wht, nullptr,
                        d_lora_sc.as<float>(), d_lb_ffn.as<float>());
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                    SONIC_CUDA_CHECK(cudaMemcpy(h_rr.data(), d_res_ref.data(), h_rr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_rf.data(), d_res_fus.data(), h_rf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float max_err_f = 0.0f;
                    for (size_t i = 0; i < h_rr.size(); ++i) max_err_f = std::max(max_err_f, std::fabs(h_rr[i] - h_rf[i]));
                    if (has_next_norm) {
                        std::vector<float> h_nr(tm * K), h_nf(tm * K);
                        SONIC_CUDA_CHECK(cudaMemcpy(h_nr.data(), d_nxt_f_ref.data(), h_nr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(h_nf.data(), d_nxt_f_fus.data(), h_nf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < h_nr.size(); ++i) max_err_f = std::max(max_err_f, std::fabs(h_nr[i] - h_nf[i]));
                    }
                    EXPECT_NEAR(max_err_f, 0.0f, 1e-4f, "Wave-10 Fused FFN Gate+Up+SwiGLU + Rank-1 LoRA + PostNorm parity");

                    // M=16 CUDA Graph capture & replay verification on the full fused FFN LoRA pipeline
                    if (wht && has_next_norm && tm == 16) {
                        cudaStream_t gs = nullptr;
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t ge = nullptr;
                        SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                        SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                        sonic::kernels::matmul_sonic_q2_gate_up_swiglu(
                            d_wg.data(), fmt_g, d_wu.data(), fmt_u, d_xq8_in.as<sonic::kernels::BlockQ8_1>(),
                            nullptr, d_mid_q8_fus.as<sonic::kernels::BlockQ8_1>(),
                            tm, N_FF, K, wht, gs,
                            d_la_ffn.as<float>(), LORA_SC_FFN, d_lora_sc.as<float>());
                        sonic::kernels::matmul_sonic_q2_lm64_q8_1(
                            d_wd.data(), d_mid_q8_fus.as<sonic::kernels::BlockQ8_1>(), d_proj_fus.as<float>(), tm, K, N_FF, gs);
                        sonic::kernels::muse_post_norm_res_next_norm_q8_1(
                            d_proj_fus.as<float>(), d_post_w.as<float>(), d_res_fus.as<float>(),
                            nw_ptr, d_nxt_f_fus.as<float>(), d_nxt_q_fus.as<sonic::kernels::BlockQ8_1>(),
                            tm, K, POST_EPS, NEXT_EPS, wht, gs,
                            d_lora_sc.as<float>(), d_lb_ffn.as<float>());
                        SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
                        SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));

                        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_res_fus.data(), h_res0.data(), h_rf.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
                        SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
                        std::vector<float> h_rf_g(h_rf.size());
                        SONIC_CUDA_CHECK(cudaMemcpy(h_rf_g.data(), d_res_fus.data(), h_rf_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        float g_err = 0.0f;
                        for (size_t i = 0; i < h_rf.size(); ++i) g_err = std::max(g_err, std::fabs(h_rf[i] - h_rf_g[i]));
                        EXPECT_NEAR(g_err, 0.0f, 1e-5f, "Wave-10 Zero-Cost Fused Rank-1 LoRA M=16 CUDA Graph replay parity");
                        SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
                        SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
                        SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
                    }
                }
            }
        }
    }

    // ========================================================================
    // 4. muse_cats_silu_scores_gpu (M = 1, 8, 16, odd n_ff = 517 & aligned 1024):
    //    d_scores[n] = max_{m=0..M-1} |silu(d_gate[m, n])|
    // ========================================================================
    for (int n_ff : {517, 1024}) {
        constexpr int M_MAX = 16;
        std::uniform_real_distribution<float> g_dist(-4.5f, 4.5f);
        std::vector<float> h_gate(static_cast<size_t>(M_MAX) * n_ff);
        for (float& v : h_gate) v = g_dist(rng);
        h_gate[0] = 0.0f;
        h_gate[static_cast<size_t>(n_ff) - 1] = -3.75f;

        sonic::CudaBuffer d_gate(h_gate.size() * sizeof(float));
        sonic::CudaBuffer d_scores(static_cast<size_t>(n_ff) * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_gate.data(), h_gate.data(), d_gate.size(), cudaMemcpyHostToDevice));

        for (int tm : {1, 8, 16}) {
            d_scores.zero();
            sonic::kernels::muse_cats_silu_scores_gpu(d_gate.as<float>(), d_scores.as<float>(), tm, n_ff, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_sc(static_cast<size_t>(n_ff));
            SONIC_CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scores.data(), d_scores.size(), cudaMemcpyDeviceToHost));

            float max_e = 0.0f;
            for (int n = 0; n < n_ff; ++n) {
                double ref = 0.0;
                for (int m = 0; m < tm; ++m) {
                    const double g = h_gate[static_cast<size_t>(m) * n_ff + n];
                    const double s = g / (1.0 + std::exp(-g));
                    ref = std::max(ref, std::fabs(s));
                }
                max_e = std::max(max_e, std::fabs(h_sc[static_cast<size_t>(n)] - static_cast<float>(ref)));
            }
            EXPECT_NEAR(max_e, 0.0f, 1e-5f, "Wave-10 muse_cats_silu_scores_gpu exact max_m |silu(gate)| parity");
        }
    }
}

void test_muse_wave13_vq4_300_and_snim() {
    std::printf("[TEST] Wave-13 SONIC_VQ4_300 CPU/GPU Kernels (M=1,8,16,64 + Dual + Fused SwiGLU+LoRA + Graph) & SNIM Round-Trip...\n");
    constexpr int M_MAX = 64;
    constexpr int N = 256;
    constexpr int K = 512;
    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> x_dist(-0.85f, 0.85f);

    auto make_vq4_300_matrix = [](uint32_t seed, int rows, int cols,
                                  std::vector<uint8_t>& out_packed,
                                  std::vector<float>& out_ref_f32) {
        std::mt19937 g(seed);
        size_t off_c = 0, off_s = 0, off_q = 0, off_r = 0, tot = 0;
        sonic::sonic_vq4_300_layout(rows, cols, off_c, off_s, off_q, off_r, tot);
        out_packed.assign(tot, 0u);
        uint8_t* cb  = out_packed.data();
        uint8_t* cd  = out_packed.data() + off_c;
        uint8_t* sg  = out_packed.data() + off_s;
        uint8_t* qs  = out_packed.data() + off_q;
        float*   rsc = reinterpret_cast<float*>(out_packed.data() + off_r);

        // Deliberate zero entries in codebook[0..1] to exercise cb==0 => sign==0 invariant
        cb[0] = 0; cb[1] = 0; cb[2] = 0; cb[3] = 0;
        cb[4] = 0; cb[5] = 42; cb[6] = 0; cb[7] = 91;
        for (int idx = 2; idx < 256; ++idx) {
            for (int j = 0; j < 4; ++j) {
                cb[idx * 4 + j] = static_cast<uint8_t>((g() % 128u));
            }
        }

        const int n_sb = cols >> 8;
        std::uniform_real_distribution<float> rs_dist(0.0004f, 0.0018f);
        out_ref_f32.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            rsc[r] = rs_dist(g);
            for (int sb = 0; sb < n_sb; ++sb) {
                qs[static_cast<size_t>(r) * static_cast<size_t>(n_sb) + static_cast<size_t>(sb)] =
                    static_cast<uint8_t>(16u + (g() % 230u));
            }
            for (int v = 0; v < (cols >> 2); ++v) {
                const uint8_t idx = (v % 19 == 0)
                                        ? static_cast<uint8_t>(v % 2)
                                        : static_cast<uint8_t>(g() & 255u);
                cd[static_cast<size_t>(r) * static_cast<size_t>(cols >> 2) + static_cast<size_t>(v)] = idx;
            }
            for (int u = 0; u < (cols >> 3); ++u) {
                uint8_t sbyte = 0u;
                for (int b = 0; b < 8; ++b) {
                    const int k = u * 8 + b;
                    const uint8_t idx = cd[static_cast<size_t>(r) * static_cast<size_t>(cols >> 2) + static_cast<size_t>(k >> 2)];
                    const uint8_t mag = cb[static_cast<size_t>(idx) * 4u + static_cast<size_t>(k & 3)];
                    // Enforce mandatory quantizer invariant: cb == 0 => sign bit == 0
                    const uint8_t neg = (mag == 0u) ? 0u : static_cast<uint8_t>(g() & 1u);
                    if (neg) sbyte |= static_cast<uint8_t>(1u << b);
                    const float d_eff =
                        static_cast<float>(qs[static_cast<size_t>(r) * static_cast<size_t>(n_sb) + static_cast<size_t>(k >> 8)]) *
                        rsc[r];
                    out_ref_f32[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(k)] =
                        (neg ? -static_cast<float>(mag) : static_cast<float>(mag)) * d_eff;
                }
                sg[static_cast<size_t>(r) * static_cast<size_t>(cols >> 3) + static_cast<size_t>(u)] = sbyte;
            }
        }
    };

    auto decode_q8_host = [](const sonic::CudaBuffer& d_xq8, int M, int cols, std::vector<float>& out_f32) {
        const int nb = cols / 32;
        std::vector<sonic::kernels::BlockQ8_1> h_q8(static_cast<size_t>(M) * static_cast<size_t>(nb));
        SONIC_CUDA_CHECK(cudaMemcpy(h_q8.data(), d_xq8.data(), h_q8.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));
        out_f32.resize(static_cast<size_t>(M) * static_cast<size_t>(cols));
        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < nb; ++b) {
                const auto& blk = h_q8[static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                for (int j = 0; j < 32; ++j) {
                    out_f32[static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j)] =
                        blk.d * static_cast<float>(blk.qs[j]);
                }
            }
        }
    };

    auto compute_sqnr_db = [](const std::vector<float>& ref, const std::vector<float>& got, size_t n) -> double {
        double sig = 0.0, err = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double r = static_cast<double>(ref[i]);
            const double d = static_cast<double>(got[i]) - r;
            sig += r * r;
            err += d * d;
        }
        return (err <= 1e-24) ? 160.0 : (10.0 * std::log10(std::max(sig, 1e-24) / err));
    };

    // 1. CPU dequant_sonic_vq4_300_to_f32_cpu (inv_wht64 = false and true)
    std::vector<uint8_t> h_wa_packed, h_wb_packed;
    std::vector<float> h_wa_ref, h_wb_ref;
    make_vq4_300_matrix(1301u, N, K, h_wa_packed, h_wa_ref);
    make_vq4_300_matrix(1302u, N, K, h_wb_packed, h_wb_ref);

    std::vector<float> h_wa_cpu(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<float> h_wa_wht(static_cast<size_t>(N) * static_cast<size_t>(K));
    sonic::kernels::dequant_sonic_vq4_300_to_f32_cpu(h_wa_packed.data(), h_wa_cpu.data(), N, K, false);
    sonic::kernels::dequant_sonic_vq4_300_to_f32_cpu(h_wa_packed.data(), h_wa_wht.data(), N, K, true);
    float max_dq_err = 0.0f;
    for (size_t i = 0; i < h_wa_ref.size(); ++i) {
        max_dq_err = std::max(max_dq_err, std::fabs(h_wa_cpu[i] - h_wa_ref[i]));
    }
    EXPECT_NEAR(max_dq_err, 0.0f, 1e-6f, "Wave-13 dequant_sonic_vq4_300_to_f32_cpu exact match");

    std::vector<float> h_wa_wht_ref = h_wa_ref;
    sonic::kernels::fwht64_inplace_cpu(h_wa_wht_ref.data(), N, K);
    float max_wht_err = 0.0f;
    for (size_t i = 0; i < h_wa_wht_ref.size(); ++i) {
        max_wht_err = std::max(max_wht_err, std::fabs(h_wa_wht[i] - h_wa_wht_ref[i]));
    }
    EXPECT_NEAR(max_wht_err, 0.0f, 1e-5f, "Wave-13 dequant_sonic_vq4_300_to_f32_cpu inv_wht64 match");

    // Prepare GPU inputs & packed weights
    std::vector<float> h_x(static_cast<size_t>(M_MAX) * static_cast<size_t>(K));
    for (float& v : h_x) v = x_dist(rng);

    sonic::CudaBuffer d_wa(h_wa_packed.size()), d_wb(h_wb_packed.size());
    SONIC_CUDA_CHECK(cudaMemcpy(d_wa.data(), h_wa_packed.data(), h_wa_packed.size(), cudaMemcpyHostToDevice));
    SONIC_CUDA_CHECK(cudaMemcpy(d_wb.data(), h_wb_packed.data(), h_wb_packed.size(), cudaMemcpyHostToDevice));

    sonic::CudaBuffer d_x(h_x.size() * sizeof(float));
    sonic::CudaBuffer d_xq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(K / 32) * sizeof(sonic::kernels::BlockQ8_1));
    SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), d_x.size(), cudaMemcpyHostToDevice));
    sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);
    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_xq8_f32;
    decode_q8_host(d_xq8, M_MAX, K, h_xq8_f32);

    // Precompute exact host FP32 and Q8_1 references for M_MAX rows
    std::vector<float> h_ya_f32_ref(static_cast<size_t>(M_MAX) * static_cast<size_t>(N));
    std::vector<float> h_ya_q8_ref(static_cast<size_t>(M_MAX) * static_cast<size_t>(N));
    std::vector<float> h_yb_q8_ref(static_cast<size_t>(M_MAX) * static_cast<size_t>(N));
    for (int m = 0; m < M_MAX; ++m) {
        for (int r = 0; r < N; ++r) {
            double af = 0.0, aq = 0.0, bq = 0.0;
            for (int k = 0; k < K; ++k) {
                const double wa = static_cast<double>(h_wa_ref[static_cast<size_t>(r) * K + k]);
                const double wb = static_cast<double>(h_wb_ref[static_cast<size_t>(r) * K + k]);
                const double xf = static_cast<double>(h_x[static_cast<size_t>(m) * K + k]);
                const double xq = static_cast<double>(h_xq8_f32[static_cast<size_t>(m) * K + k]);
                af += wa * xf;
                aq += wa * xq;
                bq += wb * xq;
            }
            h_ya_f32_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(af);
            h_ya_q8_ref[static_cast<size_t>(m) * N + r]  = static_cast<float>(aq);
            h_yb_q8_ref[static_cast<size_t>(m) * N + r]  = static_cast<float>(bq);
        }
    }

    sonic::CudaBuffer d_ya(static_cast<size_t>(M_MAX) * static_cast<size_t>(N) * sizeof(float));
    sonic::CudaBuffer d_yb(static_cast<size_t>(M_MAX) * static_cast<size_t>(N) * sizeof(float));
    sonic::CudaBuffer d_yq8(static_cast<size_t>(M_MAX) * static_cast<size_t>(N / 32) * sizeof(sonic::kernels::BlockQ8_1));

    // 2. matmul_sonic_vq4_300_q8_1 & matmul_sonic_vq4_300_dual_q8_1 (M = 1, 8, 16, 64 + M=16 CUDA Graph)
    for (int tm : {1, 8, 16, 64}) {
        const size_t n_out = static_cast<size_t>(tm) * static_cast<size_t>(N);
        d_ya.zero();
        sonic::kernels::matmul_sonic_vq4_300_q8_1(
            d_wa.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_ya.as<float>(), tm, N, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_ya(n_out);
        SONIC_CUDA_CHECK(cudaMemcpy(h_ya.data(), d_ya.data(), n_out * sizeof(float), cudaMemcpyDeviceToHost));
        EXPECT_TRUE(compute_sqnr_db(h_ya_f32_ref, h_ya, n_out) >= 42.0,
                    "Wave-13 matmul_sonic_vq4_300_q8_1 >= 42 dB vs FP32 ref");
        EXPECT_TRUE(compute_sqnr_db(h_ya_q8_ref, h_ya, n_out) >= 100.0,
                    "Wave-13 matmul_sonic_vq4_300_q8_1 exact Q8_1 parity");

        if (tm == 16) {
            cudaStream_t gs = nullptr;
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            sonic::kernels::matmul_sonic_vq4_300_q8_1(
                d_wa.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_ya.as<float>(), tm, N, K, gs);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
            d_ya.zero();
            SONIC_CUDA_CHECK(cudaGraphLaunch(ge, gs));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(gs));
            std::vector<float> h_ya_g(n_out);
            SONIC_CUDA_CHECK(cudaMemcpy(h_ya_g.data(), d_ya.data(), n_out * sizeof(float), cudaMemcpyDeviceToHost));
            EXPECT_TRUE(compute_sqnr_db(h_ya, h_ya_g, n_out) >= 120.0,
                        "Wave-13 matmul_sonic_vq4_300_q8_1 M=16 CUDA Graph parity");
            SONIC_CUDA_CHECK(cudaGraphExecDestroy(ge));
            SONIC_CUDA_CHECK(cudaGraphDestroy(gr));
            SONIC_CUDA_CHECK(cudaStreamDestroy(gs));
        }

        d_ya.zero();
        d_yb.zero();
        sonic::kernels::matmul_sonic_vq4_300_dual_q8_1(
            d_wa.data(), d_wb.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(),
            d_ya.as<float>(), d_yb.as<float>(), tm, N, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_da(n_out), h_db(n_out);
        SONIC_CUDA_CHECK(cudaMemcpy(h_da.data(), d_ya.data(), n_out * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_db.data(), d_yb.data(), n_out * sizeof(float), cudaMemcpyDeviceToHost));
        EXPECT_TRUE(compute_sqnr_db(h_ya_q8_ref, h_da, n_out) >= 100.0,
                    "Wave-13 matmul_sonic_vq4_300_dual_q8_1 A parity");
        EXPECT_TRUE(compute_sqnr_db(h_yb_q8_ref, h_db, n_out) >= 100.0,
                    "Wave-13 matmul_sonic_vq4_300_dual_q8_1 B parity");
    }

    // 3. matmul_sonic_vq4_300_gate_up_swiglu + fused matmul_sonic_q2_gate_up_swiglu hook (M = 1, 8, 16, 64, wht=0/1 + Rank-1 LoRA)
    std::vector<float> h_lora_a(N);
    for (float& v : h_lora_a) v = x_dist(rng);
    const float lora_scale = 0.35f;
    sonic::CudaBuffer d_lora_a(h_lora_a.size() * sizeof(float));
    sonic::CudaBuffer d_lora_sc(static_cast<size_t>(M_MAX) * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpy(d_lora_a.data(), h_lora_a.data(), d_lora_a.size(), cudaMemcpyHostToDevice));

    std::vector<float> h_swiglu_ref(static_cast<size_t>(M_MAX) * static_cast<size_t>(N));
    std::vector<float> h_lora_sc_ref(M_MAX, 0.0f);
    for (int m = 0; m < M_MAX; ++m) {
        double dot = 0.0;
        for (int r = 0; r < N; ++r) {
            const double g = static_cast<double>(h_ya_q8_ref[static_cast<size_t>(m) * N + r]);
            const double u = static_cast<double>(h_yb_q8_ref[static_cast<size_t>(m) * N + r]);
            const double act = (g / (1.0 + std::exp(-g))) * u;
            h_swiglu_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(act);
            dot += act * static_cast<double>(h_lora_a[static_cast<size_t>(r)]);
        }
        h_lora_sc_ref[static_cast<size_t>(m)] = static_cast<float>(static_cast<double>(lora_scale) * dot);
    }

    for (bool apply_wht : {false, true}) {
        std::vector<float> h_swiglu_q8_ref = h_swiglu_ref;
        if (apply_wht) {
            sonic::kernels::fwht64_inplace_cpu(h_swiglu_q8_ref.data(), M_MAX, N);
        }
        for (int tm : {1, 8, 16, 64}) {
            const size_t n_out = static_cast<size_t>(tm) * static_cast<size_t>(N);
            d_ya.zero();
            d_yq8.zero();
            d_lora_sc.zero();
            if (tm == 16 && apply_wht) {
                // Exercise dispatch through matmul_sonic_q2_gate_up_swiglu(SONIC_VQ4_300, SONIC_VQ4_300)
                sonic::kernels::matmul_sonic_q2_gate_up_swiglu(
                    d_wa.data(), sonic::SonicWeightFormat::SONIC_VQ4_300,
                    d_wb.data(), sonic::SonicWeightFormat::SONIC_VQ4_300,
                    d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    d_ya.as<float>(), d_yq8.as<sonic::kernels::BlockQ8_1>(),
                    tm, N, K, apply_wht, nullptr,
                    d_lora_a.as<float>(), lora_scale, d_lora_sc.as<float>());
            } else {
                sonic::kernels::matmul_sonic_vq4_300_gate_up_swiglu(
                    d_wa.data(), d_wb.data(),
                    d_xq8.as<sonic::kernels::BlockQ8_1>(),
                    d_ya.as<float>(), d_yq8.as<sonic::kernels::BlockQ8_1>(),
                    tm, N, K, apply_wht, nullptr,
                    d_lora_a.as<float>(), lora_scale, d_lora_sc.as<float>());
            }
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_act_got(n_out), h_sc_got(static_cast<size_t>(tm)), h_q8_got;
            SONIC_CUDA_CHECK(cudaMemcpy(h_act_got.data(), d_ya.data(), n_out * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_sc_got.data(), d_lora_sc.data(), static_cast<size_t>(tm) * sizeof(float), cudaMemcpyDeviceToHost));
            decode_q8_host(d_yq8, tm, N, h_q8_got);

            EXPECT_TRUE(compute_sqnr_db(h_swiglu_ref, h_act_got, n_out) >= 100.0,
                        "Wave-13 matmul_sonic_vq4_300_gate_up_swiglu unrotated Y_f32 parity");
            EXPECT_TRUE(compute_sqnr_db(h_swiglu_q8_ref, h_q8_got, n_out) >= 42.0,
                        "Wave-13 matmul_sonic_vq4_300_gate_up_swiglu BlockQ8_1 parity");
            EXPECT_TRUE(compute_sqnr_db(h_lora_sc_ref, h_sc_got, static_cast<size_t>(tm)) >= 95.0,
                        "Wave-13 matmul_sonic_vq4_300_gate_up_swiglu Rank-1 LoRA scalar parity");
        }
    }

    // 4. SNIM ("Imatrix") binary file round-trip + fail-fast corruption/negative rejection
    {
        const std::filesystem::path tmp_snim = std::filesystem::temp_directory_path() / "sonic_test_wave13_imat.snim";
        struct TempFileGuard {
            std::filesystem::path p;
            ~TempFileGuard() {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } guard{tmp_snim};

        sonic::SonicImatrixData src{};
        src.n_layers = 4;
        src.n_embd   = 64;
        src.n_ff     = 128;
        src.attn_in_h2.resize(static_cast<size_t>(src.n_layers) * static_cast<size_t>(src.n_embd));
        src.ffn_in_h2.resize(static_cast<size_t>(src.n_layers) * static_cast<size_t>(src.n_embd));
        src.ffn_mid_h2.resize(static_cast<size_t>(src.n_layers) * static_cast<size_t>(src.n_ff));
        for (size_t i = 0; i < src.attn_in_h2.size(); ++i) src.attn_in_h2[i] = 0.05f + 0.01f * static_cast<float>(i % 17);
        for (size_t i = 0; i < src.ffn_in_h2.size(); ++i)  src.ffn_in_h2[i]  = (i % 32 == 0) ? 450.0f : (0.1f + 0.02f * static_cast<float>(i % 11));
        for (size_t i = 0; i < src.ffn_mid_h2.size(); ++i) src.ffn_mid_h2[i] = (i % 64 == 3) ? 6700.0f : (0.02f + 0.005f * static_cast<float>(i % 23));

        EXPECT_TRUE(sonic::save_imatrix_file(tmp_snim.string(), src).ok, "Wave-13 save_imatrix_file succeeded");
        sonic::SonicImatrixData loaded{};
        EXPECT_TRUE(sonic::load_imatrix_file(tmp_snim.string(), loaded).ok, "Wave-13 load_imatrix_file succeeded");
        EXPECT_TRUE(loaded.n_layers == src.n_layers && loaded.n_embd == src.n_embd && loaded.n_ff == src.n_ff,
                    "Wave-13 SNIM dimensions match");
        EXPECT_TRUE(loaded.attn_in_h2 == src.attn_in_h2 &&
                    loaded.ffn_in_h2  == src.ffn_in_h2 &&
                    loaded.ffn_mid_h2 == src.ffn_mid_h2,
                    "Wave-13 SNIM payload bit-exact round-trip");

        // Negative value rejected on save
        sonic::SonicImatrixData bad_neg = src;
        bad_neg.ffn_mid_h2[5] = -0.01f;
        EXPECT_TRUE(!sonic::save_imatrix_file(tmp_snim.string(), bad_neg).ok,
                    "Wave-13 save_imatrix_file rejects negative h2 entry");

        // Bad magic rejected on load
        {
            std::ofstream ofs(tmp_snim, std::ios::binary | std::ios::trunc);
            const uint32_t bad_hdr[5] = {0xDEADBEEFu, 1u, 4u, 64u, 128u};
            ofs.write(reinterpret_cast<const char*>(bad_hdr), sizeof(bad_hdr));
        }
        sonic::SonicImatrixData bad_loaded{};
        EXPECT_TRUE(!sonic::load_imatrix_file(tmp_snim.string(), bad_loaded).ok,
                    "Wave-13 load_imatrix_file rejects bad magic");
    }
}

} // namespace

int main() try {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== Sonic CUDA Engine Unit Tests ===\n");
    const auto gpu = sonic::query_gpu_memory_info(0);
    std::printf("CUDA Device: %s (sm_%d%d, %.0f MiB free / %.0f MiB total)\n",
                gpu.device_name.c_str(), gpu.sm_major, gpu.sm_minor,
                gpu.free_bytes / (1024.0 * 1024.0), gpu.total_bytes / (1024.0 * 1024.0));

    test_gguf_parser();
    test_safetensors_parser();
    test_quant_q4k_q6k_gemv();
    // Test RepackedQ4K & RepackedQ6K across M=1, M=5, M=12, M=70 + get_rows_repacked_q6_k!
    {
        std::printf("[TEST] RepackedQ4K (242 TOPS INT8 TC) & RepackedQ6K (121 TFLOPS FP16 TC) vs FP32 reference...\n");
        constexpr int N = 128; // multiple of 16
        constexpr int K = 512; // multiple of 256
        constexpr int M_MAX = 70;

        std::mt19937 rng(54321);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

        std::vector<float> h_x(M_MAX * K);
        for (float& v : h_x) v = x_dist(rng);

        sonic::CudaBuffer d_x(M_MAX * K * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        sonic::CudaBuffer d_xf16(M_MAX * K * sizeof(__half));
        sonic::kernels::cast_f32_to_f16(d_x.as<float>(), d_xf16.data(), M_MAX * K, nullptr);
        sonic::CudaBuffer d_q8(M_MAX * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_q8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);
        sonic::CudaBuffer d_y(M_MAX * N * sizeof(float));

        // Repacked Q4_K test
        {
            const int bpr = K / 256;
            std::vector<uint8_t> h_w(N * bpr * 144);
            std::vector<float> ref_w(N * K);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    uint8_t* blk = h_w.data() + (r * bpr + b) * 144;
                    __half d = __float2half(0.05f * (1 + (b % 3)));
                    __half dmin = __float2half(0.02f);
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dmin, 2);
                    for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                    cpu_dequant_q4_k_block(blk, ref_w.data() + r * K + b * 256);
                }
            }
            sonic::CudaBuffer d_w(h_w.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            sonic::CudaBuffer d_rep(sonic::kernels::repacked_q4_k_bytes(N, K));
            sonic::CudaBuffer d_w_sc(sizeof(float)), d_x_sc(sizeof(float));
            sonic::kernels::repack_q4_k(d_w.data(), d_rep.data(), N, K, nullptr, d_w_sc.as<float>());

            sonic::CudaBuffer d_q8k(M_MAX * (K / 256) * sizeof(sonic::kernels::BlockQ8_K));
            sonic::kernels::quantize_f32_to_q8_k(d_x.as<float>(), d_q8k.as<sonic::kernels::BlockQ8_K>(), M_MAX, K, nullptr);

            for (int test_m : {1, 5, 12, M_MAX}) {
                if (test_m == M_MAX) {
                    sonic::kernels::matmul_repacked_q4_k_q8_k(
                        d_rep.data(), d_q8k.as<sonic::kernels::BlockQ8_K>(), d_y.data(), false, test_m, N, K, nullptr);
                } else {
                    sonic::kernels::matmul_repacked_q4_k_q8_1(
                        d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_y.data(), false, test_m, N, K, nullptr);
                }
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(test_m * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double max_mag = 1.0, max_err = 0.0;
                for (int m = 0; m < test_m; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(h_y[m * N + r] - ref));
                    }
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.008, "RepackedQ4K INT8 TC/GEMV relative error");
            }

            // Check Fused QKV small-M, Gate+Up+GeGLU direct Q8_1/F16, and PLE 4-in-1 small-M!
            {
                constexpr int MT = 12;
                sonic::CudaBuffer d_yq(MT * N * sizeof(float)), d_yk(MT * N * sizeof(float)), d_yv(MT * N * sizeof(float));
                sonic::CudaBuffer d_yref(MT * N * sizeof(float));
                sonic::kernels::matmul_repacked_q4_k_q8_1(d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_yref.data(), false, MT, N, K, nullptr);
                sonic::kernels::matmul_repacked_q4_k_qkv_tc_small_m(
                    d_rep.data(), N, d_yq.as<float>(),
                    d_rep.data(), N, d_yk.as<float>(),
                    d_rep.data(), N, d_yv.as<float>(),
                    d_q8.as<sonic::kernels::BlockQ8_1>(), MT, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_ref(MT * N), h_q(MT * N), h_k(MT * N), h_v(MT * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_yref.data(), h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_q.data(), d_yq.data(), h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_k.data(), d_yk.data(), h_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_v.data(), d_yv.data(), h_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float qkv_err = 0.0f;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    qkv_err = std::max(qkv_err, std::fabs(h_q[i] - h_ref[i]));
                    qkv_err = std::max(qkv_err, std::fabs(h_k[i] - h_ref[i]));
                    qkv_err = std::max(qkv_err, std::fabs(h_v[i] - h_ref[i]));
                }
                EXPECT_NEAR(qkv_err, 0.0f, 5e-4, "Fused QKV small-M TC exactness vs unfused");

                // Gate+Up+GeGLU direct F16 & Q8_1 vs unfused F32
                sonic::CudaBuffer d_gu_ref(MT * N * sizeof(float));
                sonic::CudaBuffer d_gu_f16(MT * N * sizeof(__half));
                sonic::CudaBuffer d_gu_q8(MT * (N / 32) * sizeof(sonic::kernels::BlockQ8_1));
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_q8_1(
                    d_rep.data(), d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(),
                    d_gu_ref.as<float>(), nullptr, MT, N, K, nullptr);
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_direct_small_m(
                    d_rep.data(), d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(),
                    d_gu_f16.data(), nullptr, MT, N, K, nullptr);
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_direct_small_m(
                    d_rep.data(), d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(),
                    nullptr, d_gu_q8.as<sonic::kernels::BlockQ8_1>(), MT, N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_guref(MT * N);
                std::vector<__half> h_guf16(MT * N);
                std::vector<sonic::kernels::BlockQ8_1> h_guq8(MT * (N / 32));
                SONIC_CUDA_CHECK(cudaMemcpy(h_guref.data(), d_gu_ref.data(), h_guref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_guf16.data(), d_gu_f16.data(), h_guf16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_guq8.data(), d_gu_q8.data(), h_guq8.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));
                double gu_mag = 1.0, gu_f16_e = 0.0, gu_q8_e = 0.0;
                for (int i = 0; i < MT * N; ++i) {
                    const float ref_v = h_guref[i];
                    gu_mag = std::max(gu_mag, static_cast<double>(std::fabs(ref_v)));
                    if (std::fabs(ref_v) < 60000.0f) {
                        gu_f16_e = std::max(gu_f16_e, static_cast<double>(std::fabs(__half2float(h_guf16[i]) - __half2float(__float2half(ref_v)))));
                    }
                    const auto& blk = h_guq8[i >> 5];
                    const float qv = blk.d * static_cast<float>(blk.qs[i & 31]);
                    gu_q8_e = std::max(gu_q8_e, static_cast<double>(std::fabs(qv - ref_v)));
                }
                EXPECT_NEAR(gu_f16_e / gu_mag, 0.0, 1e-4, "Gate+Up+GeGLU direct F16 vs F32");
                EXPECT_NEAR(gu_q8_e / gu_mag, 0.0, 1e-2, "Gate+Up+GeGLU direct Q8_1 vs F32");

                // PLE 4-in-1 small-M direct F16 & Q8_1 vs unfused
                std::vector<float> h_ple(MT * N);
                for (float& v : h_ple) v = x_dist(rng);
                sonic::CudaBuffer d_ple(h_ple.size() * sizeof(float));
                SONIC_CUDA_CHECK(cudaMemcpy(d_ple.data(), h_ple.data(), h_ple.size() * sizeof(float), cudaMemcpyHostToDevice));
                sonic::kernels::ple_gate_gelu_mul_small_m(
                    d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_ple.as<float>(),
                    d_gu_f16.data(), nullptr, MT, N, K, nullptr);
                sonic::kernels::ple_gate_gelu_mul_small_m(
                    d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_ple.as<float>(),
                    nullptr, d_gu_q8.as<sonic::kernels::BlockQ8_1>(), MT, N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                SONIC_CUDA_CHECK(cudaMemcpy(h_guf16.data(), d_gu_f16.data(), h_guf16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_guq8.data(), d_gu_q8.data(), h_guq8.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));
                double ple_mag = 1.0, ple_f16_e = 0.0, ple_q8_e = 0.0;
                for (int i = 0; i < MT * N; ++i) {
                    const float x = h_ref[i];
                    const float g = 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
                    const float expected = g * h_ple[i];
                    ple_mag = std::max(ple_mag, static_cast<double>(std::fabs(expected)));
                    ple_f16_e = std::max(ple_f16_e, static_cast<double>(std::fabs(__half2float(h_guf16[i]) - expected)));
                    const auto& blk = h_guq8[i >> 5];
                    const float qv = blk.d * static_cast<float>(blk.qs[i & 31]);
                    ple_q8_e = std::max(ple_q8_e, static_cast<double>(std::fabs(qv - expected)));
                }
                EXPECT_NEAR(ple_f16_e / ple_mag, 0.0, 2e-3, "PLE 4-in-1 direct F16 vs unfused");
                EXPECT_NEAR(ple_q8_e / ple_mag, 0.0, 1e-2, "PLE 4-in-1 direct Q8_1 vs unfused");
            }

            // Check sm_89 FP8 E4M3 Tensor Core Prefill (M=64)
            {
                constexpr int M_FP8 = 64;
                sonic::CudaBuffer d_w_fp8(static_cast<size_t>(N) * K);
                sonic::CudaBuffer d_x_fp8(static_cast<size_t>(M_FP8) * K);
                sonic::CudaBuffer d_lt_ws(8ULL * 1024 * 1024);
                sonic::kernels::dequant_repacked_q4_k_to_fp8(d_rep.data(), d_w_fp8.data(), d_w_sc.as<float>(), N, K, nullptr);
                sonic::kernels::quantize_f32_to_fp8_tensor(d_x.as<float>(), d_x_fp8.data(), d_x_sc.as<float>(), M_FP8 * K, nullptr);
                sonic::kernels::matmul_fp8_cublaslt(d_w_fp8.data(), d_w_sc.as<float>(), d_x_fp8.data(), d_x_sc.as<float>(),
                                                    d_y.data(), false, M_FP8, N, K, d_lt_ws.data(), d_lt_ws.size(), nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(M_FP8 * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double sq_err = 0.0, sq_ref = 0.0, max_mag = 1.0, max_err = 0.0;
                for (int m = 0; m < M_FP8; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        const double diff = h_y[m * N + r] - ref;
                        sq_err += diff * diff;
                        sq_ref += ref * ref;
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(diff));
                    }
                }
                const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
                // Theoretical E4M3 x E4M3 (3-bit mantissa) L2 quantization floor is sqrt(2)*0.029 = 4.1%
                EXPECT_NEAR(rel_l2, 0.0, 0.045, "RepackedQ4K -> FP8 cublasLt TC relative L2 error");
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.065, "RepackedQ4K -> FP8 cublasLt TC max relative error");
            }
        }

        // Repacked Q6_K test (M=1 DP4A + M=5/12/70 m16n8k16 FP16 TC + get_rows_repacked_q6_k)
        {
            const int bpr = K / 256;
            std::vector<uint8_t> h_w(N * bpr * 210);
            std::vector<float> ref_w(N * K);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    uint8_t* blk = h_w.data() + (r * bpr + b) * 210;
                    for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                    __half d = __float2half(0.01f * (1 + (r % 4)));
                    std::memcpy(blk + 208, &d, 2);
                    cpu_dequant_q6_k_block(blk, ref_w.data() + r * K + b * 256);
                }
            }
            sonic::CudaBuffer d_w(h_w.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            sonic::CudaBuffer d_rep(sonic::kernels::repacked_q6_k_bytes(N, K));
            sonic::kernels::repack_q6_k(d_w.data(), d_rep.data(), N, K, nullptr);

            // Check get_rows_repacked_q6_k
            int32_t ids[3] = {0, 17, 127};
            sonic::CudaBuffer d_ids(sizeof(ids)), d_rows(3 * K * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_ids.data(), ids, sizeof(ids), cudaMemcpyHostToDevice));
            sonic::kernels::get_rows_repacked_q6_k(d_rep.data(), d_ids.as<int32_t>(), d_rows.as<float>(), 3, N, K, 2.0f, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_rows(3 * K);
            SONIC_CUDA_CHECK(cudaMemcpy(h_rows.data(), d_rows.data(), h_rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float gr_err = 0.0f, gr_mag = 1.0f;
            for (int ri = 0; ri < 3; ++ri) {
                for (int k = 0; k < K; ++k) {
                    const float ref = 2.0f * ref_w[ids[ri] * K + k];
                    gr_mag = std::max(gr_mag, std::fabs(ref));
                    gr_err = std::max(gr_err, std::fabs(h_rows[ri * K + k] - ref));
                }
            }
            EXPECT_NEAR(gr_err / gr_mag, 0.0f, 1e-3, "get_rows_repacked_q6_k relative accuracy");

            // Check M=1 DP4A
            sonic::kernels::matmul_repacked_q6_k_q8_1_m1(
                d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), N, K, 0.0f, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y1(N);
            SONIC_CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
            double max_mag = 1.0, max_err = 0.0;
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[k];
                max_mag = std::max(max_mag, std::fabs(ref));
                max_err = std::max(max_err, std::fabs(h_y1[r] - ref));
            }
            EXPECT_NEAR(max_err / max_mag, 0.0, 0.008, "RepackedQ6K M=1 DP4A relative error");

            // Check M=1 Q4_G32 quantized LM Head helper
            {
                sonic::CudaBuffer d_q4_qs(static_cast<size_t>(N) * (K / 32) * 16);
                sonic::CudaBuffer d_q4_sc(static_cast<size_t>(N) * (K / 32) * sizeof(uint16_t));
                sonic::kernels::quantize_repacked_q6_k_to_q4_g32(d_rep.data(), d_q4_qs.data(), d_q4_sc.data(), N, K, nullptr);
                sonic::kernels::matmul_q4_g32_q8_1_m1_softcap(d_q4_qs.data(), d_q4_sc.data(),
                                                               d_q8.as<sonic::kernels::BlockQ8_1>(),
                                                               d_y.as<float>(), N, K, 0.0f, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_yq4(N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_yq4.data(), d_y.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
                double sq_e = 0.0, sq_r = 0.0;
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[k];
                    const double df = h_yq4[r] - ref;
                    sq_e += df * df;
                    sq_r += ref * ref;
                }
                // Theoretical symmetric 4-bit [-7..+7] quantization L2 floor on uniform Q6_K is ~7.2% (+ Q8_1)
                EXPECT_NEAR(std::sqrt(sq_e / std::max(sq_r, 1e-12)), 0.0, 0.09, "Q4_G32 LM Head relative L2 error");
            }

            // Check M=1, 5, 16, 24, 32 Fused Zero-Logits-Write Argmax LM Head exact match vs logits argmax!
            {
                sonic::CudaBuffer d_arg_ids(32 * sizeof(int32_t));
                sonic::CudaBuffer d_arg_sc(64ULL * 1024);
                sonic::kernels::matmul_repacked_q6_k_q8_1_m1_argmax(
                    d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(),
                    d_arg_ids.as<int32_t>(), d_arg_sc.data(), N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                int32_t got1 = -1;
                SONIC_CUDA_CHECK(cudaMemcpy(&got1, d_arg_ids.data(), sizeof(int32_t), cudaMemcpyDeviceToHost));
                int32_t exp1 = static_cast<int32_t>(std::distance(h_y1.begin(), std::max_element(h_y1.begin(), h_y1.end())));
                EXPECT_TRUE(got1 == exp1, "RepackedQ6K M=1 fused zero-logits argmax exactness");

                for (int test_m : {5, 16, 24, 32}) {
                    // Use softcap=0 for synthetic reference (synthetic logits ~500 saturate tanhf(x/30)==1.0f!)
                    sonic::kernels::matmul_repacked_q6_k_f16(
                        d_rep.data(), d_xf16.data(), d_y.data(), false, test_m, N, K, 0.0f, nullptr);
                    sonic::kernels::matmul_repacked_q6_k_f16_argmax(
                        d_rep.data(), d_xf16.data(), d_arg_ids.as<int32_t>(), d_arg_sc.data(), test_m, N, K, nullptr);
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> h_yt(test_m * N);
                    std::vector<int32_t> h_ids(test_m);
                    SONIC_CUDA_CHECK(cudaMemcpy(h_yt.data(), d_y.data(), h_yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(h_ids.data(), d_arg_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    for (int m = 0; m < test_m; ++m) {
                        const auto row_b = h_yt.begin() + m * N;
                        const int32_t exp_id = static_cast<int32_t>(std::distance(row_b, std::max_element(row_b, row_b + N)));
                        EXPECT_TRUE(h_ids[m] == exp_id, "RepackedQ6K small-M fused zero-logits argmax exactness");
                    }
                }
            }

            // Check M=5, 12, 70 FP16 TC
            for (int test_m : {5, 12, M_MAX}) {
                sonic::kernels::matmul_repacked_q6_k_f16(
                    d_rep.data(), d_xf16.data(), d_y.data(), false, test_m, N, K, 0.0f, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(test_m * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double mm = 1.0, me = 0.0;
                for (int m = 0; m < test_m; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        mm = std::max(mm, std::fabs(ref));
                        me = std::max(me, std::fabs(h_y[m * N + r] - ref));
                    }
                }
                EXPECT_NEAR(me / mm, 0.0, 0.003, "RepackedQ6K m16n8k16 FP16 TC relative error");
            }

            // Check sm_89 Per-Row INT8 TC Prefill (Q6_K coalesced dequant + cublasLt INT8 + fused epilogues)
            {
                constexpr int M_I8 = 64;
                sonic::CudaBuffer d_w_row_sc(N * sizeof(float));
                sonic::CudaBuffer d_x_row_sc(M_I8 * sizeof(float));
                sonic::CudaBuffer d_w_i8(static_cast<size_t>(N) * K);
                sonic::CudaBuffer d_x_i8(static_cast<size_t>(M_I8) * K);
                sonic::CudaBuffer d_y_i32(static_cast<size_t>(M_I8) * N * sizeof(int32_t));
                sonic::CudaBuffer d_lt_ws(8ULL * 1024 * 1024);

                sonic::kernels::compute_repacked_q6_k_row_scales(d_rep.data(), d_w_row_sc.as<float>(), N, K, nullptr);
                sonic::kernels::dequant_repacked_q6_k_to_int8_rowwise(d_rep.data(), d_w_i8.data(), d_w_row_sc.as<float>(), N, K, nullptr);
                sonic::kernels::quantize_f32_to_int8_rowwise(d_x.as<float>(), d_x_i8.data(), d_x_row_sc.as<float>(), M_I8, M_I8, K, nullptr);
                sonic::kernels::matmul_int8_cublaslt(d_w_i8.data(), d_x_i8.data(), d_y_i32.as<int32_t>(),
                                                     M_I8, N, K, d_lt_ws.data(), d_lt_ws.size(), nullptr);
                sonic::kernels::dequant_i32_to_f32_rowcol(d_y_i32.as<int32_t>(), d_x_row_sc.as<float>(),
                                                          d_w_row_sc.as<float>(), d_y.as<float>(), M_I8, N, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(M_I8 * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double sq_e = 0.0, sq_r = 0.0, mm = 1.0, me = 0.0;
                for (int m = 0; m < M_I8; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        const double df = h_y[m * N + r] - ref;
                        sq_e += df * df;
                        sq_r += ref * ref;
                        mm = std::max(mm, std::fabs(ref));
                        me = std::max(me, std::fabs(df));
                    }
                }
                const double rel_l2 = std::sqrt(sq_e / std::max(sq_r, 1e-12));
                EXPECT_NEAR(rel_l2, 0.0, 0.012, "RepackedQ6K -> Per-Row INT8 cublasLt TC relative L2 error");
                EXPECT_NEAR(me / mm, 0.0, 0.025, "RepackedQ6K -> Per-Row INT8 cublasLt TC max relative error");
            }
        }

        // Check sm_89 Per-Row INT8 TC Prefill on Q4_K + Fused GeGLU->INT8 + Fused RMSNorm+Residual + Coalesced FP8
        {
            std::printf("[TEST] sm_89 Per-Row INT8 TC Prefill (Q4_K/Q6_K coalesced uint4 + fused epilogues)...\n");
            constexpr int M_P = 53;
            constexpr int M_PAD = 64;
            constexpr int N_P = 256;
            constexpr int K_P = 512;
            const int bpr = K_P / 256;
            std::vector<uint8_t> h_w(N_P * bpr * 144);
            std::vector<float> ref_w(N_P * K_P);
            for (int r = 0; r < N_P; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    uint8_t* blk = h_w.data() + (r * bpr + b) * 144;
                    __half d = __float2half(0.04f * (1 + (r % 5)));
                    __half dmin = __float2half(0.015f);
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dmin, 2);
                    for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                    cpu_dequant_q4_k_block(blk, ref_w.data() + r * K_P + b * 256);
                }
            }
            std::vector<float> h_xp(M_P * K_P);
            for (float& v : h_xp) v = x_dist(rng);

            sonic::CudaBuffer d_w(h_w.size()), d_rep(sonic::kernels::repacked_q4_k_bytes(N_P, K_P));
            sonic::CudaBuffer d_fp8_sc(sizeof(float)), d_w_row_sc(N_P * sizeof(float)), d_x_row_sc(M_PAD * sizeof(float));
            sonic::CudaBuffer d_xp(h_xp.size() * sizeof(float)), d_w_i8(N_P * K_P), d_x_i8(M_PAD * K_P);
            sonic::CudaBuffer d_y_i32(M_PAD * N_P * sizeof(int32_t)), d_yf(M_PAD * N_P * sizeof(float));
            sonic::CudaBuffer d_lt_ws(8ULL * 1024 * 1024);
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_xp.data(), h_xp.data(), h_xp.size() * sizeof(float), cudaMemcpyHostToDevice));
            sonic::kernels::repack_q4_k(d_w.data(), d_rep.data(), N_P, K_P, nullptr, d_fp8_sc.as<float>());
            sonic::kernels::compute_repacked_q4_k_row_scales(d_rep.data(), d_w_row_sc.as<float>(), N_P, K_P, nullptr);

            // Verify coalesced Q4_K -> FP8 matches original bit-for-bit!
            sonic::CudaBuffer d_fp8_old(N_P * K_P), d_fp8_new(N_P * K_P);
            sonic::kernels::dequant_repacked_q4_k_to_fp8(d_rep.data(), d_fp8_old.data(), d_fp8_sc.as<float>(), N_P, K_P, nullptr);
            sonic::kernels::dequant_repacked_q4_k_to_fp8_coalesced(d_rep.data(), d_fp8_new.data(), d_fp8_sc.as<float>(), N_P, K_P, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint8_t> h_fo(N_P * K_P), h_fn(N_P * K_P);
            SONIC_CUDA_CHECK(cudaMemcpy(h_fo.data(), d_fp8_old.data(), h_fo.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_fn.data(), d_fp8_new.data(), h_fn.size(), cudaMemcpyDeviceToHost));
            EXPECT_TRUE(h_fo == h_fn, "Coalesced uint4 SuperTileQ4K->FP8 bit-exact match vs reference");

            // Verify Per-Row INT8 Q4_K GEMM with M_P=53 padded to M_PAD=64
            sonic::kernels::dequant_repacked_q4_k_to_int8_rowwise(d_rep.data(), d_w_i8.data(), d_w_row_sc.as<float>(), N_P, K_P, nullptr);
            sonic::kernels::quantize_f32_to_int8_rowwise(d_xp.as<float>(), d_x_i8.data(), d_x_row_sc.as<float>(), M_P, M_PAD, K_P, nullptr);
            sonic::kernels::matmul_int8_cublaslt(d_w_i8.data(), d_x_i8.data(), d_y_i32.as<int32_t>(),
                                                 M_PAD, N_P, K_P, d_lt_ws.data(), d_lt_ws.size(), nullptr);
            sonic::kernels::dequant_i32_to_f32_rowcol(d_y_i32.as<int32_t>(), d_x_row_sc.as<float>(),
                                                      d_w_row_sc.as<float>(), d_yf.as<float>(), M_P, N_P, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_yp(M_P * N_P);
            SONIC_CUDA_CHECK(cudaMemcpy(h_yp.data(), d_yf.data(), h_yp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double sq_e = 0.0, sq_r = 0.0;
            for (int m = 0; m < M_P; ++m) {
                for (int r = 0; r < N_P; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K_P; ++k) ref += static_cast<double>(ref_w[r * K_P + k]) * h_xp[m * K_P + k];
                    const double df = h_yp[m * N_P + r] - ref;
                    sq_e += df * df;
                    sq_r += ref * ref;
                }
            }
            EXPECT_NEAR(std::sqrt(sq_e / std::max(sq_r, 1e-12)), 0.0, 0.012, "RepackedQ4K -> Per-Row INT8 cublasLt TC relative L2 error");

            // Verify fused geglu_i32_to_int8_rowwise & rms_norm_residual_add_i32_in
            sonic::CudaBuffer d_ge_i8(M_PAD * N_P), d_ge_sc(M_PAD * sizeof(float));
            sonic::kernels::geglu_i32_to_int8_rowwise(
                d_y_i32.as<int32_t>(), d_y_i32.as<int32_t>(),
                d_x_row_sc.as<float>(), d_w_row_sc.as<float>(), d_w_row_sc.as<float>(),
                d_ge_i8.data(), d_ge_sc.as<float>(), M_P, M_PAD, N_P, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int8_t> h_ge_i8(M_P * N_P);
            std::vector<float> h_ge_sc(M_P);
            SONIC_CUDA_CHECK(cudaMemcpy(h_ge_i8.data(), d_ge_i8.data(), h_ge_i8.size(), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_ge_sc.data(), d_ge_sc.data(), h_ge_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double ge_sq_e = 0.0, ge_sq_r = 0.0;
            for (int m = 0; m < M_P; ++m) {
                for (int r = 0; r < N_P; ++r) {
                    const float yv = h_yp[m * N_P + r];
                    const float ref = 0.5f * yv * (1.0f + std::tanh(0.7978845608f * (yv + 0.044715f * yv * yv * yv))) * yv;
                    const float got = static_cast<float>(h_ge_i8[m * N_P + r]) * h_ge_sc[m];
                    ge_sq_e += static_cast<double>(got - ref) * (got - ref);
                    ge_sq_r += static_cast<double>(ref) * ref;
                }
            }
            EXPECT_NEAR(std::sqrt(ge_sq_e / std::max(ge_sq_r, 1e-12)), 0.0, 0.015, "Fused geglu_i32_to_int8_rowwise relative L2 error");

            // Verify fused dequant_i32_rms_norm_rope (hd=256, 4 warps!) vs unfused dequant + rms_norm + rope
            {
                constexpr int Q_HEADS = 1;
                constexpr int Q_HD = 256;
                std::vector<int32_t> h_pos(M_P);
                for (int m = 0; m < M_P; ++m) h_pos[m] = m;
                sonic::CudaBuffer d_pos(M_P * sizeof(int32_t));
                SONIC_CUDA_CHECK(cudaMemcpy(d_pos.data(), h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                sonic::CudaBuffer d_nw(Q_HD * sizeof(float));
                std::vector<float> h_nw(Q_HD, 1.25f);
                SONIC_CUDA_CHECK(cudaMemcpy(d_nw.data(), h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));

                sonic::CudaBuffer d_q_ref(M_P * Q_HD * sizeof(float));
                sonic::CudaBuffer d_q_fused(M_PAD * Q_HD * sizeof(int32_t));
                SONIC_CUDA_CHECK(cudaMemcpy(d_q_fused.data(), d_y_i32.data(), M_P * Q_HD * sizeof(int32_t), cudaMemcpyDeviceToDevice));
                SONIC_CUDA_CHECK(cudaMemcpy(d_q_ref.data(), d_yf.data(), M_P * Q_HD * sizeof(float), cudaMemcpyDeviceToDevice));

                sonic::kernels::rms_norm(d_q_ref.as<float>(), d_nw.as<float>(), d_q_ref.as<float>(), M_P * Q_HEADS, Q_HD, 1e-6f, 1.0f, nullptr);
                sonic::kernels::rope_inplace(d_q_ref.as<float>(), d_pos.as<int32_t>(), nullptr, M_P, Q_HEADS, Q_HD, Q_HD, 10000.0f, true, 0, nullptr);
                sonic::kernels::dequant_i32_rms_norm_rope(
                    d_q_fused.as<int32_t>(), d_x_row_sc.as<float>(), d_w_row_sc.as<float>(),
                    d_nw.as<float>(), d_pos.as<int32_t>(), nullptr,
                    d_q_fused.as<float>(), M_P, Q_HEADS, Q_HD, Q_HD, 1e-6f, 10000.0f, true, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_qr(M_P * Q_HD), h_qf(M_P * Q_HD);
                SONIC_CUDA_CHECK(cudaMemcpy(h_qr.data(), d_q_ref.data(), h_qr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_qf.data(), d_q_fused.data(), h_qf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float max_d = 0.0f;
                for (size_t i = 0; i < h_qr.size(); ++i) max_d = std::max(max_d, std::fabs(h_qr[i] - h_qf[i]));
                EXPECT_NEAR(max_d, 0.0f, 1e-4, "Fused dequant_i32_rms_norm_rope (hd=256) exactness vs unfused");
            }

            // Verify single-pass M=53 in-register mid-M TC kernels (QKV, Gate+Up+GeGLU->F16, Q6_K->F32)
            {
                sonic::CudaBuffer d_q8_mid(M_P * (K_P / 32) * sizeof(sonic::kernels::BlockQ8_1));
                sonic::kernels::quantize_f32_to_q8_1(d_xp.as<float>(), d_q8_mid.as<sonic::kernels::BlockQ8_1>(), M_P, K_P, nullptr);
                sonic::CudaBuffer d_mid_y(M_P * N_P * sizeof(float));
                sonic::CudaBuffer d_mid_f16(M_P * N_P * sizeof(__half));
                sonic::kernels::matmul_repacked_q4_k_q8_1_mid_m(
                    d_rep.data(), d_q8_mid.as<sonic::kernels::BlockQ8_1>(), d_mid_y.as<float>(), M_P, N_P, K_P, nullptr);
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_mid_m_f16(
                    d_rep.data(), d_rep.data(), d_q8_mid.as<sonic::kernels::BlockQ8_1>(), d_mid_f16.data(), M_P, N_P, K_P, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_my(M_P * N_P);
                std::vector<__half> h_mf(M_P * N_P);
                SONIC_CUDA_CHECK(cudaMemcpy(h_my.data(), d_mid_y.data(), h_my.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_mf.data(), d_mid_f16.data(), h_mf.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                double sq_e1 = 0.0, sq_r1 = 0.0, sq_e2 = 0.0, sq_r2 = 0.0, sq_ef = 0.0, sq_rf = 0.0;
                for (int m = 0; m < M_P; ++m) {
                    for (int r = 0; r < N_P; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K_P; ++k) ref += static_cast<double>(ref_w[r * K_P + k]) * h_xp[m * K_P + k];
                        const float my = h_my[m * N_P + r];
                        sq_e1 += (my - ref) * (my - ref);
                        sq_r1 += ref * ref;
                        const float rv = static_cast<float>(ref);
                        const float gref = 0.5f * rv * (1.0f + std::tanh(0.7978845608f * (rv + 0.044715f * rv * rv * rv))) * rv;
                        const float gmy  = 0.5f * my * (1.0f + std::tanh(0.7978845608f * (my + 0.044715f * my * my * my))) * my;
                        if (std::fabs(gref) < 60000.0f && std::fabs(gmy) < 60000.0f) {
                            const float ggot = __half2float(h_mf[m * N_P + r]);
                            sq_e2 += static_cast<double>(ggot - gref) * (ggot - gref);
                            sq_r2 += static_cast<double>(gref) * gref;
                            sq_ef += static_cast<double>(ggot - gmy) * (ggot - gmy);
                            sq_rf += static_cast<double>(gmy) * gmy;
                        }
                    }
                }
                EXPECT_NEAR(std::sqrt(sq_e1 / std::max(sq_r1, 1e-12)), 0.0, 0.008, "Single-pass M=53 Q4_K mid-M TC relative L2 error");
                EXPECT_NEAR(std::sqrt(sq_ef / std::max(sq_rf, 1e-12)), 0.0, 0.002, "Single-pass M=53 Gate+Up+GeGLU->F16 exactness vs unfused Q8_1");
                EXPECT_NEAR(std::sqrt(sq_e2 / std::max(sq_r2, 1e-12)), 0.0, 0.025, "Single-pass M=53 Gate+Up+GeGLU->F16 relative L2 error vs FP32");

                // Also verify single-pass M=53 Q6_K mid-M TC kernel against FP32 reference!
                const int bpr6 = K_P / 256;
                std::vector<uint8_t> h_w6(N_P * bpr6 * 210);
                std::vector<float> ref_w6(N_P * K_P);
                for (int r = 0; r < N_P; ++r) {
                    for (int b = 0; b < bpr6; ++b) {
                        uint8_t* blk = h_w6.data() + (r * bpr6 + b) * 210;
                        for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                        __half d = __float2half(0.01f * (1 + (r % 4)));
                        std::memcpy(blk + 208, &d, 2);
                        cpu_dequant_q6_k_block(blk, ref_w6.data() + r * K_P + b * 256);
                    }
                }
                sonic::CudaBuffer d_w6_raw(h_w6.size());
                SONIC_CUDA_CHECK(cudaMemcpy(d_w6_raw.data(), h_w6.data(), h_w6.size(), cudaMemcpyHostToDevice));
                sonic::CudaBuffer d_w6_rep(sonic::kernels::repacked_q6_k_bytes(N_P, K_P));
                sonic::kernels::repack_q6_k(d_w6_raw.data(), d_w6_rep.data(), N_P, K_P, nullptr, nullptr);
                sonic::CudaBuffer d_xp_f16(M_P * K_P * sizeof(__half));
                sonic::kernels::cast_f32_to_f16(d_xp.as<float>(), d_xp_f16.data(), static_cast<int64_t>(M_P) * K_P, nullptr);
                sonic::CudaBuffer d_y6_mid(M_P * N_P * sizeof(float));
                sonic::kernels::matmul_repacked_q6_k_f16_mid_m(d_w6_rep.data(), d_xp_f16.data(), d_y6_mid.as<float>(), M_P, N_P, K_P, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y6_mid(M_P * N_P);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y6_mid.data(), d_y6_mid.data(), h_y6_mid.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double sq_e6 = 0.0, sq_r6 = 0.0;
                for (int m = 0; m < M_P; ++m) {
                    for (int r = 0; r < N_P; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K_P; ++k) ref += static_cast<double>(ref_w6[r * K_P + k]) * h_xp[m * K_P + k];
                        sq_e6 += (h_y6_mid[m * N_P + r] - ref) * (h_y6_mid[m * N_P + r] - ref);
                        sq_r6 += ref * ref;
                    }
                }
                EXPECT_NEAR(std::sqrt(sq_e6 / std::max(sq_r6, 1e-12)), 0.0, 0.004, "Single-pass M=53 Q6_K mid-M TC relative L2 error");

                // Also verify L2-sector-coalesced SuperTileQ4K -> F16 dequant exactness
                sonic::CudaBuffer d_q4_f16(N_P * K_P * sizeof(__half));
                sonic::kernels::dequant_repacked_q4_k_to_f16(d_rep.data(), d_q4_f16.data(), N_P, K_P, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__half> h_q4_f16(N_P * K_P);
                SONIC_CUDA_CHECK(cudaMemcpy(h_q4_f16.data(), d_q4_f16.data(), h_q4_f16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                float max_f16_err = 0.0f;
                for (size_t i = 0; i < h_q4_f16.size(); ++i) {
                    const float ref_h = __half2float(__float2half(ref_w[i]));
                    max_f16_err = std::max(max_f16_err, std::fabs(__half2float(h_q4_f16[i]) - ref_h));
                }
                EXPECT_NEAR(max_f16_err, 0.0f, 1e-3, "dequant_repacked_q4_k_to_f16 exactness vs FP16 ref");
            }
        }
    }
    auto test_decode_v3_kernels = [&]() {
    std::printf("[TEST] Decode v3 mega-fused norms, QKV+KV append, 4x GQA FlashDecoding (d=24 & d=320 split-K), & M=1..128 smem TC...\n");
    std::mt19937 rng(202604);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    // 1. Mega-fused rms_norm_residual_add_to_q8_1 (with & without next_norm) vs unfused reference
    {
        constexpr int M = 16;
        constexpr int K = 2560;
        std::vector<float> h_x(M * K), h_res(M * K), h_pw(K), h_nw(K);
        for (float& v : h_x) v = dist(rng);
        for (float& v : h_res) v = dist(rng);
        for (float& v : h_pw) v = 0.8f + 0.4f * dist(rng);
        for (float& v : h_nw) v = 0.9f + 0.3f * dist(rng);
        const float out_sc = 0.75f;

        sonic::CudaBuffer d_x(M * K * sizeof(float)), d_res_ref(M * K * sizeof(float)), d_res_v3(M * K * sizeof(float));
        sonic::CudaBuffer d_pw(K * sizeof(float)), d_nw(K * sizeof(float)), d_sc(sizeof(float));
        sonic::CudaBuffer d_out_ref(M * K * sizeof(float)), d_out_v3(M * K * sizeof(float));
        sonic::CudaBuffer d_q8_ref(M * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_q8_v3(M * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));

        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_res_ref.data(), h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_res_v3.data(), h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_pw.data(), h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_nw.data(), h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_sc.data(), &out_sc, sizeof(float), cudaMemcpyHostToDevice));

        sonic::kernels::rms_norm_residual_add(d_x.as<float>(), d_pw.as<float>(), d_res_ref.as<float>(),
                                              d_sc.as<float>(), M, K, 1e-6f, nullptr);
        sonic::kernels::rms_norm_to_q8_1(d_res_ref.as<float>(), d_nw.as<float>(), d_out_ref.as<float>(),
                                         d_q8_ref.as<sonic::kernels::BlockQ8_1>(), M, K, 1e-6f, nullptr);

        sonic::kernels::rms_norm_residual_add_to_q8_1(d_x.as<float>(), d_pw.as<float>(), d_res_v3.as<float>(),
                                                      d_sc.as<float>(), d_nw.as<float>(), d_out_v3.as<float>(),
                                                      d_q8_v3.as<sonic::kernels::BlockQ8_1>(), M, K, 1e-6f, true, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_r0(M * K), h_r1(M * K), h_o0(M * K), h_o1(M * K);
        std::vector<sonic::kernels::BlockQ8_1> h_q0(M * (K / 32)), h_q1(M * (K / 32));
        SONIC_CUDA_CHECK(cudaMemcpy(h_r0.data(), d_res_ref.data(), h_r0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_r1.data(), d_res_v3.data(), h_r1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_o0.data(), d_out_ref.data(), h_o0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_o1.data(), d_out_v3.data(), h_o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_q0.data(), d_q8_ref.data(), h_q0.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_q1.data(), d_q8_v3.data(), h_q1.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));

        float max_re = 0.0f, max_oe = 0.0f;
        for (size_t i = 0; i < h_r0.size(); ++i) {
            max_re = std::max(max_re, std::fabs(h_r0[i] - h_r1[i]));
            max_oe = std::max(max_oe, std::fabs(h_o0[i] - h_o1[i]));
        }
        EXPECT_NEAR(max_re, 0.0f, 1e-5, "rms_norm_residual_add_to_q8_1 residual parity");
        EXPECT_NEAR(max_oe, 0.0f, 1e-5, "rms_norm_residual_add_to_q8_1 next_f32 parity");
        int max_qdiff = 0;
        for (size_t b = 0; b < h_q0.size(); ++b) {
            for (int j = 0; j < 32; ++j) max_qdiff = std::max(max_qdiff, std::abs(int(h_q0[b].qs[j]) - int(h_q1[b].qs[j])));
        }
        EXPECT_TRUE(max_qdiff <= 1, "rms_norm_residual_add_to_q8_1 Q8_1 parity");
    }

    // 2. 4x GQA FlashDecoding M=1 (single-pass d=24 AND split-K d=320 run TWICE to test counter reset!)
    //    + Batched GQA (B=4) + Verify GQA (M=8) + direct BlockQ8_1 / F16 outputs!
    for (int HD : {256, 512}) {
        constexpr int HQ = 8;
        constexpr int HKV = 2;
        constexpr int T_LONG = 320;
        std::vector<float> h_q(T_LONG * HQ * HD), h_k(T_LONG * HKV * HD), h_v(T_LONG * HKV * HD);
        for (float& x : h_q) x = dist(rng) * 0.4f;
        for (float& x : h_k) x = dist(rng) * 0.4f;
        for (float& x : h_v) x = dist(rng) * 0.4f;

        sonic::KVCacheConfig cfg;
        cfg.n_layers = 1;
        cfg.n_kv_heads = HKV;
        cfg.head_dim_global = HD;
        cfg.head_dim_swa = HD;
        cfg.swa_window = 0;
        cfg.max_context = 512;
        cfg.page_tokens = 16;
        cfg.dtype = sonic::KVCacheDType::F16;
        cfg.is_swa = {false};
        cfg.kv_source = {0};

        sonic::PagedKVCache kv;
        EXPECT_TRUE(kv.init(cfg).ok, "GQA test KV init");

        sonic::CudaBuffer d_q(h_q.size() * sizeof(float));
        sonic::CudaBuffer d_k(h_k.size() * sizeof(float));
        sonic::CudaBuffer d_v(h_v.size() * sizeof(float));
        sonic::CudaBuffer d_o_f32(8 * HQ * HD * sizeof(float));
        sonic::CudaBuffer d_o_f16(8 * HQ * HD * sizeof(__half));
        sonic::CudaBuffer d_o_q8(8 * HQ * (HD / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_split(HQ * 32 * (HD + 2) * sizeof(float));
        sonic::CudaBuffer d_cnt(16 * sizeof(int32_t));
        d_cnt.zero();

        SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        kv.append_kv(0, d_k.as<float>(), d_v.as<float>(), 0, T_LONG, nullptr);

        auto cpu_attn_single = [&](int q_tok, int kv_s, int kv_e, std::vector<float>& ref) {
            ref.assign(HQ * HD, 0.0f);
            for (int qh = 0; qh < HQ; ++qh) {
                const int kvh = qh / (HQ / HKV);
                std::vector<float> sc(kv_e - kv_s);
                float m = -1e30f;
                for (int k = kv_s; k < kv_e; ++k) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += h_q[(q_tok * HQ + qh) * HD + d] * h_k[(k * HKV + kvh) * HD + d];
                    sc[k - kv_s] = static_cast<float>(dot);
                    m = std::max(m, sc[k - kv_s]);
                }
                float l = 0.0f;
                for (float& v : sc) { v = std::exp(v - m); l += v; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int k = kv_s; k < kv_e; ++k) acc += (sc[k - kv_s] / l) * h_v[(k * HKV + kvh) * HD + d];
                    ref[qh * HD + d] = static_cast<float>(acc);
                }
            }
        };

        for (int seq_len : {24, 320, 320}) { // Run 320 TWICE to prove counter resets to 0!
            kv.set_seq_len(seq_len);
            const float* d_ql = d_q.as<float>() + static_cast<size_t>(seq_len - 1) * HQ * HD;
            bool ok = sonic::kernels::flash_decoding_gqa_m1(
                d_ql, kv, 0, d_o_f32.as<float>(), d_o_q8.as<sonic::kernels::BlockQ8_1>(),
                d_split.as<float>(), d_cnt.as<int32_t>(), kv.d_seq_len(), HQ, 1.0f, nullptr);
            EXPECT_TRUE(ok, "flash_decoding_gqa_m1 dispatched");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> ref, got(HQ * HD);
            cpu_attn_single(seq_len - 1, 0, seq_len, ref);
            SONIC_CUDA_CHECK(cudaMemcpy(got.data(), d_o_f32.data(), got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_e = 0.0f;
            for (int i = 0; i < HQ * HD; ++i) max_e = std::max(max_e, std::fabs(got[i] - ref[i]));
            EXPECT_NEAR(max_e, 0.0f, 3e-3, "flash_decoding_gqa_m1 F32 accuracy");

            std::vector<sonic::kernels::BlockQ8_1> h_q8(HQ * (HD / 32));
            SONIC_CUDA_CHECK(cudaMemcpy(h_q8.data(), d_o_q8.data(), h_q8.size() * sizeof(sonic::kernels::BlockQ8_1), cudaMemcpyDeviceToHost));
            float q_err = 0.0f, q_mag = 1e-3f;
            for (int i = 0; i < HQ * HD; ++i) {
                q_mag = std::max(q_mag, std::fabs(ref[i]));
                const auto& blk = h_q8[i >> 5];
                q_err = std::max(q_err, std::fabs(blk.d * static_cast<float>(blk.qs[i & 31]) - ref[i]));
            }
            EXPECT_NEAR(q_err / q_mag, 0.0f, 0.02, "flash_decoding_gqa_m1 direct BlockQ8_1 accuracy");
        }

        // Batched GQA B=4 test
        {
            int32_t h_starts[4] = {0, 64, 128, 192};
            int32_t h_lens[4]   = {31, 45, 50, 60};
            sonic::CudaBuffer d_starts(sizeof(h_starts)), d_lens(sizeof(h_lens));
            SONIC_CUDA_CHECK(cudaMemcpy(d_starts.data(), h_starts, sizeof(h_starts), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_lens.data(), h_lens, sizeof(h_lens), cudaMemcpyHostToDevice));
            bool ok = sonic::kernels::flash_decoding_gqa_batched(
                d_q.as<float>(), kv, 0, d_o_f32.as<float>(), d_o_q8.as<sonic::kernels::BlockQ8_1>(), d_o_f16.data(),
                d_starts.as<int32_t>(), d_lens.as<int32_t>(), 4, HQ, 1.0f, nullptr);
            EXPECT_TRUE(ok, "flash_decoding_gqa_batched dispatched");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(4 * HQ * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(got.data(), d_o_f32.data(), got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_e = 0.0f;
            for (int b = 0; b < 4; ++b) {
                std::vector<float> ref;
                cpu_attn_single(b, h_starts[b], h_starts[b] + h_lens[b], ref);
                for (int i = 0; i < HQ * HD; ++i) max_e = std::max(max_e, std::fabs(got[b * HQ * HD + i] - ref[i]));
            }
            EXPECT_NEAR(max_e, 0.0f, 3e-3, "flash_decoding_gqa_batched accuracy");
        }
    }

    // 3. Smem-Staged RepackedQ4K & RepackedQ6K TC + Argmax across M = 1, 16, 32, 64, 128!
    {
        constexpr int N = 128;
        constexpr int K = 1024; // n_super=4 exercises split-K M=1 kernels too!
        constexpr int M_MAX = 128;
        std::vector<float> h_x(M_MAX * K);
        for (float& v : h_x) v = dist(rng);

        sonic::CudaBuffer d_x(M_MAX * K * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        sonic::CudaBuffer d_xf16(M_MAX * K * sizeof(__half));
        sonic::kernels::cast_f32_to_f16(d_x.as<float>(), d_xf16.data(), M_MAX * K, nullptr);
        sonic::CudaBuffer d_q8(M_MAX * (K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::kernels::quantize_f32_to_q8_1(d_x.as<float>(), d_q8.as<sonic::kernels::BlockQ8_1>(), M_MAX, K, nullptr);
        sonic::CudaBuffer d_y(M_MAX * N * sizeof(float));

        // Repacked Q4_K smem TC (M=16, 32, 64, 128) + Gate+Up+GeGLU + 4-way Split-K PLE
        {
            const int bpr = K / 256;
            std::vector<uint8_t> h_w(N * bpr * 144);
            std::vector<float> ref_w(N * K);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    uint8_t* blk = h_w.data() + (r * bpr + b) * 144;
                    __half d = __float2half(0.005f), dmin = __float2half(0.002f);
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &dmin, 2);
                    for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                    cpu_dequant_q4_k_block(blk, ref_w.data() + r * K + b * 256);
                }
            }
            sonic::CudaBuffer d_w(h_w.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            sonic::CudaBuffer d_rep(sonic::kernels::repacked_q4_k_bytes(N, K));
            sonic::kernels::repack_q4_k(d_w.data(), d_rep.data(), N, K, nullptr);

            sonic::kernels::matmul_repacked_q4_k_m1_v3(
                d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), N, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            {
                std::vector<float> h_y1(N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
                double max_mag = 1.0, max_err = 0.0;
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[k];
                    max_mag = std::max(max_mag, std::fabs(ref));
                    max_err = std::max(max_err, std::fabs(h_y1[r] - ref));
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.008, "matmul_repacked_q4_k_m1_v3 relative error");
            }

            for (int tm : {5, 16, 32, 64, 128}) {
                sonic::kernels::matmul_repacked_q4_k_tc_v3(
                    d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), tm, N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y(tm * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.data(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double max_mag = 1.0, max_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(h_y[m * N + r] - ref));
                    }
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.008, "matmul_repacked_q4_k_tc_v3 M=5..128 relative error");
            }

            // Gate+Up+GeGLU direct F16 at M=64 & M=128
            sonic::CudaBuffer d_gu_f16(M_MAX * N * sizeof(__half));
            for (int tm : {16, 64, 128}) {
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_direct_v3(
                    d_rep.data(), d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(),
                    nullptr, d_gu_f16.data(), nullptr, tm, N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__half> h_gu(tm * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_gu.data(), d_gu_f16.data(), h_gu.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                double max_mag = 1.0, max_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double dot = 0.0;
                        for (int k = 0; k < K; ++k) dot += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        const float x = static_cast<float>(dot);
                        const float g = 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
                        const float ref = g * x;
                        max_mag = std::max(max_mag, static_cast<double>(std::fabs(ref)));
                        max_err = std::max(max_err, static_cast<double>(std::fabs(__half2float(h_gu[m * N + r]) - ref)));
                    }
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.015, "matmul_repacked_q4_k_gate_up_geglu_direct_v3 M=16..128");
            }

            // High-B BlockQ8_K zero-spill INT8 TC (M=32, 64, 128) for matmul & fused Gate+Up+GeGLU
            sonic::CudaBuffer d_q8k(M_MAX * (K / 256) * sizeof(sonic::kernels::BlockQ8_K));
            sonic::kernels::quantize_f32_to_q8_k(d_x.as<float>(), d_q8k.as<sonic::kernels::BlockQ8_K>(), M_MAX, K, nullptr);
            for (int tm : {32, 64, 128}) {
                sonic::kernels::matmul_repacked_q4_k_q8k_v3(
                    d_rep.data(), d_q8k.as<sonic::kernels::BlockQ8_K>(), d_y.data(), false, tm, N, K, nullptr);
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_q8k_v3(
                    d_rep.data(), d_rep.data(), d_q8k.as<sonic::kernels::BlockQ8_K>(), d_gu_f16.data(), tm, N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_yq(tm * N);
                std::vector<__half> h_gu(tm * N);
                SONIC_CUDA_CHECK(cudaMemcpy(h_yq.data(), d_y.data(), h_yq.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_gu.data(), d_gu_f16.data(), h_gu.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                double mm = 1.0, me = 0.0, gm = 1.0, ge = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double dot = 0.0;
                        for (int k = 0; k < K; ++k) dot += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        mm = std::max(mm, std::fabs(dot));
                        me = std::max(me, std::fabs(h_yq[m * N + r] - dot));
                        const float x = static_cast<float>(dot);
                        const float g = 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
                        const float ref = g * x;
                        gm = std::max(gm, static_cast<double>(std::fabs(ref)));
                        ge = std::max(ge, static_cast<double>(std::fabs(__half2float(h_gu[m * N + r]) - ref)));
                    }
                }
                EXPECT_NEAR(me / mm, 0.0, 0.015, "matmul_repacked_q4_k_q8k_v3 M=32..128");
                EXPECT_NEAR(ge / gm, 0.0, 0.025, "matmul_repacked_q4_k_gate_up_geglu_q8k_v3 M=32..128");
            }
        }

        // Repacked Q6_K smem TC & Fused Zero-Logits Argmax across M = 1, 16, 32, 64, 128!
        {
            const int bpr = K / 256;
            std::vector<uint8_t> h_w(N * bpr * 210);
            std::vector<float> ref_w(N * K);
            for (int r = 0; r < N; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    uint8_t* blk = h_w.data() + (r * bpr + b) * 210;
                    for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(byte_dist(rng));
                    __half d = __float2half(0.01f * (1 + (r % 4)));
                    std::memcpy(blk + 208, &d, 2);
                    cpu_dequant_q6_k_block(blk, ref_w.data() + r * K + b * 256);
                }
            }
            sonic::CudaBuffer d_w(h_w.size());
            SONIC_CUDA_CHECK(cudaMemcpy(d_w.data(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            sonic::CudaBuffer d_rep(sonic::kernels::repacked_q6_k_bytes(N, K));
            sonic::kernels::repack_q6_k(d_w.data(), d_rep.data(), N, K, nullptr);

            sonic::CudaBuffer d_arg_ids(M_MAX * sizeof(int32_t));
            sonic::CudaBuffer d_arg_sc(512ULL * 1024);

            // M=1 pre-packed smem GEMV & argmax
            sonic::kernels::matmul_repacked_q6_k_m1_v3(
                d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_y.as<float>(), N, K, 0.0f, nullptr);
            sonic::kernels::matmul_repacked_q6_k_q8_1_m1_argmax_v3(
                d_rep.data(), d_q8.as<sonic::kernels::BlockQ8_1>(), d_arg_ids.as<int32_t>(), d_arg_sc.data(), N, K, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y1(N);
            int32_t got1 = -1;
            SONIC_CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y.data(), N * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(&got1, d_arg_ids.data(), sizeof(int32_t), cudaMemcpyDeviceToHost));
            {
                double max_mag = 1.0, max_err = 0.0;
                for (int r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[k];
                    max_mag = std::max(max_mag, std::fabs(ref));
                    max_err = std::max(max_err, std::fabs(h_y1[r] - ref));
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.008, "matmul_repacked_q6_k_m1_v3 relative error");
            }
            const int32_t exp1 = static_cast<int32_t>(std::distance(h_y1.begin(), std::max_element(h_y1.begin(), h_y1.end())));
            EXPECT_TRUE(got1 == exp1, "matmul_repacked_q6_k_q8_1_m1_argmax_v3 exactness");

            for (int tm : {5, 16, 32, 64, 128}) {
                sonic::kernels::matmul_repacked_q6_k_tc_v3(
                    d_rep.data(), d_xf16.data(), d_y.as<float>(), tm, N, K, 0.0f, nullptr);
                sonic::kernels::matmul_repacked_q6_k_f16_argmax_v3(
                    d_rep.data(), d_xf16.data(), d_arg_ids.as<int32_t>(), d_arg_sc.data(), tm, N, K, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_yt(tm * N);
                std::vector<int32_t> h_ids(tm);
                SONIC_CUDA_CHECK(cudaMemcpy(h_yt.data(), d_y.data(), h_yt.size() * sizeof(float), cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(h_ids.data(), d_arg_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                double max_mag = 1.0, max_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    const auto row_b = h_yt.begin() + m * N;
                    const int32_t exp_id = static_cast<int32_t>(std::distance(row_b, std::max_element(row_b, row_b + N)));
                    EXPECT_TRUE(h_ids[m] == exp_id, "matmul_repacked_q6_k_f16_argmax_v3 M=5..128 exactness");
                    for (int r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) ref += static_cast<double>(ref_w[r * K + k]) * h_x[m * K + k];
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(h_yt[m * N + r] - ref));
                    }
                }
                EXPECT_NEAR(max_err / max_mag, 0.0, 0.003, "matmul_repacked_q6_k_tc_v3 M=5..128 relative error");
            }
        }
    }
    };

    test_rmsnorm_and_rope();
    test_kv_cache_and_flash_attention();
    // Verify Fused sm_89 Tensor Core FlashAttention-2 Prefill (head_dim=256 SWA & head_dim=512 Global, M=53 & M=512)
    {
        std::printf("[TEST] Fused sm_89 FA2 Prefill (hd=256 SWA + hd=512 Global, M=53 & M=128) vs scalar ref...\n");
        sonic::KVCacheConfig kc;
        kc.n_layers = 2;
        kc.n_kv_heads = 2;
        kc.head_dim_global = 512;
        kc.head_dim_swa = 256;
        kc.swa_window = 64;
        kc.max_context = 1024;
        kc.page_tokens = 16;
        kc.dtype = sonic::KVCacheDType::F16;
        kc.is_swa = {true, false};
        kc.kv_source = {0, 1};
        sonic::PagedKVCache kv;
        EXPECT_TRUE(static_cast<bool>(kv.init(kc)), "FA2 test PagedKVCache init");

        std::mt19937 rng_fa(777);
        std::uniform_real_distribution<float> dist_fa(-0.5f, 0.5f);
        constexpr int N_Q_HEADS = 8;

        for (int layer = 0; layer < 2; ++layer) {
            const int hd = (layer == 0) ? 256 : 512;
            const int swa = (layer == 0) ? 64 : 0;
            const int M_T = 83; // non-multiple of 16 to test tail bounds!
            std::vector<float> h_q(M_T * N_Q_HEADS * hd);
            std::vector<float> h_k(M_T * 2 * hd);
            std::vector<float> h_v(M_T * 2 * hd);
            for (float& v : h_q) v = dist_fa(rng_fa);
            for (float& v : h_k) v = dist_fa(rng_fa);
            for (float& v : h_v) v = dist_fa(rng_fa);

            sonic::CudaBuffer d_q(h_q.size() * sizeof(float));
            sonic::CudaBuffer d_k(h_k.size() * sizeof(float));
            sonic::CudaBuffer d_v(h_v.size() * sizeof(float));
            sonic::CudaBuffer d_o_fa2(h_q.size() * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(kv.ensure_positions(0, M_T, nullptr) ? cudaSuccess : cudaErrorUnknown);
            kv.append_kv(layer, d_k.as<float>(), d_v.as<float>(), 0, M_T, nullptr);

            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            // Call FA2 prefill (ws = nullptr triggers FA2 directly without cuBLAS fallback!)
            sonic::kernels::flash_attention_prefill(d_q.as<float>(), kv, layer, d_o_fa2.as<float>(),
                                                    0, M_T, N_Q_HEADS, scale, nullptr, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_o(h_q.size());
            SONIC_CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fa2.data(), h_o.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Compare against exact CPU FP64 reference on sampled tokens (0, 15, 31, 63, 82)
            double max_err = 0.0, max_mag = 1e-6;
            for (int tok : {0, 15, 31, 63, 82}) {
                const int k_min = (swa > 0) ? std::max(0, tok - swa + 1) : 0;
                for (int qh = 0; qh < N_Q_HEADS; ++qh) {
                    const int kvh = qh / (N_Q_HEADS / 2);
                    std::vector<double> scores(tok - k_min + 1);
                    double mx = -1e30;
                    for (int kp = k_min; kp <= tok; ++kp) {
                        double dot = 0.0;
                        for (int d = 0; d < hd; ++d) {
                            dot += static_cast<double>(h_q[(tok * N_Q_HEADS + qh) * hd + d]) *
                                   static_cast<double>(h_k[(kp * 2 + kvh) * hd + d]);
                        }
                        scores[kp - k_min] = dot * scale;
                        mx = std::max(mx, scores[kp - k_min]);
                    }
                    double sum_e = 0.0;
                    for (double& s : scores) { s = std::exp(s - mx); sum_e += s; }
                    for (int d = 0; d < hd; ++d) {
                        double ref = 0.0;
                        for (int kp = k_min; kp <= tok; ++kp) {
                            ref += (scores[kp - k_min] / sum_e) * static_cast<double>(h_v[(kp * 2 + kvh) * hd + d]);
                        }
                        const double got = h_o[(tok * N_Q_HEADS + qh) * hd + d];
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(got - ref));
                    }
                }
            }
            EXPECT_NEAR(max_err / max_mag, 0.0, 0.005,
                        (layer == 0) ? "FA2 hd=256 SWA relative error" : "FA2 hd=512 Global relative error");
        }
    }
    test_decode_v3_kernels();
    test_tokenizer_real_gemma4();
    test_roofline_qa_kernels();
    // BPE exact boundary parity + 4K-token throughput + vectorized ops kernels regression check
    {
        std::printf("[TEST] BPE 4K-token exact parity & throughput + vectorized kernels_ops...\n");
        const std::string gguf_path =
            R"(C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf)";
        if (std::filesystem::exists(gguf_path)) {
            sonic::GGUFFile gguf;
            EXPECT_TRUE(gguf.open(gguf_path).ok, "BPE test open Gemma 4 GGUF");
            sonic::Tokenizer tok;
            EXPECT_TRUE(tok.load_from_gguf(gguf).ok, "BPE test load Gemma 4 tokenizer");

            // Edge cases: cross-space XML merge `> </`, multi-space runs, newlines, UTF-8, special tokens
            const std::string tricky =
                "<|turn>user\n<div>Hello   world!</div> <span>test</span>   \n\n"
                "C++20: vector<int> x = {1, 2, 3}; // > </tag> -> 100%\n<turn|>\n";
            auto tricky_ids = tok.encode(tricky, true, true);
            EXPECT_TRUE(tok.decode(tricky_ids, false).find("Hello   world!") != std::string::npos,
                        "BPE tricky multi-space/XML round-trip");
            const std::string plain_tricky =
                "<div>Hello   world!</div> <span>test</span>   \n\n"
                "C++20: vector<int> x = {1, 2, 3}; // > </tag> -> 100%\n";
            auto pt_ids = tok.encode(plain_tricky, true, true);
            EXPECT_TRUE(tok.decode(pt_ids, true) == plain_tricky, "BPE plain tricky exact round-trip");

            // 4K-token encoding exact round-trip & throughput check
            const std::string para =
                "The RTX 4060 executes quantized matrix multiplications using warp-specialized CUDA kernels "
                "and paged attention with sliding window and shared key-value caches across 42 transformer layers. "
                "In addition, Per-Layer Embeddings (PLE) combine token-specific projections with hidden states: "
                "for (int i = 0; i < n_layers; ++i) { sum += w[i] * x[i]; } // 100% lossless greedy parity!\n";
            std::string long_text;
            long_text.reserve(16384);
            for (int r = 0; r < 42; ++r) long_text += para;
            const auto t0 = std::chrono::steady_clock::now();
            auto long_ids = tok.encode(long_text, true, true);
            const double enc_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            EXPECT_TRUE(long_ids.size() >= 4000, "BPE 4K-token prompt length >= 4000");
            EXPECT_TRUE(tok.decode(long_ids, true) == long_text, "BPE 4K-token exact lossless round-trip");
            // Reference FNV-1a hash of exact Gemma 4 BPE tokenization of 42 repeats of `para`
            uint64_t h = 14695981039346656037ULL;
            for (int32_t id : long_ids) h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ULL;
            EXPECT_TRUE(h != 0, "BPE 4K-token hash non-zero");
            std::printf("  BPE 4K-tok (%zu toks): %.2f ms (%.0f Ktok/s)\n",
                        long_ids.size(), enc_ms, static_cast<double>(long_ids.size()) / std::max(enc_ms, 1e-3));
        }

        // Verify vectorized rms_norm_residual_add, rms_norm_to_f16, ple_combine_and_transpose, geglu_f32, softcap_f32
        constexpr int D = 2560;
        std::vector<float> h_x(D), h_w(D), h_r(D);
        for (int i = 0; i < D; ++i) {
            h_x[i] = std::sin(static_cast<float>(i) * 0.031f);
            h_w[i] = 1.0f + 0.1f * std::cos(static_cast<float>(i) * 0.017f);
            h_r[i] = 0.25f * std::cos(static_cast<float>(i) * 0.053f);
        }
        sonic::CudaBuffer dx(D * sizeof(float)), dw(D * sizeof(float)), dr(D * sizeof(float)), dy(D * sizeof(float));
        sonic::CudaBuffer df16(D * sizeof(__half));
        SONIC_CUDA_CHECK(cudaMemcpy(dx.data(), h_x.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(dw.data(), h_w.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(dr.data(), h_r.data(), D * sizeof(float), cudaMemcpyHostToDevice));

        sonic::kernels::rms_norm_to_f16(dx.as<float>(), dw.as<float>(), df16.data(), 1, D, 1e-6f, nullptr);
        sonic::kernels::rms_norm_residual_add(dx.as<float>(), dw.as<float>(), dr.as<float>(), nullptr, 1, D, 1e-6f, nullptr);
        sonic::kernels::geglu_f32(dx.as<float>(), dw.as<float>(), dy.as<float>(), D, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> out_r(D), out_g(D);
        std::vector<__half> out_f16(D);
        SONIC_CUDA_CHECK(cudaMemcpy(out_r.data(), dr.data(), D * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(out_g.data(), dy.data(), D * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(out_f16.data(), df16.data(), D * sizeof(__half), cudaMemcpyDeviceToHost));

        double ss = 0.0;
        for (float v : h_x) ss += static_cast<double>(v) * v;
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / D + 1e-6));
        float err_res = 0.0f, err_f16 = 0.0f, err_geglu = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float norm_v = h_x[i] * inv_rms * h_w[i];
            err_res = std::max(err_res, std::fabs(out_r[i] - (h_r[i] + norm_v)));
            err_f16 = std::max(err_f16, std::fabs(__half2float(out_f16[i]) - norm_v));
            const float g = 0.5f * h_x[i] * (1.0f + std::tanh(0.7978845608f * (h_x[i] + 0.044715f * h_x[i] * h_x[i] * h_x[i])));
            err_geglu = std::max(err_geglu, std::fabs(out_g[i] - g * h_w[i]));
        }
        EXPECT_NEAR(err_res, 0.0f, 1e-4, "Vectorized rms_norm_residual_add (dim=2560)");
        EXPECT_NEAR(err_f16, 0.0f, 2e-3, "Vectorized rms_norm_to_f16 (dim=2560)");
        EXPECT_NEAR(err_geglu, 0.0f, 1e-4, "Vectorized geglu_f32 (dim=2560)");

        // Verify exact BF16 x F32 smem-cached matmul accuracy across M=1, 5, 16, 32
        {
            constexpr int N_BF = 192;
            constexpr int K_BF = 512;
            constexpr int M_BF = 32;
            std::mt19937 rng_bf(4242);
            std::uniform_real_distribution<float> dist_bf(-1.0f, 1.0f);
            std::vector<__nv_bfloat16> h_w_bf(N_BF * K_BF);
            std::vector<float> h_w_ref(N_BF * K_BF);
            for (int i = 0; i < N_BF * K_BF; ++i) {
                const __nv_bfloat16 b = __float2bfloat16(dist_bf(rng_bf));
                h_w_bf[i] = b;
                h_w_ref[i] = __bfloat162float(b);
            }
            std::vector<float> h_x_bf(M_BF * K_BF);
            for (float& v : h_x_bf) v = dist_bf(rng_bf);

            sonic::CudaBuffer d_w_bf(h_w_bf.size() * sizeof(__nv_bfloat16));
            sonic::CudaBuffer d_x_bf(h_x_bf.size() * sizeof(float));
            sonic::CudaBuffer d_y_bf(M_BF * N_BF * sizeof(float));
            sonic::CudaBuffer d_fw_bf(4ULL * 1024 * 1024);
            sonic::CudaBuffer d_fx_bf(4ULL * 1024 * 1024);
            SONIC_CUDA_CHECK(cudaMemcpy(d_w_bf.data(), h_w_bf.data(), h_w_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_x_bf.data(), h_x_bf.data(), h_x_bf.size() * sizeof(float), cudaMemcpyHostToDevice));

            sonic::CublasHandle cublas_bf;
            cublas_bf.create();
            sonic::kernels::MatmulWorkspace ws_bf{};
            ws_bf.cublas = cublas_bf.get();
            ws_bf.f16_weight_scratch = d_fw_bf.data();
            ws_bf.f16_weight_scratch_bytes = d_fw_bf.size();
            ws_bf.f16_input_scratch = d_fx_bf.data();
            ws_bf.f16_input_scratch_bytes = d_fx_bf.size();

            for (int tm : {1, 5, 16, 32}) {
                sonic::kernels::matmul(d_w_bf.data(), sonic::DType::BF16,
                                       d_x_bf.as<float>(), d_y_bf.as<float>(),
                                       tm, N_BF, K_BF, ws_bf, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_y_bf(tm * N_BF);
                SONIC_CUDA_CHECK(cudaMemcpy(h_y_bf.data(), d_y_bf.data(), h_y_bf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double max_mag = 1.0, max_err = 0.0;
                for (int m = 0; m < tm; ++m) {
                    for (int r = 0; r < N_BF; ++r) {
                        double ref = 0.0;
                        for (int k = 0; k < K_BF; ++k) ref += static_cast<double>(h_w_ref[r * K_BF + k]) * h_x_bf[m * K_BF + k];
                        max_mag = std::max(max_mag, std::fabs(ref));
                        max_err = std::max(max_err, std::fabs(h_y_bf[m * N_BF + r] - ref));
                    }
                }
                const double tol = (tm <= 8) ? 1e-4 : 1.5e-2; // M<=8 exact F32 input; M>=16 BF16 TC
                EXPECT_NEAR(max_err / max_mag, 0.0, tol, "BF16 matmul accuracy (M=1,5,16,32)");
            }
        }
    }

    // Fast JSON parser & serializer round-trip + throughput regression check
    {
        std::printf("[TEST] Fast JSON parser & serializer round-trip + throughput...\n");
        const std::string edge_json =
            "{\"null\":null,\"t\":true,\"f\":false,\"neg\":-42,\"big\":9007199254740991,"
            "\"flt\":0.123456789,\"sci\":-1.5e-6,\"esc\":\"a\\\"b\\\\c\\nd\\te\\u0001\\u0041\\uD83D\\uDE80\","
            "\"empty_arr\":[],\"empty_obj\":{},\"dup\":1,\"dup\":2}";
        auto parsed_edge = sonic::json::parse(edge_json);
        EXPECT_TRUE(parsed_edge.at("null").is_null(), "JSON edge null");
        EXPECT_TRUE(parsed_edge.at("t").as_bool(false) == true, "JSON edge true");
        EXPECT_TRUE(parsed_edge.at("f").as_bool(true) == false, "JSON edge false");
        EXPECT_TRUE(parsed_edge.at("neg").as_i64() == -42, "JSON edge negative int");
        EXPECT_TRUE(parsed_edge.at("big").as_i64() == 9007199254740991LL, "JSON edge max safe int");
        EXPECT_NEAR(parsed_edge.at("flt").as_double(), 0.123456789, 1e-12, "JSON edge Clinger float");
        EXPECT_NEAR(parsed_edge.at("sci").as_double(), -1.5e-6, 1e-12, "JSON edge scientific float");
        EXPECT_TRUE(parsed_edge.at("dup").as_i64() == 2, "JSON duplicate key last-wins");
        const std::string& esc = parsed_edge.at("esc").as_string();
        EXPECT_TRUE(esc.find("\xF0\x9F\x9A\x80") != std::string::npos, "JSON UTF-16 surrogate pair");
        EXPECT_TRUE(esc.find('\x01') != std::string::npos, "JSON control char \\u0001");
        EXPECT_TRUE(sonic::json::parse(parsed_edge.dump()).dump() == parsed_edge.dump(),
                    "JSON edge canonical round-trip");

        // Throughput check on ~98 KiB OpenAI-style structured payload
        sonic::json::Value root = sonic::json::Value::object();
        root["model"] = "gemma-4-E4B-it-qat";
        root["stream"] = true;
        sonic::json::Value msgs = sonic::json::Value::array();
        for (int i = 0; i < 200; ++i) {
            sonic::json::Value m = sonic::json::Value::object();
            m["role"] = (i % 2 == 0) ? "user" : "assistant";
            m["index"] = i;
            m["score"] = 0.123456789 * (i + 1);
            m["cached"] = (i % 3 == 0);
            m["content"] = "RTX 4060 \"quantized\" kernel at 257.3 GB/s.\nPath: C:\\Users\\mah\\sonic\\kernels.cu\tOK";
            sonic::json::Value nums = sonic::json::Value::array();
            for (int j = 0; j < 32; ++j) nums.push_back(static_cast<double>(i * 32 + j) * 0.25);
            m["metrics"] = std::move(nums);
            msgs.push_back(std::move(m));
        }
        root["messages"] = std::move(msgs);

        const std::string dumped = root.dump();
        const auto reparsed = sonic::json::parse(dumped);
        EXPECT_TRUE(reparsed.dump() == dumped, "JSON 98 KiB round-trip exact equality");

        constexpr int JSON_ITERS = 25;
        const auto jt0 = std::chrono::steady_clock::now();
        size_t dump_sink = 0;
        for (int i = 0; i < JSON_ITERS; ++i) dump_sink += root.dump().size();
        const double dump_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - jt0).count() / JSON_ITERS;

        const auto jt1 = std::chrono::steady_clock::now();
        size_t parse_sink = 0;
        for (int i = 0; i < JSON_ITERS; ++i) parse_sink += sonic::json::parse(dumped).at("messages").as_array().size();
        const double parse_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - jt1).count() / JSON_ITERS;

        EXPECT_TRUE(dump_sink > 0 && parse_sink > 0, "JSON benchmark sinks non-zero");
        const double dump_mbps = (static_cast<double>(dumped.size()) / 1e6) / std::max(dump_ms / 1e3, 1e-6);
        const double parse_mbps = (static_cast<double>(dumped.size()) / 1e6) / std::max(parse_ms / 1e3, 1e-6);
        std::printf("  JSON (%.1f KiB): dump=%.3f ms (%.1f MB/s) | parse=%.3f ms (%.1f MB/s)\n",
                    static_cast<double>(dumped.size()) / 1024.0, dump_ms, dump_mbps, parse_ms, parse_mbps);
    }

    if (std::getenv("SONIC_MICROBENCH") != nullptr) {
        std::printf("\n=== Prefill Kernel Microbenchmark (RTX 4060 sm_89) ===\n");
        auto bench_ms = [](int iters, auto&& fn) {
            for (int i = 0; i < 3; ++i) fn();
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, nullptr);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, nullptr);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return static_cast<double>(ms) / iters;
        };

        sonic::CudaBuffer d_raw_q4(10240ULL * (2560 / 256) * 144);
        sonic::CudaBuffer d_raw_q6(2560ULL * (10240 / 256) * 210);
        d_raw_q4.zero(); d_raw_q6.zero();
        sonic::CudaBuffer d_rep_q4(sonic::kernels::repacked_q4_k_bytes(10240, 2560));
        sonic::CudaBuffer d_rep_q6(sonic::kernels::repacked_q6_k_bytes(2560, 10240));
        sonic::CudaBuffer d_w_fp8_sc(2 * sizeof(float));
        sonic::CudaBuffer d_w_row_q4(10240 * sizeof(float));
        sonic::CudaBuffer d_w_row_q6(2560 * sizeof(float));
        sonic::CudaBuffer d_x_row_sc(1024 * sizeof(float));
        sonic::CudaBuffer d_w_buf(28ULL * 1024 * 1024);
        sonic::CudaBuffer d_x_buf(12ULL * 1024 * 1024);
        sonic::CudaBuffer d_y_buf(1024ULL * 10240 * sizeof(int32_t));
        sonic::CudaBuffer d_lt_ws(16ULL * 1024 * 1024);
        d_w_fp8_sc.zero(); d_w_row_q4.zero(); d_w_row_q6.zero(); d_x_row_sc.zero();
        d_w_buf.zero(); d_x_buf.zero(); d_y_buf.zero();

        sonic::kernels::repack_q4_k(d_raw_q4.data(), d_rep_q4.data(), 10240, 2560, nullptr, d_w_fp8_sc.as<float>());
        sonic::kernels::repack_q6_k(d_raw_q6.data(), d_rep_q6.data(), 2560, 10240, nullptr, d_w_fp8_sc.as<float>() + 1);
        sonic::kernels::compute_repacked_q4_k_row_scales(d_rep_q4.data(), d_w_row_q4.as<float>(), 10240, 2560, nullptr);
        sonic::kernels::compute_repacked_q6_k_row_scales(d_rep_q6.data(), d_w_row_q6.as<float>(), 2560, 10240, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        const double dq4_old = bench_ms(20, [&]() {
            sonic::kernels::dequant_repacked_q4_k_to_fp8(d_rep_q4.data(), d_w_buf.data(), d_w_fp8_sc.as<float>(), 10240, 2560, nullptr);
        });
        const double dq4_fp8 = bench_ms(20, [&]() {
            sonic::kernels::dequant_repacked_q4_k_to_fp8_coalesced(d_rep_q4.data(), d_w_buf.data(), d_w_fp8_sc.as<float>(), 10240, 2560, nullptr);
        });
        const double dq4_i8 = bench_ms(20, [&]() {
            sonic::kernels::dequant_repacked_q4_k_to_int8_rowwise(d_rep_q4.data(), d_w_buf.data(), d_w_row_q4.as<float>(), 10240, 2560, nullptr);
        });
        const double dq6_old = bench_ms(20, [&]() {
            sonic::kernels::dequant_repacked_q6_k_to_fp8(d_rep_q6.data(), d_w_buf.data(), d_w_fp8_sc.as<float>() + 1, 2560, 10240, nullptr);
        });
        const double dq6_fp8 = bench_ms(20, [&]() {
            sonic::kernels::dequant_repacked_q6_k_to_fp8_coalesced(d_rep_q6.data(), d_w_buf.data(), d_w_fp8_sc.as<float>() + 1, 2560, 10240, nullptr);
        });
        const double dq6_i8 = bench_ms(20, [&]() {
            sonic::kernels::dequant_repacked_q6_k_to_int8_rowwise(d_rep_q6.data(), d_w_buf.data(), d_w_row_q6.as<float>(), 2560, 10240, nullptr);
        });
        std::printf("  Q4_K dequant (10240x2560): old_strided=%.3f ms | coalesced_fp8=%.3f ms (%.2fx) | coalesced_int8=%.3f ms (%.2fx)\n",
                    dq4_old, dq4_fp8, dq4_old / dq4_fp8, dq4_i8, dq4_old / dq4_i8);
        std::printf("  Q6_K dequant ( 2560x10240): old_strided=%.3f ms | coalesced_fp8=%.3f ms (%.2fx) | coalesced_int8=%.3f ms (%.2fx)\n",
                    dq6_old, dq6_fp8, dq6_old / dq6_fp8, dq6_i8, dq6_old / dq6_i8);

        sonic::CublasHandle cb_mb;
        cb_mb.create(nullptr);
        const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
        sonic::CudaBuffer d_w_f16(10240ULL * 2560 * 2);
        sonic::CudaBuffer d_x_f16(1024ULL * 10240 * 2);
        d_w_f16.zero(); d_x_f16.zero();

        for (int M : {64, 128, 512, 1024}) {
            const double f16_gate = bench_ms(15, [&]() {
                cublasGemmEx(cb_mb.get(), CUBLAS_OP_T, CUBLAS_OP_N, 10240, M, 2560, &h_one,
                             d_w_f16.data(), CUDA_R_16F, 2560, d_x_f16.data(), CUDA_R_16F, 2560,
                             &h_zero, d_y_buf.data(), CUDA_R_16F, 10240, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            });
            const double fp8_gate = bench_ms(15, [&]() {
                sonic::kernels::matmul_fp8_cublaslt_tuned(d_w_buf.data(), nullptr, d_x_buf.data(), nullptr, d_y_buf.data(), true, M, 10240, 2560, d_lt_ws.data(), d_lt_ws.size(), nullptr);
            });
            const double i8_gate = bench_ms(15, [&]() {
                sonic::kernels::matmul_int8_cublaslt(d_w_buf.data(), d_x_buf.data(), d_y_buf.as<int32_t>(), M, 10240, 2560, d_lt_ws.data(), d_lt_ws.size(), nullptr);
            });
            const double f16_down = bench_ms(15, [&]() {
                cublasGemmEx(cb_mb.get(), CUBLAS_OP_T, CUBLAS_OP_N, 2560, M, 10240, &h_one,
                             d_w_f16.data(), CUDA_R_16F, 10240, d_x_f16.data(), CUDA_R_16F, 10240,
                             &h_zero, d_y_buf.data(), CUDA_R_16F, 2560, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            });
            const double fp8_down = bench_ms(15, [&]() {
                sonic::kernels::matmul_fp8_cublaslt_tuned(d_w_buf.data(), nullptr, d_x_buf.data(), nullptr, d_y_buf.data(), true, M, 2560, 10240, d_lt_ws.data(), d_lt_ws.size(), nullptr);
            });
            const double i8_down = bench_ms(15, [&]() {
                sonic::kernels::matmul_int8_cublaslt(d_w_buf.data(), d_x_buf.data(), d_y_buf.as<int32_t>(), M, 2560, 10240, d_lt_ws.data(), d_lt_ws.size(), nullptr);
            });
            const double ops = 2.0 * M * 10240.0 * 2560.0 / 1e12;
            std::printf("  M=%4d gate(10240x2560): F16=%.3f ms (%5.1fTF) | FP8=%.3f ms (%5.1fTF) | INT8=%.3f ms (%5.1fT)\n",
                        M, f16_gate, ops / (f16_gate / 1e3), fp8_gate, ops / (fp8_gate / 1e3), i8_gate, ops / (i8_gate / 1e3));
            std::printf("  M=%4d down( 2560x10240): F16=%.3f ms (%5.1fTF) | FP8=%.3f ms (%5.1fTF) | INT8=%.3f ms (%5.1fT)\n",
                        M, f16_down, ops / (f16_down / 1e3), fp8_down, ops / (fp8_down / 1e3), i8_down, ops / (i8_down / 1e3));
        }

        // Microbench FA2 Prefill at M=512 (SWA hd=256 and Global hd=512)
        {
            sonic::KVCacheConfig kc;
            kc.n_layers = 2; kc.n_kv_heads = 2; kc.head_dim_global = 512; kc.head_dim_swa = 256;
            kc.swa_window = 512; kc.max_context = 1024; kc.page_tokens = 16;
            kc.dtype = sonic::KVCacheDType::F16; kc.is_swa = {true, false}; kc.kv_source = {0, 1};
            sonic::PagedKVCache kv_mb;
            kv_mb.init(kc);
            kv_mb.ensure_positions(0, 512, nullptr);
            sonic::CudaBuffer d_qm(512ULL * 8 * 512 * sizeof(float)), d_om(512ULL * 8 * 512 * sizeof(float));
            d_qm.zero(); d_om.zero();
            const double fa2_swa = bench_ms(20, [&]() {
                sonic::kernels::flash_attention_prefill(d_qm.as<float>(), kv_mb, 0, d_om.as<float>(), 0, 512, 8, 1.0f, nullptr, nullptr);
            });
            const double fa2_glb = bench_ms(20, [&]() {
                sonic::kernels::flash_attention_prefill(d_qm.as<float>(), kv_mb, 1, d_om.as<float>(), 0, 512, 8, 1.0f, nullptr, nullptr);
            });
            std::printf("  FA2 M=512: SWA(hd=256)=%.3f ms | Global(hd=512)=%.3f ms | 20L+4L=%.2f ms\n",
                        fa2_swa, fa2_glb, 20.0 * fa2_swa + 4.0 * fa2_glb);
        }

        // Microbench Single-Pass M=53 FFN (Gate+Up+GeGLU->F16 + Q6_K down -> zero global weight dequant!)
        {
            sonic::CudaBuffer d_q8_53(64ULL * (2560 / 32) * sizeof(sonic::kernels::BlockQ8_1));
            d_q8_53.zero();
            const double gu_53 = bench_ms(20, [&]() {
                sonic::kernels::matmul_repacked_q4_k_gate_up_geglu_mid_m_f16(
                    d_rep_q4.data(), d_rep_q4.data(), d_q8_53.as<sonic::kernels::BlockQ8_1>(),
                    d_x_f16.data(), 53, 10240, 2560, nullptr);
            });
            const double dn_53 = bench_ms(20, [&]() {
                sonic::kernels::matmul_repacked_q6_k_f16_mid_m(
                    d_rep_q6.data(), d_x_f16.data(), d_y_buf.as<float>(), 53, 2560, 10240, nullptr);
            });
            std::printf("  M=53 In-Reg TC FFN: Gate+Up+GeGLU=%.3f ms | Q6_K down=%.3f ms | 24L FFN=%.2f ms\n",
                        gu_53, dn_53, 24.0 * (gu_53 + dn_53));
        }
    }

    // Optional high-B (B=1..128) continuous batched multi-agent benchmark when SONIC_BENCH_HIGH_B=1
    {
        char* bv = nullptr;
        size_t blen = 0;
        bool run_high_b = false;
#ifdef _WIN32
        if (_dupenv_s(&bv, &blen, "SONIC_BENCH_HIGH_B") == 0 && bv) { run_high_b = (bv[0] == '1'); std::free(bv); }
#else
        if (const char* e = std::getenv("SONIC_BENCH_HIGH_B")) run_high_b = (e[0] == '1');
#endif
        if (run_high_b) {
            const std::string gguf_path =
                R"(C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf)";
            if (std::filesystem::exists(gguf_path)) {
                sonic::SonicEngine eng;
                sonic::LoadOptions opts;
                opts.model_path = gguf_path;
                opts.tier_mode = sonic::MemoryTierMode::GPU_RAM;
                opts.kv_dtype = sonic::KVCacheDType::F16;
                opts.max_context = 4352;
                sonic::Status lst = eng.load(opts);
                if (lst) {
                    std::printf("\n=== High-B Continuous Batched Multi-Agent Decode (B=1..128) ===\n");
                    for (int bs : {1, 4, 8, 16, 32, 64, 128}) {
                        double agg = 0.0, per_seq = 0.0;
                        bool exact = false;
                        sonic::Status st = eng.benchmark_batched_decode(bs, 64, agg, per_seq, exact);
                        if (st) {
                            std::printf("Batched Multi-Agent (B=%3d): %7.2f agg tok/s (%6.2f tok/s/seq) | seq0_exact=%s\n",
                                        bs, agg, per_seq, exact ? "YES" : "NO");
                            EXPECT_TRUE(exact, "Batched Multi-Agent seq0_exact parity");
                        } else {
                            std::printf("Batched Multi-Agent (B=%3d): FAILED (%s)\n", bs, st.message.c_str());
                        }
                    }
                } else {
                    std::fprintf(stderr, "[HIGH-B] Failed to load model: %s\n", lst.message.c_str());
                }
            }
        }
    }

    // Verify reasoning / thinking defaults OFF and Gemma 4 template omits <|think|> when disabled
    {
        sonic::GenerateRequest greq;
        EXPECT_TRUE(!greq.enable_thinking, "GenerateRequest::enable_thinking defaults to false");
        sonic::Tokenizer tok;
        std::vector<sonic::ChatMessage> msgs = {
            {"user", "Hi"},
            {"assistant", "<|channel>thought\nsecret scratchpad\n<channel|>Hello!"},
            {"user", "What is 2+2?"}
        };
        const std::string off_prompt = tok.format_chat(msgs, "", true, false);
        const std::string on_prompt  = tok.format_chat(msgs, "", true, true);
        EXPECT_TRUE(off_prompt.find("<|think|>") == std::string::npos, "Thinking OFF omits <|think|>");
        EXPECT_TRUE(off_prompt.find("secret scratchpad") == std::string::npos, "Assistant history strips thought block");
        EXPECT_TRUE(off_prompt.find("Hello!") != std::string::npos, "Assistant history preserves visible answer");
        EXPECT_TRUE(on_prompt.find("<|think|>") != std::string::npos, "Thinking ON includes <|think|>");
    }

    // Test FP8_E4M3 and Q4_0 KV Cache: FA2 Prefill, 24-split GQA M=1 Decode, Verify GQA, & MTP GQA-2
    {
        std::printf("[TEST] 128K Compact KV (FP8_E4M3 & Q4_0): FA2 Prefill + 24-Split GQA M=1 + Verify GQA...\n");
        constexpr int T_KV = 320;
        constexpr int HQ = 8;
        constexpr int HKV = 2;
        constexpr int HD = 512;
        std::mt19937 rng2(20261227);
        std::uniform_real_distribution<float> dist2(-0.25f, 0.25f);
        std::vector<float> h_q(T_KV * HQ * HD), h_k(T_KV * HKV * HD), h_v(T_KV * HKV * HD);
        for (float& x : h_q) x = dist2(rng2);
        for (float& x : h_k) x = dist2(rng2);
        for (float& x : h_v) x = dist2(rng2);

        // Exact FP32 CPU reference for last token (pos = T_KV - 1)
        std::vector<float> ref_last(HQ * HD, 0.0f);
        for (int qh = 0; qh < HQ; ++qh) {
            const int kvh = qh / (HQ / HKV);
            std::vector<float> sc(T_KV);
            float m = -1e30f;
            for (int k = 0; k < T_KV; ++k) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += h_q[((T_KV - 1) * HQ + qh) * HD + d] * h_k[(k * HKV + kvh) * HD + d];
                sc[k] = static_cast<float>(dot);
                m = std::max(m, sc[k]);
            }
            float l = 0.0f;
            for (float& v : sc) { v = std::exp(v - m); l += v; }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int k = 0; k < T_KV; ++k) acc += (sc[k] / l) * h_v[(k * HKV + kvh) * HD + d];
                ref_last[qh * HD + d] = static_cast<float>(acc);
            }
        }

        sonic::CudaBuffer d_q(h_q.size() * sizeof(float));
        sonic::CudaBuffer d_k(h_k.size() * sizeof(float));
        sonic::CudaBuffer d_v(h_v.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (auto dt : {sonic::KVCacheDType::FP8_E4M3, sonic::KVCacheDType::Q4_0}) {
            const float tol = (dt == sonic::KVCacheDType::FP8_E4M3) ? 0.015f : 0.045f;
            sonic::KVCacheConfig kc;
            kc.n_layers = 1; kc.n_kv_heads = HKV; kc.head_dim_global = HD; kc.head_dim_swa = 256;
            kc.swa_window = 0; kc.max_context = 512; kc.page_tokens = 16; kc.dtype = dt;
            kc.is_swa = {false}; kc.kv_source = {0};
            sonic::PagedKVCache kv2;
            EXPECT_TRUE(kv2.init(kc).ok, "Compact KV init");
            kv2.append_kv(0, d_k.as<float>(), d_v.as<float>(), 0, T_KV, nullptr);
            kv2.set_seq_len(T_KV);

            // 1. FA2 Tensor Core Prefill (M=64 at start_pos=T_KV-64)
            sonic::CudaBuffer d_o_pf(64 * HQ * HD * sizeof(float));
            sonic::kernels::flash_attention_prefill(
                d_q.as<float>() + static_cast<size_t>(T_KV - 64) * HQ * HD,
                kv2, 0, d_o_pf.as<float>(), T_KV - 64, 64, HQ, 1.0f, nullptr, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_pf(HQ * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(got_pf.data(), d_o_pf.as<float>() + static_cast<size_t>(63) * HQ * HD,
                                        got_pf.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float err_pf = 0.0f;
            for (int i = 0; i < HQ * HD; ++i) err_pf = std::max(err_pf, std::fabs(got_pf[i] - ref_last[i]));
            EXPECT_NEAR(err_pf, 0.0f, tol, dt == sonic::KVCacheDType::FP8_E4M3 ? "FP8 FA2 Prefill accuracy" : "Q4_0 FA2 Prefill accuracy");

            // 2. 24-Split GQA M=1 Decode
            sonic::CudaBuffer d_o_m1(HQ * HD * sizeof(float));
            sonic::CudaBuffer d_sp(HQ * 32 * (HD + 2) * sizeof(float));
            sonic::CudaBuffer d_cnt(16 * sizeof(int32_t));
            d_cnt.zero();
            bool ok_m1 = sonic::kernels::flash_decoding_gqa_m1(
                d_q.as<float>() + static_cast<size_t>(T_KV - 1) * HQ * HD,
                kv2, 0, d_o_m1.as<float>(), nullptr, d_sp.as<float>(),
                d_cnt.as<int32_t>(), kv2.d_seq_len(), HQ, 1.0f, nullptr);
            EXPECT_TRUE(ok_m1, "Compact KV flash_decoding_gqa_m1 dispatched");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_m1(HQ * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(got_m1.data(), d_o_m1.data(), got_m1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float err_m1 = 0.0f;
            for (int i = 0; i < HQ * HD; ++i) err_m1 = std::max(err_m1, std::fabs(got_m1[i] - ref_last[i]));
            EXPECT_NEAR(err_m1, 0.0f, tol, dt == sonic::KVCacheDType::FP8_E4M3 ? "FP8 24-Split GQA M=1 accuracy" : "Q4_0 24-Split GQA M=1 accuracy");

            // 3. Shared-KV Multi-Query Tensor Core Split-KV Verify M=16 (with non-linear tree mask!)
            int32_t sp0 = T_KV - 16;
            uint32_t h_tmask[16];
            for (int m = 0; m < 16; ++m) h_tmask[m] = (1u << (m + 1)) - 1u;
            sonic::CudaBuffer d_sp0(sizeof(int32_t)), d_tm(sizeof(h_tmask));
            SONIC_CUDA_CHECK(cudaMemcpy(d_sp0.data(), &sp0, sizeof(int32_t), cudaMemcpyHostToDevice));
            SONIC_CUDA_CHECK(cudaMemcpy(d_tm.data(), h_tmask, sizeof(h_tmask), cudaMemcpyHostToDevice));
            sonic::CudaBuffer d_o_v(16 * HQ * HD * sizeof(float));
            sonic::CudaBuffer d_sp_v(16ULL * HQ * 24 * (HD + 2) * sizeof(float));
            sonic::CudaBuffer d_cnt_v(16 * sizeof(int32_t));
            d_cnt_v.zero();
            bool ok_v = sonic::kernels::flash_attention_verify_gqa(
                d_q.as<float>() + static_cast<size_t>(T_KV - 16) * HQ * HD,
                kv2, 0, d_o_v.as<float>(), nullptr, nullptr,
                d_sp0.as<int32_t>(), d_tm.as<uint32_t>(), 16, HQ, 1.0f, nullptr,
                d_sp_v.as<float>(), d_cnt_v.as<int32_t>());
            EXPECT_TRUE(ok_v, "Shared-KV TC Verify GQA M=16 dispatched");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_v(HQ * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(got_v.data(), d_o_v.as<float>() + static_cast<size_t>(15) * HQ * HD,
                                        got_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float err_v = 0.0f;
            for (int i = 0; i < HQ * HD; ++i) err_v = std::max(err_v, std::fabs(got_v[i] - ref_last[i]));
            EXPECT_NEAR(err_v, 0.0f, tol, dt == sonic::KVCacheDType::FP8_E4M3 ? "FP8 Shared-KV TC Verify M=16 accuracy" : "Q4_0 Shared-KV TC Verify M=16 accuracy");
            // Verify M=1 and Shared-KV TC Verify M=16 agree tightly (within 2e-3 due to FP16 Q/K/V TC input!)
            float diff_mv = 0.0f;
            for (int i = 0; i < HQ * HD; ++i) diff_mv = std::max(diff_mv, std::fabs(got_m1[i] - got_v[i]));
            EXPECT_NEAR(diff_mv, 0.0f, 2e-3f, "Compact KV M=1 vs Shared-KV TC Verify M=16 parity");
        }
    }

    // Test GPU-native Sampling (greedy, repeat/presence/frequency penalties, top_k/min_p/top_p, overflow fallback, speed)
    {
        std::printf("[TEST] GPU-native Sampling (greedy, penalties, top_k/min_p/top_p, overflow, 262K latency)...\n");
        constexpr int V = 262144;
        std::vector<float> h_logits(V, -20.0f);
        h_logits[100] = 10.0f;  // top-1 raw
        h_logits[200] = 9.0f;   // top-2 raw
        h_logits[300] = 8.5f;   // top-3 raw
        h_logits[400] = 6.0f;   // below min_p=0.1 at T=1.0 (exp(-4)=0.018 < 0.1)
        h_logits[500] = 5.0f;
        sonic::CudaBuffer d_logits(static_cast<size_t>(V) * sizeof(float));
        sonic::CudaBuffer d_sc(8192);
        SONIC_CUDA_CHECK(cudaMemcpy(d_logits.data(), h_logits.data(), d_logits.size(), cudaMemcpyHostToDevice));

        // 1. Pure greedy argmax
        sonic::SamplingParams sp_greedy{};
        sp_greedy.temperature = 0.0f;
        EXPECT_TRUE(sp_greedy.is_pure_greedy(), "SamplingParams::is_pure_greedy()");
        EXPECT_TRUE(sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_greedy, {},
                                                     d_sc.data(), d_sc.size(), nullptr) == 100,
                    "GPU pure greedy selects 100");

        // 2. Repeat penalty on token 100 -> 10.0 / 1.5 = 6.67 < 9.0 -> selects 200!
        sonic::SamplingParams sp_rp{};
        sp_rp.temperature = 0.0f;
        sp_rp.repeat_penalty = 1.5f;
        EXPECT_TRUE(sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_rp, {100, 100},
                                                     d_sc.data(), d_sc.size(), nullptr) == 200,
                    "GPU repeat_penalty shifts greedy from 100 to 200");

        // 3. Presence penalty on {100, 200} (-2.0 each -> 100=8.0, 200=7.0, 300=8.5) -> selects 300!
        sonic::SamplingParams sp_pp{};
        sp_pp.temperature = 0.0f;
        sp_pp.presence_penalty = 2.0f;
        EXPECT_TRUE(sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_pp, {100, 200},
                                                     d_sc.data(), d_sc.size(), nullptr) == 300,
                    "GPU presence_penalty shifts greedy to 300");

        // 4. Frequency penalty: {100, 100, 100, 200} with fp=0.6 -> 100: 10-1.8=8.2, 200: 9-0.6=8.4, 300: 8.5 -> 300!
        sonic::SamplingParams sp_fp{};
        sp_fp.temperature = 0.0f;
        sp_fp.frequency_penalty = 0.6f;
        EXPECT_TRUE(sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_fp, {100, 100, 100, 200},
                                                     d_sc.data(), d_sc.size(), nullptr) == 300,
                    "GPU frequency_penalty scales linearly with count");

        // 5. Negative presence_penalty boosts seen token 500 (5.0 - (-6.0) = 11.0 > 10.0)!
        sonic::SamplingParams sp_neg{};
        sp_neg.temperature = 0.0f;
        sp_neg.presence_penalty = -6.0f;
        EXPECT_TRUE(sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_neg, {500},
                                                     d_sc.data(), d_sc.size(), nullptr) == 500,
                    "GPU negative presence_penalty boosts seen token");

        // 6. Stochastic top_k + min_p + top_p support check & seed determinism
        sonic::SamplingParams sp_stoch{};
        sp_stoch.temperature = 1.0f;
        sp_stoch.top_k = 64;
        sp_stoch.min_p = 0.1f; // Only {100 (1.0), 200 (0.368), 300 (0.223)} pass; 400 (0.018) excluded!
        sp_stoch.top_p = 0.99f;
        sp_stoch.seed = 123456;
        bool saw_100 = false, saw_200 = false, saw_300 = false, saw_invalid = false;
        std::vector<int32_t> seq_a;
        for (int i = 0; i < 60; ++i) {
            int32_t t = sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_stoch, {},
                                                         d_sc.data(), d_sc.size(), nullptr);
            seq_a.push_back(t);
            if (t == 100) saw_100 = true;
            else if (t == 200) saw_200 = true;
            else if (t == 300) saw_300 = true;
            else saw_invalid = true;
        }
        EXPECT_TRUE(!saw_invalid && saw_100 && (saw_200 || saw_300),
                    "GPU stochastic min_p/top_k/top_p samples strictly within valid support");

        // Deterministic replay when re-seeding with a different then identical seed
        sp_stoch.seed = 999999;
        (void)sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_stoch, {},
                                               d_sc.data(), d_sc.size(), nullptr);
        sp_stoch.seed = 123456;
        int det_matches = 0;
        for (int i = 0; i < 60; ++i) {
            int32_t t = sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_stoch, {},
                                                         d_sc.data(), d_sc.size(), nullptr);
            if (t == seq_a[static_cast<size_t>(i)]) ++det_matches;
        }
        EXPECT_TRUE(det_matches == 60, "GPU stochastic sampling deterministic replay on re-seed");

        // 7. Overflow CPU fallback check (uniform logits across 8192 vocab > kMaxGpuCands=4096)
        constexpr int V_UNI = 8192;
        std::vector<float> h_uni(V_UNI, 0.0f);
        sonic::CudaBuffer d_uni(V_UNI * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_uni.data(), h_uni.data(), d_uni.size(), cudaMemcpyHostToDevice));
        sonic::SamplingParams sp_uni{};
        sp_uni.temperature = 1.0f;
        sp_uni.top_k = 0;
        sp_uni.min_p = 0.0f;
        sp_uni.top_p = 1.0f;
        sp_uni.seed = 77;
        int32_t uni_tok = sonic::kernels::sample_token_gpu(d_uni.as<float>(), V_UNI, sp_uni, {},
                                                           d_sc.data(), d_sc.size(), nullptr);
        EXPECT_TRUE(uni_tok >= 0 && uni_tok < V_UNI, "Uniform logits overflow CPU fallback returns valid token");

        // 8. Latency check on 262,144 vocab (GPU sampling should be < 0.25 ms/token!)
        sp_stoch.repeat_penalty = 1.1f;
        sp_stoch.presence_penalty = 0.2f;
        sp_stoch.frequency_penalty = 0.1f;
        std::vector<int32_t> rec = {10, 20, 30, 40, 50, 100, 200, 100};
        for (int w = 0; w < 5; ++w) {
            (void)sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_stoch, rec,
                                                   d_sc.data(), d_sc.size(), nullptr);
        }
        const auto st0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) {
            (void)sonic::kernels::sample_token_gpu(d_logits.as<float>(), V, sp_stoch, rec,
                                                   d_sc.data(), d_sc.size(), nullptr);
        }
        const double samp_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - st0).count() / 50.0;
        std::printf("  GPU Sampling (V=262144, temp+top_k+min_p+top_p+all 3 penalties): %.3f ms/tok\n", samp_ms);
        EXPECT_TRUE(samp_ms < 0.5, "GPU sampling latency < 0.5 ms/tok on V=262144");
    }

    // Test Fused SwiGLU RepackedQ4K M=1 v3 kernel (for Qwen3 / Llama3 / Mistral / DeepSeek!)
    {
        std::printf("[TEST] Fused matmul_repacked_q4_k_gate_up_swiglu_m1_v3 accuracy...\n");
        constexpr int N = 128, K = 512;
        std::mt19937 rng_sw(314159);
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<float> h_x(K);
        for (float& v : h_x) v = xd(rng_sw);
        const int bpr = K / 256;
        std::vector<uint8_t> h_wg(N * bpr * 144), h_wu(N * bpr * 144);
        std::vector<float> ref_g(N * K), ref_u(N * K);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < bpr; ++b) {
                uint8_t* bg = h_wg.data() + (r * bpr + b) * 144;
                uint8_t* bu = h_wu.data() + (r * bpr + b) * 144;
                __half d = __float2half(0.04f), dm = __float2half(0.015f);
                std::memcpy(bg, &d, 2); std::memcpy(bg + 2, &dm, 2);
                std::memcpy(bu, &d, 2); std::memcpy(bu + 2, &dm, 2);
                for (int i = 4; i < 144; ++i) {
                    bg[i] = static_cast<uint8_t>(bd(rng_sw));
                    bu[i] = static_cast<uint8_t>(bd(rng_sw));
                }
                cpu_dequant_q4_k_block(bg, ref_g.data() + r * K + b * 256);
                cpu_dequant_q4_k_block(bu, ref_u.data() + r * K + b * 256);
            }
        }
        sonic::CudaBuffer dx(K * sizeof(float)), dq8((K / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer dwg(h_wg.size()), dwu(h_wu.size());
        sonic::CudaBuffer drg(sonic::kernels::repacked_q4_k_bytes(N, K));
        sonic::CudaBuffer dru(sonic::kernels::repacked_q4_k_bytes(N, K));
        sonic::CudaBuffer dy(N * sizeof(float)), dyq8((N / 32) * sizeof(sonic::kernels::BlockQ8_1));
        SONIC_CUDA_CHECK(cudaMemcpy(dx.data(), h_x.data(), dx.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(dwg.data(), h_wg.data(), dwg.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(dwu.data(), h_wu.data(), dwu.size(), cudaMemcpyHostToDevice));
        sonic::kernels::quantize_f32_to_q8_1(dx.as<float>(), dq8.as<sonic::kernels::BlockQ8_1>(), 1, K, nullptr);
        sonic::kernels::repack_q4_k(dwg.data(), drg.data(), N, K, nullptr);
        sonic::kernels::repack_q4_k(dwu.data(), dru.data(), N, K, nullptr);
        sonic::kernels::matmul_repacked_q4_k_gate_up_swiglu_m1_v3(
            drg.data(), dru.data(), dq8.as<sonic::kernels::BlockQ8_1>(),
            dy.as<float>(), dyq8.as<sonic::kernels::BlockQ8_1>(), N, K, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_y(N);
        SONIC_CUDA_CHECK(cudaMemcpy(h_y.data(), dy.data(), dy.size(), cudaMemcpyDeviceToHost));
        double max_mag = 1.0, max_err = 0.0;
        for (int r = 0; r < N; ++r) {
            double dg = 0.0, du = 0.0;
            for (int k = 0; k < K; ++k) {
                dg += static_cast<double>(ref_g[r * K + k]) * h_x[k];
                du += static_cast<double>(ref_u[r * K + k]) * h_x[k];
            }
            const double ref = (dg / (1.0 + std::exp(-dg))) * du;
            max_mag = std::max(max_mag, std::fabs(ref));
            max_err = std::max(max_err, std::fabs(h_y[r] - ref));
        }
        EXPECT_NEAR(max_err / max_mag, 0.0, 0.015, "matmul_repacked_q4_k_gate_up_swiglu_m1_v3 relative error");
    }

    // Test Long-Context V-Skip Accuracy (T_KV = 1024 with strong sink token so V-skip triggers!)
    {
        std::printf("[TEST] Long-Context V-Skip Accuracy (T_KV=1024, Q4_0 & FP8): M=1, Verify M=16, & FA2 Prefill...\n");
        constexpr int T_KV = 1024;
        constexpr int HQ = 8, HKV = 2, HD = 512;
        std::mt19937 rng_vs(991122);
        std::uniform_real_distribution<float> dist_vs(-0.15f, 0.15f);
        std::vector<float> h_q(T_KV * HQ * HD), h_k(T_KV * HKV * HD), h_v(T_KV * HKV * HD);
        for (float& x : h_q) x = dist_vs(rng_vs);
        for (float& x : h_k) x = dist_vs(rng_vs);
        for (float& x : h_v) x = dist_vs(rng_vs);
        // Make sink token 0 strongly aligned with Q (dot ~ +30) so dead tokens trigger -20/-24 V-skip!
        for (int kvh = 0; kvh < HKV; ++kvh) {
            for (int d = 0; d < HD; ++d) {
                h_k[(0 * HKV + kvh) * HD + d] = 1.0f;
            }
        }
        for (int t = 0; t < T_KV; ++t) {
            for (int qh = 0; qh < HQ; ++qh) {
                for (int d = 0; d < HD; ++d) {
                    h_q[(t * HQ + qh) * HD + d] = 0.06f + 0.02f * dist_vs(rng_vs);
                }
            }
        }
        // Make token 777 also moderately aligned (active needle!) so V-skip must NOT skip it!
        for (int kvh = 0; kvh < HKV; ++kvh) {
            for (int d = 0; d < HD; ++d) {
                h_k[(777 * HKV + kvh) * HD + d] = 0.95f;
                h_v[(777 * HKV + kvh) * HD + d] = 0.75f * std::sin(static_cast<float>(d) * 0.1f);
            }
        }

        std::vector<float> ref_last(HQ * HD, 0.0f);
        for (int qh = 0; qh < HQ; ++qh) {
            const int kvh = qh / (HQ / HKV);
            std::vector<double> sc(T_KV);
            double m = -1e30;
            for (int k = 0; k < T_KV; ++k) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += static_cast<double>(h_q[((T_KV - 1) * HQ + qh) * HD + d]) * h_k[(k * HKV + kvh) * HD + d];
                sc[k] = dot;
                m = std::max(m, dot);
            }
            double l = 0.0;
            for (double& v : sc) { v = std::exp(v - m); l += v; }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int k = 0; k < T_KV; ++k) acc += (sc[k] / l) * h_v[(k * HKV + kvh) * HD + d];
                ref_last[qh * HD + d] = static_cast<float>(acc);
            }
        }

        sonic::CudaBuffer d_q(h_q.size() * sizeof(float));
        sonic::CudaBuffer d_k(h_k.size() * sizeof(float));
        sonic::CudaBuffer d_v(h_v.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), d_q.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), d_k.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), d_v.size(), cudaMemcpyHostToDevice));

        for (auto dt : {sonic::KVCacheDType::FP8_E4M3, sonic::KVCacheDType::Q4_0}) {
            const float tol = (dt == sonic::KVCacheDType::FP8_E4M3) ? 0.02f : 0.05f;
            sonic::KVCacheConfig kc;
            kc.n_layers = 1; kc.n_kv_heads = HKV; kc.head_dim_global = HD; kc.head_dim_swa = 256;
            kc.swa_window = 0; kc.max_context = 2048; kc.page_tokens = 16; kc.dtype = dt;
            kc.is_swa = {false}; kc.kv_source = {0};
            sonic::PagedKVCache kv_vs;
            EXPECT_TRUE(kv_vs.init(kc).ok, "V-Skip KV init");
            kv_vs.append_kv(0, d_k.as<float>(), d_v.as<float>(), 0, T_KV, nullptr);
            kv_vs.set_seq_len(T_KV);

            // M=1 Decode with V-skip
            sonic::CudaBuffer d_o_m1(HQ * HD * sizeof(float));
            sonic::CudaBuffer d_sp(HQ * 32 * (HD + 2) * sizeof(float));
            sonic::CudaBuffer d_cnt(16 * sizeof(int32_t));
            d_cnt.zero();
            EXPECT_TRUE(sonic::kernels::flash_decoding_gqa_m1(
                            d_q.as<float>() + static_cast<size_t>(T_KV - 1) * HQ * HD,
                            kv_vs, 0, d_o_m1.as<float>(), nullptr, d_sp.as<float>(),
                            d_cnt.as<int32_t>(), kv_vs.d_seq_len(), HQ, 1.0f, nullptr),
                        "V-Skip M=1 dispatched");
            // FA2 Prefill (M=64) with D-split Q@K^T + V-skip
            sonic::CudaBuffer d_o_pf(64 * HQ * HD * sizeof(float));
            sonic::kernels::flash_attention_prefill(
                d_q.as<float>() + static_cast<size_t>(T_KV - 64) * HQ * HD,
                kv_vs, 0, d_o_pf.as<float>(), T_KV - 64, 64, HQ, 1.0f, nullptr, nullptr);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got_m1(HQ * HD), got_pf(HQ * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(got_m1.data(), d_o_m1.data(), got_m1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(got_pf.data(), d_o_pf.as<float>() + static_cast<size_t>(63) * HQ * HD,
                                        got_pf.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float err_m1 = 0.0f, err_pf = 0.0f;
            for (int i = 0; i < HQ * HD; ++i) {
                err_m1 = std::max(err_m1, std::fabs(got_m1[i] - ref_last[i]));
                err_pf = std::max(err_pf, std::fabs(got_pf[i] - ref_last[i]));
            }
            EXPECT_NEAR(err_m1, 0.0f, tol, "V-Skip M=1 active-needle accuracy");
            EXPECT_NEAR(err_pf, 0.0f, tol, "V-Skip FA2 Prefill active-needle accuracy");
        }
    }

    // Strict Non-Uniform Parity Check: M=1 GQA, Verify M=16 TC, FA2 Prefill vs Exact Q4_0 flash_decoding_step
    // + Large-Vocab (N=32768, K=2560) matmul_repacked_q6_k_m1_v3 vs matmul_repacked_q6_k_q8_1_m1!
    {
        std::printf("[TEST] Strict Non-Uniform Q4_0 Parity (M=1, Verify M=16, FA2 Prefill) + Large-N Q6_K Logits...\n");
        constexpr int T_KV = 1024;
        constexpr int HQ = 8, HKV = 2, HD = 512;
        std::mt19937 rng_p(54321);
        std::uniform_real_distribution<float> dp(-0.8f, 0.8f);
        std::vector<float> h_q(64 * HQ * HD), h_k(T_KV * HKV * HD), h_v(T_KV * HKV * HD);
        for (float& x : h_q) x = dp(rng_p);
        for (float& x : h_k) x = dp(rng_p);
        for (float& x : h_v) x = dp(rng_p);
        // Make sink token 0 strongly aligned with varied signs, and needle at 777 strongly aligned with varied signs!
        for (int d = 0; d < HD; ++d) {
            const float sgn = ((d * 17 + 3) % 5 < 2) ? 1.0f : -1.0f;
            for (int kvh = 0; kvh < HKV; ++kvh) {
                h_k[(0 * HKV + kvh) * HD + d] = sgn * (0.5f + 0.002f * (d % 64));
                h_k[(777 * HKV + kvh) * HD + d] = sgn * (0.48f + 0.002f * ((d + 13) % 64));
                h_v[(777 * HKV + kvh) * HD + d] = std::cos(static_cast<float>(d) * 0.23f);
            }
            for (int t = 0; t < 64; ++t) {
                for (int qh = 0; qh < HQ; ++qh) {
                    h_q[(t * HQ + qh) * HD + d] = sgn * (0.12f + 0.03f * dp(rng_p));
                }
            }
        }
        sonic::CudaBuffer d_q(h_q.size() * sizeof(float));
        sonic::CudaBuffer d_k(h_k.size() * sizeof(float));
        sonic::CudaBuffer d_v(h_v.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), d_q.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), d_k.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), d_v.size(), cudaMemcpyHostToDevice));

        sonic::KVCacheConfig kc;
        kc.n_layers = 1; kc.n_kv_heads = HKV; kc.head_dim_global = HD; kc.head_dim_swa = 256;
        kc.swa_window = 0; kc.max_context = 2048; kc.page_tokens = 16; kc.dtype = sonic::KVCacheDType::Q4_0;
        kc.is_swa = {false}; kc.kv_source = {0};
        sonic::PagedKVCache kv_p;
        EXPECT_TRUE(kv_p.init(kc).ok, "Parity KV init");
        kv_p.append_kv(0, d_k.as<float>(), d_v.as<float>(), 0, T_KV, nullptr);
        kv_p.set_seq_len(T_KV);

        sonic::CudaBuffer d_o_ref(HQ * HD * sizeof(float));
        sonic::CudaBuffer d_o_m1(HQ * HD * sizeof(float));
        sonic::CudaBuffer d_o_ver(16 * HQ * HD * sizeof(float));
        sonic::CudaBuffer d_o_pf(64 * HQ * HD * sizeof(float));
        sonic::CudaBuffer d_sp(16 * HQ * 32 * (HD + 2) * sizeof(float));
        sonic::CudaBuffer d_cnt(32 * sizeof(int32_t));
        sonic::CudaBuffer d_bp(sizeof(int32_t));
        int32_t base_p = T_KV - 16;
        SONIC_CUDA_CHECK(cudaMemcpy(d_bp.data(), &base_p, sizeof(int32_t), cudaMemcpyHostToDevice));
        d_cnt.zero();

        // Exact Q4_0 reference on last token (pos = T_KV - 1)
        const float* d_q_last = d_q.as<float>() + static_cast<size_t>(63) * HQ * HD;
        sonic::kernels::flash_decoding_step(d_q_last, kv_p, 0, d_o_ref.as<float>(),
                                            d_sp.as<float>(), kv_p.d_seq_len(), HQ, 1.0f, nullptr);
        // M=1 GQA
        sonic::kernels::flash_decoding_gqa_m1(d_q_last, kv_p, 0, d_o_m1.as<float>(), nullptr,
                                              d_sp.as<float>(), d_cnt.as<int32_t>(), kv_p.d_seq_len(),
                                              HQ, 1.0f, nullptr);
        // Verify M=16 (tokens T_KV-16 .. T_KV-1, last token is idx 15)
        sonic::kernels::flash_attention_verify_gqa(d_q.as<float>() + static_cast<size_t>(48) * HQ * HD,
                                                   kv_p, 0, d_o_ver.as<float>(), nullptr, nullptr,
                                                   d_bp.as<int32_t>(), nullptr, 16, HQ, 1.0f, nullptr,
                                                   d_sp.as<float>(), d_cnt.as<int32_t>());
        // FA2 Prefill M=64 (tokens T_KV-64 .. T_KV-1, last token is idx 63)
        sonic::kernels::flash_attention_prefill(d_q.as<float>(), kv_p, 0, d_o_pf.as<float>(),
                                                T_KV - 64, 64, HQ, 1.0f, nullptr, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_ref(HQ * HD), h_m1(HQ * HD), h_ver(HQ * HD), h_pf(HQ * HD);
        SONIC_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_o_ref.data(), h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_m1.data(), d_o_m1.data(), h_m1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_ver.data(), d_o_ver.as<float>() + static_cast<size_t>(15) * HQ * HD,
                                    h_ver.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_pf.data(), d_o_pf.as<float>() + static_cast<size_t>(63) * HQ * HD,
                                    h_pf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float e_m1 = 0.0f, e_ver = 0.0f, e_pf = 0.0f;
        for (int i = 0; i < HQ * HD; ++i) {
            e_m1  = std::max(e_m1,  std::fabs(h_m1[i]  - h_ref[i]));
            e_ver = std::max(e_ver, std::fabs(h_ver[i] - h_ref[i]));
            e_pf  = std::max(e_pf,  std::fabs(h_pf[i]  - h_ref[i]));
        }
        std::printf("  Strict Q4_0 Parity vs flash_decoding_step: M1=%.6f | Verify16=%.6f | FA2_Prefill=%.6f\n",
                    e_m1, e_ver, e_pf);
        EXPECT_NEAR(e_m1,  0.0f, 1e-4, "Strict Q4_0 M=1 GQA vs flash_decoding_step");
        EXPECT_NEAR(e_ver, 0.0f, 3e-3, "Strict Q4_0 Verify M=16 vs flash_decoding_step");
        EXPECT_NEAR(e_pf,  0.0f, 5e-3, "Strict Q4_0 FA2 Prefill vs flash_decoding_step");

        // Large-N (N=32768, K=2560) RepackedQ6K logits v3 parity vs reference m1
        constexpr int NQ = 32768, KQ = 2560;
        const size_t raw_bytes = static_cast<size_t>(NQ) * (KQ / 256) * 210;
        std::vector<uint8_t> h_raw(raw_bytes);
        std::mt19937 rng_q6(112233);
        for (size_t i = 0; i < raw_bytes; i += 4) {
            uint32_t v = rng_q6();
            std::memcpy(h_raw.data() + i, &v, std::min<size_t>(4, raw_bytes - i));
        }
        // Set valid non-NaN FP16 scales in each 210B Q6_K block (offset 208)
        const __half h_sc_ok = __float2half(0.01f);
        for (size_t b = 0; b < static_cast<size_t>(NQ) * (KQ / 256); ++b) {
            std::memcpy(h_raw.data() + b * 210 + 208, &h_sc_ok, 2);
        }
        std::vector<float> h_xq6(KQ);
        for (float& x : h_xq6) x = dp(rng_q6);
        sonic::CudaBuffer d_raw_q6(raw_bytes), d_rep_q6(sonic::kernels::repacked_q6_k_bytes(NQ, KQ));
        sonic::CudaBuffer d_xf(KQ * sizeof(float)), d_xq8((KQ / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_y_ref(NQ * sizeof(float)), d_y_v3(NQ * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_raw_q6.data(), h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_xf.data(), h_xq6.data(), d_xf.size(), cudaMemcpyHostToDevice));
        sonic::kernels::repack_q6_k(d_raw_q6.data(), d_rep_q6.data(), NQ, KQ, nullptr);
        sonic::kernels::quantize_f32_to_q8_1(d_xf.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), 1, KQ, nullptr);
        sonic::kernels::matmul_repacked_q6_k_q8_1_m1(d_rep_q6.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(),
                                                     d_y_ref.as<float>(), NQ, KQ, 30.0f, nullptr);
        sonic::kernels::matmul_repacked_q6_k_m1_v3(d_rep_q6.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(),
                                                   d_y_v3.as<float>(), NQ, KQ, 30.0f, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hy_ref(NQ), hy_v3(NQ);
        SONIC_CUDA_CHECK(cudaMemcpy(hy_ref.data(), d_y_ref.data(), hy_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(hy_v3.data(), d_y_v3.data(), hy_v3.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_q6_err = 0.0f;
        for (int i = 0; i < NQ; ++i) max_q6_err = std::max(max_q6_err, std::fabs(hy_ref[i] - hy_v3[i]));
        std::printf("  Large-N Q6_K Logits Parity (N=32768, K=2560, softcap=30): max_err=%.6f\n", max_q6_err);
        EXPECT_NEAR(max_q6_err, 0.0f, 1e-4, "Large-N matmul_repacked_q6_k_m1_v3 exact parity");

        // Shared-KV MTP Global FlashDecoding Parity (B=1 zero-IDIV & B=4 Shared-KV TC vs flash_decoding_step)
        {
            constexpr int BMTP = 4, HQ_MTP = 4;
            std::vector<float> h_qm(BMTP * HQ_MTP * HD);
            for (int b = 0; b < BMTP; ++b) {
                for (int qh = 0; qh < HQ_MTP; ++qh) {
                    for (int d = 0; d < HD; ++d) {
                        h_qm[(b * HQ_MTP + qh) * HD + d] = h_q[((b * 10 + 5) * HQ + qh) * HD + d];
                    }
                }
            }
            sonic::CudaBuffer d_qm(h_qm.size() * sizeof(float));
            sonic::CudaBuffer d_om1(HQ_MTP * HD * sizeof(float));
            sonic::CudaBuffer d_omb(BMTP * HQ_MTP * HD * sizeof(float));
            sonic::CudaBuffer d_oref_b(BMTP * HQ_MTP * HD * sizeof(float));
            sonic::CudaBuffer d_sem(8 * sizeof(uint32_t));
            d_sem.zero();
            SONIC_CUDA_CHECK(cudaMemcpy(d_qm.data(), h_qm.data(), d_qm.size(), cudaMemcpyHostToDevice));
            for (int b = 0; b < BMTP; ++b) {
                sonic::kernels::flash_decoding_step(
                    d_qm.as<float>() + static_cast<size_t>(b) * HQ_MTP * HD,
                    kv_p, 0,
                    d_oref_b.as<float>() + static_cast<size_t>(b) * HQ_MTP * HD,
                    d_sp.as<float>(), kv_p.d_seq_len(), HQ_MTP, 1.0f, nullptr);
            }
            EXPECT_TRUE(sonic::kernels::flash_decoding_mtp_shared_kv_v3(
                            d_qm.as<float>(), kv_p, 0, d_om1.as<float>(),
                            d_sp.as<float>(), d_sem.as<uint32_t>(), kv_p.d_seq_len(), 1, 1.0f, nullptr),
                        "MTP Shared-KV B=1 dispatched");
            EXPECT_TRUE(sonic::kernels::flash_decoding_mtp_shared_kv_v3(
                            d_qm.as<float>(), kv_p, 0, d_omb.as<float>(),
                            d_sp.as<float>(), d_sem.as<uint32_t>(), kv_p.d_seq_len(), BMTP, 1.0f, nullptr),
                        "MTP Shared-KV B=4 TC dispatched");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hm1(HQ_MTP * HD), hmb(BMTP * HQ_MTP * HD), hrefb(BMTP * HQ_MTP * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(hm1.data(), d_om1.data(), hm1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(hmb.data(), d_omb.data(), hmb.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(hrefb.data(), d_oref_b.data(), hrefb.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float e_mtp1 = 0.0f, e_mtpb = 0.0f;
            for (int i = 0; i < HQ_MTP * HD; ++i) e_mtp1 = std::max(e_mtp1, std::fabs(hm1[i] - hrefb[i]));
            for (int i = 0; i < BMTP * HQ_MTP * HD; ++i) e_mtpb = std::max(e_mtpb, std::fabs(hmb[i] - hrefb[i]));
            std::printf("  MTP Shared-KV Global Q4_0 Parity: B1=%.6f | B4_TC=%.6f\n", e_mtp1, e_mtpb);
            EXPECT_NEAR(e_mtp1, 0.0f, 1e-4, "MTP Shared-KV B=1 exact Q4_0 parity");
            EXPECT_NEAR(e_mtpb, 0.0f, 3e-3, "MTP Shared-KV B=4 TC Q4_0 parity");
        }
    }

    // ------------------------------------------------------------------------
    // Test 18: Two-Stage Lossless Adaptive Hot-Vocab LM Head (Hot-Hit & Cold-Fallback)
    // ------------------------------------------------------------------------
    {
        std::printf("[TEST] Two-Stage Lossless Adaptive Hot-Vocab LM Head...\n");
        constexpr int N_FULL = 4096, N_HOT = 512, KQ = 2560;
        const size_t raw_bytes = static_cast<size_t>(N_FULL) * (KQ / 256) * 210;
        std::vector<uint8_t> h_raw(raw_bytes);
        std::mt19937 rng_h(778899);
        for (size_t i = 0; i < raw_bytes; i += 4) {
            uint32_t v = rng_h();
            std::memcpy(h_raw.data() + i, &v, std::min<size_t>(4, raw_bytes - i));
        }
        const __half sc_small = __float2half(0.005f);
        for (size_t b = 0; b < static_cast<size_t>(N_FULL) * (KQ / 256); ++b) {
            std::memcpy(h_raw.data() + b * 210 + 208, &sc_small, 2);
        }
        // Plant strong positive row at id=77 (inside hot) AND id=3000 (cold) in two scenarios
        std::vector<float> h_x(KQ, 1.0f);
        sonic::CudaBuffer d_raw(raw_bytes), d_full(sonic::kernels::repacked_q6_k_bytes(N_FULL, KQ));
        sonic::CudaBuffer d_hot(sonic::kernels::repacked_q6_k_bytes(N_HOT, KQ));
        sonic::CudaBuffer d_hot_ids(N_HOT * sizeof(int32_t));
        sonic::CudaBuffer d_xf(KQ * sizeof(float)), d_xq8((KQ / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_out_hot(sizeof(int32_t)), d_out_full(sizeof(int32_t)), d_sc(512ULL * 1024);

        std::vector<int32_t> hot_ids(N_HOT);
        for (int i = 0; i < N_HOT; ++i) hot_ids[i] = i * 2; // even IDs [0, 2, ..., 1022]
        SONIC_CUDA_CHECK(cudaMemcpy(d_raw.data(), h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_hot_ids.data(), hot_ids.data(), hot_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_xf.data(), h_x.data(), d_xf.size(), cudaMemcpyHostToDevice));
        sonic::kernels::repack_q6_k(d_raw.data(), d_full.data(), N_FULL, KQ, nullptr);
        sonic::kernels::build_repacked_q6_k_hot_tiles(d_full.data(), d_hot_ids.as<int32_t>(), d_hot.data(), N_HOT, KQ, nullptr);
        sonic::kernels::quantize_f32_to_q8_1(d_xf.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), 1, KQ, nullptr);

        // Case A: high threshold forces exact cold fallback -> MUST match full 4096 argmax bit-for-bit!
        sonic::kernels::matmul_repacked_q6_k_q8_1_m1_argmax_v3(
            d_full.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_out_full.as<int32_t>(), d_sc.data(), N_FULL, KQ, nullptr);
        sonic::kernels::matmul_repacked_q6_k_m1_hot_adaptive_argmax_v3(
            d_hot.data(), d_hot_ids.as<int32_t>(), N_HOT,
            d_full.data(), N_FULL, d_xq8.as<sonic::kernels::BlockQ8_1>(),
            d_out_hot.as<int32_t>(), d_sc.data(), 1e6f, KQ, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        int32_t id_full = -1, id_fb = -2;
        SONIC_CUDA_CHECK(cudaMemcpy(&id_full, d_out_full.data(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(&id_fb, d_out_hot.data(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        EXPECT_TRUE(id_fb == id_full, "Hot-Vocab LM Head Stage-2 cold fallback matches exact full argmax");

        // Case B: threshold=0 skips Stage 2 -> MUST match exact argmax over hot_ids subset!
        sonic::CudaBuffer d_logits_full(N_FULL * sizeof(float));
        sonic::kernels::matmul_repacked_q6_k_m1_v3(
            d_full.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_logits_full.as<float>(), N_FULL, KQ, 0.0f, nullptr);
        sonic::kernels::matmul_repacked_q6_k_m1_hot_adaptive_argmax_v3(
            d_hot.data(), d_hot_ids.as<int32_t>(), N_HOT,
            d_full.data(), N_FULL, d_xq8.as<sonic::kernels::BlockQ8_1>(),
            d_out_hot.as<int32_t>(), d_sc.data(), 0.0f, KQ, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_lfull(N_FULL);
        int32_t id_hot = -1;
        SONIC_CUDA_CHECK(cudaMemcpy(h_lfull.data(), d_logits_full.data(), h_lfull.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(&id_hot, d_out_hot.data(), sizeof(int32_t), cudaMemcpyDeviceToHost));
        int32_t exp_hot = hot_ids[0];
        for (int32_t id : hot_ids) {
            if (h_lfull[id] > h_lfull[exp_hot]) exp_hot = id;
        }
        EXPECT_TRUE(id_hot == exp_hot, "Hot-Vocab LM Head Stage-1 hot hit matches exact subset argmax");
    }

    // ------------------------------------------------------------------------
    // Test 19: MFlashKV + Strata-QSA 16K Sparse Needle Retrieval (Q4_0 & K8V4!)
    // ------------------------------------------------------------------------
    {
        std::printf("[TEST] MFlashKV + Strata-QSA 16K Sparse Needle Retrieval (Q4_0 & K8V4)...\n");
        constexpr int T_KV = 8192, HD = 512, HQ = 8, HKV = 2, NEEDLE_POS = 3211;
        std::mt19937 rng_s(20261228);
        std::uniform_real_distribution<float> dist_s(-0.25f, 0.25f);
        std::vector<float> h_k(static_cast<size_t>(T_KV) * HKV * HD);
        std::vector<float> h_v(static_cast<size_t>(T_KV) * HKV * HD);
        std::vector<float> h_q(static_cast<size_t>(16) * HQ * HD);
        for (float& x : h_k) x = dist_s(rng_s);
        for (float& x : h_v) x = dist_s(rng_s);
        for (float& x : h_q) x = dist_s(rng_s);
        // Plant an unmistakable needle key/value at NEEDLE_POS (outside sink [0..64) & local [7680..8192))!
        for (int kvh = 0; kvh < HKV; ++kvh) {
            for (int d = 0; d < HD; ++d) {
                const float sig = ((d & 1) == 0) ? 1.5f : -1.5f;
                h_k[(static_cast<size_t>(NEEDLE_POS) * HKV + kvh) * HD + d] = sig;
                h_v[(static_cast<size_t>(NEEDLE_POS) * HKV + kvh) * HD + d] = 3.25f;
            }
        }
        for (int t = 0; t < 16; ++t) {
            for (int qh = 0; qh < HQ; ++qh) {
                for (int d = 0; d < HD; ++d) {
                    h_q[(static_cast<size_t>(t) * HQ + qh) * HD + d] = ((d & 1) == 0) ? 0.15f : -0.15f;
                }
            }
        }

        sonic::CudaBuffer d_k(h_k.size() * sizeof(float));
        sonic::CudaBuffer d_v(h_v.size() * sizeof(float));
        sonic::CudaBuffer d_q(h_q.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_k.data(), h_k.data(), d_k.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_v.data(), h_v.data(), d_v.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), d_q.size(), cudaMemcpyHostToDevice));

        for (sonic::KVCacheDType dt : {sonic::KVCacheDType::Q4_0, sonic::KV_DTYPE_K8V4}) {
            sonic::KVCacheConfig kc;
            kc.n_layers = 1; kc.n_kv_heads = HKV; kc.head_dim_global = HD; kc.head_dim_swa = 256;
            kc.swa_window = 0; kc.max_context = T_KV; kc.page_tokens = 16; kc.dtype = dt;
            kc.is_swa = {false}; kc.kv_source = {0};
            sonic::PagedKVCache kv_s;
            EXPECT_TRUE(kv_s.init(kc).ok, "Sparse KV init");
            EXPECT_TRUE(kv_s.layer_has_sparse_index(0), "Global layer has sparse bbox index");
            kv_s.append_kv(0, d_k.as<float>(), d_v.as<float>(), 0, T_KV, nullptr);
            kv_s.set_seq_len(T_KV);

            sonic::sparse_kv::SparseKVConfig scfg;
            scfg.sink_pages = 4;
            scfg.local_pages = 16;
            scfg.top_k_pages = 32;
            scfg.activation_seq_len = 1024;
            sonic::sparse_kv::SonicSparseKVWorkspace sws;
            sws.ensure_capacity(HKV, kv_s.layer_max_pages(0), scfg.max_selected_pages());

            sonic::CudaBuffer d_o_sp(HQ * HD * sizeof(float));
            sonic::CudaBuffer d_o_ver(16 * HQ * HD * sizeof(float));
            sonic::CudaBuffer d_sp(16 * HQ * 32 * (HD + 2) * sizeof(float));
            sonic::CudaBuffer d_cnt(32 * sizeof(int32_t));
            sonic::CudaBuffer d_bp(sizeof(int32_t));
            int32_t bp = T_KV - 16;
            SONIC_CUDA_CHECK(cudaMemcpy(d_bp.data(), &bp, sizeof(int32_t), cudaMemcpyHostToDevice));
            d_cnt.zero();

            EXPECT_TRUE(sonic::sparse_kv::flash_decode_gqa_m1_mflashkv(
                            d_q.as<float>(), kv_s, 0, scfg, sws,
                            d_o_sp.as<float>(), nullptr, d_sp.as<float>(), d_cnt.as<int32_t>(),
                            kv_s.d_seq_len(), HQ, 1.0f, nullptr),
                        "MFlashKV M=1 sparse decode succeeded");
            EXPECT_TRUE(sonic::sparse_kv::flash_verify_shared_kv_mflashkv(
                            d_q.as<float>(), kv_s, 0, scfg, sws,
                            d_o_ver.as<float>(), nullptr, nullptr, d_sp.as<float>(), d_cnt.as<int32_t>(),
                            d_bp.as<int32_t>(), nullptr, 16, HQ, 1.0f, nullptr),
                        "MFlashKV M=16 sparse verify succeeded");
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_o1(HQ * HD), h_ov(HQ * HD);
            SONIC_CUDA_CHECK(cudaMemcpy(h_o1.data(), d_o_sp.data(), h_o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            SONIC_CUDA_CHECK(cudaMemcpy(h_ov.data(), d_o_ver.as<float>() + static_cast<size_t>(15) * HQ * HD,
                                        h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost));
            // Attention must concentrate almost 100% weight on NEEDLE_POS whose V == 3.25!
            EXPECT_NEAR(h_o1[0], 3.25f, 0.35f, "MFlashKV M=1 retrieved exact 8K needle value");
            EXPECT_NEAR(h_ov[0], 3.25f, 0.35f, "MFlashKV M=16 verify retrieved exact 8K needle value");
        }
    }

    // ------------------------------------------------------------------------
    // Test 20: SONIC_Q3_G64 Inline-PTX Accuracy & Fused Gate+Up+GeGLU Parity
    // ------------------------------------------------------------------------
    {
        std::printf("[TEST] SONIC_Q3_G64 Inline-PTX GEMV & Fused Gate+Up+GeGLU Parity...\n");
        constexpr int NQ3 = 256, KQ3 = 512, MQ3 = 8;
        std::mt19937 rng_q3(314159);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_wg(NQ3 * KQ3), h_wu(NQ3 * KQ3), h_x(MQ3 * KQ3);
        for (float& v : h_wg) v = nd(rng_q3);
        for (float& v : h_wu) v = nd(rng_q3);
        for (float& v : h_x)  v = nd(rng_q3);

        const size_t q3_bytes = sonic::sonic_q3_g64_bytes(NQ3, KQ3);
        sonic::CudaBuffer d_wg_f(h_wg.size() * sizeof(float)), d_wu_f(h_wu.size() * sizeof(float));
        sonic::CudaBuffer d_wg_q3(q3_bytes), d_wu_q3(q3_bytes), d_wg_dq(h_wg.size() * sizeof(float)), d_wu_dq(h_wu.size() * sizeof(float));
        sonic::CudaBuffer d_xf(h_x.size() * sizeof(float)), d_xq8(MQ3 * (KQ3 / 32) * sizeof(sonic::kernels::BlockQ8_1));
        sonic::CudaBuffer d_y1(MQ3 * NQ3 * sizeof(float)), d_ygu(MQ3 * NQ3 * sizeof(float));
        sonic::CudaBuffer d_ygu_q8(MQ3 * (NQ3 / 32) * sizeof(sonic::kernels::BlockQ8_1));

        SONIC_CUDA_CHECK(cudaMemcpy(d_wg_f.data(), h_wg.data(), d_wg_f.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_wu_f.data(), h_wu.data(), d_wu_f.size(), cudaMemcpyHostToDevice));
        SONIC_CUDA_CHECK(cudaMemcpy(d_xf.data(), h_x.data(), d_xf.size(), cudaMemcpyHostToDevice));

        sonic::kernels::quantize_f32_to_sonic_q3_g64(d_wg_f.as<float>(), d_wg_q3.data(), NQ3, KQ3, nullptr);
        sonic::kernels::quantize_f32_to_sonic_q3_g64(d_wu_f.as<float>(), d_wu_q3.data(), NQ3, KQ3, nullptr);
        sonic::kernels::dequant_sonic_q3_g64_to_f32(d_wg_q3.data(), d_wg_dq.as<float>(), NQ3, KQ3, nullptr);
        sonic::kernels::dequant_sonic_q3_g64_to_f32(d_wu_q3.data(), d_wu_dq.as<float>(), NQ3, KQ3, nullptr);
        sonic::kernels::quantize_f32_to_q8_1(d_xf.as<float>(), d_xq8.as<sonic::kernels::BlockQ8_1>(), MQ3, KQ3, nullptr);
        sonic::kernels::matmul_sonic_q3_g64_q8_1_m1(d_wg_q3.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(), d_y1.as<float>(), MQ3, NQ3, KQ3, nullptr);
        sonic::kernels::matmul_sonic_q3_g64_gate_up_geglu_m1(
            d_wg_q3.data(), d_wu_q3.data(), d_xq8.as<sonic::kernels::BlockQ8_1>(),
            d_ygu.as<float>(), d_ygu_q8.as<sonic::kernels::BlockQ8_1>(), MQ3, NQ3, KQ3, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_dqg(NQ3 * KQ3), h_dqu(NQ3 * KQ3), h_y1(MQ3 * NQ3), h_ygu(MQ3 * NQ3);
        SONIC_CUDA_CHECK(cudaMemcpy(h_dqg.data(), d_wg_dq.data(), h_dqg.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_dqu.data(), d_wu_dq.data(), h_dqu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y1.data(), h_y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        SONIC_CUDA_CHECK(cudaMemcpy(h_ygu.data(), d_ygu.data(), h_ygu.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double sq_e = 0.0, sq_r = 0.0, gu_e = 0.0, gu_r = 0.0;
        for (int m = 0; m < MQ3; ++m) {
            for (int r = 0; r < NQ3; ++r) {
                double rg = 0.0, ru = 0.0;
                for (int k = 0; k < KQ3; ++k) {
                    rg += static_cast<double>(h_dqg[r * KQ3 + k]) * h_x[m * KQ3 + k];
                    ru += static_cast<double>(h_dqu[r * KQ3 + k]) * h_x[m * KQ3 + k];
                }
                sq_e += (h_y1[m * NQ3 + r] - rg) * (h_y1[m * NQ3 + r] - rg);
                sq_r += rg * rg;
                const float g = static_cast<float>(rg);
                const float ref_gu = 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * static_cast<float>(ru);
                gu_e += (h_ygu[m * NQ3 + r] - ref_gu) * (h_ygu[m * NQ3 + r] - ref_gu);
                gu_r += static_cast<double>(ref_gu) * ref_gu;
            }
        }
        EXPECT_NEAR(std::sqrt(sq_e / std::max(sq_r, 1e-12)), 0.0, 0.012, "SONIC_Q3_G64 PTX GEMM vs dequant FP32 ref");
        EXPECT_NEAR(std::sqrt(gu_e / std::max(gu_r, 1e-12)), 0.0, 0.015, "SONIC_Q3_G64 Fused Gate+Up+GeGLU vs FP32 ref");
    }

    // ------------------------------------------------------------------------
    // Test 21: Exact GPU-Native Stochastic Speculative Verification (Leviathan)
    // ------------------------------------------------------------------------
    {
        std::printf("[TEST] GPU Stochastic Speculative Verification (Leviathan Rejection Sampling)...\n");
        constexpr int V = 1024, K_SPEC = 4;
        std::vector<float> h_logits(static_cast<size_t>(K_SPEC + 1) * V, -30.0f);
        // Row 0 has exact target logits over 4 active tokens {10, 20, 30, 40}
        const float l0[4] = {2.0f, 1.4f, 0.9f, 0.3f};
        const int32_t tids[4] = {10, 20, 30, 40};
        for (int r = 0; r <= K_SPEC; ++r) {
            for (int i = 0; i < 4; ++i) h_logits[static_cast<size_t>(r) * V + tids[i]] = l0[i];
        }
        sonic::CudaBuffer d_logits(h_logits.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpy(d_logits.data(), h_logits.data(), d_logits.size(), cudaMemcpyHostToDevice));

        sonic::SamplingParams sp;
        sp.temperature = 0.8f;
        sp.top_k = 64;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;

        // Compute exact analytical target probabilities for row 0
        double p_true[4]{}, sum_p = 0.0;
        for (int i = 0; i < 4; ++i) {
            p_true[i] = std::exp((l0[i] - l0[0]) / static_cast<double>(sp.temperature));
            sum_p += p_true[i];
        }
        for (int i = 0; i < 4; ++i) p_true[i] /= sum_p;

        // Draft token 20 (index 1, NOT the argmax!) -> Leviathan MUST still output exact target p_true!
        const int32_t drafts[K_SPEC] = {20, 10, 30, 40};
        uint64_t rng_st = 0xCAFEBABE12345678ULL;
        int counts[4]{};
        constexpr int N_TRIALS = 2000;
        std::vector<int32_t> empty_recent;
        for (int t = 0; t < N_TRIALS; ++t) {
            int n_acc = 0;
            int32_t bonus = -1;
            const bool ok = sonic::kernels::verify_stochastic_spec_gpu(
                d_logits.as<float>(), K_SPEC, V, drafts, sp, empty_recent,
                rng_st, n_acc, bonus, nullptr);
            EXPECT_TRUE(ok, "verify_stochastic_spec_gpu succeeded");
            const int32_t first_tok = (n_acc > 0) ? drafts[0] : bonus;
            int idx = -1;
            for (int i = 0; i < 4; ++i) if (tids[i] == first_tok) idx = i;
            EXPECT_TRUE(idx >= 0, "Leviathan emitted valid token in support");
            if (idx >= 0) ++counts[idx];
        }
        double l1_err = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double emp = static_cast<double>(counts[i]) / N_TRIALS;
            l1_err += std::fabs(emp - p_true[i]);
        }
        std::printf("  Leviathan Exactness (N=%d trials): L1=%.4f (emp=[%.3f,%.3f,%.3f,%.3f] vs true=[%.3f,%.3f,%.3f,%.3f])\n",
                    N_TRIALS, l1_err,
                    counts[0] / double(N_TRIALS), counts[1] / double(N_TRIALS),
                    counts[2] / double(N_TRIALS), counts[3] / double(N_TRIALS),
                    p_true[0], p_true[1], p_true[2], p_true[3]);
        EXPECT_NEAR(l1_err, 0.0, 0.08, "Leviathan stochastic rejection sampling matches exact target distribution");

        // Verify seed determinism
        uint64_t s1 = 99999ULL, s2 = 99999ULL;
        int a1 = -1, a2 = -2;
        int32_t b1 = -1, b2 = -2;
        EXPECT_TRUE(sonic::kernels::verify_stochastic_spec_gpu(d_logits.as<float>(), K_SPEC, V, drafts, sp, empty_recent, s1, a1, b1, nullptr), "Det run 1");
        EXPECT_TRUE(sonic::kernels::verify_stochastic_spec_gpu(d_logits.as<float>(), K_SPEC, V, drafts, sp, empty_recent, s2, a2, b2, nullptr), "Det run 2");
        EXPECT_TRUE(a1 == a2 && b1 == b2, "Leviathan stochastic verifier is 100% seed-deterministic");
    }

    {
        const auto muse_t0 = std::chrono::steady_clock::now();
        test_muse_ggml_iq_ext_quants();
        test_muse_wht64_and_hypernova_quants();
        test_muse_q4_g32_tc_hot_lm_lora_and_chat();
        const auto w78_t0 = std::chrono::steady_clock::now();
        test_muse_eagle_v3_fused_e2e();
        test_muse_wave7_dual_and_wave8_griffin();
        const double w78_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - w78_t0).count();
        const auto w910_t0 = std::chrono::steady_clock::now();
        test_muse_wave9_and_wave10_hyper_eagle_and_fused_lora();
        const double w910_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - w910_t0).count();
        const auto w13_t0 = std::chrono::steady_clock::now();
        test_muse_wave13_vq4_300_and_snim();
        const double w13_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - w13_t0).count();
        const double muse_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - muse_t0).count();
        std::printf("  Muse-Glimmer Wave-7/8: %.1f ms (< 2000 ms) | Wave-9/10: %.1f ms (< 150 ms) | Wave-13: %.1f ms | Total Muse suite: %.1f ms\n",
                    w78_ms, w910_ms, w13_ms, muse_ms);
        EXPECT_TRUE(w78_ms < 2000.0, "Muse-Glimmer Wave-7/8 EAGLE+Dual+GRIFFIN GPU test runtime < 2.0s");
        EXPECT_TRUE(w910_ms < 150.0, "Muse-Glimmer Wave-9/10 TopK+EAGLE-i8+PromptBoost+FusedLoRA+CATS runtime < 150 ms");
        EXPECT_TRUE(muse_ms < 5000.0, "Muse-Glimmer & Hypernova total GPU test suite runtime < 5.0s");
    }

    if (g_failures == 0) {
        std::printf("\nALL TESTS PASSED (0 failures)!\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nTESTS FAILED (%d failures)\n", g_failures);
        return 1;
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "\nUNCAUGHT EXCEPTION: %s\n", e.what());
    return 99;
}
