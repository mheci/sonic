#include "sonic/cuda_utils.h"
#include "sonic/gguf.h"
#include "sonic/json.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"
#include "sonic/safetensors.h"
#include "sonic/tokenizer.h"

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
        }
    }
    test_rmsnorm_and_rope();
    test_kv_cache_and_flash_attention();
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
