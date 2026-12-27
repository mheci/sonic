#include "sonic/cuda_utils.h"
#include "sonic/engine.h"
#include "sonic/gguf.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"
#include "sonic/safetensors.h"
#include "sonic/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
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
        sonic::CudaBuffer d_split(HQ * 8 * (HD + 2) * sizeof(float));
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
    test_decode_v3_kernels();
    test_tokenizer_real_gemma4();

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
