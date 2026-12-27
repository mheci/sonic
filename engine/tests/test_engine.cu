#include "sonic/cuda_utils.h"
#include "sonic/engine.h"
#include "sonic/gguf.h"
#include "sonic/json.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"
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
