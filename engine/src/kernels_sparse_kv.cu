#include "sonic/sparse_kv.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace sonic::sparse_kv {

namespace {

int read_env_int(const char* name, int default_val) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr && buf[0] != '\0') {
        const int v = std::atoi(buf);
        std::free(buf);
        return v;
    }
    if (buf) std::free(buf);
    return default_val;
#else
    const char* v = std::getenv(name);
    if (v != nullptr && v[0] != '\0') {
        return std::atoi(v);
    }
    return default_val;
#endif
}

// ============================================================================
// Hand-Tuned sm_89 Inline PTX Primitives
// ============================================================================

__device__ __forceinline__ int ptx_dp4a_s32(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ uint4 ptx_ld_global_nc_v4_u32(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ptx_ld_global_nc_v2_u32(const void* ptr) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
}

// Branchless 3-instruction sm_89 `lop3.b32` (LUT 0xEA = (A & B) | C) Q4_0 nibble unpack!
// Extracts lo/hi nibbles of byte `ub & 0xFF` -> IEEE-FP16 `(1024 + n0, 1024 + n1) + (-1032, -1032)`.
__device__ __forceinline__ float2 ptx_lop3_q4_byte_to_f2(uint32_t ub, __half2 h_bias) {
    uint32_t p;
    const uint32_t c_base = 0x64006400u;
    const uint32_t m_lo   = 0x0000000Fu;
    const uint32_t m_hi   = 0x000F0000u;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(p) : "r"(ub), "r"(m_lo), "r"(c_base));
    const uint32_t shl = ub << 12;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(p) : "r"(shl), "r"(m_hi), "r"(p));
    __half2 h;
    memcpy(&h, &p, 4);
    return __half22float2(__hadd2(h, h_bias));
}

__device__ __forceinline__ float warp_sum_sp(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_sp(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_min_sp(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32_sp(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint4 pack_8f_to_u4_h2_sp(float a0, float a1, float a2, float a3,
                                                     float a4, float a5, float a6, float a7) {
    __half2 h0 = __floats2half2_rn(a0, a1);
    __half2 h1 = __floats2half2_rn(a2, a3);
    __half2 h2 = __floats2half2_rn(a4, a5);
    __half2 h3 = __floats2half2_rn(a6, a7);
    uint4 out;
    memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
    memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
    return out;
}

// ============================================================================
// Stage 1a: Inline PTX sm_89 QSA Upper-Bound Scorer
//   score(q, page p) = sum_d max(q_d * k_min[p, d], q_d * k_max[p, d])
//                    = sum_d (q_pos_d * k_max[p, d] + q_neg_d * k_min[p, d])  [EXACT!]
// Uses `ld.global.nc.v4.u32` (128-bit streaming loads) + `dp4a.s32.s32`!
// 128 threads (4 warps) x 48 CTAs/kvh = 96 CTAs (4 CTAs/SM on RTX 4060) -> saturates GDDR6!
// ============================================================================
template <int HEAD_DIM, int GQA, int N_Q_SAMPLES>
__global__ __launch_bounds__(128, 4) void kernel_mflashkv_qsa_score_ptx(
    const float* __restrict__ Q,             // [M, n_q_heads, HEAD_DIM]
    const int8_t* __restrict__ sparse_k_min, // [max_pages, n_kv_heads, HEAD_DIM]
    const int8_t* __restrict__ sparse_k_max, // [max_pages, n_kv_heads, HEAD_DIM]
    const float* __restrict__ sparse_k_sc,   // [max_pages, n_kv_heads, HEAD_DIM / 32]
    const int32_t* __restrict__ page_table,  // [max_pages]
    float* __restrict__ d_page_scores,       // [n_kv_heads, max_pages]
    const int32_t* __restrict__ d_seq_len_ptr,
    int seq_len_add,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int page_tokens,
    int max_pages,
    int sink_pages,
    int local_pages,
    int top_k_pages,
    int activation_seq_len,
    float attn_scale) {
    const int kvh = blockIdx.x;
    const int cta_id = blockIdx.y;
    const int n_ctas = gridDim.y;
    if (kvh >= n_kv_heads) return;

    const int kv_end = *d_seq_len_ptr + seq_len_add;
    const int n_pages = (kv_end + page_tokens - 1) / page_tokens;
    const int max_sel = sink_pages + local_pages + top_k_pages;
    if (kv_end <= activation_seq_len || n_pages <= max_sel || top_k_pages <= 0) {
        return;
    }

    const int eff_sink = min(sink_pages, n_pages);
    const int mid_end = max(eff_sink, n_pages - local_pages);
    if (eff_sink >= mid_end) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int qh0 = kvh * GQA;

    constexpr int N_BLK = HEAD_DIM >> 5; // 8 (hd=256) or 16 (hd=512)
    __shared__ int8_t s_qpos[N_Q_SAMPLES][GQA][HEAD_DIM];
    __shared__ int8_t s_qneg[N_Q_SAMPLES][GQA][HEAD_DIM];
    __shared__ float  s_qsc[N_Q_SAMPLES][GQA][N_BLK];
    __shared__ float  s_ref[N_Q_SAMPLES][GQA];
    __shared__ float  s_warp_ref[4];

    int sample_m[N_Q_SAMPLES];
    if constexpr (N_Q_SAMPLES == 1) {
        sample_m[0] = 0;
    } else {
        const int last_m = max(0, M - 1);
        sample_m[0] = 0;
        sample_m[1] = last_m / 3;
        sample_m[2] = (2 * last_m) / 3;
        sample_m[3] = last_m;
    }

    // 1. Quantize Q -> (q_pos >= 0, q_neg <= 0, q_scale * attn_scale) into smem
    for (int idx = wid; idx < N_Q_SAMPLES * GQA * N_BLK; idx += 4) {
        const int blk = idx % N_BLK;
        const int tmp = idx / N_BLK;
        const int g   = tmp % GQA;
        const int qs  = tmp / GQA;
        const int d   = (blk << 5) + lane;
        const float qv = __ldg(Q + (static_cast<size_t>(sample_m[qs]) * n_q_heads + (qh0 + g)) * HEAD_DIM + d);
        const float amax = warp_max_sp(fabsf(qv));
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        const int qp = (qv > 0.0f) ? min(127, __float2int_rn(qv * inv_sc)) : 0;
        const int qn = (qv < 0.0f) ? max(-127, __float2int_rn(qv * inv_sc)) : 0;
        s_qpos[qs][g][d] = static_cast<int8_t>(qp);
        s_qneg[qs][g][d] = static_cast<int8_t>(qn);
        if (lane == 0) {
            s_qsc[qs][g][blk] = sc * attn_scale;
        }
    }
    __syncthreads();

    // Pin Q in registers for M=1 (zero smem traffic in hot loop!)
    const int blk_for_lane = (HEAD_DIM == 512) ? (lane >> 1) : (lane >> 2);
    uint4 r_qpos512[GQA];
    uint4 r_qneg512[GQA];
    uint2 r_qpos256[GQA];
    uint2 r_qneg256[GQA];
    float r_qsc1[GQA];
    if constexpr (N_Q_SAMPLES == 1) {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            if constexpr (HEAD_DIM == 512) {
                r_qpos512[g] = reinterpret_cast<const uint4*>(&s_qpos[0][g][0])[lane];
                r_qneg512[g] = reinterpret_cast<const uint4*>(&s_qneg[0][g][0])[lane];
            } else {
                r_qpos256[g] = reinterpret_cast<const uint2*>(&s_qpos[0][g][0])[lane];
                r_qneg256[g] = reinterpret_cast<const uint2*>(&s_qneg[0][g][0])[lane];
            }
            r_qsc1[g] = s_qsc[0][g][blk_for_lane];
        }
    }

    auto score_page_all = [&](int lpage, float out_scores[N_Q_SAMPLES][GQA]) {
        const int ppage = __ldg(page_table + lpage);
        const size_t base_d  = (static_cast<size_t>(ppage) * n_kv_heads + kvh) * HEAD_DIM;
        const size_t base_sc = (static_cast<size_t>(ppage) * n_kv_heads + kvh) * N_BLK;
        const float k_sc = __ldg(sparse_k_sc + base_sc + blk_for_lane);

        if constexpr (HEAD_DIM == 512) {
            const uint4 kmax4 = ptx_ld_global_nc_v4_u32(sparse_k_max + base_d + (lane << 4));
            const uint4 kmin4 = ptx_ld_global_nc_v4_u32(sparse_k_min + base_d + (lane << 4));
            #pragma unroll
            for (int qs = 0; qs < N_Q_SAMPLES; ++qs) {
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    uint4 qp, qn;
                    float q_sc;
                    if constexpr (N_Q_SAMPLES == 1) {
                        qp = r_qpos512[g];
                        qn = r_qneg512[g];
                        q_sc = r_qsc1[g];
                    } else {
                        qp = reinterpret_cast<const uint4*>(&s_qpos[qs][g][0])[lane];
                        qn = reinterpret_cast<const uint4*>(&s_qneg[qs][g][0])[lane];
                        q_sc = s_qsc[qs][g][blk_for_lane];
                    }
                    int acc = 0;
                    acc = ptx_dp4a_s32(static_cast<int>(qp.x), static_cast<int>(kmax4.x), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qp.y), static_cast<int>(kmax4.y), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qp.z), static_cast<int>(kmax4.z), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qp.w), static_cast<int>(kmax4.w), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qn.x), static_cast<int>(kmin4.x), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qn.y), static_cast<int>(kmin4.y), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qn.z), static_cast<int>(kmin4.z), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qn.w), static_cast<int>(kmin4.w), acc);
                    out_scores[qs][g] = warp_sum_sp(static_cast<float>(acc) * (q_sc * k_sc));
                }
            }
        } else {
            const uint2 kmax2 = ptx_ld_global_nc_v2_u32(sparse_k_max + base_d + (lane << 3));
            const uint2 kmin2 = ptx_ld_global_nc_v2_u32(sparse_k_min + base_d + (lane << 3));
            #pragma unroll
            for (int qs = 0; qs < N_Q_SAMPLES; ++qs) {
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    uint2 qp, qn;
                    float q_sc;
                    if constexpr (N_Q_SAMPLES == 1) {
                        qp = r_qpos256[g];
                        qn = r_qneg256[g];
                        q_sc = r_qsc1[g];
                    } else {
                        qp = reinterpret_cast<const uint2*>(&s_qpos[qs][g][0])[lane];
                        qn = reinterpret_cast<const uint2*>(&s_qneg[qs][g][0])[lane];
                        q_sc = s_qsc[qs][g][blk_for_lane];
                    }
                    int acc = 0;
                    acc = ptx_dp4a_s32(static_cast<int>(qp.x), static_cast<int>(kmax2.x), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qp.y), static_cast<int>(kmax2.y), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qn.x), static_cast<int>(kmin2.x), acc);
                    acc = ptx_dp4a_s32(static_cast<int>(qn.y), static_cast<int>(kmin2.y), acc);
                    out_scores[qs][g] = warp_sum_sp(static_cast<float>(acc) * (q_sc * k_sc));
                }
            }
        }
    };

    // 2. Compute per-(sample, GQA-head) sink reference score so softmax shift-invariance prevents
    //    any retrieval head from being drowned out by another head's baseline offset!
    if (eff_sink > 0) {
        float loc_ref[N_Q_SAMPLES][GQA];
        #pragma unroll
        for (int qs = 0; qs < N_Q_SAMPLES; ++qs) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) loc_ref[qs][g] = -1e30f;
        }
        for (int sp = wid; sp < eff_sink; sp += 4) {
            float sc[N_Q_SAMPLES][GQA];
            score_page_all(sp, sc);
            #pragma unroll
            for (int qs = 0; qs < N_Q_SAMPLES; ++qs) {
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    loc_ref[qs][g] = fmaxf(loc_ref[qs][g], sc[qs][g]);
                }
            }
        }
        #pragma unroll
        for (int qs = 0; qs < N_Q_SAMPLES; ++qs) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                if (lane == 0) s_warp_ref[wid] = loc_ref[qs][g];
                __syncthreads();
                if (tid == 0) {
                    float mr = -1e30f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) mr = fmaxf(mr, s_warp_ref[w]);
                    s_ref[qs][g] = mr;
                }
                __syncthreads();
            }
        }
    } else {
        if (tid < N_Q_SAMPLES * GQA) {
            s_ref[tid / GQA][tid % GQA] = 0.0f;
        }
        __syncthreads();
    }

    // 3. Score all middle pages [eff_sink .. mid_end) across all CTAs & warps!
    float* score_row = d_page_scores + static_cast<size_t>(kvh) * max_pages;
    const int global_warp = cta_id * 4 + wid;
    const int warp_stride = n_ctas * 4;

    for (int p = eff_sink + global_warp; p < mid_end; p += warp_stride) {
        float sc[N_Q_SAMPLES][GQA];
        score_page_all(p, sc);
        if (lane == 0) {
            float best_rel = -1e30f;
            #pragma unroll
            for (int qs = 0; qs < N_Q_SAMPLES; ++qs) {
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    best_rel = fmaxf(best_rel, sc[qs][g] - s_ref[qs][g]);
                }
            }
            score_row[p] = best_rel;
        }
    }
}

// ============================================================================
// Stage 1b: Deterministic O(N) 2-Pass 256-Bin Shared-Memory Top-K Page Selector
// Emits sorted ascending logical page indices:
//   [0 .. sink_pages)  U  Top-K(middle)  U  [n_pages - local_pages .. n_pages)
// Sets `d_selected_count[kvh] = -1` when dense fallback should be used!
// ============================================================================
__global__ void kernel_mflashkv_qsa_topk_select(
    const float* __restrict__ d_page_scores, // [n_kv_heads, max_pages]
    int32_t* __restrict__ d_selected_pages,  // [n_kv_heads, max_selected_cap]
    int32_t* __restrict__ d_selected_count,  // [n_kv_heads]
    const int32_t* __restrict__ d_seq_len_ptr,
    int seq_len_add,
    int n_kv_heads,
    int page_tokens,
    int max_pages,
    int max_selected_cap,
    int sink_pages,
    int local_pages,
    int top_k_pages,
    int activation_seq_len) {
    const int kvh = blockIdx.x;
    if (kvh >= n_kv_heads) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int kv_end = *d_seq_len_ptr + seq_len_add;
    const int n_pages = (kv_end + page_tokens - 1) / page_tokens;
    const int max_sel = min(max_selected_cap, sink_pages + local_pages + top_k_pages);

    if (kv_end <= activation_seq_len || n_pages <= max_sel || top_k_pages <= 0) {
        if (tid == 0) d_selected_count[kvh] = -1;
        return;
    }

    const int eff_sink = min(sink_pages, n_pages);
    const int mid_end  = max(eff_sink, n_pages - local_pages);
    const int eff_local = n_pages - mid_end;
    const int n_mid = mid_end - eff_sink;
    const int k_budget = min(top_k_pages, min(n_mid, max_selected_cap - eff_sink - eff_local));

    const float* scores = d_page_scores + static_cast<size_t>(kvh) * max_pages;
    int32_t* out_pages  = d_selected_pages + static_cast<size_t>(kvh) * max_selected_cap;

    // Emit sink pages [0 .. eff_sink)
    for (int i = tid; i < eff_sink; i += 256) {
        out_pages[i] = i;
    }

    if (k_budget <= 0) {
        for (int i = tid; i < eff_local; i += 256) {
            out_pages[eff_sink + i] = mid_end + i;
        }
        if (tid == 0) d_selected_count[kvh] = eff_sink + eff_local;
        return;
    }

    // Shared buffers for 2-pass histogram + O(1) warp-ballot ascending emission!
    __shared__ uint32_t s_hist[256];
    __shared__ float s_min_w[8];
    __shared__ float s_max_w[8];
    __shared__ float s_lo, s_hi, s_thresh_hi, s_thresh_lo;
    __shared__ int s_rem_ties;
    __shared__ int s_out_cursor;
    __shared__ int s_tie_cursor;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_tie[8];

    // 1. Find [min_s, max_s] across middle pages
    float lmin = 1e30f, lmax = -1e30f;
    for (int p = eff_sink + tid; p < mid_end; p += 256) {
        const float v = __ldg(scores + p);
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    lmin = warp_min_sp(lmin);
    lmax = warp_max_sp(lmax);
    if (lane == 0) {
        s_min_w[wid] = lmin;
        s_max_w[wid] = lmax;
    }
    __syncthreads();
    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_min_w[w]);
            mx = fmaxf(mx, s_max_w[w]);
        }
        s_lo = mn;
        s_hi = mx;
    }
    __syncthreads();

    if (s_hi - s_lo <= 1e-6f) {
        // Degenerate all-equal scores: take most recent k_budget middle pages before local window
        const int take_start = mid_end - k_budget;
        for (int i = tid; i < k_budget; i += 256) {
            out_pages[eff_sink + i] = take_start + i;
        }
        for (int i = tid; i < eff_local; i += 256) {
            out_pages[eff_sink + k_budget + i] = mid_end + i;
        }
        if (tid == 0) d_selected_count[kvh] = eff_sink + k_budget + eff_local;
        return;
    }

    // 2. Coarse 256-bin histogram over [s_lo, s_hi]
    s_hist[tid] = 0u;
    __syncthreads();
    {
        const float lo = s_lo;
        const float span = s_hi - lo;
        const float inv = 256.0f / span;
        for (int p = eff_sink + tid; p < mid_end; p += 256) {
            const float v = __ldg(scores + p);
            int b = static_cast<int>((v - lo) * inv);
            b = max(0, min(255, b));
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncthreads();

    __shared__ int s_coarse_pivot;
    __shared__ int s_above_coarse;
    if (tid == 0) {
        int above = 0;
        int piv = 0;
        for (int b = 255; b >= 0; --b) {
            const int cnt = static_cast<int>(s_hist[b]);
            if (above + cnt >= k_budget) {
                piv = b;
                break;
            }
            above += cnt;
        }
        s_coarse_pivot = piv;
        s_above_coarse = above;
    }
    __syncthreads();

    // 3. Fine 256-bin histogram zooming into coarse pivot bin [lo2, hi2]
    const float c_lo = s_lo;
    const float c_span = s_hi - c_lo;
    const float lo2 = c_lo + (static_cast<float>(s_coarse_pivot) / 256.0f) * c_span;
    const float hi2 = (s_coarse_pivot == 255) ? s_hi : (c_lo + (static_cast<float>(s_coarse_pivot + 1) / 256.0f) * c_span);
    s_hist[tid] = 0u;
    __syncthreads();

    const float span2 = hi2 - lo2;
    const float inv2 = (span2 > 1e-12f) ? (256.0f / span2) : 0.0f;
    for (int p = eff_sink + tid; p < mid_end; p += 256) {
        const float v = __ldg(scores + p);
        if (v >= lo2 && v <= hi2) {
            int b = (inv2 > 0.0f) ? static_cast<int>((v - lo2) * inv2) : 0;
            b = max(0, min(255, b));
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int need_in_coarse = k_budget - s_above_coarse;
        int above2 = 0;
        int piv2 = 0;
        for (int b = 255; b >= 0; --b) {
            const int cnt = static_cast<int>(s_hist[b]);
            if (above2 + cnt >= need_in_coarse) {
                piv2 = b;
                break;
            }
            above2 += cnt;
        }
        // Strict threshold: everything strictly above fine pivot bin is definitely kept.
        // Tie band: [thresh_lo, thresh_hi] fills the remaining exact slots up to k_budget.
        s_thresh_hi = (piv2 == 255) ? (hi2 + 1.0f) : (lo2 + (static_cast<float>(piv2 + 1) / 256.0f) * span2);
        s_thresh_lo = lo2 + (static_cast<float>(piv2) / 256.0f) * span2;
        if (s_coarse_pivot == 0 && piv2 == 0) s_thresh_lo = s_lo - 1.0f;
        s_out_cursor = eff_sink;
        s_tie_cursor = 0;
        s_rem_ties = 0;
    }
    __syncthreads();

    // Count exact number of strictly-above pages so tie budget is exact even with FP rounding at bin edges
    int my_strict = 0;
    for (int p = eff_sink + tid; p < mid_end; p += 256) {
        if (__ldg(scores + p) > s_thresh_hi) ++my_strict;
    }
    my_strict = warp_sum_i32_sp(my_strict);
    if (lane == 0) s_warp_cnt[wid] = my_strict;
    __syncthreads();
    if (tid == 0) {
        int total_strict = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_strict += s_warp_cnt[w];
        s_rem_ties = max(0, k_budget - total_strict);
    }
    __syncthreads();

    // 4. Emit Top-K middle pages in STRICTLY ASCENDING page order using warp-ballot (only 2 syncs/chunk!)
    const float t_hi = s_thresh_hi;
    const float t_lo = s_thresh_lo;
    const int max_ties = s_rem_ties;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int base = eff_sink; base < mid_end; base += 256) {
        const int p = base + tid;
        int is_strict = 0;
        int is_tie = 0;
        if (p < mid_end) {
            const float v = __ldg(scores + p);
            if (v > t_hi) {
                is_strict = 1;
            } else if (v >= t_lo) {
                is_tie = 1;
            }
        }
        const uint32_t tie_ballot = __ballot_sync(0xFFFFFFFFu, is_tie != 0);
        const uint32_t strict_ballot = __ballot_sync(0xFFFFFFFFu, is_strict != 0);
        if (lane == 0) {
            s_warp_tie[wid] = __popc(tie_ballot);
            s_warp_cnt[wid] = __popc(strict_ballot);
        }
        __syncthreads();

        // Fast warp-level prefix sum across the 8 warps!
        int tie_warp_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) tie_warp_off += s_warp_tie[w];
        }
        const int global_tie_idx = s_tie_cursor + tie_warp_off + __popc(tie_ballot & lane_mask_lt);
        const int keep = (is_strict || (is_tie && global_tie_idx < max_ties)) ? 1 : 0;

        const uint32_t keep_ballot = __ballot_sync(0xFFFFFFFFu, keep != 0);
        if (lane == 0) s_warp_cnt[wid] = __popc(keep_ballot);
        __syncthreads();

        int keep_warp_off = 0;
        int chunk_keep_total = 0;
        int chunk_tie_total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) keep_warp_off += s_warp_cnt[w];
            chunk_keep_total += s_warp_cnt[w];
            chunk_tie_total  += s_warp_tie[w];
        }
        const int dst_idx = s_out_cursor + keep_warp_off + __popc(keep_ballot & lane_mask_lt);
        if (keep && dst_idx < eff_sink + k_budget) {
            out_pages[dst_idx] = p;
        }
        __syncthreads();
        if (tid == 0) {
            s_out_cursor = min(eff_sink + k_budget, s_out_cursor + chunk_keep_total);
            s_tie_cursor += chunk_tie_total;
        }
        __syncthreads();
    }

    // 5. Emit local window pages [mid_end .. n_pages) right after selected middle pages!
    const int mid_written = s_out_cursor - eff_sink;
    const int local_base = eff_sink + mid_written;
    for (int i = tid; i < eff_local; i += 256) {
        out_pages[local_base + i] = mid_end + i;
    }
    if (tid == 0) {
        d_selected_count[kvh] = local_base + eff_local;
    }
}

// ============================================================================
// Vectorized KV Loaders for Sparse Attention (F16 / FP8 / Q8_0 / Q4_0 / K8V4!)
// K_MODE / V_MODE: 0=F16, 1=FP8_E4M3, 2=Q8_0, 3=Q4_0 (inline PTX lop3.b32!)
// ============================================================================
template <int MODE, int HEAD_DIM>
__device__ __forceinline__ void load_kv_lane_sparse(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int ppage, int slot, int kvh,
    int n_kv_heads, int page_tokens, size_t page_bytes,
    int lane,
    float out[HEAD_DIM / 32]) {
    constexpr int PER_LANE = HEAD_DIM / 32;
    const size_t base = static_cast<size_t>(ppage) * page_bytes;

    if constexpr (MODE == 0) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        const uint4* ptr = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(pool + base) + row_off);
        constexpr int N_U4 = PER_LANE / 8;
        #pragma unroll
        for (int vi = 0; vi < N_U4; ++vi) {
            const uint4 w = ptx_ld_global_nc_v4_u32(ptr + lane * N_U4 + vi);
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &w.x, 4); memcpy(&h1, &w.y, 4);
            memcpy(&h2, &w.z, 4); memcpy(&h3, &w.w, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            out[vi * 8 + 0] = f0.x; out[vi * 8 + 1] = f0.y;
            out[vi * 8 + 2] = f1.x; out[vi * 8 + 3] = f1.y;
            out[vi * 8 + 4] = f2.x; out[vi * 8 + 5] = f2.y;
            out[vi * 8 + 6] = f3.x; out[vi * 8 + 7] = f3.y;
        }
    } else if constexpr (MODE == 1 || MODE == 2) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const float sc = __ldg(scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
        auto unpack4 = [&](uint32_t w, int dst_idx) {
            if constexpr (MODE == 1) {
                __nv_fp8x4_e4m3 f4;
                memcpy(&f4, &w, 4);
                const float4 v = static_cast<float4>(f4);
                out[dst_idx + 0] = v.x * sc; out[dst_idx + 1] = v.y * sc;
                out[dst_idx + 2] = v.z * sc; out[dst_idx + 3] = v.w * sc;
            } else {
                out[dst_idx + 0] = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
                out[dst_idx + 1] = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * sc;
                out[dst_idx + 2] = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * sc;
                out[dst_idx + 3] = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * sc;
            }
        };
        if constexpr (HEAD_DIM == 256) {
            const uint2 w = ptx_ld_global_nc_v2_u32(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            unpack4(w.x, 0); unpack4(w.y, 4);
        } else {
            const uint4 w = ptx_ld_global_nc_v4_u32(reinterpret_cast<const uint4*>(pool + base + row_off) + lane);
            unpack4(w.x, 0); unpack4(w.y, 4); unpack4(w.z, 8); unpack4(w.w, 12);
        }
    } else {
        constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const float sc = __ldg(scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
        const __half2 h_bias = __float2half2_rn(-1032.0f);
        auto unpack8 = [&](uint32_t w, int dst_idx) {
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const float2 f = ptx_lop3_q4_byte_to_f2(w >> (bi * 8), h_bias);
                out[dst_idx + bi * 2 + 0] = f.x * sc;
                out[dst_idx + bi * 2 + 1] = f.y * sc;
            }
        };
        if constexpr (HEAD_DIM == 256) {
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pool + base + row_off) + lane);
            unpack8(w, 0);
        } else {
            const uint2 w = ptx_ld_global_nc_v2_u32(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            unpack8(w.x, 0);
            unpack8(w.y, 8);
        }
    }
}

template <int MODE, int HEAD_DIM>
__device__ __forceinline__ void load_kv_row_to_smem_f16_sparse(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int ppage, int slot, int kvh,
    int n_kv_heads, int page_tokens, size_t page_bytes,
    int lane,
    uint4* dst_u4) {
    constexpr int HD8 = HEAD_DIM >> 3;
    const size_t base = static_cast<size_t>(ppage) * page_bytes;
    if constexpr (MODE == 0) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(pool + base) + row_off);
        #pragma unroll
        for (int i = lane; i < HD8; i += 32) dst_u4[i] = ptx_ld_global_nc_v4_u32(src + i);
    } else if constexpr (MODE == 1 || MODE == 2) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        auto cvt4 = [](uint32_t w, float s) -> float4 {
            if constexpr (MODE == 1) {
                __nv_fp8x4_e4m3 f4;
                memcpy(&f4, &w, 4);
                const float4 v = static_cast<float4>(f4);
                return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
            } else {
                return make_float4(static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * s,
                                   static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * s,
                                   static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * s,
                                   static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * s);
            }
        };
        if constexpr (HEAD_DIM == 256) {
            const float sc = __ldg(scales + sc_base + (lane >> 2));
            const uint2 w = ptx_ld_global_nc_v2_u32(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            const float4 f0 = cvt4(w.x, sc), f1 = cvt4(w.y, sc);
            dst_u4[lane] = pack_8f_to_u4_h2_sp(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
        } else {
            const float sc0 = __ldg(scales + sc_base + (lane >> 2));
            const float sc1 = __ldg(scales + sc_base + 8 + (lane >> 2));
            const uint2* src2 = reinterpret_cast<const uint2*>(pool + base + row_off);
            const uint2 w0 = ptx_ld_global_nc_v2_u32(src2 + lane);
            const uint2 w1 = ptx_ld_global_nc_v2_u32(src2 + 32 + lane);
            const float4 f0 = cvt4(w0.x, sc0), f1 = cvt4(w0.y, sc0);
            const float4 f2 = cvt4(w1.x, sc1), f3 = cvt4(w1.y, sc1);
            dst_u4[lane]      = pack_8f_to_u4_h2_sp(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
            dst_u4[32 + lane] = pack_8f_to_u4_h2_sp(f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w);
        }
    } else {
        constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const __half2 h_bias = __float2half2_rn(-1032.0f);
        auto unpack8 = [h_bias](uint32_t w, float s) -> uint4 {
            const float2 f0 = ptx_lop3_q4_byte_to_f2(w, h_bias);
            const float2 f1 = ptx_lop3_q4_byte_to_f2(w >> 8, h_bias);
            const float2 f2 = ptx_lop3_q4_byte_to_f2(w >> 16, h_bias);
            const float2 f3 = ptx_lop3_q4_byte_to_f2(w >> 24, h_bias);
            return pack_8f_to_u4_h2_sp(f0.x * s, f0.y * s, f1.x * s, f1.y * s,
                                       f2.x * s, f2.y * s, f3.x * s, f3.y * s);
        };
        if constexpr (HEAD_DIM == 256) {
            const float sc = __ldg(scales + sc_base + (lane >> 2));
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pool + base + row_off) + lane);
            dst_u4[lane] = unpack8(w, sc);
        } else {
            const float sc0 = __ldg(scales + sc_base + (lane >> 2));
            const float sc1 = __ldg(scales + sc_base + 8 + (lane >> 2));
            const uint32_t* src1 = reinterpret_cast<const uint32_t*>(pool + base + row_off);
            const uint32_t w0 = __ldg(src1 + lane);
            const uint32_t w1 = __ldg(src1 + 32 + lane);
            dst_u4[lane]      = unpack8(w0, sc0);
            dst_u4[32 + lane] = unpack8(w1, sc1);
        }
    }
}

__device__ __forceinline__ void emit_head_outputs_sp(
    const float* s_out,
    float* O_f32,
    kernels::BlockQ8_1* O_q8,
    __half* O_f16,
    size_t head_flat_idx,
    int head_dim,
    int wid, int lane, int tid) {
    if (O_f32) {
        float* dst = O_f32 + head_flat_idx * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = s_out[d];
    }
    if (O_f16) {
        __half* dst = O_f16 + head_flat_idx * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = __float2half(s_out[d]);
    }
    if (O_q8) {
        const int n_grp = head_dim >> 5;
        kernels::BlockQ8_1* dst_q = O_q8 + head_flat_idx * n_grp;
        const int n_warps = blockDim.x >> 5;
        for (int b = wid; b < n_grp; b += n_warps) {
            const float val = s_out[(b << 5) + lane];
            const float amax = warp_max_sp(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_sp(q);
            kernels::BlockQ8_1& blk = dst_q[b];
            blk.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                blk.d = d;
                blk.s = d * static_cast<float>(sumi);
            }
        }
    }
}

// ============================================================================
// Stage 2a: Sparse 4x-GQA Single-Launch FlashDecoding (M = 1)
// Supports ALL 5 KV dtypes via `(K_MODE, V_MODE)`:
//   F16(0,0), FP8(1,1), Q8_0(2,2), Q4_0(3,3), K8V4(2,3)!
// Reads ONLY `d_selected_pages[kvh]` (~164 pages at 128K -> >45x KV BW cut!),
// seamlessly falls back to dense `[0 .. kv_end)` when `d_selected_count[kvh] < 0`!
// ============================================================================
template <int K_MODE, int V_MODE, int HEAD_DIM, int GQA, int SPLITS>
__global__ __launch_bounds__(256, 2) void kernel_flash_decode_gqa_m1_sparse(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_selected_pages,
    const int32_t* __restrict__ d_selected_count,
    float* __restrict__ O_f32,
    kernels::BlockQ8_1* __restrict__ O_q8,
    float* __restrict__ split_scratch, // [n_q_heads, SPLITS, HEAD_DIM + 2]
    int32_t* __restrict__ d_counters,  // [n_kv_heads], 0-initialized
    const int32_t* __restrict__ d_seq_len,
    int n_q_heads, int n_kv_heads,
    int page_tokens, int max_selected,
    size_t page_bytes_k, size_t page_bytes_v,
    float attn_scale) {
    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    if (kvh >= n_kv_heads || split_id >= SPLITS) return;

    const int kv_end = *d_seq_len;
    const int sel_count = d_selected_count ? __ldg(d_selected_count + kvh) : -1;
    const bool is_sparse = (sel_count >= 0);
    const int n_all_pages = (kv_end + page_tokens - 1) / page_tokens;
    const int total_pages = is_sparse ? sel_count : n_all_pages;

    const bool single_pass = (total_pages <= 12) || (SPLITS == 1);
    if (single_pass && split_id > 0) return;

    int p_begin, p_end;
    if (single_pass) {
        p_begin = 0;
        p_end   = total_pages;
    } else {
        const int per_split = (total_pages + SPLITS - 1) / SPLITS;
        p_begin = split_id * per_split;
        p_end   = min(total_pages, p_begin + per_split);
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qh0  = kvh * GQA;

    __shared__ float sq[GQA][HEAD_DIM];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float* qp = Q + static_cast<size_t>(qh0 + g) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += 256) sq[g][d] = __ldg(qp + d);
    }
    __syncthreads();

    constexpr int PER_LANE = HEAD_DIM / 32;
    constexpr int N_F4 = PER_LANE / 4;
    const int d0_lane = lane * PER_LANE;

    float acc[GQA][PER_LANE];
    float m_w[GQA], l_w[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        m_w[g] = -1e30f;
        l_w[g] = 0.0f;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) acc[g][r] = 0.0f;
    }

    const int32_t* sel_row = d_selected_pages ? (d_selected_pages + static_cast<size_t>(kvh) * max_selected) : nullptr;
    const __half2 h_bias = __float2half2_rn(-1032.0f);

    for (int p_idx = p_begin; p_idx < p_end; ++p_idx) {
        const int lpage = is_sparse ? __ldg(sel_row + p_idx) : p_idx;
        const int ppage = __ldg(page_table + lpage);
        const int page_tok_start = lpage * page_tokens;
        const int valid_slots = min(page_tokens, kv_end - page_tok_start);

        for (int slot = wid; slot < valid_slots; slot += 8) {
            float dot[GQA];
            if constexpr (K_MODE == 2) {
                // Zero-spill streaming INT8 K dot product (K8V4 / Q8_0: 0 bytes stack frame!)
                constexpr int N_BLK = HEAD_DIM >> 5;
                const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
                const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
                const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
                const float k_sc = __ldg(k_scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
                #pragma unroll
                for (int g = 0; g < GQA; ++g) dot[g] = 0.0f;
                auto dot_i8x4 = [&](uint32_t w, int f4_idx) {
                    const float k0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu));
                    const float k1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu));
                    const float k2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu));
                    const float k3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu));
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float4 qv = *reinterpret_cast<const float4*>(&sq[g][d0_lane + f4_idx * 4]);
                        dot[g] = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, fmaf(qv.w, k3, dot[g]))));
                    }
                };
                if constexpr (HEAD_DIM == 256) {
                    const uint2 kw = ptx_ld_global_nc_v2_u32(reinterpret_cast<const uint2*>(k_pool + base + row_off) + lane);
                    dot_i8x4(kw.x, 0); dot_i8x4(kw.y, 1);
                } else {
                    const uint4 kw = ptx_ld_global_nc_v4_u32(reinterpret_cast<const uint4*>(k_pool + base + row_off) + lane);
                    dot_i8x4(kw.x, 0); dot_i8x4(kw.y, 1); dot_i8x4(kw.z, 2); dot_i8x4(kw.w, 3);
                }
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    dot[g] = warp_sum_sp(dot[g] * k_sc) * attn_scale;
                }
            } else if constexpr (K_MODE == 3) {
                constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
                constexpr int N_BLK = HEAD_DIM >> 5;
                const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
                const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
                const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
                const float k_sc = __ldg(k_scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
                #pragma unroll
                for (int g = 0; g < GQA; ++g) dot[g] = 0.0f;
                auto dot_u32 = [&](uint32_t u, int f2_off) {
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const float2 kf = ptx_lop3_q4_byte_to_f2(u >> (bi * 8), h_bias);
                        #pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            const float2 qf = reinterpret_cast<const float2*>(&sq[g][d0_lane])[f2_off + bi];
                            dot[g] = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot[g]));
                        }
                    }
                };
                if constexpr (HEAD_DIM == 256) {
                    dot_u32(__ldg(reinterpret_cast<const uint32_t*>(k_pool + base + row_off) + lane), 0);
                } else {
                    const uint2 kw = ptx_ld_global_nc_v2_u32(reinterpret_cast<const uint2*>(k_pool + base + row_off) + lane);
                    dot_u32(kw.x, 0);
                    dot_u32(kw.y, 4);
                }
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    dot[g] = warp_sum_sp(dot[g] * k_sc) * attn_scale;
                }
            } else {
                float kv[PER_LANE];
                load_kv_lane_sparse<K_MODE, HEAD_DIM>(
                    k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, kv);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int f = 0; f < N_F4; ++f) {
                        const float4 qv = *reinterpret_cast<const float4*>(&sq[g][d0_lane + f * 4]);
                        s = fmaf(qv.x, kv[f * 4 + 0], s);
                        s = fmaf(qv.y, kv[f * 4 + 1], s);
                        s = fmaf(qv.z, kv[f * 4 + 2], s);
                        s = fmaf(qv.w, kv[f * 4 + 3], s);
                    }
                    dot[g] = warp_sum_sp(s) * attn_scale;
                }
            }

            float alpha[GQA], prob[GQA];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const float sc = dot[g];
                const float m_new = fmaxf(m_w[g], sc);
                alpha[g] = (l_w[g] > 0.0f) ? __expf(m_w[g] - m_new) : 0.0f;
                prob[g]  = __expf(sc - m_new);
                l_w[g]   = l_w[g] * alpha[g] + prob[g];
                m_w[g]   = m_new;
            }

            if constexpr (V_MODE == 3) {
                constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
                constexpr int N_BLK = HEAD_DIM >> 5;
                const size_t base = static_cast<size_t>(ppage) * page_bytes_v;
                const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
                const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
                const float v_sc = __ldg(v_scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
                #pragma unroll
                for (int g = 0; g < GQA; ++g) prob[g] *= v_sc;
                auto acc_u32 = [&](uint32_t u, int r_off) {
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const float2 vf = ptx_lop3_q4_byte_to_f2(u >> (bi * 8), h_bias);
                        #pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            acc[g][r_off + bi * 2 + 0] = fmaf(acc[g][r_off + bi * 2 + 0], alpha[g], prob[g] * vf.x);
                            acc[g][r_off + bi * 2 + 1] = fmaf(acc[g][r_off + bi * 2 + 1], alpha[g], prob[g] * vf.y);
                        }
                    }
                };
                if constexpr (HEAD_DIM == 256) {
                    acc_u32(__ldg(reinterpret_cast<const uint32_t*>(v_pool + base + row_off) + lane), 0);
                } else {
                    const uint2 vw = ptx_ld_global_nc_v2_u32(reinterpret_cast<const uint2*>(v_pool + base + row_off) + lane);
                    acc_u32(vw.x, 0);
                    acc_u32(vw.y, 8);
                }
            } else {
                float vv[PER_LANE];
                load_kv_lane_sparse<V_MODE, HEAD_DIM>(
                    v_pool, v_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, vv);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float a = alpha[g], p = prob[g];
                    #pragma unroll
                    for (int r = 0; r < PER_LANE; ++r) {
                        acc[g][r] = fmaf(acc[g][r], a, p * vv[r]);
                    }
                }
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][HEAD_DIM];
    __shared__ float s_final[HEAD_DIM];

    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { s_m[wid] = m_w[g]; s_l[wid] = l_w[g]; }
        #pragma unroll
        for (int f = 0; f < N_F4; ++f) {
            *reinterpret_cast<float4*>(&s_o[wid][d0_lane + f * 4]) =
                make_float4(acc[g][f * 4 + 0], acc[g][f * 4 + 1], acc[g][f * 4 + 2], acc[g][f * 4 + 3]);
        }
        __syncthreads();

        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float sw[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sw[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * sw[w];
        }

        const int qh = qh0 + g;
        if (single_pass) {
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            for (int d = tid; d < HEAD_DIM; d += 256) {
                float o_all = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
                s_final[d] = o_all * inv_l;
            }
            __syncthreads();
            emit_head_outputs_sp(s_final, O_f32, O_q8, nullptr, static_cast<size_t>(qh), HEAD_DIM, wid, lane, tid);
            __syncthreads();
        } else {
            float* dst = split_scratch + (static_cast<size_t>(qh) * SPLITS + split_id) * slot_stride;
            if (tid == 0) {
                dst[HEAD_DIM]     = m_all;
                dst[HEAD_DIM + 1] = l_all;
            }
            for (int d = tid; d < HEAD_DIM; d += 256) {
                float o_all = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
                dst[d] = o_all;
            }
            __syncthreads();
        }
    }

    if (single_pass) return;

    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(d_counters + kvh, 1) + 1;
        s_is_last = (done == SPLITS) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = qh0 + g;
        const float* head_base = split_scratch + static_cast<size_t>(qh) * SPLITS * slot_stride;
        float m_all = -1e30f;
        float ms[SPLITS], ls[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ms[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM);
            ls[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM + 1);
            if (ls[s] > 0.0f) m_all = fmaxf(m_all, ms[s]);
        }
        float l_all = 0.0f;
        float ws[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ws[s] = (ls[s] > 0.0f) ? __expf(ms[s] - m_all) : 0.0f;
            l_all += ls[s] * ws[s];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int d = tid; d < HEAD_DIM; d += 256) {
            float o_all = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLITS; ++s) {
                if (ws[s] > 0.0f) o_all += __ldcg(head_base + s * slot_stride + d) * ws[s];
            }
            s_final[d] = o_all * inv_l;
        }
        __syncthreads();
        emit_head_outputs_sp(s_final, O_f32, O_q8, nullptr, static_cast<size_t>(qh), HEAD_DIM, wid, lane, tid);
        __syncthreads();
    }
    if (tid == 0) {
        d_counters[kvh] = 0;
    }
}

// ============================================================================
// Stage 2b: Sparse Shared-KV Multi-Query Tensor Core Verify Attention (M=2..32)
// Reads ONLY `d_selected_pages[kvh]` ONCE across all `M * GQA` queries using
// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FULL FP32 acc_o, STACK:0)!
// ============================================================================
template <int K_MODE, int V_MODE, int HEAD_DIM, int GQA, int SPLITS>
__global__ __launch_bounds__((HEAD_DIM >= 512) ? 512 : 256, 1) void kernel_flash_verify_shared_kv_sparse(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_selected_pages,
    const int32_t* __restrict__ d_selected_count,
    float* __restrict__ O_f32,
    kernels::BlockQ8_1* __restrict__ O_q8,
    __half* __restrict__ O_f16,
    float* __restrict__ split_scratch, // [M, n_q_heads, SPLITS, HEAD_DIM + 2]
    int32_t* __restrict__ d_counters,  // [2 * n_kv_heads], 0-initialized
    const int32_t* __restrict__ d_start_pos,
    const uint32_t* __restrict__ d_tree_mask,
    int M, int n_q_heads, int n_kv_heads,
    int page_tokens, int max_selected,
    size_t page_bytes_k, size_t page_bytes_v,
    float attn_scale) {
    constexpr int M_BLOCK = 16;
    constexpr int BR = M_BLOCK * GQA;                  // 64 (GQA=4)
    constexpr int BC = 16;                             // 1 page = 16 KV tokens
    constexpr int LD_S = HEAD_DIM + 8;
    constexpr int D_PER_WARP = 128;
    constexpr int DN_TILES = D_PER_WARP / 8;           // 16 -> 64 float regs/thread
    constexpr int D_SPLITS = HEAD_DIM / D_PER_WARP;    // 2 (hd=256) or 4 (hd=512)
    constexpr int N_WARPS = (HEAD_DIM >= 512) ? 16 : 8;
    constexpr int Q_WGRPS = N_WARPS / D_SPLITS;        // 4
    static_assert(Q_WGRPS * 16 == BR, "Q_WGRPS * 16 must equal BR");

    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    const int q_chunk  = blockIdx.z;
    const int tok0     = q_chunk * M_BLOCK;
    if (kvh >= n_kv_heads || split_id >= SPLITS || tok0 >= M) return;

    const int base_pos = *d_start_pos;
    const int kv_end   = base_pos + M;
    const int sel_count = d_selected_count ? __ldg(d_selected_count + kvh) : -1;
    const bool is_sparse = (sel_count >= 0);
    const int n_all_pages = (kv_end + page_tokens - 1) / page_tokens;
    const int total_pages = is_sparse ? sel_count : n_all_pages;

    const bool single_pass = (total_pages <= 12) || (SPLITS == 1);
    if (single_pass && split_id > 0) return;

    int p_begin, p_end;
    if (single_pass) {
        p_begin = 0;
        p_end   = total_pages;
    } else {
        const int per_split = (total_pages + SPLITS - 1) / SPLITS;
        p_begin = split_id * per_split;
        p_end   = min(total_pages, p_begin + per_split);
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    extern __shared__ __half smem_sp_ver[];
    __half* sQ  = smem_sp_ver;
    __half* sKV = smem_sp_ver + BR * LD_S;
    float*  sS  = reinterpret_cast<float*>(sKV + BC * LD_S);

    const int qh0 = kvh * GQA;
    const int m_local = min(M_BLOCK, M - tok0);
    const int active_rows = m_local * GQA;

    constexpr int HD4 = HEAD_DIM >> 2;
    if (p_begin < p_end) {
        for (int r = wid; r < BR; r += N_WARPS) {
            uint2* dst4 = reinterpret_cast<uint2*>(sQ + r * LD_S);
            if (r < active_rows) {
                const int tok = tok0 + (r / GQA);
                const int qh  = qh0 + (r % GQA);
                const float4* src4 = reinterpret_cast<const float4*>(
                    Q + (static_cast<size_t>(tok) * n_q_heads + qh) * HEAD_DIM);
                #pragma unroll
                for (int i = lane; i < HD4; i += 32) {
                    const float4 v = __ldg(src4 + i);
                    __half2 h0 = __floats2half2_rn(v.x, v.y);
                    __half2 h1 = __floats2half2_rn(v.z, v.w);
                    uint2 pack;
                    memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
                    dst4[i] = pack;
                }
            } else {
                #pragma unroll
                for (int i = lane; i < HD4; i += 32) dst4[i] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    const int q_wgrp = wid / D_SPLITS;
    const int d_part = wid % D_SPLITS;
    const int d_base = d_part * D_PER_WARP;

    const int rbase  = q_wgrp * 16;
    const int row_lo = rbase + g;
    const int row_hi = rbase + g + 8;
    const int tlo = tok0 + (row_lo / GQA);
    const int thi = tok0 + (row_hi / GQA);
    const uint32_t mask_lo = (tlo < M) ? (d_tree_mask ? __ldg(d_tree_mask + tlo) : ((tlo == 31) ? 0xFFFFFFFFu : ((1u << (tlo + 1)) - 1u))) : 0u;
    const uint32_t mask_hi = (thi < M) ? (d_tree_mask ? __ldg(d_tree_mask + thi) : ((thi == 31) ? 0xFFFFFFFFu : ((1u << (thi + 1)) - 1u))) : 0u;

    float acc_o[DN_TILES][4];
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    #pragma unroll
    for (int dn = 0; dn < DN_TILES; ++dn) {
        acc_o[dn][0] = 0.0f; acc_o[dn][1] = 0.0f;
        acc_o[dn][2] = 0.0f; acc_o[dn][3] = 0.0f;
    }

    constexpr int HD8 = HEAD_DIM >> 3;
    float2* sS2 = reinterpret_cast<float2*>(sS);
    float2* s_my_s2 = sS2 + (q_wgrp * D_SPLITS + d_part) * 128;
    const int32_t* sel_row = d_selected_pages ? (d_selected_pages + static_cast<size_t>(kvh) * max_selected) : nullptr;

    for (int p_idx = p_begin; p_idx < p_end; ++p_idx) {
        const int lpage = is_sparse ? __ldg(sel_row + p_idx) : p_idx;
        const int ppage = __ldg(page_table + lpage);
        const int kv_tile = lpage * page_tokens;

        // 1. Load K page [BC, HEAD_DIM] into sKV
        #pragma unroll
        for (int r = wid; r < BC; r += N_WARPS) {
            const int pos = kv_tile + r;
            uint4* dst_k = reinterpret_cast<uint4*>(sKV + r * LD_S);
            if (pos < kv_end) {
                load_kv_row_to_smem_f16_sparse<K_MODE, HEAD_DIM>(
                    k_pool, k_scales, ppage, r, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, dst_k);
            } else {
                #pragma unroll
                for (int i = lane; i < HD8; i += 32) dst_k[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. D-Split Q @ K^T
        float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k_off = d_base + ki * 16;
            const uint32_t* sq_lo = reinterpret_cast<const uint32_t*>(sQ + row_lo * LD_S + k_off);
            const uint32_t* sq_hi = reinterpret_cast<const uint32_t*>(sQ + row_hi * LD_S + k_off);
            const uint32_t a0 = sq_lo[t], a1 = sq_hi[t], a2 = sq_lo[t + 4], a3 = sq_hi[t + 4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* sk = reinterpret_cast<const uint32_t*>(sKV + (j * 8 + g) * LD_S + k_off);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_acc[j][0]), "=f"(s_acc[j][1]), "=f"(s_acc[j][2]), "=f"(s_acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(sk[t]), "r"(sk[t + 4]),
                      "f"(s_acc[j][0]), "f"(s_acc[j][1]), "f"(s_acc[j][2]), "f"(s_acc[j][3]));
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s_my_s2[j * 32 + lane]      = make_float2(s_acc[j][0], s_acc[j][1]);
            s_my_s2[64 + j * 32 + lane] = make_float2(s_acc[j][2], s_acc[j][3]);
        }
        __syncthreads();

        // 3. Reduce D-Split S + causal/tree mask
        const bool need_mask = (kv_tile + BC > base_pos);
        float mt_lo = -1e30f, mt_hi = -1e30f;
        float s_all[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int dp = 0; dp < D_SPLITS; ++dp) {
                const float2* s_dp2 = sS2 + (q_wgrp * D_SPLITS + dp) * 128;
                const float2 fl = s_dp2[j * 32 + lane];
                const float2 fh = s_dp2[64 + j * 32 + lane];
                v0 += fl.x; v1 += fl.y;
                v2 += fh.x; v3 += fh.y;
            }
            v0 *= attn_scale; v1 *= attn_scale;
            v2 *= attn_scale; v3 *= attn_scale;
            if (need_mask) {
                const int k0 = kv_tile + j * 8 + t * 2;
                const int k1 = k0 + 1;
                const bool v0_lo = (k0 < kv_end) && (k0 < base_pos || (((mask_lo >> (k0 - base_pos)) & 1u) != 0u));
                const bool v1_lo = (k1 < kv_end) && (k1 < base_pos || (((mask_lo >> (k1 - base_pos)) & 1u) != 0u));
                const bool v0_hi = (k0 < kv_end) && (k0 < base_pos || (((mask_hi >> (k0 - base_pos)) & 1u) != 0u));
                const bool v1_hi = (k1 < kv_end) && (k1 < base_pos || (((mask_hi >> (k1 - base_pos)) & 1u) != 0u));
                if (!v0_lo) v0 = -1e30f;
                if (!v1_lo) v1 = -1e30f;
                if (!v0_hi) v2 = -1e30f;
                if (!v1_hi) v3 = -1e30f;
            }
            s_all[j][0] = v0; s_all[j][1] = v1;
            s_all[j][2] = v2; s_all[j][3] = v3;
            mt_lo = fmaxf(mt_lo, fmaxf(v0, v1));
            mt_hi = fmaxf(mt_hi, fmaxf(v2, v3));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

        const bool valid_lo = (mt_lo > -1e20f) && (row_lo < active_rows);
        const bool valid_hi = (mt_hi > -1e20f) && (row_hi < active_rows);

        // Sync sS2 reads before reusing sKV for V
        const int any_valid = (valid_lo || valid_hi) ? 1 : 0;
        if (__syncthreads_or(any_valid) == 0) continue;

        float alpha_lo = 1.0f, alpha_hi = 1.0f;
        if (valid_lo) {
            const float m_new = fmaxf(m_lo, mt_lo);
            alpha_lo = (l_lo > 0.0f) ? __expf(m_lo - m_new) : 0.0f;
            m_lo = m_new;
        }
        if (valid_hi) {
            const float m_new = fmaxf(m_hi, mt_hi);
            alpha_hi = (l_hi > 0.0f) ? __expf(m_hi - m_new) : 0.0f;
            m_hi = m_new;
        }

        float lt_lo = 0.0f, lt_hi = 0.0f;
        uint32_t p_frag[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float p0 = (valid_lo && s_all[j][0] > -1e20f) ? __expf(s_all[j][0] - m_lo) : 0.0f;
            const float p1 = (valid_lo && s_all[j][1] > -1e20f) ? __expf(s_all[j][1] - m_lo) : 0.0f;
            const float p2 = (valid_hi && s_all[j][2] > -1e20f) ? __expf(s_all[j][2] - m_hi) : 0.0f;
            const float p3 = (valid_hi && s_all[j][3] > -1e20f) ? __expf(s_all[j][3] - m_hi) : 0.0f;
            lt_lo += p0 + p1;
            lt_hi += p2 + p3;
            __half2 h_lo = __floats2half2_rn(p0, p1);
            __half2 h_hi = __floats2half2_rn(p2, p3);
            memcpy(&p_frag[j * 2 + 0], &h_lo, 4);
            memcpy(&p_frag[j * 2 + 1], &h_hi, 4);
        }
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 1);
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 2);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 1);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 2);
        if (valid_lo) l_lo = l_lo * alpha_lo + lt_lo;
        if (valid_hi) l_hi = l_hi * alpha_hi + lt_hi;

        if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                acc_o[dn][0] *= alpha_lo; acc_o[dn][1] *= alpha_lo;
                acc_o[dn][2] *= alpha_hi; acc_o[dn][3] *= alpha_hi;
            }
        }

        // 4. Load V page [BC, HEAD_DIM] into sKV
        #pragma unroll
        for (int r = wid; r < BC; r += N_WARPS) {
            const int pos = kv_tile + r;
            uint4* dst_v = reinterpret_cast<uint4*>(sKV + r * LD_S);
            if (pos < kv_end) {
                load_kv_row_to_smem_f16_sparse<V_MODE, HEAD_DIM>(
                    v_pool, v_scales, ppage, r, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, dst_v);
            } else {
                #pragma unroll
                for (int i = lane; i < HD8; i += 32) dst_v[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. O += P @ V in FULL FP32 accumulation!
        const int v_row = lane & 15;
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            const uint32_t smem_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sKV[v_row * LD_S + d_base + dn * 8]));
            uint32_t b0, b1;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0), "=r"(b1)
                : "r"(smem_addr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc_o[dn][0]), "=f"(acc_o[dn][1]), "=f"(acc_o[dn][2]), "=f"(acc_o[dn][3])
                : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]),
                  "r"(b0), "r"(b1),
                  "f"(acc_o[dn][0]), "f"(acc_o[dn][1]), "f"(acc_o[dn][2]), "f"(acc_o[dn][3]));
        }
        __syncthreads();
    }

    // 6. Store outputs or split partials
    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;
    if (single_pass) {
        // Reuse sQ + sKV as float scratch [BR, HEAD_DIM]? No, write each row into sS-sized buffer or direct via smem!
        // Emit row_lo and row_hi: for direct Q8_1 we need full row [HEAD_DIM] in smem.
        // We already have >= 64 * 520 * 2 = 66.5 KB in `smem_sp_ver`, plenty for float s_out_rows[16][HEAD_DIM] (32 KB)!
        float* s_out = reinterpret_cast<float*>(smem_sp_ver); // [Q_WGRPS * 16 = 64? For hd=512: 64*512*4=128KB > 99KB! So loop by Q_WGRP!]
        #pragma unroll
        for (int qw = 0; qw < Q_WGRPS; ++qw) {
            if (q_wgrp == qw) {
                const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
                const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
                float* r_lo_ptr = s_out + static_cast<size_t>(g) * HEAD_DIM + d_base;
                float* r_hi_ptr = s_out + static_cast<size_t>(g + 8) * HEAD_DIM + d_base;
                #pragma unroll
                for (int dn = 0; dn < DN_TILES; ++dn) {
                    *reinterpret_cast<float2*>(r_lo_ptr + dn * 8 + t * 2) =
                        make_float2(acc_o[dn][0] * inv_lo, acc_o[dn][1] * inv_lo);
                    *reinterpret_cast<float2*>(r_hi_ptr + dn * 8 + t * 2) =
                        make_float2(acc_o[dn][2] * inv_hi, acc_o[dn][3] * inv_hi);
                }
            }
            __syncthreads();
            const int r0 = qw * 16;
            const int r_end = min(active_rows, r0 + 16);
            for (int r = r0; r < r_end; ++r) {
                const int tok = tok0 + (r / GQA);
                const int qh  = qh0 + (r % GQA);
                const size_t head_flat = static_cast<size_t>(tok) * n_q_heads + qh;
                emit_head_outputs_sp(s_out + static_cast<size_t>(r - r0) * HEAD_DIM,
                                     O_f32, O_q8, O_f16, head_flat, HEAD_DIM, wid, lane, tid);
            }
            __syncthreads();
        }
        return;
    }

    // Multi-split: write partials [M, n_q_heads, SPLITS, HEAD_DIM + 2]
    if (row_lo < active_rows) {
        const int tok = tok0 + (row_lo / GQA);
        const int qh  = qh0 + (row_lo % GQA);
        float* dst = split_scratch + ((static_cast<size_t>(tok) * n_q_heads + qh) * SPLITS + split_id) * slot_stride;
        if (d_part == 0 && t == 0) {
            dst[HEAD_DIM]     = m_lo;
            dst[HEAD_DIM + 1] = l_lo;
        }
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            *reinterpret_cast<float2*>(dst + d_base + dn * 8 + t * 2) = make_float2(acc_o[dn][0], acc_o[dn][1]);
        }
    }
    if (row_hi < active_rows) {
        const int tok = tok0 + (row_hi / GQA);
        const int qh  = qh0 + (row_hi % GQA);
        float* dst = split_scratch + ((static_cast<size_t>(tok) * n_q_heads + qh) * SPLITS + split_id) * slot_stride;
        if (d_part == 0 && t == 0) {
            dst[HEAD_DIM]     = m_hi;
            dst[HEAD_DIM + 1] = l_hi;
        }
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            *reinterpret_cast<float2*>(dst + d_base + dn * 8 + t * 2) = make_float2(acc_o[dn][2], acc_o[dn][3]);
        }
    }

    __shared__ int s_is_last;
    const int ctr_idx = q_chunk * n_kv_heads + kvh;
    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(d_counters + ctr_idx, 1) + 1;
        s_is_last = (done == SPLITS) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    float* s_final = reinterpret_cast<float*>(smem_sp_ver); // [HEAD_DIM]
    for (int r = 0; r < active_rows; ++r) {
        const int tok = tok0 + (r / GQA);
        const int qh  = qh0 + (r % GQA);
        const float* head_base = split_scratch + (static_cast<size_t>(tok) * n_q_heads + qh) * SPLITS * slot_stride;
        float m_all = -1e30f;
        float ms[SPLITS], ls[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ms[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM);
            ls[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM + 1);
            if (ls[s] > 0.0f) m_all = fmaxf(m_all, ms[s]);
        }
        float l_all = 0.0f;
        float ws[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ws[s] = (ls[s] > 0.0f) ? __expf(ms[s] - m_all) : 0.0f;
            l_all += ls[s] * ws[s];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
            float o_all = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLITS; ++s) {
                if (ws[s] > 0.0f) o_all += __ldcg(head_base + s * slot_stride + d) * ws[s];
            }
            s_final[d] = o_all * inv_l;
        }
        __syncthreads();
        const size_t head_flat = static_cast<size_t>(tok) * n_q_heads + qh;
        emit_head_outputs_sp(s_final, O_f32, O_q8, O_f16, head_flat, HEAD_DIM, wid, lane, tid);
        __syncthreads();
    }
    if (tid == 0) {
        d_counters[ctr_idx] = 0;
    }
}

bool launch_qsa_select_impl(const float* Q,
                            const PagedKVCache& kv,
                            int layer,
                            const int32_t* d_seq_len_ptr,
                            int seq_len_add,
                            int M,
                            int n_q_heads,
                            float attn_scale,
                            const SparseKVConfig& cfg,
                            SonicSparseKVWorkspace& ws,
                            cudaStream_t stream) {
    if (!Q || !d_seq_len_ptr || M <= 0 || !kv.layer_has_sparse_index(layer)) return false;
    const int head_dim   = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    const int gqa        = n_q_heads / n_kv_heads;
    if ((head_dim != 256 && head_dim != 512) || (gqa != 2 && gqa != 4)) return false;

    const int max_pages = kv.layer_max_pages(layer);
    const int max_sel   = std::max(1, cfg.max_selected_pages());
    ws.ensure_capacity(n_kv_heads, max_pages, max_sel);

    constexpr int SCORER_CTAS = 48; // 48 * 2 kv_heads = 96 CTAs = 4 CTAs/SM on RTX 4060 -> saturates GDDR6!
    dim3 score_grid(static_cast<unsigned>(n_kv_heads), SCORER_CTAS);

    auto dispatch_score = [&](auto hd_tag, auto gqa_tag, auto qs_tag) {
        constexpr int HD = decltype(hd_tag)::value;
        constexpr int G  = decltype(gqa_tag)::value;
        constexpr int QS = decltype(qs_tag)::value;
        kernel_mflashkv_qsa_score_ptx<HD, G, QS><<<score_grid, 128, 0, stream>>>(
            Q,
            kv.sparse_k_min_ptr(layer),
            kv.sparse_k_max_ptr(layer),
            kv.sparse_k_scale_ptr(layer),
            kv.d_page_table(layer),
            ws.d_page_scores(),
            d_seq_len_ptr, seq_len_add, M,
            n_q_heads, n_kv_heads, kv.page_tokens(), max_pages,
            cfg.sink_pages, cfg.local_pages, cfg.top_k_pages, cfg.activation_seq_len,
            attn_scale);
    };

    if (head_dim == 512) {
        if (gqa == 4) {
            if (M == 1) dispatch_score(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
            else        dispatch_score(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        } else {
            if (M == 1) dispatch_score(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else        dispatch_score(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        }
    } else {
        if (gqa == 4) {
            if (M == 1) dispatch_score(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
            else        dispatch_score(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        } else {
            if (M == 1) dispatch_score(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else        dispatch_score(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        }
    }

    kernel_mflashkv_qsa_topk_select<<<static_cast<unsigned>(n_kv_heads), 256, 0, stream>>>(
        ws.d_page_scores(),
        ws.d_selected_pages(),
        ws.d_selected_count(),
        d_seq_len_ptr, seq_len_add,
        n_kv_heads, kv.page_tokens(), max_pages, ws.max_selected(),
        cfg.sink_pages, cfg.local_pages, cfg.top_k_pages, cfg.activation_seq_len);

    return true;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

SparseKVConfig SparseKVConfig::from_env() {
    SparseKVConfig cfg;
    cfg.top_k_pages        = std::max(0, read_env_int("SONIC_SPARSE_TOPK_PAGES", 128));
    cfg.activation_seq_len = std::max(0, read_env_int("SONIC_SPARSE_THRESHOLD", 4096));
    cfg.sink_pages         = std::max(0, read_env_int("SONIC_SPARSE_SINK_PAGES", 4));
    cfg.local_pages        = std::max(1, read_env_int("SONIC_SPARSE_LOCAL_PAGES", 32));
    return cfg;
}

void SonicSparseKVWorkspace::ensure_capacity(int n_kv_heads, int max_pages, int max_selected) {
    if (n_kv_heads <= n_kv_heads_ && max_pages <= max_pages_ && max_selected <= max_selected_) {
        return;
    }
    n_kv_heads_   = std::max(n_kv_heads_, n_kv_heads);
    max_pages_    = std::max(max_pages_, max_pages);
    max_selected_ = std::max(max_selected_, max_selected);

    d_page_scores_.allocate(static_cast<size_t>(n_kv_heads_) * max_pages_ * sizeof(float));
    d_selected_pages_.allocate(static_cast<size_t>(n_kv_heads_) * max_selected_ * sizeof(int32_t));
    d_selected_count_.allocate(static_cast<size_t>(n_kv_heads_) * sizeof(int32_t));
    d_selected_count_.zero();
}

void SonicSparseKVWorkspace::free() {
    d_page_scores_.free();
    d_selected_pages_.free();
    d_selected_count_.free();
    n_kv_heads_ = 0;
    max_pages_ = 0;
    max_selected_ = 0;
}

bool mflashkv_qsa_select(const float* Q,
                         const PagedKVCache& kv,
                         int layer,
                         const int32_t* d_seq_len,
                         int M,
                         int n_q_heads,
                         float attn_scale,
                         const SparseKVConfig& cfg,
                         SonicSparseKVWorkspace& ws,
                         cudaStream_t stream) {
    return launch_qsa_select_impl(Q, kv, layer, d_seq_len, 0, M, n_q_heads, attn_scale, cfg, ws, stream);
}

bool flash_decode_gqa_m1_sparse(const float* Q,
                                const PagedKVCache& kv,
                                int layer,
                                const SonicSparseKVWorkspace& ws,
                                float* O_f32,
                                kernels::BlockQ8_1* O_q8,
                                float* split_scratch,
                                int32_t* d_counters,
                                const int32_t* d_seq_len,
                                int n_q_heads,
                                float attn_scale,
                                cudaStream_t stream) {
    if (!Q || !split_scratch || !d_counters || !d_seq_len || kv.layer_is_swa(layer)) return false;
    const int head_dim   = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    const int gqa        = n_q_heads / n_kv_heads;
    if ((head_dim != 256 && head_dim != 512) || (gqa != 2 && gqa != 4)) return false;

    constexpr int S = 24; // 24 splits x 2 kv_heads = 48 CTAs = 2 CTAs/SM on RTX 4060 (fits d_split_kv_ 32 slots!)
    dim3 grid(static_cast<unsigned>(n_kv_heads), S);

    auto launch_kv = [&](auto k_tag, auto v_tag) {
        constexpr int KM = decltype(k_tag)::value;
        constexpr int VM = decltype(v_tag)::value;
        if (head_dim == 512) {
            if (gqa == 4) {
                kernel_flash_decode_gqa_m1_sparse<KM, VM, 512, 4, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), ws.d_selected_pages(), ws.d_selected_count(),
                    O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), ws.max_selected(),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
            } else {
                kernel_flash_decode_gqa_m1_sparse<KM, VM, 512, 2, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), ws.d_selected_pages(), ws.d_selected_count(),
                    O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), ws.max_selected(),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
            }
        } else {
            if (gqa == 4) {
                kernel_flash_decode_gqa_m1_sparse<KM, VM, 256, 4, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), ws.d_selected_pages(), ws.d_selected_count(),
                    O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), ws.max_selected(),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
            } else {
                kernel_flash_decode_gqa_m1_sparse<KM, VM, 256, 2, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), ws.d_selected_pages(), ws.d_selected_count(),
                    O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), ws.max_selected(),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
            }
        }
    };

    const KVCacheDType dt = kv.dtype();
    if (is_kv_k8v4(dt)) {
        launch_kv(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    } else if (dt == KVCacheDType::FP8_E4M3) {
        launch_kv(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (dt == KVCacheDType::Q8_0) {
        launch_kv(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    } else if (dt == KVCacheDType::Q4_0) {
        launch_kv(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    } else {
        launch_kv(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    }
    return true;
}

bool flash_verify_shared_kv_sparse(const float* Q,
                                   const PagedKVCache& kv,
                                   int layer,
                                   const SonicSparseKVWorkspace& ws,
                                   float* O_f32,
                                   kernels::BlockQ8_1* O_q8,
                                   void* O_f16,
                                   float* split_scratch,
                                   int32_t* d_counters,
                                   const int32_t* d_start_pos,
                                   const uint32_t* d_tree_mask,
                                   int n_tokens,
                                   int n_q_heads,
                                   float attn_scale,
                                   cudaStream_t stream) {
    if (!Q || !split_scratch || !d_counters || !d_start_pos || kv.layer_is_swa(layer)) return false;
    if (n_tokens <= 0 || n_tokens > 32) return false;
    const int head_dim   = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    const int gqa        = n_q_heads / n_kv_heads;
    if ((head_dim != 256 && head_dim != 512) || gqa != 4 || kv.page_tokens() != 16) return false;

    constexpr int S = 12;
    const unsigned q_chunks = static_cast<unsigned>((n_tokens + 15) / 16);
    dim3 grid(static_cast<unsigned>(n_kv_heads), S, q_chunks);

    auto launch_v = [&](auto k_tag, auto v_tag) {
        constexpr int KM = decltype(k_tag)::value;
        constexpr int VM = decltype(v_tag)::value;
        if (head_dim == 512) {
            constexpr size_t smem_bytes = (64 + 16) * (512 + 8) * sizeof(__half) + 4 * 4 * 16 * 16 * sizeof(float);
            static bool attr_512 = false;
            if (!attr_512) {
                cudaFuncSetAttribute(kernel_flash_verify_shared_kv_sparse<KM, VM, 512, 4, S>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
                attr_512 = true;
            }
            kernel_flash_verify_shared_kv_sparse<KM, VM, 512, 4, S><<<grid, 512, smem_bytes, stream>>>(
                Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                kv.d_page_table(layer), ws.d_selected_pages(), ws.d_selected_count(),
                O_f32, O_q8, static_cast<__half*>(O_f16),
                split_scratch, d_counters, d_start_pos, d_tree_mask,
                n_tokens, n_q_heads, n_kv_heads, kv.page_tokens(), ws.max_selected(),
                kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
        } else {
            constexpr size_t smem_bytes = (64 + 16) * (256 + 8) * sizeof(__half) + 4 * 2 * 16 * 16 * sizeof(float);
            static bool attr_256 = false;
            if (!attr_256) {
                cudaFuncSetAttribute(kernel_flash_verify_shared_kv_sparse<KM, VM, 256, 4, S>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
                attr_256 = true;
            }
            kernel_flash_verify_shared_kv_sparse<KM, VM, 256, 4, S><<<grid, 256, smem_bytes, stream>>>(
                Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                kv.d_page_table(layer), ws.d_selected_pages(), ws.d_selected_count(),
                O_f32, O_q8, static_cast<__half*>(O_f16),
                split_scratch, d_counters, d_start_pos, d_tree_mask,
                n_tokens, n_q_heads, n_kv_heads, kv.page_tokens(), ws.max_selected(),
                kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
        }
    };

    const KVCacheDType dt = kv.dtype();
    if (is_kv_k8v4(dt)) {
        launch_v(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    } else if (dt == KVCacheDType::FP8_E4M3) {
        launch_v(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (dt == KVCacheDType::Q8_0) {
        launch_v(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    } else if (dt == KVCacheDType::Q4_0) {
        launch_v(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    } else {
        launch_v(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    }
    return true;
}

bool flash_decode_gqa_m1_mflashkv(const float* Q,
                                  PagedKVCache& kv,
                                  int layer,
                                  const SparseKVConfig& cfg,
                                  SonicSparseKVWorkspace& ws,
                                  float* O_f32,
                                  kernels::BlockQ8_1* O_q8,
                                  float* split_scratch,
                                  int32_t* d_counters,
                                  const int32_t* d_seq_len,
                                  int n_q_heads,
                                  float attn_scale,
                                  cudaStream_t stream) {
    if (!cfg.enabled() || kv.layer_is_swa(layer) || !kv.layer_has_sparse_index(layer)) {
        return false;
    }
    if (!launch_qsa_select_impl(Q, kv, layer, d_seq_len, 0, 1, n_q_heads, attn_scale, cfg, ws, stream)) {
        return false;
    }
    if (cfg.touch_lru && kv.n_kv_heads() > 0) {
        kv.lru_touch_pages(layer, ws.d_selected_pages(), ws.d_selected_count(), ws.max_selected(), stream);
    }
    return flash_decode_gqa_m1_sparse(Q, kv, layer, ws, O_f32, O_q8, split_scratch, d_counters,
                                      d_seq_len, n_q_heads, attn_scale, stream);
}

bool flash_verify_shared_kv_mflashkv(const float* Q,
                                     PagedKVCache& kv,
                                     int layer,
                                     const SparseKVConfig& cfg,
                                     SonicSparseKVWorkspace& ws,
                                     float* O_f32,
                                     kernels::BlockQ8_1* O_q8,
                                     void* O_f16,
                                     float* split_scratch,
                                     int32_t* d_counters,
                                     const int32_t* d_start_pos,
                                     const uint32_t* d_tree_mask,
                                     int n_tokens,
                                     int n_q_heads,
                                     float attn_scale,
                                     cudaStream_t stream) {
    if (!cfg.enabled() || kv.layer_is_swa(layer) || !kv.layer_has_sparse_index(layer)) {
        return false;
    }
    if (!launch_qsa_select_impl(Q, kv, layer, d_start_pos, n_tokens, n_tokens, n_q_heads, attn_scale, cfg, ws, stream)) {
        return false;
    }
    if (cfg.touch_lru && kv.n_kv_heads() > 0) {
        kv.lru_touch_pages(layer, ws.d_selected_pages(), ws.d_selected_count(), ws.max_selected(), stream);
    }
    return flash_verify_shared_kv_sparse(Q, kv, layer, ws, O_f32, O_q8, O_f16, split_scratch, d_counters,
                                         d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
}

void sparse_kv_sync_appended_pages_gpu(PagedKVCache& kv,
                                       int layer,
                                       const int32_t* d_base_pos,
                                       int n_tokens,
                                       cudaStream_t stream) {
    kv.update_sparse_bboxes_gpu(layer, d_base_pos, n_tokens, stream);
}

} // namespace sonic::sparse_kv
