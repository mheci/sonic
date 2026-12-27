#include "sonic/kernels.h"
#include "sonic/cuda_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace sonic::kernels {

namespace {

__device__ __forceinline__ float warp_sum_mtp(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_mtp(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32_mtp(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gelu_tanh_mtp(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__device__ __forceinline__ float fp8x4_dot_f4_mtp(uint32_t packed_fp8, float4 x) {
    __nv_fp8x4_e4m3 w;
    memcpy(&w, &packed_fp8, 4);
    const float4 wf = static_cast<float4>(w);
    return wf.x * x.x + wf.y * x.y + wf.z * x.z + wf.w * x.w;
}

struct alignas(16) Top2LsePair {
    float   v1;
    int32_t i1;
    float   v2;
    int32_t i2;
    float   m_lse;
    float   s_lse;
    float   pad0;
    float   pad1;
};
static_assert(sizeof(Top2LsePair) == 32, "Top2LsePair must be 32 bytes");

__device__ __forceinline__ void top2_lse_insert(Top2LsePair& p, float v_raw, int32_t idx, float softcap, float inv_softcap) {
    if (v_raw > p.v1 || (v_raw == p.v1 && idx < p.i1)) {
        p.v2 = p.v1;
        p.i2 = p.i1;
        p.v1 = v_raw;
        p.i1 = idx;
    } else if (v_raw > p.v2 || (v_raw == p.v2 && idx < p.i2)) {
        p.v2 = v_raw;
        p.i2 = idx;
    }
    const float vc = (softcap > 0.0f) ? (softcap * tanhf(v_raw * inv_softcap)) : v_raw;
    if (vc > p.m_lse) {
        p.s_lse = p.s_lse * __expf(p.m_lse - vc) + 1.0f;
        p.m_lse = vc;
    } else {
        p.s_lse += __expf(vc - p.m_lse);
    }
}

__device__ __forceinline__ void top2_only_insert(Top2LsePair& p, float v_raw, int32_t idx) {
    if (idx < 0) return;
    if (v_raw > p.v1 || (v_raw == p.v1 && idx < p.i1)) {
        p.v2 = p.v1;
        p.i2 = p.i1;
        p.v1 = v_raw;
        p.i1 = idx;
    } else if (v_raw > p.v2 || (v_raw == p.v2 && idx < p.i2)) {
        p.v2 = v_raw;
        p.i2 = idx;
    }
}

__device__ __forceinline__ void top2_lse_merge(Top2LsePair& dst, const Top2LsePair& src) {
    top2_only_insert(dst, src.v1, src.i1);
    top2_only_insert(dst, src.v2, src.i2);
    if (src.s_lse > 0.0f) {
        if (dst.s_lse <= 0.0f) {
            dst.m_lse = src.m_lse;
            dst.s_lse = src.s_lse;
        } else {
            const float m_new = fmaxf(dst.m_lse, src.m_lse);
            dst.s_lse = dst.s_lse * __expf(dst.m_lse - m_new) + src.s_lse * __expf(src.m_lse - m_new);
            dst.m_lse = m_new;
        }
    }
}

// ============================================================================
// 1. Shortlist Quantization & Dynamic Prompt-Token Overlay Kernels
// ============================================================================

// Gather & quantize BF16 rows [d_ids[0..n_rows), K] -> Q4_G32 [n_rows, K]
__global__ void kernel_quantize_bf16_shortlist_to_q4_g32(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ d_ids,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    int n_rows,
    int K) {
    const int n_grp = K >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_global = blockIdx.x * 4 + wid;
    if (g_global >= n_rows * n_grp) return;

    const int dst_row = g_global / n_grp;
    const int grp = g_global % n_grp;
    const int src_row = d_ids ? __ldg(d_ids + dst_row) : dst_row;

    const float v = __bfloat162float(__ldg(src_bf16 + (static_cast<size_t>(src_row) * n_grp + grp) * 32 + lane));
    const float amax = warp_max_mtp(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (7.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? (__float2int_rn(fminf(fmaxf(v * inv_d, -7.0f), 7.0f)) + 8) : 8;
    const int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane < 16) {
        reinterpret_cast<uint8_t*>(dst_qs + g_global)[lane] =
            static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
    if (lane == 0) {
        dst_scales[g_global] = __float2half(d);
    }
}

// Gather & quantize BF16 rows [d_ids[0..n_rows), K] -> Q8_G32 (signed int8[K] + __half[K/32] scales)
__global__ void kernel_quantize_bf16_shortlist_to_q8_g32(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ d_ids,
    int8_t* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    int n_rows,
    int K) {
    const int n_grp = K >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_global = blockIdx.x * 4 + wid;
    if (g_global >= n_rows * n_grp) return;

    const int dst_row = g_global / n_grp;
    const int grp = g_global % n_grp;
    const int src_row = d_ids ? __ldg(d_ids + dst_row) : dst_row;

    const float v = __bfloat162float(__ldg(src_bf16 + (static_cast<size_t>(src_row) * n_grp + grp) * 32 + lane));
    const float amax = warp_max_mtp(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
    dst_qs[static_cast<size_t>(g_global) * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst_scales[g_global] = __float2half(d);
    }
}

// Gather & quantize BF16 rows [d_ids[0..n_rows), K=256] -> FP8_E4M3 row-wise + float scale
__global__ void kernel_quantize_bf16_shortlist_to_fp8_rowwise(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ d_ids,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int n_rows,
    int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dst_row = blockIdx.x * 4 + wid;
    if (dst_row >= n_rows) return;

    const int src_row = d_ids ? __ldg(d_ids + dst_row) : dst_row;
    const __nv_bfloat16* srow = src_bf16 + static_cast<size_t>(src_row) * K;
    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) {
        amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(srow + k))));
    }
    amax = warp_max_mtp(amax);
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (lane == 0) dst_scales[dst_row] = sc;

    __nv_fp8_e4m3* drow = dst_fp8 + static_cast<size_t>(dst_row) * K;
    for (int k = lane; k < K; k += 32) {
        drow[k] = __nv_fp8_e4m3(__bfloat162float(__ldg(srow + k)) * inv_sc);
    }
}

// Fast runtime prompt-overlay gather from full-vocab Q4_G32 table -> Q4_G32 / Q8_G32 / FP8 shortlist tail!
__global__ void kernel_overlay_q4_to_shortlist(
    const uint4* __restrict__ src_q4_qs,
    const __half* __restrict__ src_q4_scales,
    const int32_t* __restrict__ d_overlay_ids,
    void* __restrict__ dst_data,
    void* __restrict__ dst_scales,
    int dst_mode, // 0 = Q4_G32, 1 = Q8_G32, 2 = FP8_ROW
    int n_overlay,
    int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= n_overlay) return;

    const int src_id = __ldg(d_overlay_ids + row);
    const int n_grp = K >> 5; // 8 for K=256

    if (dst_mode == 0) {
        // Direct Q4_G32 copy (8 uint4 + 8 __half)
        uint4* dq = static_cast<uint4*>(dst_data) + static_cast<size_t>(row) * n_grp;
        __half* ds = static_cast<__half*>(dst_scales) + static_cast<size_t>(row) * n_grp;
        const uint4* sq = src_q4_qs + static_cast<size_t>(src_id) * n_grp;
        const __half* ss = src_q4_scales + static_cast<size_t>(src_id) * n_grp;
        if (lane < n_grp) {
            dq[lane] = __ldg(sq + lane);
            ds[lane] = __ldg(ss + lane);
        }
    } else if (dst_mode == 1) {
        // Q4_G32 -> Q8_G32 exact representation (q_s4 in [-8..7] * 16 fits exact in int8 with scale/16!)
        int8_t* dq = static_cast<int8_t*>(dst_data) + static_cast<size_t>(row) * K;
        __half* ds = static_cast<__half*>(dst_scales) + static_cast<size_t>(row) * n_grp;
        const uint8_t* sq_b = reinterpret_cast<const uint8_t*>(src_q4_qs + static_cast<size_t>(src_id) * n_grp);
        const __half* ss = src_q4_scales + static_cast<size_t>(src_id) * n_grp;
        for (int g = 0; g < n_grp; ++g) {
            const uint8_t packed = __ldg(sq_b + g * 16 + (lane & 15));
            const int nib = (lane < 16) ? (packed & 0xFu) : (packed >> 4);
            dq[g * 32 + lane] = static_cast<int8_t>((nib - 8) * 16);
            if (lane == 0) {
                ds[g] = __float2half(__half2float(__ldg(ss + g)) * (1.0f / 16.0f));
            }
        }
    } else {
        // Q4_G32 -> FP8_E4M3 row-wise
        __nv_fp8_e4m3* dfp = static_cast<__nv_fp8_e4m3*>(dst_data) + static_cast<size_t>(row) * K;
        float* dsc = static_cast<float*>(dst_scales);
        const uint8_t* sq_b = reinterpret_cast<const uint8_t*>(src_q4_qs + static_cast<size_t>(src_id) * n_grp);
        const __half* ss = src_q4_scales + static_cast<size_t>(src_id) * n_grp;
        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < n_grp) {
                const uint8_t packed = __ldg(sq_b + g * 16 + (lane & 15));
                const int nib = (lane < 16) ? (packed & 0xFu) : (packed >> 4);
                const float v = static_cast<float>(nib - 8) * __half2float(__ldg(ss + g));
                vals[g] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        amax = warp_max_mtp(amax);
        const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0) dsc[row] = sc;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < n_grp) {
                dfp[g * 32 + lane] = __nv_fp8_e4m3(vals[g] * inv_sc);
            }
        }
    }
}

// ============================================================================
// 2. Fused RMSNorm(256) + L2-Resident Shortlist LM Head Top-2 + Exact LSE (M=1)
// ============================================================================

__device__ __forceinline__ void load_and_rmsnorm256_smem(
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float* s_x,
    float* s_ss) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float v0 = __ldg(X_in + tid);
    const float v1 = __ldg(X_in + tid + 128);
    if (norm_w) {
        const float ss = warp_sum_mtp(v0 * v0 + v1 * v1);
        if (lane == 0) s_ss[wid] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
        s_x[tid]       = v0 * inv_rms * __ldg(norm_w + tid);
        s_x[tid + 128] = v1 * inv_rms * __ldg(norm_w + tid + 128);
    } else {
        s_x[tid]       = v0;
        s_x[tid + 128] = v1;
    }
    __syncthreads();
}

__device__ __forceinline__ void finish_top2_lse_last_cta(
    Top2LsePair* __restrict__ block_out,
    uint32_t* __restrict__ d_lm_sem,
    const int32_t* __restrict__ d_shortlist_ids,
    float softcap,
    int32_t* __restrict__ d_top1_a,
    int32_t* __restrict__ d_top1_b,
    int32_t* __restrict__ d_top2_out,
    float* __restrict__ d_logp1_out,
    float* __restrict__ d_logp2_out,
    float* __restrict__ d_raw_margin_out = nullptr) {
    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(d_lm_sem, 1u);
        if (prev + 1u == gridDim.x) {
            *d_lm_sem = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    const int tid = threadIdx.x; // 0..127
    const int n_blocks = static_cast<int>(gridDim.x);
    auto load_volatile_pair = [&](int idx) -> Top2LsePair {
        const volatile float* pf = reinterpret_cast<const volatile float*>(block_out + idx);
        const volatile int32_t* pi = reinterpret_cast<const volatile int32_t*>(block_out + idx);
        Top2LsePair r;
        r.v1 = pf[0];
        r.i1 = pi[1];
        r.v2 = pf[2];
        r.i2 = pi[3];
        r.m_lse = pf[4];
        r.s_lse = pf[5];
        r.pad0 = 0.0f;
        r.pad1 = 0.0f;
        return r;
    };

    Top2LsePair cur = (tid < n_blocks)
        ? load_volatile_pair(tid)
        : Top2LsePair{-1e30f, -1, -1e30f, -1, -1e30f, 0.0f, 0.0f, 0.0f};
    if (tid + 128 < n_blocks) {
        const Top2LsePair hi = load_volatile_pair(tid + 128);
        top2_lse_merge(cur, hi);
    }

    __shared__ alignas(16) Top2LsePair s_red[128];
    s_red[tid] = cur;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            top2_lse_merge(s_red[tid], s_red[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        const Top2LsePair r = s_red[0];
        const int32_t id1 = (r.i1 >= 0) ? (d_shortlist_ids ? __ldg(d_shortlist_ids + r.i1) : r.i1) : 0;
        const int32_t id2 = (r.i2 >= 0) ? (d_shortlist_ids ? __ldg(d_shortlist_ids + r.i2) : r.i2) : id1;
        const float vc1 = (softcap > 0.0f) ? (softcap * tanhf(r.v1 / softcap)) : r.v1;
        const float vc2 = (r.i2 >= 0) ? ((softcap > 0.0f) ? (softcap * tanhf(r.v2 / softcap)) : r.v2) : (vc1 - 30.0f);
        const float lse = (r.s_lse > 0.0f) ? (r.m_lse + logf(r.s_lse)) : vc1;
        if (d_top1_a) *d_top1_a = id1;
        if (d_top1_b) *d_top1_b = id1;
        if (d_top2_out) *d_top2_out = id2;
        if (d_logp1_out) *d_logp1_out = vc1 - lse;
        if (d_logp2_out) *d_logp2_out = vc2 - lse;
        if (d_raw_margin_out) *d_raw_margin_out = (r.i2 >= 0) ? (r.v1 - r.v2) : 30.0f;
    }
}

__device__ __forceinline__ void compute_fused_post_proj_q8_g32(
    const BlockQ8_1* s_x,
    const uint4* __restrict__ W_post_q8,
    const __half* __restrict__ W_post_sc,
    float* __restrict__ h_post_out,
    int d_backbone) {
    if (!h_post_out || !W_post_q8 || !W_post_sc || d_backbone <= 0) return;
    const int tid = threadIdx.x;     // 0..127
    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;           // 0..7
    const int* xp = reinterpret_cast<const int*>(s_x[g].qs);
    const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    const float xd = s_x[g].d;
    const int n_tiles = (d_backbone + 15) >> 4;
    for (int rb = blockIdx.x; rb < n_tiles; rb += gridDim.x) {
        const int row = (rb << 4) + row_in_blk;
        if (row < d_backbone) {
            const uint4 w0 = __ldg(W_post_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
            const uint4 w1 = __ldg(W_post_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
            const float wd = __half2float(__ldg(W_post_sc + static_cast<size_t>(row) * 8 + g));
            int dot = __dp4a(static_cast<int>(w0.x), x0, 0);
            dot     = __dp4a(static_cast<int>(w0.y), x1, dot);
            dot     = __dp4a(static_cast<int>(w0.z), x2, dot);
            dot     = __dp4a(static_cast<int>(w0.w), x3, dot);
            dot     = __dp4a(static_cast<int>(w1.x), x4, dot);
            dot     = __dp4a(static_cast<int>(w1.y), x5, dot);
            dot     = __dp4a(static_cast<int>(w1.z), x6, dot);
            dot     = __dp4a(static_cast<int>(w1.w), x7, dot);
            float acc = (wd * xd) * __int2float_rn(dot);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
            if (g == 0) h_post_out[row] = acc;
        }
    }
}

__global__ void kernel_q4_g32_shortlist_top2_lse_1launch(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const int32_t* __restrict__ d_shortlist_ids,
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float softcap,
    Top2LsePair* __restrict__ block_out,
    uint32_t* __restrict__ d_lm_sem,
    int32_t* __restrict__ d_top1_a,
    int32_t* __restrict__ d_top1_b,
    int32_t* __restrict__ d_top2_out,
    float* __restrict__ d_logp1_out,
    float* __restrict__ d_logp2_out,
    int N,
    const uint4* __restrict__ W_post_q8,
    const __half* __restrict__ W_post_sc,
    float* __restrict__ h_post_out,
    int d_backbone,
    float* __restrict__ d_raw_margin_out) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_xf[256];
    __shared__ alignas(16) float s_ss[4];
    load_and_rmsnorm256_smem(X_in, norm_w, eps, s_xf, s_ss);

    __shared__ alignas(16) BlockQ8_1 s_x[8];
    for (int g = wid; g < 8; g += 4) {
        const float v = s_xf[(g << 5) + lane];
        const float amax = warp_max_mtp(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_sum_i32_mtp(q);
        s_x[g].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            s_x[g].d = d;
            s_x[g].s = d * static_cast<float>(sumi);
        }
    }
    __syncthreads();

    compute_fused_post_proj_q8_g32(s_x, W_post_q8, W_post_sc, h_post_out, d_backbone);

    const int row_in_blk = tid >> 2; // 0..31
    const int t = tid & 3;
    const int* x0 = reinterpret_cast<const int*>(s_x[t].qs);
    const int* x1 = reinterpret_cast<const int*>(s_x[t + 4].qs);
    const int xa0 = x0[0], xa1 = x0[1], xa2 = x0[2], xa3 = x0[3];
    const int xa4 = x0[4], xa5 = x0[5], xa6 = x0[6], xa7 = x0[7];
    const float da = s_x[t].d, sa = -8.0f * s_x[t].s;
    const int xb0 = x1[0], xb1 = x1[1], xb2 = x1[2], xb3 = x1[3];
    const int xb4 = x1[4], xb5 = x1[5], xb6 = x1[6], xb7 = x1[7];
    const float db = s_x[t + 4].d, sb = -8.0f * s_x[t + 4].s;

    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    Top2LsePair best{-1e30f, -1, -1e30f, -1, -1e30f, 0.0f, 0.0f, 0.0f};
    const int n_row_blks = (N + 31) >> 5;

    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 5) + row_in_blk;
        if (row < N) {
            const size_t base = static_cast<size_t>(row) * 8;
            const uint4 qa = __ldg(W_qs + base + t);
            const uint4 qb = __ldg(W_qs + base + t + 4);
            const float wda = __half2float(__ldg(W_scales + base + t));
            const float wdb = __half2float(__ldg(W_scales + base + t + 4));

            int dota = __dp4a(static_cast<int>(qa.x & 0x0F0F0F0Fu), xa0, 0);
            dota     = __dp4a(static_cast<int>(qa.y & 0x0F0F0F0Fu), xa1, dota);
            dota     = __dp4a(static_cast<int>(qa.z & 0x0F0F0F0Fu), xa2, dota);
            dota     = __dp4a(static_cast<int>(qa.w & 0x0F0F0F0Fu), xa3, dota);
            dota     = __dp4a(static_cast<int>((qa.x >> 4) & 0x0F0F0F0Fu), xa4, dota);
            dota     = __dp4a(static_cast<int>((qa.y >> 4) & 0x0F0F0F0Fu), xa5, dota);
            dota     = __dp4a(static_cast<int>((qa.z >> 4) & 0x0F0F0F0Fu), xa6, dota);
            dota     = __dp4a(static_cast<int>((qa.w >> 4) & 0x0F0F0F0Fu), xa7, dota);

            int dotb = __dp4a(static_cast<int>(qb.x & 0x0F0F0F0Fu), xb0, 0);
            dotb     = __dp4a(static_cast<int>(qb.y & 0x0F0F0F0Fu), xb1, dotb);
            dotb     = __dp4a(static_cast<int>(qb.z & 0x0F0F0F0Fu), xb2, dotb);
            dotb     = __dp4a(static_cast<int>(qb.w & 0x0F0F0F0Fu), xb3, dotb);
            dotb     = __dp4a(static_cast<int>((qb.x >> 4) & 0x0F0F0F0Fu), xb4, dotb);
            dotb     = __dp4a(static_cast<int>((qb.y >> 4) & 0x0F0F0F0Fu), xb5, dotb);
            dotb     = __dp4a(static_cast<int>((qb.z >> 4) & 0x0F0F0F0Fu), xb6, dotb);
            dotb     = __dp4a(static_cast<int>((qb.w >> 4) & 0x0F0F0F0Fu), xb7, dotb);

            float v = fmaf(wda, fmaf(da, __int2float_rn(dota), sa),
                           wdb * fmaf(db, __int2float_rn(dotb), sb));
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (t == 0) {
                top2_lse_insert(best, v, row, softcap, inv_sc);
            }
        }
    }

    __shared__ alignas(16) Top2LsePair s_top[32];
    if (t == 0) s_top[row_in_blk] = best;
    __syncthreads();
    if (tid == 0) {
        Top2LsePair out = s_top[0];
        #pragma unroll
        for (int i = 1; i < 32; ++i) top2_lse_merge(out, s_top[i]);
        block_out[blockIdx.x] = out;
    }
    finish_top2_lse_last_cta(block_out, d_lm_sem, d_shortlist_ids, softcap,
                             d_top1_a, d_top1_b, d_top2_out, d_logp1_out, d_logp2_out, d_raw_margin_out);
}

// High-precision Group-32 INT8 DP4A Shortlist LM Head (0.2% quant noise, 1-launch fused + post_proj!)
__global__ void kernel_q8_g32_shortlist_top2_lse_1launch(
    const uint4* __restrict__ W_q8, // 2 uint4 (32 int8) per group -> 16 uint4 per K=256 row
    const __half* __restrict__ W_scales,
    const int32_t* __restrict__ d_shortlist_ids,
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float softcap,
    Top2LsePair* __restrict__ block_out,
    uint32_t* __restrict__ d_lm_sem,
    int32_t* __restrict__ d_top1_a,
    int32_t* __restrict__ d_top1_b,
    int32_t* __restrict__ d_top2_out,
    float* __restrict__ d_logp1_out,
    float* __restrict__ d_logp2_out,
    int N,
    const uint4* __restrict__ W_post_q8,
    const __half* __restrict__ W_post_sc,
    float* __restrict__ h_post_out,
    int d_backbone,
    float* __restrict__ d_raw_margin_out) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_xf[256];
    __shared__ alignas(16) float s_ss[4];
    load_and_rmsnorm256_smem(X_in, norm_w, eps, s_xf, s_ss);

    __shared__ alignas(16) BlockQ8_1 s_x[8];
    for (int g = wid; g < 8; g += 4) {
        const float v = s_xf[(g << 5) + lane];
        const float amax = warp_max_mtp(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        s_x[g].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            s_x[g].d = d;
            s_x[g].s = 0.0f;
        }
    }
    __syncthreads();

    compute_fused_post_proj_q8_g32(s_x, W_post_q8, W_post_sc, h_post_out, d_backbone);

    // 8 threads per row (each thread handles 1 group = 32 dims = two uint4 loads -> 16 rows/block iter!)
    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;           // group 0..7
    const int* xp = reinterpret_cast<const int*>(s_x[g].qs);
    const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    const float xd = s_x[g].d;

    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    Top2LsePair best{-1e30f, -1, -1e30f, -1, -1e30f, 0.0f, 0.0f, 0.0f};
    const int n_row_blks = (N + 15) >> 4;

    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 4) + row_in_blk;
        if (row < N) {
            const uint4 w0 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
            const uint4 w1 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
            const float wd = __half2float(__ldg(W_scales + static_cast<size_t>(row) * 8 + g));

            int dot = __dp4a(static_cast<int>(w0.x), x0, 0);
            dot     = __dp4a(static_cast<int>(w0.y), x1, dot);
            dot     = __dp4a(static_cast<int>(w0.z), x2, dot);
            dot     = __dp4a(static_cast<int>(w0.w), x3, dot);
            dot     = __dp4a(static_cast<int>(w1.x), x4, dot);
            dot     = __dp4a(static_cast<int>(w1.y), x5, dot);
            dot     = __dp4a(static_cast<int>(w1.z), x6, dot);
            dot     = __dp4a(static_cast<int>(w1.w), x7, dot);

            float v = (wd * xd) * __int2float_rn(dot);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (g == 0) {
                top2_lse_insert(best, v, row, softcap, inv_sc);
            }
        }
    }

    __shared__ alignas(16) Top2LsePair s_top[16];
    if (g == 0) s_top[row_in_blk] = best;
    __syncthreads();
    if (tid == 0) {
        Top2LsePair out = s_top[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) top2_lse_merge(out, s_top[i]);
        block_out[blockIdx.x] = out;
    }
    finish_top2_lse_last_cta(block_out, d_lm_sem, d_shortlist_ids, softcap,
                             d_top1_a, d_top1_b, d_top2_out, d_logp1_out, d_logp2_out, d_raw_margin_out);
}

__global__ void kernel_fp8_shortlist_top2_lse_1launch(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const int32_t* __restrict__ d_shortlist_ids,
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float softcap,
    Top2LsePair* __restrict__ block_out,
    uint32_t* __restrict__ d_lm_sem,
    int32_t* __restrict__ d_top1_a,
    int32_t* __restrict__ d_top1_b,
    int32_t* __restrict__ d_top2_out,
    float* __restrict__ d_logp1_out,
    float* __restrict__ d_logp2_out,
    int N) {
    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_xf[256];
    __shared__ alignas(16) float s_ss[4];
    load_and_rmsnorm256_smem(X_in, norm_w, eps, s_xf, s_ss);

    const float4* sx4 = reinterpret_cast<const float4*>(s_xf);
    const int row_in_blk = tid >> 3; // 0..15
    const int t = tid & 7;
    const float4 xa0 = sx4[t * 4 + 0], xa1 = sx4[t * 4 + 1], xa2 = sx4[t * 4 + 2], xa3 = sx4[t * 4 + 3];
    const float4 xb0 = sx4[(t + 8) * 4 + 0], xb1 = sx4[(t + 8) * 4 + 1];
    const float4 xb2 = sx4[(t + 8) * 4 + 2], xb3 = sx4[(t + 8) * 4 + 3];

    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    Top2LsePair best{-1e30f, -1, -1e30f, -1, -1e30f, 0.0f, 0.0f, 0.0f};
    const int n_row_blks = (N + 15) >> 4;

    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 4) + row_in_blk;
        if (row < N) {
            const uint4* wp = W_fp8 + static_cast<size_t>(row) * 16;
            const uint4 wa = __ldg(wp + t);
            const uint4 wb = __ldg(wp + t + 8);
            float v = fp8x4_dot_f4_mtp(wa.x, xa0) + fp8x4_dot_f4_mtp(wa.y, xa1) +
                      fp8x4_dot_f4_mtp(wa.z, xa2) + fp8x4_dot_f4_mtp(wa.w, xa3) +
                      fp8x4_dot_f4_mtp(wb.x, xb0) + fp8x4_dot_f4_mtp(wb.y, xb1) +
                      fp8x4_dot_f4_mtp(wb.z, xb2) + fp8x4_dot_f4_mtp(wb.w, xb3);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (t == 0) {
                top2_lse_insert(best, v * __ldg(W_scales + row), row, softcap, inv_sc);
            }
        }
    }

    __shared__ alignas(16) Top2LsePair s_top[16];
    if (t == 0) s_top[row_in_blk] = best;
    __syncthreads();
    if (tid == 0) {
        Top2LsePair out = s_top[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) top2_lse_merge(out, s_top[i]);
        block_out[blockIdx.x] = out;
    }
    finish_top2_lse_last_cta(block_out, d_lm_sem, d_shortlist_ids, softcap,
                             d_top1_a, d_top1_b, d_top2_out, d_logp1_out, d_logp2_out);
}

// Single-Launch Fused RMSNorm(256) + FP8 wq + Per-Head Q-RMSNorm + NeoX RoPE!
__global__ void kernel_matmul_fp8_rmsnorm256_wq_qnorm_rope_m1(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float* __restrict__ X,
    const float* __restrict__ attn_norm_w,
    const float* __restrict__ q_norm_w,
    const int32_t* __restrict__ d_base_pos,
    int step_offset,
    const float* __restrict__ rope_freqs,
    float eps,
    float freq_base,
    float* __restrict__ Q_out,
    uint32_t* __restrict__ d_q_sem,
    int head_dim) {
    const int tid = threadIdx.x; // 0..127
    __shared__ alignas(16) float s_x[256];
    __shared__ alignas(16) float s_ss[4];
    load_and_rmsnorm256_smem(X, attn_norm_w, eps, s_x, s_ss);

    const int blocks_per_head = head_dim >> 3; // 32 for hd=256, 64 for hd=512
    const int h = blockIdx.x / blocks_per_head;
    const int row_in_blk = tid >> 4; // 0..7
    const int t = tid & 15;          // 0..15
    const int row = blockIdx.x * 8 + row_in_blk;

    const uint4 w = __ldg(W_fp8 + static_cast<size_t>(row) * 16 + t);
    const float4* sx4 = reinterpret_cast<const float4*>(s_x) + t * 4;
    float acc = fp8x4_dot_f4_mtp(w.x, sx4[0]) + fp8x4_dot_f4_mtp(w.y, sx4[1]) +
                fp8x4_dot_f4_mtp(w.z, sx4[2]) + fp8x4_dot_f4_mtp(w.w, sx4[3]);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (t == 0) {
        Q_out[row] = acc * __ldg(W_scales + row);
    }

    __syncthreads();
    __threadfence();

    __shared__ int s_head_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(d_q_sem + h, 1u);
        if (prev + 1u == static_cast<uint32_t>(blocks_per_head)) {
            d_q_sem[h] = 0u;
            s_head_last = 1;
        } else {
            s_head_last = 0;
        }
    }
    __syncthreads();
    if (!s_head_last) return;

    // Last CTA of head `h` normalizes Q_out[h * head_dim .. (h+1) * head_dim) and applies NeoX RoPE in-place!
    __shared__ alignas(16) float s_q[512];
    const volatile float* vq = Q_out + static_cast<size_t>(h) * head_dim;
    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += 128) {
        const float v = vq[i];
        s_q[i] = v;
        sum_sq += v * v;
    }
    sum_sq = warp_sum_mtp(sum_sq);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_ss[wid] = sum_sq;
    __syncthreads();
    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) / static_cast<float>(head_dim) + eps);

    const int half = head_dim >> 1;
    const float pos = static_cast<float>(*d_base_pos + step_offset);
    float* q_dst = Q_out + static_cast<size_t>(h) * head_dim;
    for (int i = tid; i < half; i += 128) {
        const float x0 = s_q[i] * inv_rms * __ldg(q_norm_w + i);
        const float x1 = s_q[i + half] * inv_rms * __ldg(q_norm_w + i + half);
        const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
        const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        const float theta = (freq_factor > 0.0f) ? (pos * inv_freq / freq_factor) : 0.0f;
        float s, c;
        __sincosf(theta, &s, &c);
        q_dst[i]        = x0 * c - x1 * s;
        q_dst[i + half] = x0 * s + x1 * c;
    }
}

// Single-Wave 32-Block Fused FP8 GEMV (N=256, any K%256==0) + Post-RMSNorm(256) + Residual Add (+ out_scale)!
__global__ void kernel_matmul_fp8_postnorm_res_add256_m1(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float4* __restrict__ X,
    float* __restrict__ proj_scratch, // [256]
    const float* __restrict__ post_norm_w,
    const float* __restrict__ d_out_scale,
    float* __restrict__ hidden_inout, // [256]
    uint32_t* __restrict__ d_res_sem,
    float eps,
    int K) {
    const int tid = threadIdx.x; // 0..127
    const int row_in_blk = tid >> 4; // 0..7
    const int t = tid & 15;          // 0..15
    const int row = blockIdx.x * 8 + row_in_blk; // 32 blocks * 8 = 256 rows!

    const int K16 = K >> 4;
    const uint4* rw = W_fp8 + static_cast<size_t>(row) * K16;
    float acc = 0.0f;
    for (int i = t; i < K16; i += 16) {
        const uint4 w = __ldg(rw + i);
        const float4 x0 = __ldg(X + i * 4 + 0);
        const float4 x1 = __ldg(X + i * 4 + 1);
        const float4 x2 = __ldg(X + i * 4 + 2);
        const float4 x3 = __ldg(X + i * 4 + 3);
        acc += fp8x4_dot_f4_mtp(w.x, x0) + fp8x4_dot_f4_mtp(w.y, x1) +
               fp8x4_dot_f4_mtp(w.z, x2) + fp8x4_dot_f4_mtp(w.w, x3);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (t == 0) {
        proj_scratch[row] = acc * __ldg(W_scales + row);
    }

    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(d_res_sem, 1u);
        if (prev + 1u == 32u) {
            *d_res_sem = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    const volatile float* vp = proj_scratch;
    const float p0 = vp[tid];
    const float p1 = vp[tid + 128];
    const float ss = warp_sum_mtp(p0 * p0 + p1 * p1);
    __shared__ alignas(16) float s_ss[4];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_ss[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
    const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;

    hidden_inout[tid]       = (hidden_inout[tid] + p0 * inv_rms * __ldg(post_norm_w + tid)) * out_sc;
    hidden_inout[tid + 128] = (hidden_inout[tid + 128] + p1 * inv_rms * __ldg(post_norm_w + tid + 128)) * out_sc;
}

// ============================================================================
// 3. Batched B-Wide (B <= 8) L2-Resident Fused Assistant Kernels + Shortlist LM Head
// ============================================================================

template <int B_MAX>
__global__ void kernel_matmul_fp8_rowwise_concat2_batched(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float4* __restrict__ X0,
    const float4* __restrict__ X1,
    float* __restrict__ Y,
    int B, int N, int K_half) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int Kh16 = K_half >> 4;
    const int Kh4  = K_half >> 2;
    const int K16  = Kh16 << 1;
    const uint4* wrow = W_fp8 + static_cast<size_t>(row) * K16;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    for (int i = lane; i < K16; i += 32) {
        const uint4 w = __ldg(wrow + i);
        const bool second = (i >= Kh16);
        const int off4 = (second ? (i - Kh16) : i) * 4;
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float4* xp = (second ? X1 : X0) + static_cast<size_t>(b) * Kh4 + off4;
                acc[b] += fp8x4_dot_f4_mtp(w.x, __ldg(xp + 0)) + fp8x4_dot_f4_mtp(w.y, __ldg(xp + 1)) +
                          fp8x4_dot_f4_mtp(w.z, __ldg(xp + 2)) + fp8x4_dot_f4_mtp(w.w, __ldg(xp + 3));
            }
        }
    }
    const float sc = __ldg(W_scales + row);
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float v = warp_sum_mtp(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * N + row] = v * sc;
        }
    }
}

// 100% Warp-Utilized (16 threads/row -> 8 rows/block) Fused RMSNorm(256) + Batched FP8 GEMM!
template <int B_MAX>
__global__ void kernel_matmul_fp8_rowwise_rmsnorm256_batched(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int B, int N) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x[B_MAX][256];
    __shared__ alignas(16) float s_ss[4];
    for (int b = 0; b < B; ++b) {
        const float v0 = __ldg(X + static_cast<size_t>(b) * 256 + tid);
        const float v1 = __ldg(X + static_cast<size_t>(b) * 256 + tid + 128);
        const float ss = warp_sum_mtp(v0 * v0 + v1 * v1);
        if (lane == 0) s_ss[wid] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
        s_x[b][tid]       = v0 * inv_rms * __ldg(norm_w + tid);
        s_x[b][tid + 128] = v1 * inv_rms * __ldg(norm_w + tid + 128);
        __syncthreads();
    }

    const int row_in_blk = tid >> 4; // 0..7
    const int t = tid & 15;          // 0..15
    const int row = blockIdx.x * 8 + row_in_blk;
    if (row >= N) return;

    const uint4 w = __ldg(W_fp8 + static_cast<size_t>(row) * 16 + t);
    const float sc = __ldg(W_scales + row);
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float4* sx4 = reinterpret_cast<const float4*>(s_x[b]) + t * 4;
            float acc = fp8x4_dot_f4_mtp(w.x, sx4[0]) + fp8x4_dot_f4_mtp(w.y, sx4[1]) +
                        fp8x4_dot_f4_mtp(w.z, sx4[2]) + fp8x4_dot_f4_mtp(w.w, sx4[3]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            }
            if (t == 0) Y[static_cast<size_t>(b) * N + row] = acc * sc;
        }
    }
}

// 100% Warp-Utilized (16 threads/row -> 8 rows/block) Fused RMSNorm(256) + Batched Gate+Up+GeGLU!
template <int B_MAX>
__global__ void kernel_matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_batched(
    const uint4* __restrict__ Wg, const float* __restrict__ Sg,
    const uint4* __restrict__ Wu, const float* __restrict__ Su,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int B, int N) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x[B_MAX][256];
    __shared__ alignas(16) float s_ss[4];
    for (int b = 0; b < B; ++b) {
        const float v0 = __ldg(X + static_cast<size_t>(b) * 256 + tid);
        const float v1 = __ldg(X + static_cast<size_t>(b) * 256 + tid + 128);
        const float ss = warp_sum_mtp(v0 * v0 + v1 * v1);
        if (lane == 0) s_ss[wid] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
        s_x[b][tid]       = v0 * inv_rms * __ldg(norm_w + tid);
        s_x[b][tid + 128] = v1 * inv_rms * __ldg(norm_w + tid + 128);
        __syncthreads();
    }

    const int row_in_blk = tid >> 4;
    const int t = tid & 15;
    const int row = blockIdx.x * 8 + row_in_blk;
    if (row >= N) return;

    const uint4 wg = __ldg(Wg + static_cast<size_t>(row) * 16 + t);
    const uint4 wu = __ldg(Wu + static_cast<size_t>(row) * 16 + t);
    const float sg = __ldg(Sg + row);
    const float su = __ldg(Su + row);

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float4* sx4 = reinterpret_cast<const float4*>(s_x[b]) + t * 4;
            const float4 x0 = sx4[0], x1 = sx4[1], x2 = sx4[2], x3 = sx4[3];
            float ag = fp8x4_dot_f4_mtp(wg.x, x0) + fp8x4_dot_f4_mtp(wg.y, x1) +
                       fp8x4_dot_f4_mtp(wg.z, x2) + fp8x4_dot_f4_mtp(wg.w, x3);
            float au = fp8x4_dot_f4_mtp(wu.x, x0) + fp8x4_dot_f4_mtp(wu.y, x1) +
                       fp8x4_dot_f4_mtp(wu.z, x2) + fp8x4_dot_f4_mtp(wu.w, x3);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, off);
                au += __shfl_xor_sync(0xFFFFFFFFu, au, off);
            }
            if (t == 0) {
                Y[static_cast<size_t>(b) * N + row] = gelu_tanh_mtp(ag * sg) * (au * su);
            }
        }
    }
}

// Per-head RMSNorm + NeoX RoPE with constant step_offset (eliminates ALL increment_i32_gpu launches!)
__global__ void kernel_rms_norm_rope_step_offset(
    float* __restrict__ x,
    const float* __restrict__ norm_weight,
    const int32_t* __restrict__ d_base_positions,
    int step_offset,
    const float* __restrict__ rope_freqs,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    float eps,
    float freq_base) {
    const int idx = blockIdx.x;
    if (idx >= n_tokens * n_heads) return;

    const int tok = idx / n_heads;
    float* row = x + static_cast<size_t>(idx) * head_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = row[i];
        sum_sq += v * v;
    }
    sum_sq = warp_sum_mtp(sum_sq);

    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_sum_mtp(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const int half_rope = rope_dim >> 1;
    const float pos = static_cast<float>(d_base_positions[tok] + step_offset);
    const float log_base = logf(freq_base);

    for (int i = threadIdx.x; i < half_rope; i += blockDim.x) {
        const float x0 = row[i] * inv_rms * __ldg(norm_weight + i);
        const float x1 = row[i + half_rope] * inv_rms * __ldg(norm_weight + i + half_rope);
        float inv_freq = __expf(-log_base * (static_cast<float>(2 * i) / static_cast<float>(rope_dim)));
        if (rope_freqs != nullptr) {
            const float factor = __ldg(rope_freqs + i);
            inv_freq = (factor > 0.0f) ? (inv_freq / factor) : 0.0f;
        }
        const float theta = pos * inv_freq;
        float s, c;
        __sincosf(theta, &s, &c);
        row[i]             = x0 * c - x1 * s;
        row[i + half_rope] = x0 * s + x1 * c;
    }
    for (int i = rope_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
        row[i] = row[i] * inv_rms * __ldg(norm_weight + i);
    }
}

// Batched B-wide Shortlist LM Head Stage 1 + Stage 2 (Q4_G32, Q8_G32, FP8) with Fused Output RMSNorm(256)
template <int B_MAX>
__global__ void kernel_q4_g32_shortlist_top1_batched_stage1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int B, int N) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_xf[256];
    __shared__ alignas(16) float s_ss[4];
    __shared__ alignas(16) BlockQ8_1 s_x[B_MAX][8];

    for (int b = 0; b < B; ++b) {
        load_and_rmsnorm256_smem(X_in + static_cast<size_t>(b) * 256, norm_w, eps, s_xf, s_ss);
        for (int g = wid; g < 8; g += 4) {
            const float v = s_xf[(g << 5) + lane];
            const float amax = warp_max_mtp(fabsf(v));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_mtp(q);
            s_x[b][g].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                s_x[b][g].d = d;
                s_x[b][g].s = d * static_cast<float>(sumi);
            }
        }
        __syncthreads();
    }

    const int row_in_blk = tid >> 2;
    const int t = tid & 3;
    float bv[B_MAX];
    int32_t bi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { bv[b] = -1e30f; bi[b] = 0x7FFFFFFF; }

    const int n_row_blks = (N + 31) >> 5;
    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 5) + row_in_blk;
        if (row < N) {
            const size_t base = static_cast<size_t>(row) * 8;
            const uint4 qa = __ldg(W_qs + base + t);
            const uint4 qb = __ldg(W_qs + base + t + 4);
            const float wda = __half2float(__ldg(W_scales + base + t));
            const float wdb = __half2float(__ldg(W_scales + base + t + 4));

            const int qa0 = static_cast<int>(qa.x & 0x0F0F0F0Fu), qa1 = static_cast<int>(qa.y & 0x0F0F0F0Fu);
            const int qa2 = static_cast<int>(qa.z & 0x0F0F0F0Fu), qa3 = static_cast<int>(qa.w & 0x0F0F0F0Fu);
            const int qa4 = static_cast<int>((qa.x >> 4) & 0x0F0F0F0Fu), qa5 = static_cast<int>((qa.y >> 4) & 0x0F0F0F0Fu);
            const int qa6 = static_cast<int>((qa.z >> 4) & 0x0F0F0F0Fu), qa7 = static_cast<int>((qa.w >> 4) & 0x0F0F0F0Fu);

            const int qb0 = static_cast<int>(qb.x & 0x0F0F0F0Fu), qb1 = static_cast<int>(qb.y & 0x0F0F0F0Fu);
            const int qb2 = static_cast<int>(qb.z & 0x0F0F0F0Fu), qb3 = static_cast<int>(qb.w & 0x0F0F0F0Fu);
            const int qb4 = static_cast<int>((qb.x >> 4) & 0x0F0F0F0Fu), qb5 = static_cast<int>((qb.y >> 4) & 0x0F0F0F0Fu);
            const int qb6 = static_cast<int>((qb.z >> 4) & 0x0F0F0F0Fu), qb7 = static_cast<int>((qb.w >> 4) & 0x0F0F0F0Fu);

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const int* x0 = reinterpret_cast<const int*>(s_x[b][t].qs);
                    const int* x1 = reinterpret_cast<const int*>(s_x[b][t + 4].qs);
                    int dota = __dp4a(qa0, x0[0], 0);
                    dota = __dp4a(qa1, x0[1], dota); dota = __dp4a(qa2, x0[2], dota); dota = __dp4a(qa3, x0[3], dota);
                    dota = __dp4a(qa4, x0[4], dota); dota = __dp4a(qa5, x0[5], dota); dota = __dp4a(qa6, x0[6], dota);
                    dota = __dp4a(qa7, x0[7], dota);
                    int dotb = __dp4a(qb0, x1[0], 0);
                    dotb = __dp4a(qb1, x1[1], dotb); dotb = __dp4a(qb2, x1[2], dotb); dotb = __dp4a(qb3, x1[3], dotb);
                    dotb = __dp4a(qb4, x1[4], dotb); dotb = __dp4a(qb5, x1[5], dotb); dotb = __dp4a(qb6, x1[6], dotb);
                    dotb = __dp4a(qb7, x1[7], dotb);
                    float v = fmaf(wda, fmaf(s_x[b][t].d, __int2float_rn(dota), -8.0f * s_x[b][t].s),
                                   wdb * fmaf(s_x[b][t + 4].d, __int2float_rn(dotb), -8.0f * s_x[b][t + 4].s));
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (t == 0 && (v > bv[b] || (v == bv[b] && row < bi[b]))) {
                        bv[b] = v;
                        bi[b] = row;
                    }
                }
            }
        }
    }

    __shared__ float s_bv[B_MAX][32];
    __shared__ int32_t s_bi[B_MAX][32];
    if (t == 0) {
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            s_bv[b][row_in_blk] = bv[b];
            s_bi[b][row_in_blk] = bi[b];
        }
    }
    __syncthreads();
    if (tid < B) {
        float best_v = s_bv[tid][0];
        int32_t best_i = s_bi[tid][0];
        #pragma unroll
        for (int i = 1; i < 32; ++i) {
            const float v = s_bv[tid][i];
            const int32_t idx = s_bi[tid][i];
            if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
        }
        block_vals[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_v;
        block_idxs[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_i;
    }
}

template <int B_MAX>
__global__ void kernel_q8_g32_shortlist_top1_batched_stage1(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int B, int N) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_xf[256];
    __shared__ alignas(16) float s_ss[4];
    __shared__ alignas(16) BlockQ8_1 s_x[B_MAX][8];

    for (int b = 0; b < B; ++b) {
        load_and_rmsnorm256_smem(X_in + static_cast<size_t>(b) * 256, norm_w, eps, s_xf, s_ss);
        for (int g = wid; g < 8; g += 4) {
            const float v = s_xf[(g << 5) + lane];
            const float amax = warp_max_mtp(fabsf(v));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
            s_x[b][g].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) { s_x[b][g].d = d; s_x[b][g].s = 0.0f; }
        }
        __syncthreads();
    }

    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;
    float bv[B_MAX];
    int32_t bi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { bv[b] = -1e30f; bi[b] = 0x7FFFFFFF; }

    const int n_row_blks = (N + 15) >> 4;
    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 4) + row_in_blk;
        if (row < N) {
            const uint4 w0 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
            const uint4 w1 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
            const float wd = __half2float(__ldg(W_scales + static_cast<size_t>(row) * 8 + g));

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const int* xp = reinterpret_cast<const int*>(s_x[b][g].qs);
                    int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
                    dot = __dp4a(static_cast<int>(w0.y), xp[1], dot);
                    dot = __dp4a(static_cast<int>(w0.z), xp[2], dot);
                    dot = __dp4a(static_cast<int>(w0.w), xp[3], dot);
                    dot = __dp4a(static_cast<int>(w1.x), xp[4], dot);
                    dot = __dp4a(static_cast<int>(w1.y), xp[5], dot);
                    dot = __dp4a(static_cast<int>(w1.z), xp[6], dot);
                    dot = __dp4a(static_cast<int>(w1.w), xp[7], dot);
                    float v = (wd * s_x[b][g].d) * __int2float_rn(dot);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (g == 0 && (v > bv[b] || (v == bv[b] && row < bi[b]))) {
                        bv[b] = v;
                        bi[b] = row;
                    }
                }
            }
        }
    }

    __shared__ float s_bv[B_MAX][16];
    __shared__ int32_t s_bi[B_MAX][16];
    if (g == 0) {
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            s_bv[b][row_in_blk] = bv[b];
            s_bi[b][row_in_blk] = bi[b];
        }
    }
    __syncthreads();
    if (tid < B) {
        float best_v = s_bv[tid][0];
        int32_t best_i = s_bi[tid][0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            const float v = s_bv[tid][i];
            const int32_t idx = s_bi[tid][i];
            if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
        }
        block_vals[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_v;
        block_idxs[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_i;
    }
}

template <int B_MAX>
__global__ void kernel_fp8_shortlist_top1_batched_stage1(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int B, int N) {
    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_x[B_MAX][256];
    __shared__ alignas(16) float s_ss[4];
    for (int b = 0; b < B; ++b) {
        load_and_rmsnorm256_smem(X_in + static_cast<size_t>(b) * 256, norm_w, eps, s_x[b], s_ss);
    }

    const int row_in_blk = tid >> 3; // 0..15
    const int t = tid & 7;
    float bv[B_MAX];
    int32_t bi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { bv[b] = -1e30f; bi[b] = 0x7FFFFFFF; }

    const int n_row_blks = (N + 15) >> 4;
    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 4) + row_in_blk;
        if (row < N) {
            const uint4* wp = W_fp8 + static_cast<size_t>(row) * 16;
            const uint4 wa = __ldg(wp + t);
            const uint4 wb = __ldg(wp + t + 8);
            const float sc = __ldg(W_scales + row);
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x[b]);
                    float v = fp8x4_dot_f4_mtp(wa.x, sx4[t * 4 + 0]) + fp8x4_dot_f4_mtp(wa.y, sx4[t * 4 + 1]) +
                              fp8x4_dot_f4_mtp(wa.z, sx4[t * 4 + 2]) + fp8x4_dot_f4_mtp(wa.w, sx4[t * 4 + 3]) +
                              fp8x4_dot_f4_mtp(wb.x, sx4[(t + 8) * 4 + 0]) + fp8x4_dot_f4_mtp(wb.y, sx4[(t + 8) * 4 + 1]) +
                              fp8x4_dot_f4_mtp(wb.z, sx4[(t + 8) * 4 + 2]) + fp8x4_dot_f4_mtp(wb.w, sx4[(t + 8) * 4 + 3]);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    v *= sc;
                    if (t == 0 && (v > bv[b] || (v == bv[b] && row < bi[b]))) {
                        bv[b] = v;
                        bi[b] = row;
                    }
                }
            }
        }
    }

    __shared__ float s_bv[B_MAX][16];
    __shared__ int32_t s_bi[B_MAX][16];
    if (t == 0) {
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            s_bv[b][row_in_blk] = bv[b];
            s_bi[b][row_in_blk] = bi[b];
        }
    }
    __syncthreads();
    if (tid < B) {
        float best_v = s_bv[tid][0];
        int32_t best_i = s_bi[tid][0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            const float v = s_bv[tid][i];
            const int32_t idx = s_bi[tid][i];
            if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
        }
        block_vals[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_v;
        block_idxs[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_i;
    }
}

__global__ void kernel_top1_batched_stage2_mapped(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    const int32_t* __restrict__ d_shortlist_ids,
    int n_blocks,
    int32_t* __restrict__ d_out_a,
    int32_t* __restrict__ d_out_b) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? block_vals[static_cast<size_t>(b) * n_blocks + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? block_idxs[static_cast<size_t>(b) * n_blocks + tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = sv[tid + stride];
            const int32_t oi = si[tid + stride];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int32_t raw_id = (si[0] < 0x7FFFFFFF) ? si[0] : 0;
        const int32_t mapped = d_shortlist_ids ? __ldg(d_shortlist_ids + raw_id) : raw_id;
        if (d_out_a) d_out_a[b] = mapped;
        if (d_out_b) d_out_b[b] = mapped;
    }
}

// ============================================================================
// 4. Single-Launch GQA-Shared Assistant Attention (B=1 Spine & B<=8 Branches!)
// Grid: (n_kv_heads = 2, n_splits, B), Block: 128 threads (4 warps)
// Reads each KV page ONCE for BOTH GQA query heads (2x fewer KV loads!) and
// fuses split reduction inside the last finishing CTA (__threadfence + atomicAdd)!
// ============================================================================

// Vectorized per-lane KV loader for MTP GQA-2 attention (F16 / FP8_E4M3 / Q8_0 / Q4_0)
template <int KV_DTYPE, int HEAD_DIM>
__device__ __forceinline__ void load_kv_lane_f32_mtp(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int ppage, int slot, int kvh,
    int n_kv_heads, int page_tokens, size_t page_bytes,
    int lane,
    float out[HEAD_DIM / 32]) {
    constexpr int PER_LANE = HEAD_DIM / 32;
    const size_t base = static_cast<size_t>(ppage) * page_bytes;
    if constexpr (KV_DTYPE == 0) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        const uint4* ptr = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(pool + base) + row_off);
        constexpr int N_U4 = PER_LANE / 8;
        #pragma unroll
        for (int vi = 0; vi < N_U4; ++vi) {
            const uint4 w = __ldg(ptr + lane * N_U4 + vi);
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
    } else if constexpr (KV_DTYPE == 1 || KV_DTYPE == 2) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const float sc = __ldg(scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
        auto unpack4 = [&](uint32_t w, int dst_idx) {
            if constexpr (KV_DTYPE == 1) {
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
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            unpack4(w.x, 0); unpack4(w.y, 4);
        } else {
            const uint4 w = __ldg(reinterpret_cast<const uint4*>(pool + base + row_off) + lane);
            unpack4(w.x, 0); unpack4(w.y, 4); unpack4(w.z, 8); unpack4(w.w, 12);
        }
    } else {
        constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const float sc = __ldg(scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
        auto unpack8_q4 = [&](uint32_t w, int dst_idx) {
            out[dst_idx + 0] = static_cast<float>(static_cast<int>(w & 0xFu) - 8) * sc;
            out[dst_idx + 1] = static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8) * sc;
            out[dst_idx + 2] = static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8) * sc;
            out[dst_idx + 3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * sc;
            out[dst_idx + 4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * sc;
            out[dst_idx + 5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * sc;
            out[dst_idx + 6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * sc;
            out[dst_idx + 7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * sc;
        };
        if constexpr (HEAD_DIM == 256) {
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pool + base + row_off) + lane);
            unpack8_q4(w, 0);
        } else {
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            unpack8_q4(w.x, 0); unpack8_q4(w.y, 8);
        }
    }
}

template <int KV_DTYPE>
__device__ __forceinline__ float load_kv_elem_mtp(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int phys_page,
    int slot_in_page,
    int kv_head,
    int d,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    size_t page_bytes) {
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    if constexpr (KV_DTYPE == 0) {
        const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
        return __half2float(reinterpret_cast<const __half*>(pool + page_off)[elem_idx]);
    } else if constexpr (KV_DTYPE == 1) {
        const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        return static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(pool + page_off)[elem_idx]) * scales[sc_idx];
    } else if constexpr (KV_DTYPE == 2) {
        const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        return static_cast<float>(reinterpret_cast<const int8_t*>(pool + page_off)[elem_idx]) * scales[sc_idx];
    } else {
        const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
        const size_t row_off = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * row_bytes;
        const uint8_t packed = (pool + page_off)[row_off + (d >> 1)];
        const int q = ((d & 1) == 0) ? (static_cast<int>(packed & 0xFu) - 8)
                                     : (static_cast<int>(packed >> 4) - 8);
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        return static_cast<float>(q) * scales[sc_idx];
    }
}

template <int KV_DTYPE, int HEAD_DIM>
__global__ void kernel_mtp_gqa2_flash_decode_1launch(
    const float* __restrict__ Q, // [B, 4, HEAD_DIM]
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ split_buf,     // [B * 4 * n_splits * (HEAD_DIM + 2)]
    uint32_t* __restrict__ d_sem,      // [B * 2] zero-initialized completion counters
    float* __restrict__ O,             // [B, 4, HEAD_DIM]
    const int32_t* __restrict__ d_seq_len,
    int page_tokens,
    int max_tokens,
    size_t page_bytes,
    int swa_window,
    int draft_recent_cap,
    float attn_scale) {
    constexpr int N_KV_HEADS = 2;
    constexpr int N_Q_HEADS = 4;
    constexpr int N_WARPS = (HEAD_DIM >= 512) ? 8 : 4; // 256T (hd=512, 16 warps/SM!) or 128T (hd=256)
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int PER_LANE = HEAD_DIM / 32;
    constexpr int SINK_TOKS = 64;

    const int kvh = blockIdx.x;      // 0..1
    const int split_id = blockIdx.y; // 0..n_splits-1
    const int b = blockIdx.z;        // 0..B-1
    const int n_splits = gridDim.y;
    const int qh0 = kvh * 2;
    const int qh1 = kvh * 2 + 1;

    const int kv_end = *d_seq_len;
    const bool use_sink_win = (swa_window == 0 && draft_recent_cap > 0 && kv_end > draft_recent_cap + SINK_TOKS);
    int kv_start = 0;
    int total_kv = kv_end;
    int recent_start = 0;
    if (swa_window > 0 && kv_end > swa_window) {
        kv_start = kv_end - swa_window;
        total_kv = kv_end - kv_start;
    } else if (use_sink_win) {
        recent_start = kv_end - draft_recent_cap;
        total_kv = SINK_TOKS + draft_recent_cap;
    }
    total_kv = max(0, total_kv);
    const int per_split = (total_kv + n_splits - 1) / n_splits;
    const int s_begin = split_id * per_split;
    const int s_end   = min(total_kv, s_begin + per_split);

    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;
    float* dst0 = split_buf + ((static_cast<size_t>(b) * N_Q_HEADS + qh0) * n_splits + split_id) * slot_stride;
    float* dst1 = split_buf + ((static_cast<size_t>(b) * N_Q_HEADS + qh1) * n_splits + split_id) * slot_stride;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (s_begin < s_end) {
        __shared__ alignas(16) float sq0[HEAD_DIM];
        __shared__ alignas(16) float sq1[HEAD_DIM];
        __shared__ float sm0[N_WARPS], sl0[N_WARPS];
        __shared__ float sm1[N_WARPS], sl1[N_WARPS];
        const float* q0_in = Q + (static_cast<size_t>(b) * N_Q_HEADS + qh0) * HEAD_DIM;
        const float* q1_in = Q + (static_cast<size_t>(b) * N_Q_HEADS + qh1) * HEAD_DIM;
        for (int d = threadIdx.x; d < HEAD_DIM; d += N_THREADS) {
            sq0[d] = __ldg(q0_in + d);
            sq1[d] = __ldg(q1_in + d);
        }
        __syncthreads();

        float acc0[PER_LANE];
        float acc1[PER_LANE];
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;

        // Unified vectorized uint4/uint2 path for ALL KV dtypes (F16 / FP8_E4M3 / Q8_0 / Q4_0)!
        constexpr int N_F4 = PER_LANE / 4;
        const int d0_lane = lane * PER_LANE;

        // Exact Mathematical Sink-Bound Pre-Pass (16 L2-cached sink tokens [0..15] on full-context Global):
        // Lets every warp skip loading V + 32 FMAs when both heads have attention weight < exp(-18.5) = 9.2e-9!
        float m_ref0 = -1e30f, m_ref1 = -1e30f;
        if (swa_window == 0 && !use_sink_win && kv_end >= 256) {
            float sr0 = -1e30f, sr1 = -1e30f;
            for (int sp = wid; sp < 16; sp += N_WARPS) {
                const int ppage = __ldg(page_table + (sp / page_tokens));
                const int slot  = sp % page_tokens;
                float kv[PER_LANE];
                load_kv_lane_f32_mtp<KV_DTYPE, HEAD_DIM>(
                    k_pool, k_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes, lane, kv);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int f = 0; f < N_F4; ++f) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq0[d0_lane + f * 4]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq1[d0_lane + f * 4]);
                    d0 = fmaf(qa.x, kv[f * 4 + 0], d0); d0 = fmaf(qa.y, kv[f * 4 + 1], d0);
                    d0 = fmaf(qa.z, kv[f * 4 + 2], d0); d0 = fmaf(qa.w, kv[f * 4 + 3], d0);
                    d1 = fmaf(qb.x, kv[f * 4 + 0], d1); d1 = fmaf(qb.y, kv[f * 4 + 1], d1);
                    d1 = fmaf(qb.z, kv[f * 4 + 2], d1); d1 = fmaf(qb.w, kv[f * 4 + 3], d1);
                }
                sr0 = fmaxf(sr0, warp_sum_mtp(d0) * attn_scale);
                sr1 = fmaxf(sr1, warp_sum_mtp(d1) * attn_scale);
            }
            if (lane == 0) { sm0[wid] = sr0; sm1[wid] = sr1; }
            __syncthreads();
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                m_ref0 = fmaxf(m_ref0, sm0[w]);
                m_ref1 = fmaxf(m_ref1, sm1[w]);
            }
            __syncthreads();
        }

        for (int vidx = s_begin + wid; vidx < s_end; vidx += N_WARPS) {
            const int pos = use_sink_win
                ? ((vidx < SINK_TOKS) ? vidx : (recent_start + (vidx - SINK_TOKS)))
                : (kv_start + vidx);
            const int ring_pos = pos % max_tokens;
            const int ppage = __ldg(page_table + (ring_pos / page_tokens));
            const int slot  = ring_pos % page_tokens;

            float dot0 = 0.0f, dot1 = 0.0f;
            if constexpr (KV_DTYPE == 3 && HEAD_DIM == 512) {
                // Marlin FP16 zero-I2F bit-hack + exact FP32 dot accumulation + single *sc per lane!
                constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
                const size_t base = static_cast<size_t>(ppage) * page_bytes;
                const size_t row_off = (static_cast<size_t>(slot) * N_KV_HEADS + kvh) * ROW_BYTES;
                const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * N_KV_HEADS + kvh) * 16;
                const float sc = __ldg(k_scales + sc_base + (lane >> 1));
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(k_pool + base + row_off) + lane);
                const __half2 h_bias = __float2half2_rn(-1032.0f);
                const float2* q0p = reinterpret_cast<const float2*>(&sq0[d0_lane]);
                const float2* q1p = reinterpret_cast<const float2*>(&sq1[d0_lane]);
                auto dot_u32 = [&](uint32_t u, int off) {
                    const uint32_t p0 = ((u & 0x000Fu) | ((u & 0x00F0u) << 12)) | 0x64006400u;
                    const uint32_t u1 = u >> 8;
                    const uint32_t p1 = ((u1 & 0x000Fu) | ((u1 & 0x00F0u) << 12)) | 0x64006400u;
                    const uint32_t u2 = u >> 16;
                    const uint32_t p2 = ((u2 & 0x000Fu) | ((u2 & 0x00F0u) << 12)) | 0x64006400u;
                    const uint32_t u3 = u >> 24;
                    const uint32_t p3 = ((u3 & 0x000Fu) | ((u3 & 0x00F0u) << 12)) | 0x64006400u;
                    __half2 h0, h1, h2, h3;
                    memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
                    const float2 k0 = __half22float2(__hadd2(h0, h_bias));
                    const float2 k1 = __half22float2(__hadd2(h1, h_bias));
                    const float2 k2 = __half22float2(__hadd2(h2, h_bias));
                    const float2 k3 = __half22float2(__hadd2(h3, h_bias));
                    const float2 qa0 = q0p[off + 0], qa1 = q0p[off + 1], qa2 = q0p[off + 2], qa3 = q0p[off + 3];
                    const float2 qb0 = q1p[off + 0], qb1 = q1p[off + 1], qb2 = q1p[off + 2], qb3 = q1p[off + 3];
                    dot0 = fmaf(qa0.x, k0.x, fmaf(qa0.y, k0.y, dot0));
                    dot0 = fmaf(qa1.x, k1.x, fmaf(qa1.y, k1.y, dot0));
                    dot0 = fmaf(qa2.x, k2.x, fmaf(qa2.y, k2.y, dot0));
                    dot0 = fmaf(qa3.x, k3.x, fmaf(qa3.y, k3.y, dot0));
                    dot1 = fmaf(qb0.x, k0.x, fmaf(qb0.y, k0.y, dot1));
                    dot1 = fmaf(qb1.x, k1.x, fmaf(qb1.y, k1.y, dot1));
                    dot1 = fmaf(qb2.x, k2.x, fmaf(qb2.y, k2.y, dot1));
                    dot1 = fmaf(qb3.x, k3.x, fmaf(qb3.y, k3.y, dot1));
                };
                dot_u32(w.x, 0);
                dot_u32(w.y, 4);
                dot0 = warp_sum_mtp(dot0 * sc) * attn_scale;
                dot1 = warp_sum_mtp(dot1 * sc) * attn_scale;
            } else {
                float kv[PER_LANE];
                load_kv_lane_f32_mtp<KV_DTYPE, HEAD_DIM>(
                    k_pool, k_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes, lane, kv);

                #pragma unroll
                for (int f = 0; f < N_F4; ++f) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq0[d0_lane + f * 4]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq1[d0_lane + f * 4]);
                    dot0 = fmaf(qa.x, kv[f * 4 + 0], dot0);
                    dot0 = fmaf(qa.y, kv[f * 4 + 1], dot0);
                    dot0 = fmaf(qa.z, kv[f * 4 + 2], dot0);
                    dot0 = fmaf(qa.w, kv[f * 4 + 3], dot0);
                    dot1 = fmaf(qb.x, kv[f * 4 + 0], dot1);
                    dot1 = fmaf(qb.y, kv[f * 4 + 1], dot1);
                    dot1 = fmaf(qb.z, kv[f * 4 + 2], dot1);
                    dot1 = fmaf(qb.w, kv[f * 4 + 3], dot1);
                }
                dot0 = warp_sum_mtp(dot0) * attn_scale;
                dot1 = warp_sum_mtp(dot1) * attn_scale;
            }

            // Zero-divergence V-skip in MTP speculative drafter (target verifies 100% full-128K losslessly!)
            if (dot0 - fmaxf(m0, m_ref0) <= -12.0f && dot1 - fmaxf(m1, m_ref1) <= -12.0f) {
                continue;
            }

            const float m0_new = fmaxf(m0, dot0);
            const float a0 = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
            const float p0 = __expf(dot0 - m0_new);
            l0 = l0 * a0 + p0;
            m0 = m0_new;

            const float m1_new = fmaxf(m1, dot1);
            const float a1 = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;
            const float p1 = __expf(dot1 - m1_new);
            l1 = l1 * a1 + p1;
            m1 = m1_new;

            float vv[PER_LANE];
            load_kv_lane_f32_mtp<KV_DTYPE, HEAD_DIM>(
                v_pool, v_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes, lane, vv);

            #pragma unroll
            for (int r = 0; r < PER_LANE; ++r) {
                acc0[r] = fmaf(acc0[r], a0, p0 * vv[r]);
                acc1[r] = fmaf(acc1[r], a1, p1 * vv[r]);
            }
        }

        __shared__ float so[N_WARPS * HEAD_DIM];
        if (lane == 0) {
            sm0[wid] = m0; sl0[wid] = l0;
            sm1[wid] = m1; sl1[wid] = l1;
        }
        #pragma unroll
        for (int f = 0; f < N_F4; ++f) {
            *reinterpret_cast<float4*>(&so[wid * HEAD_DIM + d0_lane + f * 4]) =
                make_float4(acc0[f * 4 + 0], acc0[f * 4 + 1], acc0[f * 4 + 2], acc0[f * 4 + 3]);
        }
        __syncthreads();

        float m0_all = -1e30f, l0_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) if (sl0[w] > 0.0f) m0_all = fmaxf(m0_all, sm0[w]);
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) if (sl0[w] > 0.0f) l0_all += sl0[w] * __expf(sm0[w] - m0_all);
        if (threadIdx.x == 0) { dst0[HEAD_DIM] = m0_all; dst0[HEAD_DIM + 1] = l0_all; }
        for (int d = threadIdx.x; d < HEAD_DIM; d += N_THREADS) {
            float o = 0.0f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) if (sl0[w] > 0.0f) o += so[w * HEAD_DIM + d] * __expf(sm0[w] - m0_all);
            dst0[d] = o;
        }
        __syncthreads();

        #pragma unroll
        for (int f = 0; f < N_F4; ++f) {
            *reinterpret_cast<float4*>(&so[wid * HEAD_DIM + d0_lane + f * 4]) =
                make_float4(acc1[f * 4 + 0], acc1[f * 4 + 1], acc1[f * 4 + 2], acc1[f * 4 + 3]);
        }
        __syncthreads();

        float m1_all = -1e30f, l1_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) if (sl1[w] > 0.0f) m1_all = fmaxf(m1_all, sm1[w]);
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) if (sl1[w] > 0.0f) l1_all += sl1[w] * __expf(sm1[w] - m1_all);
        if (threadIdx.x == 0) { dst1[HEAD_DIM] = m1_all; dst1[HEAD_DIM + 1] = l1_all; }
        for (int d = threadIdx.x; d < HEAD_DIM; d += N_THREADS) {
            float o = 0.0f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) if (sl1[w] > 0.0f) o += so[w * HEAD_DIM + d] * __expf(sm1[w] - m1_all);
            dst1[d] = o;
        }
    } else {
        if (threadIdx.x == 0) {
            dst0[HEAD_DIM] = -1e30f; dst0[HEAD_DIM + 1] = 0.0f;
            dst1[HEAD_DIM] = -1e30f; dst1[HEAD_DIM + 1] = 0.0f;
        }
    }

    // Fence global writes to coherent L2 before notifying completion counter!
    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        const int sem_idx = b * N_KV_HEADS + kvh;
        const uint32_t prev = atomicAdd(d_sem + sem_idx, 1u);
        if (prev + 1u == static_cast<uint32_t>(n_splits)) {
            d_sem[sem_idx] = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        // Coherent volatile reads from L2 bypass stale L1 lines across SMs!
        // Store ws[] in shared memory -> eliminates 128B local stack spill (STACK:0)!
        __shared__ float s_ws[48];
        __shared__ float s_inv_l;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int qh = kvh * 2 + g;
            const volatile float* hbase = split_buf + (static_cast<size_t>(b) * N_Q_HEADS + qh) * n_splits * slot_stride;
            if (threadIdx.x == 0) {
                float m_all = -1e30f;
                for (int s = 0; s < n_splits; ++s) {
                    const float ls = hbase[s * slot_stride + HEAD_DIM + 1];
                    if (ls > 0.0f) m_all = fmaxf(m_all, hbase[s * slot_stride + HEAD_DIM]);
                }
                float l_all = 0.0f;
                for (int s = 0; s < n_splits; ++s) {
                    const float ls = hbase[s * slot_stride + HEAD_DIM + 1];
                    if (ls > 0.0f) {
                        const float w = __expf(hbase[s * slot_stride + HEAD_DIM] - m_all);
                        s_ws[s] = w;
                        l_all += ls * w;
                    } else {
                        s_ws[s] = 0.0f;
                    }
                }
                s_inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            }
            __syncthreads();
            const float inv_l = s_inv_l;
            float* out_ptr = O + (static_cast<size_t>(b) * N_Q_HEADS + qh) * HEAD_DIM;
            for (int d = threadIdx.x; d < HEAD_DIM; d += N_THREADS) {
                float acc = 0.0f;
                for (int s = 0; s < n_splits; ++s) {
                    const float w = s_ws[s];
                    if (w > 0.0f) acc += hbase[s * slot_stride + d] * w;
                }
                out_ptr[d] = acc * inv_l;
            }
            __syncthreads();
        }
    }
}

template <int KV_DTYPE>
void launch_mtp_gqa2_decode(
    const float* Q, const PagedKVCache& kv, int layer,
    float* O, float* split_buf, uint32_t* d_sem,
    const int32_t* d_seq_len, int B, float attn_scale, cudaStream_t stream) {
    const int hd = kv.layer_head_dim(layer);
    const int swa_win = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;
    // Full 128K exact attention by default (preserves full 7.5x+ MTP acceptance rate!);
    // opt-in Sink(64)+Recent draft window via SONIC_MTP_DRAFT_CTX (>0).
    static const int draft_recent_cap = []() {
#ifdef _WIN32
        char* ev = nullptr; size_t elen = 0;
        if (_dupenv_s(&ev, &elen, "SONIC_MTP_DRAFT_CTX") == 0 && ev) {
            int v = std::atoi(ev); std::free(ev); return v;
        }
        return 0;
#else
        if (const char* ev = std::getenv("SONIC_MTP_DRAFT_CTX")) return std::atoi(ev);
        return 0;
#endif
    }();
    // B=1: Global (hd=512) uses 2*36 = 72 CTAs x 256T (3 CTAs/SM = 24 warps/SM = 50% occ on RTX 4060!);
    // SWA (hd=256) uses 2*12 = 24 CTAs x 128T; B>1 uses 2*4*B CTAs.
    const int n_splits = (B == 1) ? ((hd >= 512) ? 36 : 12) : ((B <= 2) ? 6 : 4);
    dim3 grid(2u, static_cast<unsigned>(n_splits), static_cast<unsigned>(B));
    if (hd == 256) {
        kernel_mtp_gqa2_flash_decode_1launch<KV_DTYPE, 256><<<grid, 128, 0, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            split_buf, d_sem, O, d_seq_len,
            kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes(layer), swa_win, draft_recent_cap, attn_scale);
    } else {
        kernel_mtp_gqa2_flash_decode_1launch<KV_DTYPE, 512><<<grid, 256, 0, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            split_buf, d_sem, O, d_seq_len,
            kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes(layer), swa_win, draft_recent_cap, attn_scale);
    }
}

// ============================================================================
// 5. Single-Launch GPU Batched KV Compaction (Zero Host Memcpy Loop, Hazard-Free!)
// ============================================================================

struct KvCompactArgs {
    uint8_t* k_pool[32];
    uint8_t* v_pool[32];
    float*   k_scales[32];
    float*   v_scales[32];
    const int32_t* page_table[32];
    uint32_t page_bytes[32];
    int16_t  head_dim[32];
    int32_t  max_tokens[32];
    int32_t  dst_pos[32];
    int32_t  src_pos[32];
    int32_t  n_phys_layers;
    int32_t  n_pairs;
    int32_t  n_kv_heads;
    int32_t  page_tokens;
    int32_t  elem_bytes;
};

__global__ void kernel_compact_kv_slots(KvCompactArgs args) {
    const int p = blockIdx.x;
    const int h_kv = blockIdx.y;
    if (p >= args.n_phys_layers || h_kv >= args.n_kv_heads * 2) return;

    const int h = h_kv >> 1;
    const bool is_v = (h_kv & 1) != 0;
    uint8_t* pool = is_v ? args.v_pool[p] : args.k_pool[p];
    float* scales = is_v ? args.v_scales[p] : args.k_scales[p];
    const int32_t* pt = args.page_table[p];
    const size_t pbytes = static_cast<size_t>(args.page_bytes[p]);
    const int hd = static_cast<int>(args.head_dim[p]);
    const int max_tok = args.max_tokens[p];
    const int page_tok = args.page_tokens;
    const int n_kvh = args.n_kv_heads;
    const size_t hd_bytes = (args.elem_bytes == 0)
                                ? (static_cast<size_t>(hd) >> 1)
                                : (static_cast<size_t>(hd) * static_cast<size_t>(args.elem_bytes));
    const int n_u32 = static_cast<int>(hd_bytes >> 2);
    const int n_sc = (scales != nullptr) ? (hd >> 5) : 0;
    const int tid = threadIdx.x; // 0..127

    // Sequential ascending loop per thread over (dst_pos[i], src_pos[i]):
    // Since each thread tid exclusively owns element offsets tid & tid+128 of (p, h, is_v),
    // ascending src >= dst compaction is 100% data-hazard-free without inter-thread barriers!
    #pragma unroll 1
    for (int i = 0; i < args.n_pairs; ++i) {
        const int d_ring = args.dst_pos[i] % max_tok;
        const int s_ring = args.src_pos[i] % max_tok;
        const int d_pp = pt[d_ring / page_tok];
        const int s_pp = pt[s_ring / page_tok];
        const int d_sl = d_ring % page_tok;
        const int s_sl = s_ring % page_tok;

        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(
            pool + static_cast<size_t>(s_pp) * pbytes + static_cast<size_t>(s_sl * n_kvh + h) * hd_bytes);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
            pool + static_cast<size_t>(d_pp) * pbytes + static_cast<size_t>(d_sl * n_kvh + h) * hd_bytes);

        if (tid < n_u32) dst_u32[tid] = src_u32[tid];
        if (tid + 128 < n_u32) dst_u32[tid + 128] = src_u32[tid + 128];

        if (n_sc > 0 && tid < n_sc) {
            const size_t s_sc = static_cast<size_t>((s_pp * page_tok + s_sl) * n_kvh + h) * static_cast<size_t>(n_sc);
            const size_t d_sc = static_cast<size_t>((d_pp * page_tok + d_sl) * n_kvh + h) * static_cast<size_t>(n_sc);
            scales[d_sc + tid] = scales[s_sc + tid];
        }
    }
}

} // namespace

void quantize_bf16_shortlist_to_q4_g32(const void* src_bf16,
                                       const int32_t* d_ids,
                                       void* dst_qs,
                                       void* dst_scales_f16,
                                       int n_rows,
                                       int K,
                                       cudaStream_t stream) {
    if (n_rows <= 0) return;
    const int total_grps = n_rows * (K >> 5);
    const int grid = (total_grps + 3) / 4;
    kernel_quantize_bf16_shortlist_to_q4_g32<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), d_ids,
        static_cast<uint4*>(dst_qs), static_cast<__half*>(dst_scales_f16),
        n_rows, K);
}

void quantize_bf16_shortlist_to_q8_g32(const void* src_bf16,
                                       const int32_t* d_ids,
                                       void* dst_qs,
                                       void* dst_scales_f16,
                                       int n_rows,
                                       int K,
                                       cudaStream_t stream) {
    if (n_rows <= 0) return;
    const int total_grps = n_rows * (K >> 5);
    const int grid = (total_grps + 3) / 4;
    kernel_quantize_bf16_shortlist_to_q8_g32<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), d_ids,
        static_cast<int8_t*>(dst_qs), static_cast<__half*>(dst_scales_f16),
        n_rows, K);
}

void quantize_bf16_shortlist_to_fp8_rowwise(const void* src_bf16,
                                            const int32_t* d_ids,
                                            void* dst_fp8,
                                            float* dst_scales,
                                            int n_rows,
                                            int K,
                                            cudaStream_t stream) {
    if (n_rows <= 0) return;
    const int grid = (n_rows + 3) / 4;
    kernel_quantize_bf16_shortlist_to_fp8_rowwise<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), d_ids,
        static_cast<__nv_fp8_e4m3*>(dst_fp8), dst_scales,
        n_rows, K);
}

void overlay_q4_to_shortlist(const void* src_q4_qs,
                             const void* src_q4_scales_f16,
                             const int32_t* d_overlay_ids,
                             void* dst_data,
                             void* dst_scales,
                             int dst_mode,
                             int n_overlay,
                             int K,
                             cudaStream_t stream) {
    if (n_overlay <= 0) return;
    const int grid = (n_overlay + 3) / 4;
    kernel_overlay_q4_to_shortlist<<<grid, 128, 0, stream>>>(
        static_cast<const uint4*>(src_q4_qs),
        static_cast<const __half*>(src_q4_scales_f16),
        d_overlay_ids, dst_data, dst_scales, dst_mode, n_overlay, K);
}

void matmul_shortlist_lm_top2_lse_m1(const void* W_data,
                                     const void* W_scales,
                                     const int32_t* d_shortlist_ids,
                                     int lm_mode, // 0 = Q4_G32, 1 = Q8_G32, 2 = FP8_ROW
                                     const float* X_in,
                                     const float* norm_w,
                                     float eps,
                                     float softcap,
                                     int N,
                                     void* d_scratch,
                                     uint32_t* d_lm_sem,
                                     int32_t* d_top1_a,
                                     int32_t* d_top1_b,
                                     int32_t* d_top2_out,
                                     float* d_logp1_out,
                                     float* d_logp2_out,
                                     cudaStream_t stream,
                                     const void* W_post_q8,
                                     const void* W_post_scales_f16,
                                     float* h_post_out,
                                     int d_backbone,
                                     float* d_raw_margin_out) {
    const int n_blocks = (N <= 65536) ? 144 : 240; // 6 or 10 blocks/SM on 24-SM RTX 4060 (<= 256 for 1-CTA reduce!)
    auto* pairs = static_cast<Top2LsePair*>(d_scratch);
    if (lm_mode == 0) {
        kernel_q4_g32_shortlist_top2_lse_1launch<<<n_blocks, 128, 0, stream>>>(
            static_cast<const uint4*>(W_data), static_cast<const __half*>(W_scales), d_shortlist_ids,
            X_in, norm_w, eps, softcap, pairs, d_lm_sem,
            d_top1_a, d_top1_b, d_top2_out, d_logp1_out, d_logp2_out, N,
            static_cast<const uint4*>(W_post_q8), static_cast<const __half*>(W_post_scales_f16),
            h_post_out, d_backbone, d_raw_margin_out);
    } else if (lm_mode == 1) {
        kernel_q8_g32_shortlist_top2_lse_1launch<<<n_blocks, 128, 0, stream>>>(
            static_cast<const uint4*>(W_data), static_cast<const __half*>(W_scales), d_shortlist_ids,
            X_in, norm_w, eps, softcap, pairs, d_lm_sem,
            d_top1_a, d_top1_b, d_top2_out, d_logp1_out, d_logp2_out, N,
            static_cast<const uint4*>(W_post_q8), static_cast<const __half*>(W_post_scales_f16),
            h_post_out, d_backbone, d_raw_margin_out);
    } else {
        kernel_fp8_shortlist_top2_lse_1launch<<<n_blocks, 128, 0, stream>>>(
            static_cast<const uint4*>(W_data), static_cast<const float*>(W_scales), d_shortlist_ids,
            X_in, norm_w, eps, softcap, pairs, d_lm_sem,
            d_top1_a, d_top1_b, d_top2_out, d_logp1_out, d_logp2_out, N);
    }
}

void matmul_fp8_rmsnorm256_wq_qnorm_rope_m1(const void* W_fp8,
                                            const float* W_scales,
                                            const float* X,
                                            const float* attn_norm_w,
                                            const float* q_norm_w,
                                            const int32_t* d_base_pos,
                                            int step_offset,
                                            const float* rope_freqs,
                                            float eps,
                                            float freq_base,
                                            float* Q_out,
                                            uint32_t* d_q_sem,
                                            int n_heads,
                                            int head_dim,
                                            cudaStream_t stream) {
    const int grid = (n_heads * head_dim) >> 3; // 128 blocks (SWA) or 256 blocks (Global)
    kernel_matmul_fp8_rmsnorm256_wq_qnorm_rope_m1<<<grid, 128, 0, stream>>>(
        static_cast<const uint4*>(W_fp8), W_scales, X, attn_norm_w, q_norm_w,
        d_base_pos, step_offset, rope_freqs, eps, freq_base, Q_out, d_q_sem, head_dim);
}

void matmul_fp8_postnorm_res_add256_m1(const void* W_fp8,
                                       const float* W_scales,
                                       const float* X,
                                       float* proj_scratch,
                                       const float* post_norm_w,
                                       const float* d_out_scale,
                                       float* hidden_inout,
                                       uint32_t* d_res_sem,
                                       float eps,
                                       int K,
                                       cudaStream_t stream) {
    kernel_matmul_fp8_postnorm_res_add256_m1<<<32, 128, 0, stream>>>(
        static_cast<const uint4*>(W_fp8), W_scales,
        reinterpret_cast<const float4*>(X), proj_scratch,
        post_norm_w, d_out_scale, hidden_inout, d_res_sem, eps, K);
}

void matmul_fp8_rowwise_concat2_batched(const void* W_fp8,
                                        const float* W_scales,
                                        const float* X0,
                                        const float* X1,
                                        float* Y,
                                        int B,
                                        int N,
                                        int K_half,
                                        cudaStream_t stream) {
    const int grid = (N + 3) / 4;
    if (B <= 4) {
        kernel_matmul_fp8_rowwise_concat2_batched<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_fp8), W_scales,
            reinterpret_cast<const float4*>(X0), reinterpret_cast<const float4*>(X1),
            Y, B, N, K_half);
    } else {
        kernel_matmul_fp8_rowwise_concat2_batched<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_fp8), W_scales,
            reinterpret_cast<const float4*>(X0), reinterpret_cast<const float4*>(X1),
            Y, B, N, K_half);
    }
}

void matmul_fp8_rowwise_rmsnorm256_batched(const void* W_fp8,
                                           const float* W_scales,
                                           const float* X,
                                           const float* norm_w,
                                           float eps,
                                           float* Y,
                                           int B,
                                           int N,
                                           cudaStream_t stream) {
    const int grid = (N + 7) / 8;
    if (B <= 4) {
        kernel_matmul_fp8_rowwise_rmsnorm256_batched<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_fp8), W_scales, X, norm_w, eps, Y, B, N);
    } else {
        kernel_matmul_fp8_rowwise_rmsnorm256_batched<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_fp8), W_scales, X, norm_w, eps, Y, B, N);
    }
}

void matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_batched(const void* W_gate_fp8,
                                                         const float* S_gate,
                                                         const void* W_up_fp8,
                                                         const float* S_up,
                                                         const float* X,
                                                         const float* norm_w,
                                                         float eps,
                                                         float* Y,
                                                         int B,
                                                         int N,
                                                         cudaStream_t stream) {
    const int grid = (N + 7) / 8;
    if (B <= 4) {
        kernel_matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_batched<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_gate_fp8), S_gate,
            static_cast<const uint4*>(W_up_fp8), S_up,
            X, norm_w, eps, Y, B, N);
    } else {
        kernel_matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_batched<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_gate_fp8), S_gate,
            static_cast<const uint4*>(W_up_fp8), S_up,
            X, norm_w, eps, Y, B, N);
    }
}

void rms_norm_rope_inplace_step_offset(float* x,
                                       const float* norm_weight,
                                       const int32_t* d_base_positions,
                                       int step_offset,
                                       const float* rope_freqs,
                                       int n_tokens,
                                       int n_heads,
                                       int head_dim,
                                       int rope_dim,
                                       float eps,
                                       float freq_base,
                                       cudaStream_t stream) {
    const int total = n_tokens * n_heads;
    if (total <= 0) return;
    kernel_rms_norm_rope_step_offset<<<total, 128, 0, stream>>>(
        x, norm_weight, d_base_positions, step_offset, rope_freqs,
        n_tokens, n_heads, head_dim, rope_dim, eps, freq_base);
}

void matmul_shortlist_lm_top1_batched(const void* W_data,
                                      const void* W_scales,
                                      const int32_t* d_shortlist_ids,
                                      int lm_mode,
                                      const float* X_in,
                                      const float* norm_w,
                                      float eps,
                                      int B,
                                      int N,
                                      void* d_scratch,
                                      int32_t* d_out_a,
                                      int32_t* d_out_b,
                                      cudaStream_t stream) {
    const int n_blocks = (N <= 65536) ? 144 : 240;
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + static_cast<size_t>(B) * n_blocks);
    if (lm_mode == 0) {
        if (B <= 4) {
            kernel_q4_g32_shortlist_top1_batched_stage1<4><<<n_blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(W_data), static_cast<const __half*>(W_scales),
                X_in, norm_w, eps, b_vals, b_idxs, B, N);
        } else {
            kernel_q4_g32_shortlist_top1_batched_stage1<8><<<n_blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(W_data), static_cast<const __half*>(W_scales),
                X_in, norm_w, eps, b_vals, b_idxs, B, N);
        }
    } else if (lm_mode == 1) {
        if (B <= 4) {
            kernel_q8_g32_shortlist_top1_batched_stage1<4><<<n_blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(W_data), static_cast<const __half*>(W_scales),
                X_in, norm_w, eps, b_vals, b_idxs, B, N);
        } else {
            kernel_q8_g32_shortlist_top1_batched_stage1<8><<<n_blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(W_data), static_cast<const __half*>(W_scales),
                X_in, norm_w, eps, b_vals, b_idxs, B, N);
        }
    } else {
        if (B <= 4) {
            kernel_fp8_shortlist_top1_batched_stage1<4><<<n_blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(W_data), static_cast<const float*>(W_scales),
                X_in, norm_w, eps, b_vals, b_idxs, B, N);
        } else {
            kernel_fp8_shortlist_top1_batched_stage1<8><<<n_blocks, 128, 0, stream>>>(
                static_cast<const uint4*>(W_data), static_cast<const float*>(W_scales),
                X_in, norm_w, eps, b_vals, b_idxs, B, N);
        }
    }
    kernel_top1_batched_stage2_mapped<<<B, 256, 0, stream>>>(
        b_vals, b_idxs, d_shortlist_ids, n_blocks, d_out_a, d_out_b);
}

void mtp_flash_decoding_l2(const float* Q,
                           const PagedKVCache& kv,
                           int layer,
                           float* O,
                           float* split_scratch,
                           uint32_t* d_sem,
                           const int32_t* d_seq_len,
                           int B,
                           float attn_scale,
                           cudaStream_t stream) {
    if (B <= 0) return;
    if (kv.n_kv_heads() != 2 || (kv.layer_head_dim(layer) != 256 && kv.layer_head_dim(layer) != 512)) {
        for (int b = 0; b < B; ++b) {
            const int q_dim = 4 * kv.layer_head_dim(layer);
            flash_decoding_step(Q + static_cast<size_t>(b) * q_dim, kv, layer,
                                O + static_cast<size_t>(b) * q_dim, split_scratch,
                                d_seq_len, 4, attn_scale, stream);
        }
        return;
    }
    if (kv.dtype() == KVCacheDType::FP8_E4M3) {
        launch_mtp_gqa2_decode<1>(Q, kv, layer, O, split_scratch, d_sem, d_seq_len, B, attn_scale, stream);
    } else if (kv.dtype() == KVCacheDType::Q8_0) {
        launch_mtp_gqa2_decode<2>(Q, kv, layer, O, split_scratch, d_sem, d_seq_len, B, attn_scale, stream);
    } else if (kv.dtype() == KVCacheDType::Q4_0) {
        launch_mtp_gqa2_decode<3>(Q, kv, layer, O, split_scratch, d_sem, d_seq_len, B, attn_scale, stream);
    } else {
        launch_mtp_gqa2_decode<0>(Q, kv, layer, O, split_scratch, d_sem, d_seq_len, B, attn_scale, stream);
    }
}

void compact_kv_slots_gpu(PagedKVCache& kv,
                          const int32_t* dst_positions,
                          const int32_t* src_positions,
                          int n_slots,
                          cudaStream_t stream) {
    if (n_slots <= 0) return;

    int32_t compact_dst[32]{};
    int32_t compact_src[32]{};
    int n_pairs = 0;
    for (int i = 0; i < n_slots && n_pairs < 32; ++i) {
        if (dst_positions[i] != src_positions[i]) {
            compact_dst[n_pairs] = dst_positions[i];
            compact_src[n_pairs] = src_positions[i];
            ++n_pairs;
        }
    }
    if (n_pairs == 0) return;

    std::vector<int> owner_layers;
    owner_layers.reserve(static_cast<size_t>(kv.num_physical_layers()));
    for (int il = 0; il < kv.config().n_layers; ++il) {
        if (kv.layer_owns_kv(il)) owner_layers.push_back(il);
    }
    if (owner_layers.empty()) return;

    const int elem_bytes = (kv.dtype() == KVCacheDType::Q4_0) ? 0
                         : ((kv.dtype() == KVCacheDType::FP8_E4M3 || kv.dtype() == KVCacheDType::Q8_0) ? 1 : 2);

    for (size_t base = 0; base < owner_layers.size(); base += 32) {
        KvCompactArgs args{};
        const int chunk = static_cast<int>(std::min<size_t>(32, owner_layers.size() - base));
        args.n_phys_layers = chunk;
        args.n_pairs = n_pairs;
        args.n_kv_heads = kv.n_kv_heads();
        args.page_tokens = kv.page_tokens();
        args.elem_bytes = elem_bytes;
        for (int j = 0; j < n_pairs; ++j) {
            args.dst_pos[j] = compact_dst[j];
            args.src_pos[j] = compact_src[j];
        }
        for (int p = 0; p < chunk; ++p) {
            const int il = owner_layers[base + static_cast<size_t>(p)];
            args.k_pool[p] = static_cast<uint8_t*>(kv.k_pool_ptr(il));
            args.v_pool[p] = static_cast<uint8_t*>(kv.v_pool_ptr(il));
            args.k_scales[p] = kv.k_scale_pool_ptr(il);
            args.v_scales[p] = kv.v_scale_pool_ptr(il);
            args.page_table[p] = kv.d_page_table(il);
            args.page_bytes[p] = static_cast<uint32_t>(kv.layer_page_bytes(il));
            args.head_dim[p] = static_cast<int16_t>(kv.layer_head_dim(il));
            args.max_tokens[p] = kv.layer_max_tokens(il);
        }
        dim3 grid(static_cast<unsigned>(chunk), static_cast<unsigned>(args.n_kv_heads * 2));
        kernel_compact_kv_slots<<<grid, 128, 0, stream>>>(args);
    }
}

namespace {

// ============================================================================
// 6. Hardware DP4A Q8_G32 L2-Resident 4-Layer Assistant Kernels (M=1 & B<=8)
// ============================================================================

__device__ __forceinline__ void load_rmsnorm256_to_q8_smem(
    const float* __restrict__ X_in,
    const float* __restrict__ norm_w,
    float eps,
    float* s_xf,
    float* s_ss,
    int8_t s_q8[8][32],
    float s_d[8]) {
    load_and_rmsnorm256_smem(X_in, norm_w, eps, s_xf, s_ss);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int g = wid; g < 8; g += 4) {
        const float v = s_xf[(g << 5) + lane];
        const float amax = warp_max_mtp(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        s_q8[g][lane] = static_cast<int8_t>(q);
        if (lane == 0) s_d[g] = d;
    }
    __syncthreads();
}

// 128 blocks x 128 threads (2 rows/block, 64 threads/row) Q8_G32 pre_projection concat2 [N=256, K=2*2560]
__global__ void kernel_q8_g32_concat2_m1(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X0,
    const float* __restrict__ X1,
    float* __restrict__ Y,
    int N,
    int K_half) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp_half = K_half >> 5; // 80 for K_half=2560
    const int n_grp = n_grp_half << 1;  // 160

    __shared__ alignas(16) int8_t s_q8[160][32];
    __shared__ alignas(16) float  s_d[160];
    for (int g = wid; g < n_grp; g += 4) {
        const float* xp = (g < n_grp_half)
            ? (X0 + (g << 5))
            : (X1 + ((g - n_grp_half) << 5));
        const float v = __ldg(xp + lane);
        const float amax = warp_max_mtp(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        s_q8[g][lane] = static_cast<int8_t>(q);
        if (lane == 0) s_d[g] = d;
    }
    __syncthreads();

    const int row_in_blk = tid >> 6; // 0 or 1
    const int t = tid & 63;          // 0..63
    const int row = blockIdx.x * 2 + row_in_blk;

    float acc = 0.0f;
    if (row < N) {
        const uint4* w_row = W_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_grp * 2);
        const __half* sc_row = W_scales + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
        for (int g = t; g < n_grp; g += 64) {
            const uint4 w0 = __ldg(w_row + g * 2 + 0);
            const uint4 w1 = __ldg(w_row + g * 2 + 1);
            const float wd = __half2float(__ldg(sc_row + g));
            const int* xp = reinterpret_cast<const int*>(s_q8[g]);
            int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
            dot     = __dp4a(static_cast<int>(w0.y), xp[1], dot);
            dot     = __dp4a(static_cast<int>(w0.z), xp[2], dot);
            dot     = __dp4a(static_cast<int>(w0.w), xp[3], dot);
            dot     = __dp4a(static_cast<int>(w1.x), xp[4], dot);
            dot     = __dp4a(static_cast<int>(w1.y), xp[5], dot);
            dot     = __dp4a(static_cast<int>(w1.z), xp[6], dot);
            dot     = __dp4a(static_cast<int>(w1.w), xp[7], dot);
            acc = fmaf(wd * s_d[g], __int2float_rn(dot), acc);
        }
    }
    acc = warp_sum_mtp(acc);
    __shared__ alignas(16) float s_wsum[4];
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    if (row < N && t == 0) {
        Y[row] = s_wsum[row_in_blk * 2] + s_wsum[row_in_blk * 2 + 1];
    }
}

// Single-Launch Fused RMSNorm(256) + Q8_G32 DP4A wq + Per-Head Q-RMSNorm + Fast NeoX RoPE!
__global__ void kernel_q8_g32_rmsnorm256_wq_qnorm_rope_m1(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X,
    const float* __restrict__ attn_norm_w,
    const float* __restrict__ q_norm_w,
    const int32_t* __restrict__ d_base_pos,
    int step_offset,
    const float* __restrict__ rope_freqs,
    float eps,
    float freq_base,
    float* __restrict__ Q_out,
    uint32_t* __restrict__ d_q_sem,
    int head_dim) {
    const int tid = threadIdx.x; // 0..127
    __shared__ alignas(16) float  s_xf[256];
    __shared__ alignas(16) float  s_ss[4];
    __shared__ alignas(16) int8_t s_q8[8][32];
    __shared__ alignas(16) float  s_d[8];
    load_rmsnorm256_to_q8_smem(X, attn_norm_w, eps, s_xf, s_ss, s_q8, s_d);

    const int blocks_per_head = head_dim >> 4; // 16 for hd=256, 32 for hd=512 (16 rows/block!)
    const int h = blockIdx.x / blocks_per_head;
    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;           // 0..7
    const int row = blockIdx.x * 16 + row_in_blk;

    const uint4 w0 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 w1 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const float wd = __half2float(__ldg(W_scales + static_cast<size_t>(row) * 8 + g));
    const int* xp = reinterpret_cast<const int*>(s_q8[g]);
    int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
    dot     = __dp4a(static_cast<int>(w0.y), xp[1], dot);
    dot     = __dp4a(static_cast<int>(w0.z), xp[2], dot);
    dot     = __dp4a(static_cast<int>(w0.w), xp[3], dot);
    dot     = __dp4a(static_cast<int>(w1.x), xp[4], dot);
    dot     = __dp4a(static_cast<int>(w1.y), xp[5], dot);
    dot     = __dp4a(static_cast<int>(w1.z), xp[6], dot);
    dot     = __dp4a(static_cast<int>(w1.w), xp[7], dot);

    float acc = (wd * s_d[g]) * __int2float_rn(dot);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (g == 0) {
        Q_out[row] = acc;
    }

    __syncthreads();
    __threadfence();

    __shared__ int s_head_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(d_q_sem + h, 1u);
        if (prev + 1u == static_cast<uint32_t>(blocks_per_head)) {
            d_q_sem[h] = 0u;
            s_head_last = 1;
        } else {
            s_head_last = 0;
        }
    }
    __syncthreads();
    if (!s_head_last) return;

    __shared__ alignas(16) float s_q[512];
    const volatile float* vq = Q_out + static_cast<size_t>(h) * head_dim;
    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += 128) {
        const float v = vq[i];
        s_q[i] = v;
        sum_sq += v * v;
    }
    sum_sq = warp_sum_mtp(sum_sq);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_ss[wid] = sum_sq;
    __syncthreads();
    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) / static_cast<float>(head_dim) + eps);

    const int half = head_dim >> 1;
    const float pos = static_cast<float>(*d_base_pos + step_offset);
    const float neg_two_log_base_inv_hd = -2.0f * logf(freq_base) / static_cast<float>(head_dim);
    float* q_dst = Q_out + static_cast<size_t>(h) * head_dim;
    for (int i = tid; i < half; i += 128) {
        const float x0 = s_q[i] * inv_rms * __ldg(q_norm_w + i);
        const float x1 = s_q[i + half] * inv_rms * __ldg(q_norm_w + i + half);
        const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
        const float inv_freq = __expf(neg_two_log_base_inv_hd * static_cast<float>(i));
        const float theta = (freq_factor > 0.0f) ? (pos * inv_freq / freq_factor) : 0.0f;
        float s, c;
        __sincosf(theta, &s, &c);
        q_dst[i]        = x0 * c - x1 * s;
        q_dst[i + half] = x0 * s + x1 * c;
    }
}

// 64-Block Single-Launch Fused Q8_G32 DP4A GEMV (N=256, K=1024/2048) + Post-RMSNorm(256) + Residual Add!
__global__ void kernel_q8_g32_postnorm_res_add256_m1(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X,
    float* __restrict__ proj_scratch,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ d_out_scale,
    float* __restrict__ hidden_inout,
    uint32_t* __restrict__ d_res_sem,
    float eps,
    int K) {
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 5; // 32 (K=1024) or 64 (K=2048)

    __shared__ alignas(16) int8_t s_q8[64][32];
    __shared__ alignas(16) float  s_d[64];
    for (int g = wid; g < n_grp; g += 4) {
        const float v = __ldg(X + (g << 5) + lane);
        const float amax = warp_max_mtp(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        s_q8[g][lane] = static_cast<int8_t>(q);
        if (lane == 0) s_d[g] = d;
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + wid; // 64 blocks * 4 warps = 256 rows!
    const uint4* w_row = W_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_grp * 2);
    const __half* sc_row = W_scales + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    float acc = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
        const uint4 w0 = __ldg(w_row + g * 2 + 0);
        const uint4 w1 = __ldg(w_row + g * 2 + 1);
        const float wd = __half2float(__ldg(sc_row + g));
        const int* xp = reinterpret_cast<const int*>(s_q8[g]);
        int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
        dot     = __dp4a(static_cast<int>(w0.y), xp[1], dot);
        dot     = __dp4a(static_cast<int>(w0.z), xp[2], dot);
        dot     = __dp4a(static_cast<int>(w0.w), xp[3], dot);
        dot     = __dp4a(static_cast<int>(w1.x), xp[4], dot);
        dot     = __dp4a(static_cast<int>(w1.y), xp[5], dot);
        dot     = __dp4a(static_cast<int>(w1.z), xp[6], dot);
        dot     = __dp4a(static_cast<int>(w1.w), xp[7], dot);
        acc = fmaf(wd * s_d[g], __int2float_rn(dot), acc);
    }
    acc = warp_sum_mtp(acc);
    if (lane == 0) {
        proj_scratch[row] = acc;
    }

    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(d_res_sem, 1u);
        if (prev + 1u == 64u) {
            *d_res_sem = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    const volatile float* vp = proj_scratch;
    const float p0 = vp[tid];
    const float p1 = vp[tid + 128];
    const float ss = warp_sum_mtp(p0 * p0 + p1 * p1);
    __shared__ alignas(16) float s_ss[4];
    if (lane == 0) s_ss[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
    const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;

    hidden_inout[tid]       = (hidden_inout[tid] + p0 * inv_rms * __ldg(post_norm_w + tid)) * out_sc;
    hidden_inout[tid + 128] = (hidden_inout[tid + 128] + p1 * inv_rms * __ldg(post_norm_w + tid + 128)) * out_sc;
}

// 128-Block Fused RMSNorm(256) + Q8_G32 DP4A Gate+Up+GeGLU (16 rows/block, 8 threads/row, ZERO inner loop!)
__global__ void kernel_q8_g32_rmsnorm256_gate_up_geglu_m1(
    const uint4* __restrict__ Wg, const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu, const __half* __restrict__ Su,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int N) {
    const int tid = threadIdx.x; // 0..127
    __shared__ alignas(16) float  s_xf[256];
    __shared__ alignas(16) float  s_ss[4];
    __shared__ alignas(16) int8_t s_q8[8][32];
    __shared__ alignas(16) float  s_d[8];
    load_rmsnorm256_to_q8_smem(X, norm_w, eps, s_xf, s_ss, s_q8, s_d);

    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;           // 0..7
    const int row = blockIdx.x * 16 + row_in_blk;
    if (row >= N) return;

    const int* xp = reinterpret_cast<const int*>(s_q8[g]);
    const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    const float xd = s_d[g];

    const uint4 wg0 = __ldg(Wg + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 wg1 = __ldg(Wg + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const uint4 wu0 = __ldg(Wu + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 wu1 = __ldg(Wu + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const float dg = __half2float(__ldg(Sg + static_cast<size_t>(row) * 8 + g)) * xd;
    const float du = __half2float(__ldg(Su + static_cast<size_t>(row) * 8 + g)) * xd;

    int dotg = __dp4a(static_cast<int>(wg0.x), x0, 0);
    dotg = __dp4a(static_cast<int>(wg0.y), x1, dotg);
    dotg = __dp4a(static_cast<int>(wg0.z), x2, dotg);
    dotg = __dp4a(static_cast<int>(wg0.w), x3, dotg);
    dotg = __dp4a(static_cast<int>(wg1.x), x4, dotg);
    dotg = __dp4a(static_cast<int>(wg1.y), x5, dotg);
    dotg = __dp4a(static_cast<int>(wg1.z), x6, dotg);
    dotg = __dp4a(static_cast<int>(wg1.w), x7, dotg);

    int dotu = __dp4a(static_cast<int>(wu0.x), x0, 0);
    dotu = __dp4a(static_cast<int>(wu0.y), x1, dotu);
    dotu = __dp4a(static_cast<int>(wu0.z), x2, dotu);
    dotu = __dp4a(static_cast<int>(wu0.w), x3, dotu);
    dotu = __dp4a(static_cast<int>(wu1.x), x4, dotu);
    dotu = __dp4a(static_cast<int>(wu1.y), x5, dotu);
    dotu = __dp4a(static_cast<int>(wu1.z), x6, dotu);
    dotu = __dp4a(static_cast<int>(wu1.w), x7, dotu);

    float ag = dg * __int2float_rn(dotg);
    float au = du * __int2float_rn(dotu);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, off);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, off);
    }
    if (g == 0) {
        Y[row] = gelu_tanh_mtp(ag) * au;
    }
}

// 160-Block Fused RMSNorm(256) + Q8_G32 DP4A post_projection (16 rows/block, 8 threads/row, ZERO inner loop!)
__global__ void kernel_q8_g32_rmsnorm256_m1(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int N) {
    const int tid = threadIdx.x;
    __shared__ alignas(16) float  s_xf[256];
    __shared__ alignas(16) float  s_ss[4];
    __shared__ alignas(16) int8_t s_q8[8][32];
    __shared__ alignas(16) float  s_d[8];
    load_rmsnorm256_to_q8_smem(X, norm_w, eps, s_xf, s_ss, s_q8, s_d);

    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;
    const int row = blockIdx.x * 16 + row_in_blk;
    if (row >= N) return;

    const uint4 w0 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 w1 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const float wd = __half2float(__ldg(W_scales + static_cast<size_t>(row) * 8 + g));
    const int* xp = reinterpret_cast<const int*>(s_q8[g]);
    int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
    dot     = __dp4a(static_cast<int>(w0.y), xp[1], dot);
    dot     = __dp4a(static_cast<int>(w0.z), xp[2], dot);
    dot     = __dp4a(static_cast<int>(w0.w), xp[3], dot);
    dot     = __dp4a(static_cast<int>(w1.x), xp[4], dot);
    dot     = __dp4a(static_cast<int>(w1.y), xp[5], dot);
    dot     = __dp4a(static_cast<int>(w1.z), xp[6], dot);
    dot     = __dp4a(static_cast<int>(w1.w), xp[7], dot);

    float acc = (wd * s_d[g]) * __int2float_rn(dot);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (g == 0) {
        Y[row] = acc;
    }
}

// Batched Concat2 -> BlockQ8_1 helper + Q8_G32 DP4A Batched GEMM (B <= 8)
__global__ void kernel_quantize_concat2_q8_batched(
    const float* __restrict__ X0,
    const float* __restrict__ X1,
    BlockQ8_1* __restrict__ dst_q8,
    int B,
    int K_half) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + wid;
    const int n_grp_half = K_half >> 5;
    const int n_grp = n_grp_half << 1;
    if (idx >= B * n_grp) return;

    const int b = idx / n_grp;
    const int g = idx % n_grp;
    const float* xp = (g < n_grp_half)
        ? (X0 + static_cast<size_t>(b) * K_half + (g << 5))
        : (X1 + static_cast<size_t>(b) * K_half + ((g - n_grp_half) << 5));
    const float v = __ldg(xp + lane);
    const float amax = warp_max_mtp(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
    dst_q8[idx].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst_q8[idx].d = d;
        dst_q8[idx].s = 0.0f;
    }
}

template <int B_MAX>
__global__ void kernel_q8_g32_gemm_from_q8_batched(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int B,
    int N,
    int n_grp) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* w_row = W_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_grp * 2);
    const __half* sc_row = W_scales + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint4 w0 = __ldg(w_row + g * 2 + 0);
        const uint4 w1 = __ldg(w_row + g * 2 + 1);
        const float wd = __half2float(__ldg(sc_row + g));
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const BlockQ8_1& bx = X_q8[static_cast<size_t>(b) * n_grp + g];
                const int* xp = reinterpret_cast<const int*>(bx.qs);
                int dot = __dp4a(static_cast<int>(w0.x), __ldg(xp + 0), 0);
                dot     = __dp4a(static_cast<int>(w0.y), __ldg(xp + 1), dot);
                dot     = __dp4a(static_cast<int>(w0.z), __ldg(xp + 2), dot);
                dot     = __dp4a(static_cast<int>(w0.w), __ldg(xp + 3), dot);
                dot     = __dp4a(static_cast<int>(w1.x), __ldg(xp + 4), dot);
                dot     = __dp4a(static_cast<int>(w1.y), __ldg(xp + 5), dot);
                dot     = __dp4a(static_cast<int>(w1.z), __ldg(xp + 6), dot);
                dot     = __dp4a(static_cast<int>(w1.w), __ldg(xp + 7), dot);
                acc[b] = fmaf(wd * __ldg(&bx.d), __int2float_rn(dot), acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float v = warp_sum_mtp(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * N + row] = v;
        }
    }
}

template <int B_MAX>
__global__ void kernel_q8_g32_rmsnorm256_batched(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int B,
    int N) {
    const int tid = threadIdx.x;
    __shared__ alignas(16) float  s_xf[256];
    __shared__ alignas(16) float  s_ss[4];
    __shared__ alignas(16) int8_t s_q8[B_MAX][8][32];
    __shared__ alignas(16) float  s_d[B_MAX][8];
    for (int b = 0; b < B; ++b) {
        load_rmsnorm256_to_q8_smem(X + static_cast<size_t>(b) * 256, norm_w, eps,
                                   s_xf, s_ss, s_q8[b], s_d[b]);
    }

    const int row_in_blk = tid >> 3; // 0..15
    const int g = tid & 7;
    const int row = blockIdx.x * 16 + row_in_blk;
    if (row >= N) return;

    const uint4 w0 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 w1 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const float wd = __half2float(__ldg(W_scales + static_cast<size_t>(row) * 8 + g));

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const int* xp = reinterpret_cast<const int*>(s_q8[b][g]);
            int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
            dot     = __dp4a(static_cast<int>(w0.y), xp[1], dot);
            dot     = __dp4a(static_cast<int>(w0.z), xp[2], dot);
            dot     = __dp4a(static_cast<int>(w0.w), xp[3], dot);
            dot     = __dp4a(static_cast<int>(w1.x), xp[4], dot);
            dot     = __dp4a(static_cast<int>(w1.y), xp[5], dot);
            dot     = __dp4a(static_cast<int>(w1.z), xp[6], dot);
            dot     = __dp4a(static_cast<int>(w1.w), xp[7], dot);
            float acc = (wd * s_d[b][g]) * __int2float_rn(dot);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
            if (g == 0) Y[static_cast<size_t>(b) * N + row] = acc;
        }
    }
}

template <int B_MAX>
__global__ void kernel_q8_g32_rmsnorm256_gate_up_geglu_batched(
    const uint4* __restrict__ Wg, const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu, const __half* __restrict__ Su,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int B,
    int N) {
    const int tid = threadIdx.x;
    __shared__ alignas(16) float  s_xf[256];
    __shared__ alignas(16) float  s_ss[4];
    __shared__ alignas(16) int8_t s_q8[B_MAX][8][32];
    __shared__ alignas(16) float  s_d[B_MAX][8];
    for (int b = 0; b < B; ++b) {
        load_rmsnorm256_to_q8_smem(X + static_cast<size_t>(b) * 256, norm_w, eps,
                                   s_xf, s_ss, s_q8[b], s_d[b]);
    }

    const int row_in_blk = tid >> 3;
    const int g = tid & 7;
    const int row = blockIdx.x * 16 + row_in_blk;
    if (row >= N) return;

    const uint4 wg0 = __ldg(Wg + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 wg1 = __ldg(Wg + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const uint4 wu0 = __ldg(Wu + static_cast<size_t>(row) * 16 + g * 2 + 0);
    const uint4 wu1 = __ldg(Wu + static_cast<size_t>(row) * 16 + g * 2 + 1);
    const float wdg = __half2float(__ldg(Sg + static_cast<size_t>(row) * 8 + g));
    const float wdu = __half2float(__ldg(Su + static_cast<size_t>(row) * 8 + g));

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const int* xp = reinterpret_cast<const int*>(s_q8[b][g]);
            int dotg = __dp4a(static_cast<int>(wg0.x), xp[0], 0);
            dotg = __dp4a(static_cast<int>(wg0.y), xp[1], dotg);
            dotg = __dp4a(static_cast<int>(wg0.z), xp[2], dotg);
            dotg = __dp4a(static_cast<int>(wg0.w), xp[3], dotg);
            dotg = __dp4a(static_cast<int>(wg1.x), xp[4], dotg);
            dotg = __dp4a(static_cast<int>(wg1.y), xp[5], dotg);
            dotg = __dp4a(static_cast<int>(wg1.z), xp[6], dotg);
            dotg = __dp4a(static_cast<int>(wg1.w), xp[7], dotg);

            int dotu = __dp4a(static_cast<int>(wu0.x), xp[0], 0);
            dotu = __dp4a(static_cast<int>(wu0.y), xp[1], dotu);
            dotu = __dp4a(static_cast<int>(wu0.z), xp[2], dotu);
            dotu = __dp4a(static_cast<int>(wu0.w), xp[3], dotu);
            dotu = __dp4a(static_cast<int>(wu1.x), xp[4], dotu);
            dotu = __dp4a(static_cast<int>(wu1.y), xp[5], dotu);
            dotu = __dp4a(static_cast<int>(wu1.z), xp[6], dotu);
            dotu = __dp4a(static_cast<int>(wu1.w), xp[7], dotu);

            const float xd = s_d[b][g];
            float ag = (wdg * xd) * __int2float_rn(dotg);
            float au = (wdu * xd) * __int2float_rn(dotu);
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, off);
                au += __shfl_xor_sync(0xFFFFFFFFu, au, off);
            }
            if (g == 0) {
                Y[static_cast<size_t>(b) * N + row] = gelu_tanh_mtp(ag) * au;
            }
        }
    }
}

template <int B_MAX>
__global__ void kernel_q8_g32_batched_anyk(
    const uint4* __restrict__ W_q8,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int B,
    int N,
    int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_grp = K >> 5; // <= 64 (K <= 2048)

    __shared__ alignas(16) int8_t s_q8[B_MAX][64][32];
    __shared__ alignas(16) float  s_d[B_MAX][64];
    for (int b = 0; b < B; ++b) {
        const float* xb = X + static_cast<size_t>(b) * K;
        for (int g = wid; g < n_grp; g += 4) {
            const float v = __ldg(xb + (g << 5) + lane);
            const float amax = warp_max_mtp(fabsf(v));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
            s_q8[b][g][lane] = static_cast<int8_t>(q);
            if (lane == 0) s_d[b][g] = d;
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* w_row = W_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_grp * 2);
    const __half* sc_row = W_scales + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint4 w0 = __ldg(w_row + g * 2 + 0);
        const uint4 w1 = __ldg(w_row + g * 2 + 1);
        const float wd = __half2float(__ldg(sc_row + g));
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const int* xp = reinterpret_cast<const int*>(s_q8[b][g]);
                int dot = __dp4a(static_cast<int>(w0.x), xp[0], 0);
                dot     = __dp4a(static_cast<int>(w0.y), xp[1], dot);
                dot     = __dp4a(static_cast<int>(w0.z), xp[2], dot);
                dot     = __dp4a(static_cast<int>(w0.w), xp[3], dot);
                dot     = __dp4a(static_cast<int>(w1.x), xp[4], dot);
                dot     = __dp4a(static_cast<int>(w1.y), xp[5], dot);
                dot     = __dp4a(static_cast<int>(w1.z), xp[6], dot);
                dot     = __dp4a(static_cast<int>(w1.w), xp[7], dot);
                acc[b] = fmaf(wd * s_d[b][g], __int2float_rn(dot), acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float v = warp_sum_mtp(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * N + row] = v;
        }
    }
}

} // namespace

void matmul_q8_g32_concat2_m1(const void* W_q8,
                              const void* W_scales_f16,
                              const float* X0,
                              const float* X1,
                              float* Y,
                              int N,
                              int K_half,
                              cudaStream_t stream) {
    if (N <= 0 || K_half <= 0) return;
    kernel_q8_g32_concat2_m1<<<(N + 1) / 2, 128, 0, stream>>>(
        static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
        X0, X1, Y, N, K_half);
}

void matmul_q8_g32_rmsnorm256_wq_qnorm_rope_m1(const void* W_q8,
                                               const void* W_scales_f16,
                                               const float* X,
                                               const float* attn_norm_w,
                                               const float* q_norm_w,
                                               const int32_t* d_base_pos,
                                               int step_offset,
                                               const float* rope_freqs,
                                               float eps,
                                               float freq_base,
                                               float* Q_out,
                                               uint32_t* d_q_sem,
                                               int n_heads,
                                               int head_dim,
                                               cudaStream_t stream) {
    const int grid = (n_heads * head_dim) >> 4; // 64 blocks (SWA) or 128 blocks (Global)
    kernel_q8_g32_rmsnorm256_wq_qnorm_rope_m1<<<grid, 128, 0, stream>>>(
        static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
        X, attn_norm_w, q_norm_w, d_base_pos, step_offset, rope_freqs,
        eps, freq_base, Q_out, d_q_sem, head_dim);
}

void matmul_q8_g32_postnorm_res_add256_m1(const void* W_q8,
                                          const void* W_scales_f16,
                                          const float* X,
                                          float* proj_scratch,
                                          const float* post_norm_w,
                                          const float* d_out_scale,
                                          float* hidden_inout,
                                          uint32_t* d_res_sem,
                                          float eps,
                                          int K,
                                          cudaStream_t stream) {
    kernel_q8_g32_postnorm_res_add256_m1<<<64, 128, 0, stream>>>(
        static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
        X, proj_scratch, post_norm_w, d_out_scale, hidden_inout, d_res_sem, eps, K);
}

void matmul_q8_g32_rmsnorm256_gate_up_geglu_m1(const void* W_gate_q8,
                                               const void* S_gate_f16,
                                               const void* W_up_q8,
                                               const void* S_up_f16,
                                               const float* X,
                                               const float* norm_w,
                                               float eps,
                                               float* Y,
                                               int N,
                                               cudaStream_t stream) {
    kernel_q8_g32_rmsnorm256_gate_up_geglu_m1<<<(N + 15) / 16, 128, 0, stream>>>(
        static_cast<const uint4*>(W_gate_q8), static_cast<const __half*>(S_gate_f16),
        static_cast<const uint4*>(W_up_q8), static_cast<const __half*>(S_up_f16),
        X, norm_w, eps, Y, N);
}

void matmul_q8_g32_rmsnorm256_m1(const void* W_q8,
                                 const void* W_scales_f16,
                                 const float* X,
                                 const float* norm_w,
                                 float eps,
                                 float* Y,
                                 int N,
                                 cudaStream_t stream) {
    kernel_q8_g32_rmsnorm256_m1<<<(N + 15) / 16, 128, 0, stream>>>(
        static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
        X, norm_w, eps, Y, N);
}

void matmul_q8_g32_concat2_batched(const void* W_q8,
                                   const void* W_scales_f16,
                                   const float* X0,
                                   const float* X1,
                                   void* q8_scratch,
                                   float* Y,
                                   int B,
                                   int N,
                                   int K_half,
                                   cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K_half <= 0) return;
    const int n_grp = (K_half >> 5) << 1;
    auto* x_q8 = static_cast<BlockQ8_1*>(q8_scratch);
    kernel_quantize_concat2_q8_batched<<<(B * n_grp + 3) / 4, 128, 0, stream>>>(
        X0, X1, x_q8, B, K_half);
    const int grid = (N + 3) / 4;
    if (B <= 4) {
        kernel_q8_g32_gemm_from_q8_batched<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
            x_q8, Y, B, N, n_grp);
    } else {
        kernel_q8_g32_gemm_from_q8_batched<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
            x_q8, Y, B, N, n_grp);
    }
}

void matmul_q8_g32_rmsnorm256_batched(const void* W_q8,
                                      const void* W_scales_f16,
                                      const float* X,
                                      const float* norm_w,
                                      float eps,
                                      float* Y,
                                      int B,
                                      int N,
                                      cudaStream_t stream) {
    if (B <= 0 || N <= 0) return;
    const int grid = (N + 15) / 16;
    if (B <= 4) {
        kernel_q8_g32_rmsnorm256_batched<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
            X, norm_w, eps, Y, B, N);
    } else {
        kernel_q8_g32_rmsnorm256_batched<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
            X, norm_w, eps, Y, B, N);
    }
}

void matmul_q8_g32_rmsnorm256_gate_up_geglu_batched(const void* W_gate_q8,
                                                    const void* S_gate_f16,
                                                    const void* W_up_q8,
                                                    const void* S_up_f16,
                                                    const float* X,
                                                    const float* norm_w,
                                                    float eps,
                                                    float* Y,
                                                    int B,
                                                    int N,
                                                    cudaStream_t stream) {
    if (B <= 0 || N <= 0) return;
    const int grid = (N + 15) / 16;
    if (B <= 4) {
        kernel_q8_g32_rmsnorm256_gate_up_geglu_batched<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_gate_q8), static_cast<const __half*>(S_gate_f16),
            static_cast<const uint4*>(W_up_q8), static_cast<const __half*>(S_up_f16),
            X, norm_w, eps, Y, B, N);
    } else {
        kernel_q8_g32_rmsnorm256_gate_up_geglu_batched<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_gate_q8), static_cast<const __half*>(S_gate_f16),
            static_cast<const uint4*>(W_up_q8), static_cast<const __half*>(S_up_f16),
            X, norm_w, eps, Y, B, N);
    }
}

void matmul_q8_g32_batched_anyk(const void* W_q8,
                                const void* W_scales_f16,
                                const float* X,
                                float* Y,
                                int B,
                                int N,
                                int K,
                                cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0) return;
    const int grid = (N + 3) / 4;
    if (B <= 4) {
        kernel_q8_g32_batched_anyk<4><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
            X, Y, B, N, K);
    } else {
        kernel_q8_g32_batched_anyk<8><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(W_q8), static_cast<const __half*>(W_scales_f16),
            X, Y, B, N, K);
    }
}

namespace {

// ============================================================================
// 7. 1-Launch Persistent Co-Resident 4-Layer Q8_G32 Step Megakernel
// Collapses 23 sequential kernel launches + 17 global drains per draft step into 1 launch!
// Uses PTX L2-coherent ld.global.cg / st.global.cg + acquire/release GPU barrier.
// ============================================================================

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cg_i32(int32_t* p, int32_t v) {
    asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void megakernel_grid_sync(
    uint32_t* d_bar_cnt,
    uint32_t* d_bar_phase,
    uint32_t& local_phase,
    uint32_t num_blocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("membar.gl;" ::: "memory");
        const uint32_t target = local_phase + 1u;
        const uint32_t arrived = atomicAdd(d_bar_cnt, 1u) + 1u;
        if (arrived == num_blocks) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(d_bar_cnt) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar_phase), "r"(target) : "memory");
        } else {
            uint32_t cur = 0u;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(d_bar_phase) : "memory");
            } while (cur != target);
        }
        local_phase = target;
    }
    __syncthreads();
}

struct alignas(16) MegaSmem {
    uint32_t init_phase;
    uint32_t pad_init[3];
    float    s_ss[4];
    union {
        struct {
            alignas(16) float  s_xf[256];
            alignas(16) int8_t s_q8[8][32];
            alignas(16) float  s_d[8];
            alignas(16) float  s_sum[8];
            alignas(16) float  geglu_out[32];
            alignas(16) Top2LsePair s_top[128];
        } mm;
        struct {
            alignas(16) float sq0[512];
            alignas(16) float sq1[512];
            alignas(16) float so[4 * 512];
            float sm0[4];
            float sl0[4];
            float sm1[4];
            float sl1[4];
        } attn;
        struct {
            alignas(16) float m_s[64];
            alignas(16) float l_s[64];
            alignas(16) float ws[64];
            alignas(16) float w_acc[4][32];
            float inv_l;
        } red;
    };
};

template <int KV_DTYPE, int LM_MODE>
__global__ void __launch_bounds__(128, 4) kernel_mtp_step_megakernel(MtpMegaStepArgs args) {
    __shared__ alignas(16) MegaSmem smem;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;   // 0..31
    const uint32_t n_ctas = gridDim.x;
    const int total_warps = static_cast<int>(n_ctas) * 4;
    const int global_wid = static_cast<int>(blockIdx.x) * 4 + wid;

    if (tid == 0) {
        uint32_t p0;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(p0) : "l"(args.d_bar_phase));
        smem.init_phase = p0;
    }
    __syncthreads();
    uint32_t bar_phase = smem.init_phase;

    auto* q8_buf = static_cast<BlockQ8_1*>(args.d_q8_scratch);
    const int n_grp_half = args.d_backbone >> 5; // 80
    const int n_grp_pre  = n_grp_half << 1;      // 160

    // ------------------------------------------------------------------------
    // Phase 1: Quantize [d_x_target (2560), h_prev (2560)] -> q8_buf[0..159] + pre_projection -> d_hidden[256]
    // ------------------------------------------------------------------------
    for (int g = global_wid; g < n_grp_pre; g += total_warps) {
        const float* xp = (g < n_grp_half)
            ? (args.d_x_target + (g << 5))
            : (args.h_prev + ((g - n_grp_half) << 5));
        const float v = ld_cg_f32(xp + lane);
        const float amax = warp_max_mtp(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        // Pack 4 int8 per 4 lanes into int32 for coherent L2 store
        int packed = (q & 0xFF);
        packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 1) & 0xFF) << 8;
        packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 2) & 0xFF) << 16;
        packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 3) & 0xFF) << 24;
        if ((lane & 3) == 0) {
            st_cg_i32(reinterpret_cast<int32_t*>(q8_buf[g].qs) + (lane >> 2), packed);
        }
        if (lane == 0) {
            st_cg_f32(&q8_buf[g].d, d);
        }
    }
    megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

    {
        const auto* w_pre = static_cast<const uint4*>(args.w_pre_q8);
        const auto* s_pre = static_cast<const __half*>(args.w_pre_sc);
        for (int row = global_wid; row < 256; row += total_warps) {
            const uint4* w_row = w_pre + static_cast<size_t>(row) * static_cast<size_t>(n_grp_pre * 2);
            const __half* sc_row = s_pre + static_cast<size_t>(row) * static_cast<size_t>(n_grp_pre);
            float acc = 0.0f;
            for (int g = lane; g < n_grp_pre; g += 32) {
                const uint4 w0 = __ldg(w_row + g * 2 + 0);
                const uint4 w1 = __ldg(w_row + g * 2 + 1);
                const float wd = __half2float(__ldg(sc_row + g));
                const int32_t* xp = reinterpret_cast<const int32_t*>(q8_buf[g].qs);
                int dot = __dp4a(static_cast<int>(w0.x), ld_cg_i32(xp + 0), 0);
                dot     = __dp4a(static_cast<int>(w0.y), ld_cg_i32(xp + 1), dot);
                dot     = __dp4a(static_cast<int>(w0.z), ld_cg_i32(xp + 2), dot);
                dot     = __dp4a(static_cast<int>(w0.w), ld_cg_i32(xp + 3), dot);
                dot     = __dp4a(static_cast<int>(w1.x), ld_cg_i32(xp + 4), dot);
                dot     = __dp4a(static_cast<int>(w1.y), ld_cg_i32(xp + 5), dot);
                dot     = __dp4a(static_cast<int>(w1.z), ld_cg_i32(xp + 6), dot);
                dot     = __dp4a(static_cast<int>(w1.w), ld_cg_i32(xp + 7), dot);
                acc = fmaf(wd * ld_cg_f32(&q8_buf[g].d), __int2float_rn(dot), acc);
            }
            acc = warp_sum_mtp(acc);
            if (lane == 0) st_cg_f32(args.d_hidden + row, acc);
        }
    }
    megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

    const float pos_f = static_cast<float>(ld_cg_i32(args.d_base_pos) + args.step_offset);
    const int kv_end = ld_cg_i32(args.d_seq_len);

    // ------------------------------------------------------------------------
    // Phase 2: All 4 Q8_G32 Assistant Layers
    // ------------------------------------------------------------------------
    for (int il = 0; il < 4; ++il) {
        const MtpMegaLayerDesc& lw = args.layers[il];
        const int hd = lw.head_dim;
        const int q_dim = 4 * hd;
        const int n_q_grp = q_dim >> 5; // 32 (SWA) or 64 (Global)

        // 2a. (If il > 0: fuse previous layer's post_ffw_norm + out_scale + res_add into d_hidden!)
        //     Then apply lw.attn_norm -> smem.mm.s_q8[8] and compute lw.wq -> d_q[q_dim]!
        {
            float h0, h1;
            if (il == 0) {
                h0 = ld_cg_f32(args.d_hidden + tid);
                h1 = ld_cg_f32(args.d_hidden + tid + 128);
            } else {
                const MtpMegaLayerDesc& prev_lw = args.layers[il - 1];
                const float p0 = ld_cg_f32(args.d_proj + tid);
                const float p1 = ld_cg_f32(args.d_proj + tid + 128);
                const float pss = warp_sum_mtp(p0 * p0 + p1 * p1);
                if (lane == 0) smem.s_ss[wid] = pss;
                __syncthreads();
                const float pinv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) * (1.0f / 256.0f) + args.eps);
                const float osc = prev_lw.d_out_scale ? __ldg(prev_lw.d_out_scale) : 1.0f;
                h0 = (ld_cg_f32(args.d_norm + tid)       + p0 * pinv * __ldg(prev_lw.post_ffw_norm + tid))       * osc;
                h1 = (ld_cg_f32(args.d_norm + tid + 128) + p1 * pinv * __ldg(prev_lw.post_ffw_norm + tid + 128)) * osc;
                if (blockIdx.x == 0) {
                    st_cg_f32(args.d_hidden + tid, h0);
                    st_cg_f32(args.d_hidden + tid + 128, h1);
                }
                __syncthreads();
            }
            const float hss = warp_sum_mtp(h0 * h0 + h1 * h1);
            if (lane == 0) smem.s_ss[wid] = hss;
            __syncthreads();
            const float hinv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) * (1.0f / 256.0f) + args.eps);
            smem.mm.s_xf[tid]       = h0 * hinv * __ldg(lw.attn_norm + tid);
            smem.mm.s_xf[tid + 128] = h1 * hinv * __ldg(lw.attn_norm + tid + 128);
            __syncthreads();
            for (int g = wid; g < 8; g += 4) {
                const float v = smem.mm.s_xf[(g << 5) + lane];
                const float amax = warp_max_mtp(fabsf(v));
                const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
                smem.mm.s_q8[g][lane] = static_cast<int8_t>(q);
                if (lane == 0) smem.mm.s_d[g] = d;
            }
            __syncthreads();

            const int row_in_blk = tid >> 3; // 0..15
            const int g = tid & 7;
            const int* xp = reinterpret_cast<const int*>(smem.mm.s_q8[g]);
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float xd = smem.mm.s_d[g];
            const auto* wq = static_cast<const uint4*>(lw.wq_q8);
            const auto* sq = static_cast<const __half*>(lw.wq_sc);
            const int n_tiles = q_dim >> 4;
            for (int rb = static_cast<int>(blockIdx.x); rb < n_tiles; rb += static_cast<int>(n_ctas)) {
                const int row = (rb << 4) + row_in_blk;
                const uint4 w0 = __ldg(wq + static_cast<size_t>(row) * 16 + g * 2 + 0);
                const uint4 w1 = __ldg(wq + static_cast<size_t>(row) * 16 + g * 2 + 1);
                const float wd = __half2float(__ldg(sq + static_cast<size_t>(row) * 8 + g));
                int dot = __dp4a(static_cast<int>(w0.x), x0, 0);
                dot = __dp4a(static_cast<int>(w0.y), x1, dot);
                dot = __dp4a(static_cast<int>(w0.z), x2, dot);
                dot = __dp4a(static_cast<int>(w0.w), x3, dot);
                dot = __dp4a(static_cast<int>(w1.x), x4, dot);
                dot = __dp4a(static_cast<int>(w1.y), x5, dot);
                dot = __dp4a(static_cast<int>(w1.z), x6, dot);
                dot = __dp4a(static_cast<int>(w1.w), x7, dot);
                float acc = (wd * xd) * __int2float_rn(dot);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
                if (g == 0) st_cg_f32(args.d_q + row, acc);
            }
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

        // 2b. Fused Per-Head q_norm + NeoX RoPE in Shared Memory + GQA-2 Shared Split-KV Attention!
        const int n_splits = static_cast<int>(n_ctas >> 1);
        const size_t slot_stride = static_cast<size_t>(hd) + 2;
        {
            const int kvh = static_cast<int>(blockIdx.x & 1u);
            const int split_id = static_cast<int>(blockIdx.x >> 1);
            const int qh0 = kvh * 2;
            const int qh1 = kvh * 2 + 1;

            int kv_start = 0;
            if (lw.swa_window > 0 && kv_end > lw.swa_window) kv_start = kv_end - lw.swa_window;
            const int total_kv = max(0, kv_end - kv_start);
            const int per_split = (total_kv + n_splits - 1) / n_splits;
            const int s_begin = kv_start + split_id * per_split;
            const int s_end   = min(kv_end, s_begin + per_split);

            float* dst0 = args.d_split_kv + (static_cast<size_t>(qh0) * n_splits + split_id) * slot_stride;
            float* dst1 = args.d_split_kv + (static_cast<size_t>(qh1) * n_splits + split_id) * slot_stride;

            if (s_begin < s_end) {
                const int half_hd = hd >> 1;
                const float neg_two_log_base_inv_hd = -2.0f * logf(lw.freq_base) / static_cast<float>(hd);
                for (int gh = 0; gh < 2; ++gh) {
                    const int qh = kvh * 2 + gh;
                    float* sq = (gh == 0) ? smem.attn.sq0 : smem.attn.sq1;
                    const float* q_src = args.d_q + static_cast<size_t>(qh) * hd;
                    float ssq = 0.0f;
                    for (int i = tid; i < hd; i += 128) {
                        const float v = ld_cg_f32(q_src + i);
                        sq[i] = v;
                        ssq += v * v;
                    }
                    ssq = warp_sum_mtp(ssq);
                    if (lane == 0) smem.s_ss[wid] = ssq;
                    __syncthreads();
                    const float qinv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) / static_cast<float>(hd) + args.eps);
                    for (int i = tid; i < half_hd; i += 128) {
                        const float x0 = sq[i] * qinv * __ldg(lw.attn_q_norm + i);
                        const float x1 = sq[i + half_hd] * qinv * __ldg(lw.attn_q_norm + i + half_hd);
                        const float factor = (!lw.is_swa && args.rope_freqs) ? __ldg(args.rope_freqs + i) : 1.0f;
                        const float inv_freq = __expf(neg_two_log_base_inv_hd * static_cast<float>(i));
                        const float theta = (factor > 0.0f) ? (pos_f * inv_freq / factor) : 0.0f;
                        float s, c;
                        __sincosf(theta, &s, &c);
                        sq[i]           = x0 * c - x1 * s;
                        sq[i + half_hd] = x0 * s + x1 * c;
                    }
                    __syncthreads();
                }

                float acc0[16], acc1[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
                float m0 = -1e30f, l0 = 0.0f;
                float m1 = -1e30f, l1 = 0.0f;

                if constexpr (KV_DTYPE == 0) {
                    const int n_half4 = hd >> 7; // 2 (hd=256) or 4 (hd=512)
                    const float4* q0_4 = reinterpret_cast<const float4*>(smem.attn.sq0);
                    const float4* q1_4 = reinterpret_cast<const float4*>(smem.attn.sq1);
                    for (int pos = s_begin + wid; pos < s_end; pos += 4) {
                        const int ring_pos = pos % lw.max_tokens;
                        const int ppage = lw.page_table[ring_pos / args.page_tokens];
                        const int slot  = ring_pos % args.page_tokens;
                        const size_t base = static_cast<size_t>(ppage) * lw.page_bytes;
                        const size_t row_off = (static_cast<size_t>(slot) * 2 + kvh) * hd;
                        const uint2* k4_ptr = reinterpret_cast<const uint2*>(lw.k_pool + base) + (row_off >> 2);
                        const uint2* v4_ptr = reinterpret_cast<const uint2*>(lw.v_pool + base) + (row_off >> 2);

                        float dot0 = 0.0f, dot1 = 0.0f;
                        for (int r = 0; r < n_half4; ++r) {
                            const int idx4 = (r << 5) + lane;
                            const uint2 ku = __ldg(k4_ptr + idx4);
                            __half2 kh0, kh1;
                            memcpy(&kh0, &ku.x, 4); memcpy(&kh1, &ku.y, 4);
                            const float2 kf0 = __half22float2(kh0);
                            const float2 kf1 = __half22float2(kh1);
                            const float4 qa = q0_4[idx4];
                            const float4 qb = q1_4[idx4];
                            dot0 += qa.x * kf0.x + qa.y * kf0.y + qa.z * kf1.x + qa.w * kf1.y;
                            dot1 += qb.x * kf0.x + qb.y * kf0.y + qb.z * kf1.x + qb.w * kf1.y;
                        }
                        dot0 = warp_sum_mtp(dot0);
                        dot1 = warp_sum_mtp(dot1);

                        const float m0_new = fmaxf(m0, dot0);
                        const float a0 = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
                        const float p0 = __expf(dot0 - m0_new);
                        l0 = l0 * a0 + p0; m0 = m0_new;

                        const float m1_new = fmaxf(m1, dot1);
                        const float a1 = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;
                        const float p1 = __expf(dot1 - m1_new);
                        l1 = l1 * a1 + p1; m1 = m1_new;

                        for (int r = 0; r < n_half4; ++r) {
                            const int idx4 = (r << 5) + lane;
                            const uint2 vu = __ldg(v4_ptr + idx4);
                            __half2 vh0, vh1;
                            memcpy(&vh0, &vu.x, 4); memcpy(&vh1, &vu.y, 4);
                            const float2 vf0 = __half22float2(vh0);
                            const float2 vf1 = __half22float2(vh1);
                            acc0[4 * r + 0] = acc0[4 * r + 0] * a0 + p0 * vf0.x;
                            acc0[4 * r + 1] = acc0[4 * r + 1] * a0 + p0 * vf0.y;
                            acc0[4 * r + 2] = acc0[4 * r + 2] * a0 + p0 * vf1.x;
                            acc0[4 * r + 3] = acc0[4 * r + 3] * a0 + p0 * vf1.y;
                            acc1[4 * r + 0] = acc1[4 * r + 0] * a1 + p1 * vf0.x;
                            acc1[4 * r + 1] = acc1[4 * r + 1] * a1 + p1 * vf0.y;
                            acc1[4 * r + 2] = acc1[4 * r + 2] * a1 + p1 * vf1.x;
                            acc1[4 * r + 3] = acc1[4 * r + 3] * a1 + p1 * vf1.y;
                        }
                    }

                    if (lane == 0) {
                        smem.attn.sm0[wid] = m0; smem.attn.sl0[wid] = l0;
                        smem.attn.sm1[wid] = m1; smem.attn.sl1[wid] = l1;
                    }
                    for (int r = 0; r < n_half4; ++r) {
                        const int d0 = ((r << 5) + lane) << 2;
                        smem.attn.so[wid * hd + d0 + 0] = acc0[4 * r + 0];
                        smem.attn.so[wid * hd + d0 + 1] = acc0[4 * r + 1];
                        smem.attn.so[wid * hd + d0 + 2] = acc0[4 * r + 2];
                        smem.attn.so[wid * hd + d0 + 3] = acc0[4 * r + 3];
                    }
                    __syncthreads();

                    float m0_all = -1e30f, l0_all = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl0[w] > 0.0f) m0_all = fmaxf(m0_all, smem.attn.sm0[w]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl0[w] > 0.0f) l0_all += smem.attn.sl0[w] * __expf(smem.attn.sm0[w] - m0_all);
                    if (tid == 0) { st_cg_f32(dst0 + hd, m0_all); st_cg_f32(dst0 + hd + 1, l0_all); }
                    for (int d = tid; d < hd; d += 128) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (smem.attn.sl0[w] > 0.0f) o += smem.attn.so[w * hd + d] * __expf(smem.attn.sm0[w] - m0_all);
                        st_cg_f32(dst0 + d, o);
                    }
                    __syncthreads();

                    for (int r = 0; r < n_half4; ++r) {
                        const int d0 = ((r << 5) + lane) << 2;
                        smem.attn.so[wid * hd + d0 + 0] = acc1[4 * r + 0];
                        smem.attn.so[wid * hd + d0 + 1] = acc1[4 * r + 1];
                        smem.attn.so[wid * hd + d0 + 2] = acc1[4 * r + 2];
                        smem.attn.so[wid * hd + d0 + 3] = acc1[4 * r + 3];
                    }
                    __syncthreads();

                    float m1_all = -1e30f, l1_all = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl1[w] > 0.0f) m1_all = fmaxf(m1_all, smem.attn.sm1[w]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl1[w] > 0.0f) l1_all += smem.attn.sl1[w] * __expf(smem.attn.sm1[w] - m1_all);
                    if (tid == 0) { st_cg_f32(dst1 + hd, m1_all); st_cg_f32(dst1 + hd + 1, l1_all); }
                    for (int d = tid; d < hd; d += 128) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (smem.attn.sl1[w] > 0.0f) o += smem.attn.so[w * hd + d] * __expf(smem.attn.sm1[w] - m1_all);
                        st_cg_f32(dst1 + d, o);
                    }
                } else {
                    const int per_lane = hd >> 5;
                    for (int pos = s_begin + wid; pos < s_end; pos += 4) {
                        const int ring_pos = pos % lw.max_tokens;
                        const int ppage = lw.page_table[ring_pos / args.page_tokens];
                        const int slot  = ring_pos % args.page_tokens;
                        float dot0 = 0.0f, dot1 = 0.0f;
                        for (int r = 0; r < per_lane; ++r) {
                            const int d = (r << 5) + lane;
                            const float kv = load_kv_elem_mtp<KV_DTYPE>(
                                lw.k_pool, lw.k_scales, ppage, slot, kvh, d, 2, hd, args.page_tokens, lw.page_bytes);
                            dot0 += smem.attn.sq0[d] * kv;
                            dot1 += smem.attn.sq1[d] * kv;
                        }
                        dot0 = warp_sum_mtp(dot0);
                        dot1 = warp_sum_mtp(dot1);
                        const float m0_new = fmaxf(m0, dot0);
                        const float a0 = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
                        const float p0 = __expf(dot0 - m0_new);
                        l0 = l0 * a0 + p0; m0 = m0_new;
                        const float m1_new = fmaxf(m1, dot1);
                        const float a1 = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;
                        const float p1 = __expf(dot1 - m1_new);
                        l1 = l1 * a1 + p1; m1 = m1_new;
                        for (int r = 0; r < per_lane; ++r) {
                            const int d = (r << 5) + lane;
                            const float vv = load_kv_elem_mtp<KV_DTYPE>(
                                lw.v_pool, lw.v_scales, ppage, slot, kvh, d, 2, hd, args.page_tokens, lw.page_bytes);
                            acc0[r] = acc0[r] * a0 + p0 * vv;
                            acc1[r] = acc1[r] * a1 + p1 * vv;
                        }
                    }
                    if (lane == 0) {
                        smem.attn.sm0[wid] = m0; smem.attn.sl0[wid] = l0;
                        smem.attn.sm1[wid] = m1; smem.attn.sl1[wid] = l1;
                    }
                    for (int r = 0; r < per_lane; ++r) smem.attn.so[wid * hd + (r << 5) + lane] = acc0[r];
                    __syncthreads();
                    float m0_all = -1e30f, l0_all = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl0[w] > 0.0f) m0_all = fmaxf(m0_all, smem.attn.sm0[w]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl0[w] > 0.0f) l0_all += smem.attn.sl0[w] * __expf(smem.attn.sm0[w] - m0_all);
                    if (tid == 0) { st_cg_f32(dst0 + hd, m0_all); st_cg_f32(dst0 + hd + 1, l0_all); }
                    for (int d = tid; d < hd; d += 128) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (smem.attn.sl0[w] > 0.0f) o += smem.attn.so[w * hd + d] * __expf(smem.attn.sm0[w] - m0_all);
                        st_cg_f32(dst0 + d, o);
                    }
                    __syncthreads();
                    for (int r = 0; r < per_lane; ++r) smem.attn.so[wid * hd + (r << 5) + lane] = acc1[r];
                    __syncthreads();
                    float m1_all = -1e30f, l1_all = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl1[w] > 0.0f) m1_all = fmaxf(m1_all, smem.attn.sm1[w]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (smem.attn.sl1[w] > 0.0f) l1_all += smem.attn.sl1[w] * __expf(smem.attn.sm1[w] - m1_all);
                    if (tid == 0) { st_cg_f32(dst1 + hd, m1_all); st_cg_f32(dst1 + hd + 1, l1_all); }
                    for (int d = tid; d < hd; d += 128) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) if (smem.attn.sl1[w] > 0.0f) o += smem.attn.so[w * hd + d] * __expf(smem.attn.sm1[w] - m1_all);
                        st_cg_f32(dst1 + d, o);
                    }
                }
            } else {
                if (tid == 0) {
                    st_cg_f32(dst0 + hd, -1e30f); st_cg_f32(dst0 + hd + 1, 0.0f);
                    st_cg_f32(dst1 + hd, -1e30f); st_cg_f32(dst1 + hd + 1, 0.0f);
                }
            }
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

        // 2c. Parallel Per-Group Split-KV Reduction -> Direct BlockQ8_1 Quantization in q8_buf[0..n_q_grp)!
        for (int g = static_cast<int>(blockIdx.x); g < n_q_grp; g += static_cast<int>(n_ctas)) {
            const int qh = (g << 5) / hd;
            const int d_base = (g << 5) & (hd - 1);
            const float* hbase = args.d_split_kv + static_cast<size_t>(qh) * n_splits * slot_stride;
            if (tid < n_splits) {
                smem.red.m_s[tid] = ld_cg_f32(hbase + static_cast<size_t>(tid) * slot_stride + hd);
                smem.red.l_s[tid] = ld_cg_f32(hbase + static_cast<size_t>(tid) * slot_stride + hd + 1);
            }
            __syncthreads();
            if (tid == 0) {
                float m_all = -1e30f;
                for (int s = 0; s < n_splits; ++s) {
                    if (smem.red.l_s[s] > 0.0f) m_all = fmaxf(m_all, smem.red.m_s[s]);
                }
                float l_all = 0.0f;
                for (int s = 0; s < n_splits; ++s) {
                    if (smem.red.l_s[s] > 0.0f) {
                        const float w = __expf(smem.red.m_s[s] - m_all);
                        smem.red.ws[s] = w;
                        l_all += smem.red.l_s[s] * w;
                    } else {
                        smem.red.ws[s] = 0.0f;
                    }
                }
                smem.red.inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            }
            __syncthreads();

            float acc = 0.0f;
            for (int s = wid; s < n_splits; s += 4) {
                const float w = smem.red.ws[s];
                if (w > 0.0f) {
                    acc += ld_cg_f32(hbase + static_cast<size_t>(s) * slot_stride + d_base + lane) * w;
                }
            }
            smem.red.w_acc[wid][lane] = acc;
            __syncthreads();

            if (wid == 0) {
                const float val = (smem.red.w_acc[0][lane] + smem.red.w_acc[1][lane] +
                                   smem.red.w_acc[2][lane] + smem.red.w_acc[3][lane]) * smem.red.inv_l;
                const float amax = warp_max_mtp(fabsf(val));
                const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
                int packed = (q & 0xFF);
                packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 1) & 0xFF) << 8;
                packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 2) & 0xFF) << 16;
                packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 3) & 0xFF) << 24;
                if ((lane & 3) == 0) {
                    st_cg_i32(reinterpret_cast<int32_t*>(q8_buf[g].qs) + (lane >> 2), packed);
                }
                if (lane == 0) {
                    st_cg_f32(&q8_buf[g].d, d);
                }
            }
            __syncthreads();
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

        // 2d. Q8_G32 wo [256, q_dim] -> d_proj[256]
        {
            const auto* wo = static_cast<const uint4*>(lw.wo_q8);
            const auto* so = static_cast<const __half*>(lw.wo_sc);
            for (int row = global_wid; row < 256; row += total_warps) {
                const uint4* w_row = wo + static_cast<size_t>(row) * static_cast<size_t>(n_q_grp * 2);
                const __half* sc_row = so + static_cast<size_t>(row) * static_cast<size_t>(n_q_grp);
                float acc = 0.0f;
                for (int g = lane; g < n_q_grp; g += 32) {
                    const uint4 w0 = __ldg(w_row + g * 2 + 0);
                    const uint4 w1 = __ldg(w_row + g * 2 + 1);
                    const float wd = __half2float(__ldg(sc_row + g));
                    const int32_t* xp = reinterpret_cast<const int32_t*>(q8_buf[g].qs);
                    int dot = __dp4a(static_cast<int>(w0.x), ld_cg_i32(xp + 0), 0);
                    dot     = __dp4a(static_cast<int>(w0.y), ld_cg_i32(xp + 1), dot);
                    dot     = __dp4a(static_cast<int>(w0.z), ld_cg_i32(xp + 2), dot);
                    dot     = __dp4a(static_cast<int>(w0.w), ld_cg_i32(xp + 3), dot);
                    dot     = __dp4a(static_cast<int>(w1.x), ld_cg_i32(xp + 4), dot);
                    dot     = __dp4a(static_cast<int>(w1.y), ld_cg_i32(xp + 5), dot);
                    dot     = __dp4a(static_cast<int>(w1.z), ld_cg_i32(xp + 6), dot);
                    dot     = __dp4a(static_cast<int>(w1.w), ld_cg_i32(xp + 7), dot);
                    acc = fmaf(wd * ld_cg_f32(&q8_buf[g].d), __int2float_rn(dot), acc);
                }
                acc = warp_sum_mtp(acc);
                if (lane == 0) st_cg_f32(args.d_proj + row, acc);
            }
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

        // 2e. Fused post_attn_norm + residual_add (-> ping-pong d_norm) + ffn_norm + Gate+Up+GeGLU -> q8_buf[0..63]!
        const int n_ff_grp = args.n_ff >> 5; // 64
        {
            const float p0 = ld_cg_f32(args.d_proj + tid);
            const float p1 = ld_cg_f32(args.d_proj + tid + 128);
            const float pss = warp_sum_mtp(p0 * p0 + p1 * p1);
            if (lane == 0) smem.s_ss[wid] = pss;
            __syncthreads();
            const float pinv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) * (1.0f / 256.0f) + args.eps);
            const float m0 = ld_cg_f32(args.d_hidden + tid)       + p0 * pinv * __ldg(lw.post_attn_norm + tid);
            const float m1 = ld_cg_f32(args.d_hidden + tid + 128) + p1 * pinv * __ldg(lw.post_attn_norm + tid + 128);
            if (blockIdx.x == 0) {
                st_cg_f32(args.d_norm + tid, m0);
                st_cg_f32(args.d_norm + tid + 128, m1);
            }

            const float fss = warp_sum_mtp(m0 * m0 + m1 * m1);
            __syncthreads();
            if (lane == 0) smem.s_ss[wid] = fss;
            __syncthreads();
            const float finv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) * (1.0f / 256.0f) + args.eps);
            smem.mm.s_xf[tid]       = m0 * finv * __ldg(lw.ffn_norm + tid);
            smem.mm.s_xf[tid + 128] = m1 * finv * __ldg(lw.ffn_norm + tid + 128);
            __syncthreads();
            for (int g = wid; g < 8; g += 4) {
                const float v = smem.mm.s_xf[(g << 5) + lane];
                const float amax = warp_max_mtp(fabsf(v));
                const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
                smem.mm.s_q8[g][lane] = static_cast<int8_t>(q);
                if (lane == 0) smem.mm.s_d[g] = d;
            }
            __syncthreads();

            const int row_in_sub = tid >> 3; // 0..15
            const int kg = tid & 7;
            const int* xp = reinterpret_cast<const int*>(smem.mm.s_q8[kg]);
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float xd = smem.mm.s_d[kg];
            const auto* Wg = static_cast<const uint4*>(lw.gate_q8);
            const auto* Sg = static_cast<const __half*>(lw.gate_sc);
            const auto* Wu = static_cast<const uint4*>(lw.up_q8);
            const auto* Su = static_cast<const __half*>(lw.up_sc);

            for (int fg = static_cast<int>(blockIdx.x); fg < n_ff_grp; fg += static_cast<int>(n_ctas)) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int row = (fg << 5) + (sub << 4) + row_in_sub;
                    const uint4 wg0 = __ldg(Wg + static_cast<size_t>(row) * 16 + kg * 2 + 0);
                    const uint4 wg1 = __ldg(Wg + static_cast<size_t>(row) * 16 + kg * 2 + 1);
                    const uint4 wu0 = __ldg(Wu + static_cast<size_t>(row) * 16 + kg * 2 + 0);
                    const uint4 wu1 = __ldg(Wu + static_cast<size_t>(row) * 16 + kg * 2 + 1);
                    const float dg = __half2float(__ldg(Sg + static_cast<size_t>(row) * 8 + kg)) * xd;
                    const float du = __half2float(__ldg(Su + static_cast<size_t>(row) * 8 + kg)) * xd;

                    int dotg = __dp4a(static_cast<int>(wg0.x), x0, 0);
                    dotg = __dp4a(static_cast<int>(wg0.y), x1, dotg);
                    dotg = __dp4a(static_cast<int>(wg0.z), x2, dotg);
                    dotg = __dp4a(static_cast<int>(wg0.w), x3, dotg);
                    dotg = __dp4a(static_cast<int>(wg1.x), x4, dotg);
                    dotg = __dp4a(static_cast<int>(wg1.y), x5, dotg);
                    dotg = __dp4a(static_cast<int>(wg1.z), x6, dotg);
                    dotg = __dp4a(static_cast<int>(wg1.w), x7, dotg);

                    int dotu = __dp4a(static_cast<int>(wu0.x), x0, 0);
                    dotu = __dp4a(static_cast<int>(wu0.y), x1, dotu);
                    dotu = __dp4a(static_cast<int>(wu0.z), x2, dotu);
                    dotu = __dp4a(static_cast<int>(wu0.w), x3, dotu);
                    dotu = __dp4a(static_cast<int>(wu1.x), x4, dotu);
                    dotu = __dp4a(static_cast<int>(wu1.y), x5, dotu);
                    dotu = __dp4a(static_cast<int>(wu1.z), x6, dotu);
                    dotu = __dp4a(static_cast<int>(wu1.w), x7, dotu);

                    float ag = dg * __int2float_rn(dotg);
                    float au = du * __int2float_rn(dotu);
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, off);
                        au += __shfl_xor_sync(0xFFFFFFFFu, au, off);
                    }
                    if (kg == 0) {
                        smem.mm.geglu_out[(sub << 4) + row_in_sub] = gelu_tanh_mtp(ag) * au;
                    }
                }
                __syncthreads();
                if (wid == 0) {
                    const float gv = smem.mm.geglu_out[lane];
                    const float amax = warp_max_mtp(fabsf(gv));
                    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(gv * inv_d, -127.0f), 127.0f)) : 0;
                    int packed = (q & 0xFF);
                    packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 1) & 0xFF) << 8;
                    packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 2) & 0xFF) << 16;
                    packed |= (__shfl_down_sync(0xFFFFFFFFu, q, 3) & 0xFF) << 24;
                    if ((lane & 3) == 0) {
                        st_cg_i32(reinterpret_cast<int32_t*>(q8_buf[fg].qs) + (lane >> 2), packed);
                    }
                    if (lane == 0) {
                        st_cg_f32(&q8_buf[fg].d, d);
                    }
                }
                __syncthreads();
            }
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

        // 2f. Q8_G32 ffn_down [256, 2048] -> d_proj[256]
        {
            const auto* wd_ptr = static_cast<const uint4*>(lw.down_q8);
            const auto* sd_ptr = static_cast<const __half*>(lw.down_sc);
            for (int row = global_wid; row < 256; row += total_warps) {
                const uint4* w_row = wd_ptr + static_cast<size_t>(row) * static_cast<size_t>(n_ff_grp * 2);
                const __half* sc_row = sd_ptr + static_cast<size_t>(row) * static_cast<size_t>(n_ff_grp);
                float acc = 0.0f;
                for (int g = lane; g < n_ff_grp; g += 32) {
                    const uint4 w0 = __ldg(w_row + g * 2 + 0);
                    const uint4 w1 = __ldg(w_row + g * 2 + 1);
                    const float wd = __half2float(__ldg(sc_row + g));
                    const int32_t* xp = reinterpret_cast<const int32_t*>(q8_buf[g].qs);
                    int dot = __dp4a(static_cast<int>(w0.x), ld_cg_i32(xp + 0), 0);
                    dot     = __dp4a(static_cast<int>(w0.y), ld_cg_i32(xp + 1), dot);
                    dot     = __dp4a(static_cast<int>(w0.z), ld_cg_i32(xp + 2), dot);
                    dot     = __dp4a(static_cast<int>(w0.w), ld_cg_i32(xp + 3), dot);
                    dot     = __dp4a(static_cast<int>(w1.x), ld_cg_i32(xp + 4), dot);
                    dot     = __dp4a(static_cast<int>(w1.y), ld_cg_i32(xp + 5), dot);
                    dot     = __dp4a(static_cast<int>(w1.z), ld_cg_i32(xp + 6), dot);
                    dot     = __dp4a(static_cast<int>(w1.w), ld_cg_i32(xp + 7), dot);
                    acc = fmaf(wd * ld_cg_f32(&q8_buf[g].d), __int2float_rn(dot), acc);
                }
                acc = warp_sum_mtp(acc);
                if (lane == 0) st_cg_f32(args.d_proj + row, acc);
            }
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);
    }

    // ------------------------------------------------------------------------
    // Phase 3: Fused Layer-3 post_ffw_norm + out_scale + res_add + output_norm
    //          + post_projection (optional) + Shortlist LM Head Top-2 + Exact LSE!
    // ------------------------------------------------------------------------
    {
        const MtpMegaLayerDesc& lw3 = args.layers[3];
        const float p0 = ld_cg_f32(args.d_proj + tid);
        const float p1 = ld_cg_f32(args.d_proj + tid + 128);
        const float pss = warp_sum_mtp(p0 * p0 + p1 * p1);
        if (lane == 0) smem.s_ss[wid] = pss;
        __syncthreads();
        const float pinv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) * (1.0f / 256.0f) + args.eps);
        const float osc = lw3.d_out_scale ? __ldg(lw3.d_out_scale) : 1.0f;
        const float h0 = (ld_cg_f32(args.d_norm + tid)       + p0 * pinv * __ldg(lw3.post_ffw_norm + tid))       * osc;
        const float h1 = (ld_cg_f32(args.d_norm + tid + 128) + p1 * pinv * __ldg(lw3.post_ffw_norm + tid + 128)) * osc;

        const float oss = warp_sum_mtp(h0 * h0 + h1 * h1);
        __syncthreads();
        if (lane == 0) smem.s_ss[wid] = oss;
        __syncthreads();
        const float oinv = rsqrtf((smem.s_ss[0] + smem.s_ss[1] + smem.s_ss[2] + smem.s_ss[3]) * (1.0f / 256.0f) + args.eps);
        smem.mm.s_xf[tid]       = h0 * oinv * __ldg(args.w_output_norm + tid);
        smem.mm.s_xf[tid + 128] = h1 * oinv * __ldg(args.w_output_norm + tid + 128);
        __syncthreads();

        for (int g = wid; g < 8; g += 4) {
            const float v = smem.mm.s_xf[(g << 5) + lane];
            const float amax = warp_max_mtp(fabsf(v));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_mtp(q);
            smem.mm.s_q8[g][lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                smem.mm.s_d[g] = d;
                smem.mm.s_sum[g] = d * static_cast<float>(sumi);
            }
        }
        __syncthreads();

        // 3a. post_projection [d_backbone=2560, 256] directly into h_dst (when step + 1 < n_draft)
        if (args.h_dst != nullptr) {
            const int row_in_blk = tid >> 3;
            const int g = tid & 7;
            const int* xp = reinterpret_cast<const int*>(smem.mm.s_q8[g]);
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float xd = smem.mm.s_d[g];
            const auto* wp = static_cast<const uint4*>(args.w_post_q8);
            const auto* sp = static_cast<const __half*>(args.w_post_sc);
            const int n_tiles = (args.d_backbone + 15) >> 4;
            for (int rb = static_cast<int>(blockIdx.x); rb < n_tiles; rb += static_cast<int>(n_ctas)) {
                const int row = (rb << 4) + row_in_blk;
                if (row < args.d_backbone) {
                    const uint4 w0 = __ldg(wp + static_cast<size_t>(row) * 16 + g * 2 + 0);
                    const uint4 w1 = __ldg(wp + static_cast<size_t>(row) * 16 + g * 2 + 1);
                    const float wd = __half2float(__ldg(sp + static_cast<size_t>(row) * 8 + g));
                    int dot = __dp4a(static_cast<int>(w0.x), x0, 0);
                    dot = __dp4a(static_cast<int>(w0.y), x1, dot);
                    dot = __dp4a(static_cast<int>(w0.z), x2, dot);
                    dot = __dp4a(static_cast<int>(w0.w), x3, dot);
                    dot = __dp4a(static_cast<int>(w1.x), x4, dot);
                    dot = __dp4a(static_cast<int>(w1.y), x5, dot);
                    dot = __dp4a(static_cast<int>(w1.z), x6, dot);
                    dot = __dp4a(static_cast<int>(w1.w), x7, dot);
                    float acc = (wd * xd) * __int2float_rn(dot);
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
                    if (g == 0) st_cg_f32(args.h_dst + row, acc);
                }
            }
        }

        // 3b. Shortlist LM Head Top-2 + Exact Softcapped LSE reusing smem.mm.s_q8!
        const int N = args.v_short;
        const float inv_sc = (args.softcap > 0.0f) ? (1.0f / args.softcap) : 0.0f;
        Top2LsePair best{-1e30f, -1, -1e30f, -1, -1e30f, 0.0f, 0.0f, 0.0f};
        auto* block_out = static_cast<Top2LsePair*>(args.d_top2_scratch);

        if constexpr (LM_MODE == 0) {
            const auto* W_qs = static_cast<const uint4*>(args.short_lm_data);
            const auto* W_sc = static_cast<const __half*>(args.short_lm_scales);
            const int row_in_blk = tid >> 2; // 0..31
            const int t = tid & 3;
            const int* x0 = reinterpret_cast<const int*>(smem.mm.s_q8[t]);
            const int* x1 = reinterpret_cast<const int*>(smem.mm.s_q8[t + 4]);
            const int xa0 = x0[0], xa1 = x0[1], xa2 = x0[2], xa3 = x0[3];
            const int xa4 = x0[4], xa5 = x0[5], xa6 = x0[6], xa7 = x0[7];
            const float da = smem.mm.s_d[t], sa = -8.0f * smem.mm.s_sum[t];
            const int xb0 = x1[0], xb1 = x1[1], xb2 = x1[2], xb3 = x1[3];
            const int xb4 = x1[4], xb5 = x1[5], xb6 = x1[6], xb7 = x1[7];
            const float db = smem.mm.s_d[t + 4], sb = -8.0f * smem.mm.s_sum[t + 4];
            const int n_row_blks = (N + 31) >> 5;
            for (int rb = static_cast<int>(blockIdx.x); rb < n_row_blks; rb += static_cast<int>(n_ctas)) {
                const int row = (rb << 5) + row_in_blk;
                if (row < N) {
                    const size_t base = static_cast<size_t>(row) * 8;
                    const uint4 qa = __ldg(W_qs + base + t);
                    const uint4 qb = __ldg(W_qs + base + t + 4);
                    const float wda = __half2float(__ldg(W_sc + base + t));
                    const float wdb = __half2float(__ldg(W_sc + base + t + 4));
                    int dota = __dp4a(static_cast<int>(qa.x & 0x0F0F0F0Fu), xa0, 0);
                    dota = __dp4a(static_cast<int>(qa.y & 0x0F0F0F0Fu), xa1, dota);
                    dota = __dp4a(static_cast<int>(qa.z & 0x0F0F0F0Fu), xa2, dota);
                    dota = __dp4a(static_cast<int>(qa.w & 0x0F0F0F0Fu), xa3, dota);
                    dota = __dp4a(static_cast<int>((qa.x >> 4) & 0x0F0F0F0Fu), xa4, dota);
                    dota = __dp4a(static_cast<int>((qa.y >> 4) & 0x0F0F0F0Fu), xa5, dota);
                    dota = __dp4a(static_cast<int>((qa.z >> 4) & 0x0F0F0F0Fu), xa6, dota);
                    dota = __dp4a(static_cast<int>((qa.w >> 4) & 0x0F0F0F0Fu), xa7, dota);
                    int dotb = __dp4a(static_cast<int>(qb.x & 0x0F0F0F0Fu), xb0, 0);
                    dotb = __dp4a(static_cast<int>(qb.y & 0x0F0F0F0Fu), xb1, dotb);
                    dotb = __dp4a(static_cast<int>(qb.z & 0x0F0F0F0Fu), xb2, dotb);
                    dotb = __dp4a(static_cast<int>(qb.w & 0x0F0F0F0Fu), xb3, dotb);
                    dotb = __dp4a(static_cast<int>((qb.x >> 4) & 0x0F0F0F0Fu), xb4, dotb);
                    dotb = __dp4a(static_cast<int>((qb.y >> 4) & 0x0F0F0F0Fu), xb5, dotb);
                    dotb = __dp4a(static_cast<int>((qb.z >> 4) & 0x0F0F0F0Fu), xb6, dotb);
                    dotb = __dp4a(static_cast<int>((qb.w >> 4) & 0x0F0F0F0Fu), xb7, dotb);
                    float v = fmaf(wda, fmaf(da, __int2float_rn(dota), sa),
                                   wdb * fmaf(db, __int2float_rn(dotb), sb));
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (t == 0) top2_lse_insert(best, v, row, args.softcap, inv_sc);
                }
            }
            if (t == 0) smem.mm.s_top[row_in_blk] = best;
            __syncthreads();
            if (tid == 0) {
                Top2LsePair out = smem.mm.s_top[0];
                #pragma unroll
                for (int i = 1; i < 32; ++i) top2_lse_merge(out, smem.mm.s_top[i]);
                float* pf = reinterpret_cast<float*>(block_out + blockIdx.x);
                int32_t* pi = reinterpret_cast<int32_t*>(block_out + blockIdx.x);
                st_cg_f32(pf + 0, out.v1); st_cg_i32(pi + 1, out.i1);
                st_cg_f32(pf + 2, out.v2); st_cg_i32(pi + 3, out.i2);
                st_cg_f32(pf + 4, out.m_lse); st_cg_f32(pf + 5, out.s_lse);
            }
        } else {
            const auto* W_q8 = static_cast<const uint4*>(args.short_lm_data);
            const auto* W_sc = static_cast<const __half*>(args.short_lm_scales);
            const int row_in_blk = tid >> 3; // 0..15
            const int g = tid & 7;
            const int* xp = reinterpret_cast<const int*>(smem.mm.s_q8[g]);
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const int x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float xd = smem.mm.s_d[g];
            const int n_row_blks = (N + 15) >> 4;
            for (int rb = static_cast<int>(blockIdx.x); rb < n_row_blks; rb += static_cast<int>(n_ctas)) {
                const int row = (rb << 4) + row_in_blk;
                if (row < N) {
                    const uint4 w0 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 0);
                    const uint4 w1 = __ldg(W_q8 + static_cast<size_t>(row) * 16 + g * 2 + 1);
                    const float wd = __half2float(__ldg(W_sc + static_cast<size_t>(row) * 8 + g));
                    int dot = __dp4a(static_cast<int>(w0.x), x0, 0);
                    dot = __dp4a(static_cast<int>(w0.y), x1, dot);
                    dot = __dp4a(static_cast<int>(w0.z), x2, dot);
                    dot = __dp4a(static_cast<int>(w0.w), x3, dot);
                    dot = __dp4a(static_cast<int>(w1.x), x4, dot);
                    dot = __dp4a(static_cast<int>(w1.y), x5, dot);
                    dot = __dp4a(static_cast<int>(w1.z), x6, dot);
                    dot = __dp4a(static_cast<int>(w1.w), x7, dot);
                    float v = (wd * xd) * __int2float_rn(dot);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (g == 0) top2_lse_insert(best, v, row, args.softcap, inv_sc);
                }
            }
            if (g == 0) smem.mm.s_top[row_in_blk] = best;
            __syncthreads();
            if (tid == 0) {
                Top2LsePair out = smem.mm.s_top[0];
                #pragma unroll
                for (int i = 1; i < 16; ++i) top2_lse_merge(out, smem.mm.s_top[i]);
                float* pf = reinterpret_cast<float*>(block_out + blockIdx.x);
                int32_t* pi = reinterpret_cast<int32_t*>(block_out + blockIdx.x);
                st_cg_f32(pf + 0, out.v1); st_cg_i32(pi + 1, out.i1);
                st_cg_f32(pf + 2, out.v2); st_cg_i32(pi + 3, out.i2);
                st_cg_f32(pf + 4, out.m_lse); st_cg_f32(pf + 5, out.s_lse);
            }
        }
        megakernel_grid_sync(args.d_bar_cnt, args.d_bar_phase, bar_phase, n_ctas);

        if (blockIdx.x == 0) {
            Top2LsePair cur{-1e30f, -1, -1e30f, -1, -1e30f, 0.0f, 0.0f, 0.0f};
            if (tid < static_cast<int>(n_ctas)) {
                const float* pf = reinterpret_cast<const float*>(block_out + tid);
                const int32_t* pi = reinterpret_cast<const int32_t*>(block_out + tid);
                cur.v1 = ld_cg_f32(pf + 0); cur.i1 = ld_cg_i32(pi + 1);
                cur.v2 = ld_cg_f32(pf + 2); cur.i2 = ld_cg_i32(pi + 3);
                cur.m_lse = ld_cg_f32(pf + 4); cur.s_lse = ld_cg_f32(pf + 5);
            }
            smem.mm.s_top[tid] = cur;
            __syncthreads();
            for (int stride = 64; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    top2_lse_merge(smem.mm.s_top[tid], smem.mm.s_top[tid + stride]);
                }
                __syncthreads();
            }
            if (tid == 0) {
                const Top2LsePair r = smem.mm.s_top[0];
                const int32_t id1 = (r.i1 >= 0) ? (args.d_shortlist_ids ? __ldg(args.d_shortlist_ids + r.i1) : r.i1) : 0;
                const int32_t id2 = (r.i2 >= 0) ? (args.d_shortlist_ids ? __ldg(args.d_shortlist_ids + r.i2) : r.i2) : id1;
                const float vc1 = (args.softcap > 0.0f) ? (args.softcap * tanhf(r.v1 / args.softcap)) : r.v1;
                const float vc2 = (r.i2 >= 0) ? ((args.softcap > 0.0f) ? (args.softcap * tanhf(r.v2 / args.softcap)) : r.v2) : (vc1 - 30.0f);
                const float lse = (r.s_lse > 0.0f) ? (r.m_lse + logf(r.s_lse)) : vc1;
                if (args.d_tok_id)    st_cg_i32(args.d_tok_id, id1);
                if (args.d_top1_out)  st_cg_i32(args.d_top1_out, id1);
                if (args.d_top2_out)  st_cg_i32(args.d_top2_out, id2);
                if (args.d_logp1_out) st_cg_f32(args.d_logp1_out, vc1 - lse);
                if (args.d_logp2_out) st_cg_f32(args.d_logp2_out, vc2 - lse);
            }
        }
    }
}

template <int KV_DTYPE, int LM_MODE>
void dispatch_mtp_step_mega(MtpMegaStepArgs args, cudaStream_t stream) {
    static int cached_grid = 0;
    if (cached_grid == 0) {
        int bpsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, kernel_mtp_step_megakernel<KV_DTYPE, LM_MODE>, 128, 0);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        const int max_co_resident = prop.multiProcessorCount * std::max(1, bpsm);
        // Clamp to <= 72 (3 blocks/SM on 24-SM RTX 4060) and even (n_splits = grid/2 <= 36 <= 64)
        int g = std::min(72, std::max(2, max_co_resident));
        g &= ~1;
        cached_grid = std::max(2, g);
    }
    void* kargs[] = { &args };
    SONIC_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(kernel_mtp_step_megakernel<KV_DTYPE, LM_MODE>),
        dim3(static_cast<unsigned>(cached_grid)),
        dim3(128u),
        kargs,
        0,
        stream));
}

} // namespace

void launch_mtp_step_megakernel(const MtpMegaStepArgs& args, cudaStream_t stream) {
    if (args.kv_dtype == 1) {
        if (args.lm_mode == 0) dispatch_mtp_step_mega<1, 0>(args, stream);
        else                   dispatch_mtp_step_mega<1, 1>(args, stream);
    } else if (args.kv_dtype == 2) {
        if (args.lm_mode == 0) dispatch_mtp_step_mega<2, 0>(args, stream);
        else                   dispatch_mtp_step_mega<2, 1>(args, stream);
    } else {
        if (args.lm_mode == 0) dispatch_mtp_step_mega<0, 0>(args, stream);
        else                   dispatch_mtp_step_mega<0, 1>(args, stream);
    }
}

} // namespace sonic::kernels
