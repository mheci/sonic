#include "sonic/muse_eagle.h"
#include "sonic/kernels.h"
#include "sonic/muse_kernels.h"
#include "sonic/sonic_format.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace sonic {
namespace {

constexpr int kEagleBlock = 256;

// ============================================================================
// Shared Forward / Backward CUDA Kernels (Zero Spills, Zero Unaligned UB)
// ============================================================================

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_sum_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum_f32(float v, float* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_f32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    float out = (tid < n_warps) ? smem[tid] : 0.0f;
    if (wid == 0) out = warp_sum_f32(out);
    if (tid == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// Deterministic Box-Muller Gaussian noise on F32 latent g_0 (training only!)
__global__ void k_add_gaussian_noise_f32(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int64_t n, float sigma, uint32_t seed) {
    const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t i0 = pair_idx * 2;
    if (i0 >= n) return;
    const uint32_t h0 = hash_u32(static_cast<uint32_t>(pair_idx) ^ (seed * 0x9E3779B9u));
    const uint32_t h1 = hash_u32(h0 ^ (seed * 0x85EBCA6Bu + 1u));
    const float u1 = fmaxf(1e-7f, (static_cast<float>(h0 & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f));
    const float u2 = (static_cast<float>(h1 & 0x00FFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    const float r = sigma * sqrtf(-2.0f * logf(u1));
    float s_val = 0.0f, c_val = 0.0f;
    sincosf(6.28318530718f * u2, &s_val, &c_val);
    dst[i0] = src[i0] + r * c_val;
    if (i0 + 1 < n) {
        dst[i0 + 1] = src[i0 + 1] + r * s_val;
    }
}

// Deterministic inverted latent dropout on F32 g_0 (training forward + exact backward mask!)
__global__ void k_apply_latent_dropout_f32(float* __restrict__ x,
                                           int64_t n, float p, uint32_t seed) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float inv_keep = 1.0f / (1.0f - p);
    const uint32_t h = hash_u32(static_cast<uint32_t>(idx) ^ (seed * 0x9E3779B9u + 0x517CC1B7u));
    const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
    x[idx] = (u < p) ? 0.0f : (x[idx] * inv_keep);
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __half2float(src[idx]);
}

// Per-row INT8 + float scale -> FP16 dequantizer for Half-RAM Wave-10 trainer
__global__ void k_dequant_i8_row_to_f16(const int8_t* __restrict__ src_i8,
                                        const float* __restrict__ src_sc,
                                        __half* __restrict__ dst_f16,
                                        int n_rows, int dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(n_rows) * static_cast<int64_t>(dim);
    if (idx >= tot) return;
    const int row = static_cast<int>(idx / dim);
    dst_f16[idx] = __float2half(static_cast<float>(src_i8[idx]) * src_sc[row]);
}

// Per-row symmetric INT8 quantizer (FP16 -> int8_t[N, K] + float row_scale[N], ~42 dB SQNR)
__global__ void k_quant_f16_to_i8_rowwise(const __half* __restrict__ src,
                                          int8_t* __restrict__ dst_i8,
                                          float* __restrict__ dst_scale,
                                          int N, int K) {
    __shared__ float smem[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N) return;
    const __half* sr = src + static_cast<size_t>(r) * K;
    float amax = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < K; i += static_cast<int>(blockDim.x)) {
        amax = fmaxf(amax, fabsf(__half2float(sr[i])));
    }
    // Block max reduction
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    float gmax = (tid < n_warps) ? smem[tid] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
        }
    }
    if (tid == 0) smem[0] = gmax;
    __syncthreads();
    gmax = smem[0];

    const float sc = gmax / 127.0f;
    const float inv_sc = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) dst_scale[r] = sc;

    int8_t* dr = dst_i8 + static_cast<size_t>(r) * K;
    for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
        int q = __float2int_rn(__half2float(sr[i]) * inv_sc);
        q = max(-127, min(127, q));
        dr[i] = static_cast<int8_t>(q);
    }
}

// RMSNorm forward: y[r, i] = x[r, i] * inv_rms[r] * (w ? w[i] : 1.0f)
__global__ void k_rms_norm_fwd(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ y_f32,
                               __half* __restrict__ y_f16,
                               float* __restrict__ inv_rms_out,
                               int n_rows, int dim, float eps) {
    __shared__ float smem[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const float* xr = x + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    const float ir = rsqrtf(block_sum_f32(ss, smem) / static_cast<float>(dim) + eps);
    if (inv_rms_out && threadIdx.x == 0) inv_rms_out[r] = ir;

    float* yr = y_f32 ? (y_f32 + static_cast<size_t>(r) * dim) : nullptr;
    __half* yh = y_f16 ? (y_f16 + static_cast<size_t>(r) * dim) : nullptr;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        const float val = xr[i] * ir * (w ? w[i] : 1.0f);
        if (yr) yr[i] = val;
        if (yh) yh[i] = __float2half(val);
    }
}

__global__ void k_rms_norm_f16in_fwd(const __half* __restrict__ x,
                                     float* __restrict__ y_f32,
                                     __half* __restrict__ y_f16,
                                     float* __restrict__ inv_rms_out,
                                     int n_rows, int dim, float eps) {
    __shared__ float smem[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const __half* xr = x + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        const float v = __half2float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    const float ir = rsqrtf(block_sum_f32(ss, smem) / static_cast<float>(dim) + eps);
    if (inv_rms_out && threadIdx.x == 0) inv_rms_out[r] = ir;

    float* yr = y_f32 ? (y_f32 + static_cast<size_t>(r) * dim) : nullptr;
    __half* yh = y_f16 ? (y_f16 + static_cast<size_t>(r) * dim) : nullptr;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        const float val = __half2float(xr[i]) * ir;
        if (yr) yr[i] = val;
        if (yh) yh[i] = __float2half(val);
    }
}

__global__ void k_rms_norm_bwd(const float* __restrict__ dy,
                               const float* __restrict__ x,
                               const float* __restrict__ w,
                               const float* __restrict__ inv_rms,
                               float* __restrict__ dx,
                               float* __restrict__ dw,
                               int n_rows, int dim, bool add_to_dx) {
    __shared__ float smem[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const float* dyr = dy + static_cast<size_t>(r) * dim;
    const float* xr  = x  + static_cast<size_t>(r) * dim;
    float* dxr = dx + static_cast<size_t>(r) * dim;
    const float ir = inv_rms[r];

    float dot_g = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        const float wi = w ? w[i] : 1.0f;
        dot_g = fmaf(dyr[i] * wi, xr[i], dot_g);
    }
    const float c = (block_sum_f32(dot_g, smem) / static_cast<float>(dim)) * (ir * ir);

    for (int i = static_cast<int>(threadIdx.x); i < dim; i += static_cast<int>(blockDim.x)) {
        const float wi = w ? w[i] : 1.0f;
        const float xi = xr[i];
        const float dyi = dyr[i];
        const float dxi = ir * (dyi * wi - xi * c);
        if (add_to_dx) dxr[i] += dxi;
        else dxr[i] = dxi;
        if (dw) atomicAdd(dw + i, dyi * xi * ir);
    }
}

__global__ void k_add2_bias(const float* __restrict__ a,
                            const float* __restrict__ b,
                            const float* __restrict__ bias,
                            float* __restrict__ out,
                            int n_rows, int dim) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(n_rows) * dim;
    if (idx >= tot) return;
    const int c = static_cast<int>(idx % dim);
    out[idx] = a[idx] + b[idx] + bias[c];
}

__global__ void k_bias_bwd(const float* __restrict__ dy, float* __restrict__ db, int n_rows, int dim) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= dim) return;
    float s = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        s += dy[static_cast<size_t>(r) * dim + c];
    }
    db[c] += s;
}

__global__ void k_add_elem(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_swiglu_fwd(const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ act_f32,
                             __half* __restrict__ act_f16,
                             int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float v = g * sig * up[i];
    if (act_f32) act_f32[i] = v;
    if (act_f16) act_f16[i] = __float2half(v);
}

__global__ void k_swiglu_bwd(const float* __restrict__ dact,
                             const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ dgate,
                             float* __restrict__ dup,
                             int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float u = up[i];
    const float da = dact[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float silu = g * sig;
    dup[i] = da * silu;
    dgate[i] = da * u * sig * (1.0f + g * (1.0f - sig));
}

__global__ void k_rope_neox_batched(float* __restrict__ x,
                                    int B, int S, int n_heads, int head_dim,
                                    float freq_base, float dir) {
    const int half = head_dim >> 1;
    const int64_t total_pairs = static_cast<int64_t>(B) * S * n_heads * half;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    const int i = static_cast<int>(idx % half);
    int64_t rem = idx / half;
    const int h = static_cast<int>(rem % n_heads);
    rem /= n_heads;
    const int pos = static_cast<int>(rem % S);
    const int b = static_cast<int>(rem / S);

    const float exponent = -static_cast<float>(2 * i) / static_cast<float>(head_dim);
    const float theta = static_cast<float>(pos) * powf(freq_base, exponent);
    float s_val = 0.0f, c_val = 0.0f;
    sincosf(theta, &s_val, &c_val);
    s_val *= dir;

    const size_t base = ((static_cast<size_t>(b) * S + pos) * n_heads + h) * head_dim;
    const float a = x[base + i];
    const float bv = x[base + i + half];
    x[base + i]        = a * c_val - bv * s_val;
    x[base + i + half] = a * s_val + bv * c_val;
}

__device__ __forceinline__ const float* select_kv_step(const float* p0,
                                                       const float* p1,
                                                       const float* p2,
                                                       int s) {
    return (s == 0) ? p0 : ((s == 1) ? p1 : p2);
}

// TRUE EAGLE-3 Train-Time-Test Causal GQA Forward:
// At rollout step r (0..2), query position t attends to key/value at j <= t from
// step s = max(0, r - (t - j)):
//   r=0: K0[0..t]
//   r=1: K0[0..t-1] + K1[t]
//   r=2: K0[0..t-2] + K1[t-1] + K2[t]
// Matches inference draft_tree() KV cache 100% identically!
__global__ void k_train_gqa_fwd(const float* __restrict__ Q,
                                const float* __restrict__ K0,
                                const float* __restrict__ K1,
                                const float* __restrict__ K2,
                                const float* __restrict__ V0,
                                const float* __restrict__ V1,
                                const float* __restrict__ V2,
                                float* __restrict__ O,
                                float* __restrict__ P,
                                int B, int S, int H, int Hkv, float scale, int step_r) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row_idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    const int total_rows = B * H * S;
    if (row_idx >= total_rows) return;

    const int t = row_idx % S;
    const int tmp = row_idx / S;
    const int h = tmp % H;
    const int b = tmp / H;
    const int kv_h = h / (H / Hkv);

    const float* q_ptr = Q + ((static_cast<size_t>(b) * S + t) * H + h) * 64;
    const float q0 = q_ptr[lane];
    const float q1 = q_ptr[lane + 32];

    float* p_row = P + ((static_cast<size_t>(b) * H + h) * S + t) * S;

    float max_s = -1e30f;
    for (int j = 0; j <= t; ++j) {
        const int dist = t - j;
        const int s = (step_r > dist) ? (step_r - dist) : 0;
        const float* K_src = select_kv_step(K0, K1, K2, s);
        const float* k_ptr = K_src + ((static_cast<size_t>(b) * S + j) * Hkv + kv_h) * 64;
        float dot = q0 * k_ptr[lane] + q1 * k_ptr[lane + 32];
        dot = warp_sum_f32(dot) * scale;
        if (lane == 0) p_row[j] = dot;
        max_s = fmaxf(max_s, dot);
    }
    max_s = __shfl_sync(0xFFFFFFFFu, max_s, 0);

    float sum_e = 0.0f;
    for (int j = lane; j <= t; j += 32) {
        const float e = expf(p_row[j] - max_s);
        p_row[j] = e;
        sum_e += e;
    }
    sum_e = warp_sum_f32(sum_e);
    const float inv_se = 1.0f / sum_e;
    for (int j = lane; j <= t; j += 32) {
        p_row[j] *= inv_se;
    }
    __syncwarp();

    float o0 = 0.0f, o1 = 0.0f;
    for (int j = 0; j <= t; ++j) {
        const float pj = p_row[j];
        const int dist = t - j;
        const int s = (step_r > dist) ? (step_r - dist) : 0;
        const float* V_src = select_kv_step(V0, V1, V2, s);
        const float* v_ptr = V_src + ((static_cast<size_t>(b) * S + j) * Hkv + kv_h) * 64;
        o0 = fmaf(pj, v_ptr[lane], o0);
        o1 = fmaf(pj, v_ptr[lane + 32], o1);
    }
    float* o_ptr = O + ((static_cast<size_t>(b) * S + t) * H + h) * 64;
    o_ptr[lane]      = o0;
    o_ptr[lane + 32] = o1;
}

__global__ void k_train_gqa_bwd_dq(const float* __restrict__ dO,
                                   const float* __restrict__ O,
                                   const float* __restrict__ P,
                                   const float* __restrict__ K0,
                                   const float* __restrict__ K1,
                                   const float* __restrict__ K2,
                                   const float* __restrict__ V0,
                                   const float* __restrict__ V1,
                                   const float* __restrict__ V2,
                                   float* __restrict__ dQ,
                                   float* __restrict__ dS,
                                   int B, int S, int H, int Hkv, float scale, int step_r) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row_idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    const int total_rows = B * H * S;
    if (row_idx >= total_rows) return;

    const int t = row_idx % S;
    const int tmp = row_idx / S;
    const int h = tmp % H;
    const int b = tmp / H;
    const int kv_h = h / (H / Hkv);

    const size_t q_off = ((static_cast<size_t>(b) * S + t) * H + h) * 64;
    const float do0 = dO[q_off + lane];
    const float do1 = dO[q_off + lane + 32];
    const float D_t = warp_sum_f32(do0 * O[q_off + lane] + do1 * O[q_off + lane + 32]);

    const float* p_row  = P  + ((static_cast<size_t>(b) * H + h) * S + t) * S;
    float*       ds_row = dS + ((static_cast<size_t>(b) * H + h) * S + t) * S;

    float dq0 = 0.0f, dq1 = 0.0f;
    for (int j = 0; j <= t; ++j) {
        const int dist = t - j;
        const int s = (step_r > dist) ? (step_r - dist) : 0;
        const float* K_src = select_kv_step(K0, K1, K2, s);
        const float* V_src = select_kv_step(V0, V1, V2, s);
        const size_t kv_off = ((static_cast<size_t>(b) * S + j) * Hkv + kv_h) * 64;
        const float dp = warp_sum_f32(do0 * V_src[kv_off + lane] + do1 * V_src[kv_off + lane + 32]);
        const float ds_j = p_row[j] * (dp - D_t) * scale;
        if (lane == 0) ds_row[j] = ds_j;
        dq0 = fmaf(ds_j, K_src[kv_off + lane], dq0);
        dq1 = fmaf(ds_j, K_src[kv_off + lane + 32], dq1);
    }
    dQ[q_off + lane]      = dq0;
    dQ[q_off + lane + 32] = dq1;
}

// Exact Train-Time-Test dK/dV scatter-accumulate into dK0/dK1/dK2 & dV0/dV1/dV2 (ZERO atomics!):
// For fixed key position j and rollout step_r:
//   - t = j          -> contributes to step s = step_r
//   - t = j + 1      -> (when step_r == 2 && j+1 < S) contributes to step s = 1
//   - t >= j + step_r -> (for step_r == 0: t >= j; for step_r > 0: t >= j + step_r) contributes to step s = 0
__global__ void k_train_gqa_bwd_dkv(const float* __restrict__ dO,
                                    const float* __restrict__ Q,
                                    const float* __restrict__ P,
                                    const float* __restrict__ dS,
                                    float* __restrict__ dK0,
                                    float* __restrict__ dK1,
                                    float* __restrict__ dK2,
                                    float* __restrict__ dV0,
                                    float* __restrict__ dV1,
                                    float* __restrict__ dV2,
                                    int B, int S, int H, int Hkv, int step_r) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row_idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    const int total_rows = B * Hkv * S;
    if (row_idx >= total_rows) return;

    const int j = row_idx % S;
    const int tmp = row_idx / S;
    const int kv_h = tmp % Hkv;
    const int b = tmp / Hkv;
    const int gqa = H / Hkv;
    const size_t kv_off = ((static_cast<size_t>(b) * S + j) * Hkv + kv_h) * 64;

    float dk_s0_0 = 0.0f, dk_s0_1 = 0.0f, dv_s0_0 = 0.0f, dv_s0_1 = 0.0f;
    float dk_s1_0 = 0.0f, dk_s1_1 = 0.0f, dv_s1_0 = 0.0f, dv_s1_1 = 0.0f;
    float dk_s2_0 = 0.0f, dk_s2_1 = 0.0f, dv_s2_0 = 0.0f, dv_s2_1 = 0.0f;

    const int t_s0_begin = j + step_r;
    for (int g = 0; g < gqa; ++g) {
        const int h = kv_h * gqa + g;
        const float* p_base  = P  + (static_cast<size_t>(b) * H + h) * S * S;
        const float* ds_base = dS + (static_cast<size_t>(b) * H + h) * S * S;

        if (step_r == 2) {
            // t = j -> s = 2
            {
                const float pij  = p_base[static_cast<size_t>(j) * S + j];
                const float dsij = ds_base[static_cast<size_t>(j) * S + j];
                const size_t q_off = ((static_cast<size_t>(b) * S + j) * H + h) * 64;
                dk_s2_0 = fmaf(dsij, Q[q_off + lane], dk_s2_0);
                dk_s2_1 = fmaf(dsij, Q[q_off + lane + 32], dk_s2_1);
                dv_s2_0 = fmaf(pij, dO[q_off + lane], dv_s2_0);
                dv_s2_1 = fmaf(pij, dO[q_off + lane + 32], dv_s2_1);
            }
            // t = j + 1 -> s = 1
            if (j + 1 < S) {
                const int t1 = j + 1;
                const float pij  = p_base[static_cast<size_t>(t1) * S + j];
                const float dsij = ds_base[static_cast<size_t>(t1) * S + j];
                const size_t q_off = ((static_cast<size_t>(b) * S + t1) * H + h) * 64;
                dk_s1_0 = fmaf(dsij, Q[q_off + lane], dk_s1_0);
                dk_s1_1 = fmaf(dsij, Q[q_off + lane + 32], dk_s1_1);
                dv_s1_0 = fmaf(pij, dO[q_off + lane], dv_s1_0);
                dv_s1_1 = fmaf(pij, dO[q_off + lane + 32], dv_s1_1);
            }
        } else if (step_r == 1) {
            // t = j -> s = 1
            const float pij  = p_base[static_cast<size_t>(j) * S + j];
            const float dsij = ds_base[static_cast<size_t>(j) * S + j];
            const size_t q_off = ((static_cast<size_t>(b) * S + j) * H + h) * 64;
            dk_s1_0 = fmaf(dsij, Q[q_off + lane], dk_s1_0);
            dk_s1_1 = fmaf(dsij, Q[q_off + lane + 32], dk_s1_1);
            dv_s1_0 = fmaf(pij, dO[q_off + lane], dv_s1_0);
            dv_s1_1 = fmaf(pij, dO[q_off + lane + 32], dv_s1_1);
        }

        // t in [j + step_r, S - 1] -> s = 0
        for (int t = t_s0_begin; t < S; ++t) {
            const float pij  = p_base[static_cast<size_t>(t) * S + j];
            const float dsij = ds_base[static_cast<size_t>(t) * S + j];
            const size_t q_off = ((static_cast<size_t>(b) * S + t) * H + h) * 64;
            dk_s0_0 = fmaf(dsij, Q[q_off + lane], dk_s0_0);
            dk_s0_1 = fmaf(dsij, Q[q_off + lane + 32], dk_s0_1);
            dv_s0_0 = fmaf(pij, dO[q_off + lane], dv_s0_0);
            dv_s0_1 = fmaf(pij, dO[q_off + lane + 32], dv_s0_1);
        }
    }

    if (dK0 && dV0) {
        dK0[kv_off + lane]      += dk_s0_0;
        dK0[kv_off + lane + 32] += dk_s0_1;
        dV0[kv_off + lane]      += dv_s0_0;
        dV0[kv_off + lane + 32] += dv_s0_1;
    }
    if (step_r >= 1 && dK1 && dV1) {
        dK1[kv_off + lane]      += dk_s1_0;
        dK1[kv_off + lane + 32] += dk_s1_1;
        dV1[kv_off + lane]      += dv_s1_0;
        dV1[kv_off + lane + 32] += dv_s1_1;
    }
    if (step_r == 2 && dK2 && dV2) {
        dK2[kv_off + lane]      += dk_s2_0;
        dK2[kv_off + lane + 32] += dk_s2_1;
        dV2[kv_off + lane]      += dv_s2_0;
        dV2[kv_off + lane + 32] += dv_s2_1;
    }
}

// SmoothL1 + Cosine loss with per-sequence loss_start_t masking!
// d_metrics[0] += l1_sum, [1] += cos_sum, [8] += n_hidden_valid
__global__ void k_hidden_loss_bwd(const float* __restrict__ h_pred,
                                  const __half* __restrict__ h_tgt,
                                  const int32_t* __restrict__ d_loss_start_t,
                                  float* __restrict__ dh_pred,
                                  float* __restrict__ d_metrics,
                                  int B, int S, int D, int min_t, int n_valid_total,
                                  float loss_weight, float l1_weight, float cos_weight, bool compute_grad) {
    __shared__ float smem[8];
    const int row = static_cast<int>(blockIdx.x);
    const int total_rows = B * S;
    if (row >= total_rows) return;
    const int b = row / S;
    const int t = row % S;
    const int seq_start = d_loss_start_t ? d_loss_start_t[b] : 0;
    const int eff_min_t = (min_t > seq_start) ? min_t : seq_start;

    float* dhr = dh_pred ? (dh_pred + static_cast<size_t>(row) * D) : nullptr;
    if (t < eff_min_t) {
        if (compute_grad && dhr) {
            for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
                dhr[i] = 0.0f;
            }
        }
        return;
    }

    const float* pr = h_pred + static_cast<size_t>(row) * D;
    const __half* yr = h_tgt + static_cast<size_t>(row) * D;

    float np2 = 0.0f, ny2 = 0.0f, dot = 0.0f, l1 = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
        const float p = pr[i];
        const float y = __half2float(yr[i]);
        np2 = fmaf(p, p, np2);
        ny2 = fmaf(y, y, ny2);
        dot = fmaf(p, y, dot);
        const float diff = fabsf(p - y);
        l1 += (diff < 1.0f) ? (0.5f * diff * diff) : (diff - 0.5f);
    }
    const float sum_np2 = block_sum_f32(np2, smem);
    const float sum_ny2 = block_sum_f32(ny2, smem);
    const float sum_dot = block_sum_f32(dot, smem);
    const float sum_l1  = block_sum_f32(l1, smem);

    const float inv_np = rsqrtf(sum_np2 + 1e-8f);
    const float inv_ny = rsqrtf(sum_ny2 + 1e-8f);
    const float cos_sim = sum_dot * inv_np * inv_ny;

    if (threadIdx.x == 0 && d_metrics) {
        atomicAdd(d_metrics + 0, sum_l1 / static_cast<float>(D));
        atomicAdd(d_metrics + 1, cos_sim);
        atomicAdd(d_metrics + 8, 1.0f);
    }

    if (compute_grad && dhr) {
        const float denom = static_cast<float>(max(1, n_valid_total));
        const float inv_n_d = (loss_weight * l1_weight) / (denom * static_cast<float>(D));
        const float cos_scale = (loss_weight * cos_weight) / denom;
        const float c_p = cos_scale * cos_sim * (inv_np * inv_np);
        const float c_y = cos_scale * (inv_np * inv_ny);
        for (int i = static_cast<int>(threadIdx.x); i < D; i += static_cast<int>(blockDim.x)) {
            const float p = pr[i];
            const float y = __half2float(yr[i]);
            const float diff = p - y;
            const float g_l1 = (fabsf(diff) < 1.0f) ? diff : copysignf(1.0f, diff);
            dhr[i] = g_l1 * inv_n_d + (c_p * p - c_y * y);
        }
    }
}

// Exact 16,384-Way Soft-Target KL Divergence + Top-1/Top-2 Agreement with per-sequence loss_start_t masking!
__global__ void k_kl_logits_bwd(const float* __restrict__ pred_logits,
                                const float* __restrict__ tgt_logits,
                                const int32_t* __restrict__ hard_target_ids,
                                const int32_t* __restrict__ d_loss_start_t,
                                __half* __restrict__ d_pred_logits_f16,
                                float* __restrict__ d_kl_stats,
                                int n_rows, int vocab, int min_t, int S, int row_offset,
                                float inv_T, float grad_scale, bool compute_grad) {
    __shared__ float smem[8];
    __shared__ float smem_v1[8];
    __shared__ float smem_v2[8];
    __shared__ int32_t smem_i1[8];
    __shared__ int32_t smem_i2[8];
    __shared__ float smem_tv1[8];
    __shared__ int32_t smem_ti1[8];

    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int global_row = row_offset + r;
    const int b = global_row / S;
    const int t = global_row % S;
    const int seq_start = d_loss_start_t ? d_loss_start_t[b] : 0;
    const int eff_min_t = (min_t > seq_start) ? min_t : seq_start;

    __half* dl = d_pred_logits_f16 ? (d_pred_logits_f16 + static_cast<size_t>(r) * vocab) : nullptr;
    if (t < eff_min_t) {
        if (compute_grad && dl) {
            for (int j = static_cast<int>(threadIdx.x); j < vocab; j += static_cast<int>(blockDim.x)) {
                dl[j] = __float2half(0.0f);
            }
        }
        return;
    }

    const float* pr = pred_logits + static_cast<size_t>(r) * vocab;
    const float* tr = tgt_logits  + static_cast<size_t>(r) * vocab;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float best1 = -1e30f, best2 = -1e30f, tbest1 = -1e30f;
    int32_t idx1 = -1, idx2 = -1, tidx1 = -1;
    for (int j = tid; j < vocab; j += static_cast<int>(blockDim.x)) {
        const float pv = pr[j];
        if (pv > best1) {
            best2 = best1; idx2 = idx1;
            best1 = pv; idx1 = j;
        } else if (pv > best2) {
            best2 = pv; idx2 = j;
        }
        const float tv = tr[j];
        if (tv > tbest1) {
            tbest1 = tv; tidx1 = j;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ob1 = __shfl_xor_sync(0xFFFFFFFFu, best1, off);
        const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, idx1, off);
        const float ob2 = __shfl_xor_sync(0xFFFFFFFFu, best2, off);
        const int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, idx2, off);
        if (ob1 > best1) {
            best2 = fmaxf(best1, ob2);
            idx2 = (best1 >= ob2) ? idx1 : oi2;
            best1 = ob1;
            idx1 = oi1;
        } else if (ob1 > best2 && oi1 != idx1) {
            best2 = ob1;
            idx2 = oi1;
        }
        const float ot1 = __shfl_xor_sync(0xFFFFFFFFu, tbest1, off);
        const int32_t oti1 = __shfl_xor_sync(0xFFFFFFFFu, tidx1, off);
        if (ot1 > tbest1) {
            tbest1 = ot1;
            tidx1 = oti1;
        }
    }
    if (lane == 0) {
        smem_v1[wid] = best1; smem_i1[wid] = idx1;
        smem_v2[wid] = best2; smem_i2[wid] = idx2;
        smem_tv1[wid] = tbest1; smem_ti1[wid] = tidx1;
    }
    __syncthreads();
    if (tid == 0) {
        float g1 = -1e30f, g2 = -1e30f, gt1 = -1e30f;
        int32_t gi1 = -1, gi2 = -1, gti1 = -1;
        const int n_warps = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < n_warps; ++w) {
            const float w1 = smem_v1[w]; const int32_t wi1 = smem_i1[w];
            const float w2 = smem_v2[w]; const int32_t wi2 = smem_i2[w];
            if (w1 > g1) {
                g2 = g1; gi2 = gi1;
                g1 = w1; gi1 = wi1;
                if (w2 > g2) { g2 = w2; gi2 = wi2; }
            } else if (w1 > g2) {
                g2 = w1; gi2 = wi1;
            }
            if (smem_tv1[w] > gt1) {
                gt1 = smem_tv1[w];
                gti1 = smem_ti1[w];
            }
        }
        smem_v1[0] = g1; smem_i1[0] = gi1; smem_i2[0] = gi2;
        smem_tv1[0] = gt1; smem_ti1[0] = gti1;
    }
    __syncthreads();

    const float max_p = smem_v1[0];
    const float max_t = smem_tv1[0];

    float se_p = 0.0f, se_t = 0.0f;
    for (int j = tid; j < vocab; j += static_cast<int>(blockDim.x)) {
        se_p += expf((pr[j] - max_p) * inv_T);
        se_t += expf((tr[j] - max_t) * inv_T);
    }
    const float sum_ep = block_sum_f32(se_p, smem);
    const float sum_et = block_sum_f32(se_t, smem);
    const float log_zp = logf(sum_ep + 1e-12f);
    const float log_zt = logf(sum_et + 1e-12f);
    const float inv_sep = 1.0f / (sum_ep + 1e-12f);
    const float inv_set = 1.0f / (sum_et + 1e-12f);

    float kl_local = 0.0f;
    for (int j = tid; j < vocab; j += static_cast<int>(blockDim.x)) {
        const float lp = (pr[j] - max_p) * inv_T;
        const float lt = (tr[j] - max_t) * inv_T;
        const float pp = expf(lp) * inv_sep;
        const float pt = expf(lt) * inv_set;
        if (pt > 1e-12f) {
            kl_local += pt * ((lt - log_zt) - (lp - log_zp));
        }
        if (compute_grad && dl) {
            dl[j] = __float2half((pp - pt) * grad_scale);
        }
    }
    const float kl_row = block_sum_f32(kl_local, smem);

    if (tid == 0 && d_kl_stats) {
        const int32_t pi1 = smem_i1[0];
        const int32_t pi2 = smem_i2[0];
        const int32_t ti1 = smem_ti1[0];
        atomicAdd(d_kl_stats + 0, kl_row);
        atomicAdd(d_kl_stats + 1, 1.0f);
        if (pi1 == ti1) atomicAdd(d_kl_stats + 2, 1.0f);
        if (pi1 == ti1 || pi2 == ti1) atomicAdd(d_kl_stats + 3, 1.0f);
        if (hard_target_ids) {
            const int32_t h_tgt = hard_target_ids[r];
            if (h_tgt >= 0 && h_tgt < vocab) {
                atomicAdd(d_kl_stats + 5, 1.0f);
                if (pi1 == h_tgt) atomicAdd(d_kl_stats + 4, 1.0f);
            }
        }
    }
}

// Direct-latent shift for EAGLE-3 rollout step-(k+1) in d_e-dim space (ZERO 6656-d bottleneck!):
// For t < min_t: copy prev_gin[b, t]; for t >= min_t: copy prev_gout[b, t - 1]
__global__ void k_shift_latent_rollout_f32(const float* __restrict__ prev_gin,
                                           const float* __restrict__ prev_gout,
                                           float* __restrict__ next_gin,
                                           int B, int S, int E, int min_t) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(B) * S * E;
    if (idx >= tot) return;
    const int e = static_cast<int>(idx % E);
    const int64_t row = idx / E;
    const int t = static_cast<int>(row % S);
    const int b = static_cast<int>(row / S);
    if (t < min_t) {
        next_gin[idx] = prev_gin[idx];
    } else {
        const size_t src_off = (static_cast<size_t>(b) * S + (t - 1)) * E + e;
        next_gin[idx] = prev_gout[src_off];
    }
}

// Add BPTT gradient from rollout step-(k+1) d_gin into step-k d_gout in d_e-dim space:
// d_gout_prev[b, t - 1] += d_gin_next[b, t] for t >= min_t
__global__ void k_add_latent_bptt_f32(const float* __restrict__ d_gin_next,
                                      float* __restrict__ d_gout_prev,
                                      int B, int S, int E, int min_t) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(B) * S * E;
    if (idx >= tot) return;
    const int e = static_cast<int>(idx % E);
    const int64_t row = idx / E;
    const int t = static_cast<int>(row % S);
    const int b = static_cast<int>(row / S);
    if (t >= min_t) {
        const size_t dst_off = (static_cast<size_t>(b) * S + (t - 1)) * E + e;
        d_gout_prev[dst_off] += d_gin_next[idx];
    }
}

__global__ void k_grad_norm_sq(const float* __restrict__ g, float* __restrict__ d_norm_sq,
                               int64_t n, float inv_grad_scale) {
    __shared__ float smem[8];
    float s = 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = g[i] * inv_grad_scale;
        s = fmaf(v, v, s);
    }
    const float bsum = block_sum_f32(s, smem);
    if (threadIdx.x == 0) atomicAdd(d_norm_sq, bsum);
}

__global__ void k_adamw_step(float* __restrict__ w,
                             __half* __restrict__ w_f16,
                             const float* __restrict__ g,
                             float* __restrict__ m,
                             float* __restrict__ v,
                             const float* __restrict__ d_norm_sq,
                             int64_t n,
                             float lr, float wd, float beta1, float beta2,
                             float inv_bc1, float inv_bc2,
                             float inv_grad_scale, float max_grad_norm) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float norm = sqrtf(d_norm_sq[0]);
    const float clip = (norm > max_grad_norm && norm > 0.0f) ? (max_grad_norm / norm) : 1.0f;
    const float raw_g = g[i] * inv_grad_scale;
    const float gi = isfinite(raw_g) ? (raw_g * clip) : 0.0f;
    const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    const float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float m_hat = mi * inv_bc1;
    const float v_hat = vi * inv_bc2;
    float wi = w[i];
    wi = wi * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + 1e-8f));
    w[i] = wi;
    if (w_f16) w_f16[i] = __float2half(wi);
}

// ============================================================================
// Ultra-Fast L2-Cache-Resident INT8 DP4A & FP16 Inference Kernels (M = 1..16)
// ============================================================================

// Per-row symmetric INT8 weights x BlockQ8_1 activations via dp4a.s32.s32!
// 1 warp (32 lanes) per output row; 4 lanes per 32-elem BlockQ8_1 -> 256B coalesced loads!
// Requires K % 32 == 0. Supports optional residual add (ADD_RES) or accumulate (ACC_OUT).
template <int MAX_M, bool ADD_RES, bool ACC_OUT>
__global__ void k_eagle_i8_gemv(const int8_t* __restrict__ W_i8,
                                const float* __restrict__ W_sc,
                                const kernels::BlockQ8_1* __restrict__ X_q8,
                                const float* __restrict__ res,
                                float* __restrict__ Y,
                                int M, int N, int K) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    if (row >= N) return;

    const int nb = K >> 5;
    const int blk_off = lane >> 1;  // 0..15 (2 lanes per 32-elem BlockQ8_1 -> 512B coalesced W loads!)
    const int half    = lane & 1;   // 0..1 (16 bytes = int4 W, 2x aligned int2 X -> 4x dp4a!)
    const int4* wr4 = reinterpret_cast<const int4*>(W_i8 + static_cast<size_t>(row) * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = blk_off; b < nb; b += 16) {
        const int4 w4 = __ldg(wr4 + (b << 1) + half);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const kernels::BlockQ8_1* xb = X_q8 + static_cast<size_t>(m) * nb + b;
                const float xd = __ldg(&xb->d);
                const int2* xq2 = reinterpret_cast<const int2*>(xb->qs) + (half << 1);
                const int2 xa = __ldg(xq2);
                const int2 xb2 = __ldg(xq2 + 1);
                int32_t dp = __dp4a(w4.x, xa.x, __dp4a(w4.y, xa.y, 0));
                dp = __dp4a(w4.z, xb2.x, __dp4a(w4.w, xb2.y, dp));
                acc[m] = fmaf(xd, static_cast<float>(dp), acc[m]);
            }
        }
    }

    const float ws = __ldg(W_sc + row);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_sum_f32(acc[m]) * ws;
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m) * N + row;
                if constexpr (ADD_RES) {
                    Y[out_idx] = sum + res[out_idx];
                } else if constexpr (ACC_OUT) {
                    Y[out_idx] += sum;
                } else {
                    Y[out_idx] = sum;
                }
            }
        }
    }
}

void launch_eagle_i8_gemv(const int8_t* W_i8, const float* W_sc,
                          const kernels::BlockQ8_1* X_q8,
                          const float* res, float* Y,
                          int M, int N, int K,
                          bool add_res, bool acc_out, cudaStream_t stream) {
    const int warps = (N <= 256) ? 4 : 8;
    const unsigned int grid = static_cast<unsigned int>((N + warps - 1) / warps);
    const unsigned int block = static_cast<unsigned int>(warps * 32);
    auto dispatch = [&](auto max_m_tag) {
        constexpr int MM = decltype(max_m_tag)::value;
        if (add_res)      k_eagle_i8_gemv<MM, true,  false><<<grid, block, 0, stream>>>(W_i8, W_sc, X_q8, res,     Y, M, N, K);
        else if (acc_out) k_eagle_i8_gemv<MM, false, true ><<<grid, block, 0, stream>>>(W_i8, W_sc, X_q8, nullptr, Y, M, N, K);
        else              k_eagle_i8_gemv<MM, false, false><<<grid, block, 0, stream>>>(W_i8, W_sc, X_q8, nullptr, Y, M, N, K);
    };
    if (M == 1)      dispatch(std::integral_constant<int, 1>{});
    else if (M <= 4) dispatch(std::integral_constant<int, 4>{});
    else if (M <= 8) dispatch(std::integral_constant<int, 8>{});
    else             dispatch(std::integral_constant<int, 16>{});
}

// Fused QKV INT8 DP4A GEMV: reads X_q8 once from L1/L2 across [Wq; Wk; Wv] in 1 launch!
template <int MAX_M>
__global__ void k_eagle_i8_gemv_qkv(const int8_t* __restrict__ Wq, const float* __restrict__ Sq,
                                    const int8_t* __restrict__ Wk, const float* __restrict__ Sk,
                                    const int8_t* __restrict__ Wv, const float* __restrict__ Sv,
                                    const kernels::BlockQ8_1* __restrict__ X_q8,
                                    float* __restrict__ Q, float* __restrict__ K_out, float* __restrict__ V,
                                    int M, int Qdim, int KVdim, int K) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int g_row = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    const int total_n = Qdim + KVdim + KVdim;
    if (g_row >= total_n) return;

    const int8_t* W_ptr = nullptr;
    const float*  S_ptr = nullptr;
    float*        Y_ptr = nullptr;
    int row = 0;
    int N_out = 0;
    if (g_row < Qdim) {
        W_ptr = Wq; S_ptr = Sq; Y_ptr = Q; row = g_row; N_out = Qdim;
    } else if (g_row < Qdim + KVdim) {
        W_ptr = Wk; S_ptr = Sk; Y_ptr = K_out; row = g_row - Qdim; N_out = KVdim;
    } else {
        W_ptr = Wv; S_ptr = Sv; Y_ptr = V; row = g_row - Qdim - KVdim; N_out = KVdim;
    }

    const int nb = K >> 5;
    const int blk_off = lane >> 1;
    const int half    = lane & 1;
    const int4* wr4 = reinterpret_cast<const int4*>(W_ptr + static_cast<size_t>(row) * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = blk_off; b < nb; b += 16) {
        const int4 w4 = __ldg(wr4 + (b << 1) + half);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const kernels::BlockQ8_1* xb = X_q8 + static_cast<size_t>(m) * nb + b;
                const float xd = __ldg(&xb->d);
                const int2* xq2 = reinterpret_cast<const int2*>(xb->qs) + (half << 1);
                const int2 xa = __ldg(xq2);
                const int2 xb2 = __ldg(xq2 + 1);
                int32_t dp = __dp4a(w4.x, xa.x, __dp4a(w4.y, xa.y, 0));
                dp = __dp4a(w4.z, xb2.x, __dp4a(w4.w, xb2.y, dp));
                acc[m] = fmaf(xd, static_cast<float>(dp), acc[m]);
            }
        }
    }

    const float ws = __ldg(S_ptr + row);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_sum_f32(acc[m]) * ws;
            if (lane == 0) Y_ptr[static_cast<size_t>(m) * N_out + row] = sum;
        }
    }
}

void launch_eagle_i8_gemv_qkv(const int8_t* Wq, const float* Sq,
                              const int8_t* Wk, const float* Sk,
                              const int8_t* Wv, const float* Sv,
                              const kernels::BlockQ8_1* X_q8,
                              float* Q, float* K_out, float* V,
                              int M, int Qdim, int KVdim, int K, cudaStream_t stream) {
    constexpr int kWarps = 8;
    const int total_n = Qdim + KVdim + KVdim;
    const unsigned int grid = static_cast<unsigned int>((total_n + kWarps - 1) / kWarps);
    const unsigned int block = kWarps * 32;
    if (M == 1)      k_eagle_i8_gemv_qkv<1><<<grid, block, 0, stream>>>(Wq, Sq, Wk, Sk, Wv, Sv, X_q8, Q, K_out, V, M, Qdim, KVdim, K);
    else if (M <= 4) k_eagle_i8_gemv_qkv<4><<<grid, block, 0, stream>>>(Wq, Sq, Wk, Sk, Wv, Sv, X_q8, Q, K_out, V, M, Qdim, KVdim, K);
    else if (M <= 8) k_eagle_i8_gemv_qkv<8><<<grid, block, 0, stream>>>(Wq, Sq, Wk, Sk, Wv, Sv, X_q8, Q, K_out, V, M, Qdim, KVdim, K);
    else             k_eagle_i8_gemv_qkv<16><<<grid, block, 0, stream>>>(Wq, Sq, Wk, Sk, Wv, Sv, X_q8, Q, K_out, V, M, Qdim, KVdim, K);
}

// Fused Gate+Up INT8 DP4A GEMV: reads X_q8 once across [W_gate; W_up] in 1 launch!
template <int MAX_M>
__global__ void k_eagle_i8_gemv_dual(const int8_t* __restrict__ Wa, const float* __restrict__ Sa,
                                     const int8_t* __restrict__ Wb, const float* __restrict__ Sb,
                                     const kernels::BlockQ8_1* __restrict__ X_q8,
                                     float* __restrict__ Ya, float* __restrict__ Yb,
                                     int M, int N, int K) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int g_row = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    if (g_row >= 2 * N) return;

    const bool is_b = (g_row >= N);
    const int row = is_b ? (g_row - N) : g_row;
    const int8_t* W_ptr = is_b ? Wb : Wa;
    const float*  S_ptr = is_b ? Sb : Sa;
    float*        Y_ptr = is_b ? Yb : Ya;

    const int nb = K >> 5;
    const int blk_off = lane >> 1;
    const int half    = lane & 1;
    const int4* wr4 = reinterpret_cast<const int4*>(W_ptr + static_cast<size_t>(row) * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = blk_off; b < nb; b += 16) {
        const int4 w4 = __ldg(wr4 + (b << 1) + half);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const kernels::BlockQ8_1* xb = X_q8 + static_cast<size_t>(m) * nb + b;
                const float xd = __ldg(&xb->d);
                const int2* xq2 = reinterpret_cast<const int2*>(xb->qs) + (half << 1);
                const int2 xa = __ldg(xq2);
                const int2 xb2 = __ldg(xq2 + 1);
                int32_t dp = __dp4a(w4.x, xa.x, __dp4a(w4.y, xa.y, 0));
                dp = __dp4a(w4.z, xb2.x, __dp4a(w4.w, xb2.y, dp));
                acc[m] = fmaf(xd, static_cast<float>(dp), acc[m]);
            }
        }
    }

    const float ws = __ldg(S_ptr + row);
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_sum_f32(acc[m]) * ws;
            if (lane == 0) Y_ptr[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

void launch_eagle_i8_gemv_dual(const int8_t* Wa, const float* Sa,
                               const int8_t* Wb, const float* Sb,
                               const kernels::BlockQ8_1* X_q8,
                               float* Ya, float* Yb,
                               int M, int N, int K, cudaStream_t stream) {
    constexpr int kWarps = 8;
    const unsigned int grid = static_cast<unsigned int>((2 * N + kWarps - 1) / kWarps);
    const unsigned int block = kWarps * 32;
    if (M == 1)      k_eagle_i8_gemv_dual<1><<<grid, block, 0, stream>>>(Wa, Sa, Wb, Sb, X_q8, Ya, Yb, M, N, K);
    else if (M <= 4) k_eagle_i8_gemv_dual<4><<<grid, block, 0, stream>>>(Wa, Sa, Wb, Sb, X_q8, Ya, Yb, M, N, K);
    else if (M <= 8) k_eagle_i8_gemv_dual<8><<<grid, block, 0, stream>>>(Wa, Sa, Wb, Sb, X_q8, Ya, Yb, M, N, K);
    else             k_eagle_i8_gemv_dual<16><<<grid, block, 0, stream>>>(Wa, Sa, Wb, Sb, X_q8, Ya, Yb, M, N, K);
}

// Wave-11 Fused 3-Stream RMSNorm -> BlockQ8_1 (h_low, h_mid, h_high in 1 launch!)
__global__ void k_eagle_rms_norm3_to_q8_1(const float* __restrict__ h0,
                                          const float* __restrict__ h1,
                                          const float* __restrict__ h2,
                                          kernels::BlockQ8_1* __restrict__ out_q8,
                                          int M, int D, float eps) {
    __shared__ float smem[8];
    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= 3 * M) return;
    const int slot = blk / M;
    const int row  = blk % M;
    const float* base = (slot == 0) ? h0 : ((slot == 1) ? h1 : h2);
    const float* xr = base + static_cast<size_t>(row) * static_cast<size_t>(D);

    const int tid = static_cast<int>(threadIdx.x);
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __ldg(xr + i);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_sum_f32(ss, smem) / static_cast<float>(D) + eps);

    const int nb = D >> 5;
    kernels::BlockQ8_1* qrow = out_q8 + static_cast<size_t>(blk) * static_cast<size_t>(nb);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    for (int b = wid; b < nb; b += 8) {
        const int idx = (b << 5) + lane;
        const float val = __ldg(xr + idx) * inv_rms;
        const float amax = warp_max_f32(fabsf(val));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const float qs = warp_sum_f32(static_cast<float>(q));
        qrow[b].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            qrow[b].d = d;
            qrow[b].s = d * qs;
        }
    }
}

// Wave-11 Fused 3-Layer Feature Fusion GEMV: Y = W0 @ X0 + W1 @ X1 + W2 @ X2 in 1 launch (writes Y ONCE!)
template <int MAX_M>
__global__ void k_eagle_i8_gemv_fuse3(const int8_t* __restrict__ W0, const float* __restrict__ S0,
                                      const int8_t* __restrict__ W1, const float* __restrict__ S1,
                                      const int8_t* __restrict__ W2, const float* __restrict__ S2,
                                      const kernels::BlockQ8_1* __restrict__ X3_q8,
                                      float* __restrict__ Y,
                                      int m_base, int M_cur, int M_stride, int N, int K) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    if (row >= N) return;

    const int nb = K >> 5;
    const int blk_off = lane >> 1;
    const int half    = lane & 1;

    float tot[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) tot[m] = 0.0f;

    auto accum_stream = [&](const int8_t* W, const float* S, int s_idx) {
        const int4* wr4 = reinterpret_cast<const int4*>(W + static_cast<size_t>(row) * static_cast<size_t>(K));
        const kernels::BlockQ8_1* xs = X3_q8 + static_cast<size_t>(s_idx * M_stride + m_base) * static_cast<size_t>(nb);
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int b = blk_off; b < nb; b += 16) {
            const int4 w4 = __ldg(wr4 + (b << 1) + half);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M_cur) {
                    const kernels::BlockQ8_1* xb = xs + static_cast<size_t>(m) * static_cast<size_t>(nb) + b;
                    const float xd = __ldg(&xb->d);
                    const int2* xq2 = reinterpret_cast<const int2*>(xb->qs) + (half << 1);
                    const int2 xa = __ldg(xq2);
                    const int2 xb2 = __ldg(xq2 + 1);
                    int32_t dp = __dp4a(w4.x, xa.x, __dp4a(w4.y, xa.y, 0));
                    dp = __dp4a(w4.z, xb2.x, __dp4a(w4.w, xb2.y, dp));
                    acc[m] = fmaf(xd, static_cast<float>(dp), acc[m]);
                }
            }
        }
        const float ws = __ldg(S + row);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M_cur) tot[m] = fmaf(warp_sum_f32(acc[m]), ws, tot[m]);
        }
    };

    accum_stream(W0, S0, 0);
    accum_stream(W1, S1, 1);
    accum_stream(W2, S2, 2);

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M_cur) Y[static_cast<size_t>(m_base + m) * static_cast<size_t>(N) + row] = tot[m];
        }
    }
}

void launch_eagle_i8_gemv_fuse3(const int8_t* W0, const float* S0,
                                const int8_t* W1, const float* S1,
                                const int8_t* W2, const float* S2,
                                const kernels::BlockQ8_1* X3_q8,
                                float* Y, int M, int N, int K, cudaStream_t stream) {
    constexpr int kWarps = 8;
    const unsigned int grid = static_cast<unsigned int>((N + kWarps - 1) / kWarps);
    const unsigned int block = kWarps * 32;
    if (M == 1) {
        k_eagle_i8_gemv_fuse3<1><<<grid, block, 0, stream>>>(W0, S0, W1, S1, W2, S2, X3_q8, Y, 0, 1, 1, N, K);
    } else if (M <= 4) {
        k_eagle_i8_gemv_fuse3<4><<<grid, block, 0, stream>>>(W0, S0, W1, S1, W2, S2, X3_q8, Y, 0, M, M, N, K);
    } else {
        for (int mb = 0; mb < M; mb += 8) {
            const int mc = std::min(8, M - mb);
            k_eagle_i8_gemv_fuse3<8><<<grid, block, 0, stream>>>(W0, S0, W1, S1, W2, S2, X3_q8, Y, mb, mc, M, N, K);
        }
    }
}

// Wave-11 Fused Gate + Up + SwiGLU -> BlockQ8_1 Kernel (1 CTA = 32 FFN rows = 1 BlockQ8_1!)
// 8 lanes per row (4 rows/warp x 8 warps = 32 rows/CTA): 100% active lanes, 128B coalesced W loads,
// shared-memory broadcast of X_q8, ZERO global d_gate / d_up round-trips, eliminates SwiGLU launch!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_eagle_i8_gemv_swiglu_q8_1(
    const int8_t* __restrict__ Wg, const float* __restrict__ Sg,
    const int8_t* __restrict__ Wu, const float* __restrict__ Su,
    const kernels::BlockQ8_1* __restrict__ X_q8,
    kernels::BlockQ8_1* __restrict__ out_q8,
    int M, int FF, int K) {
    extern __shared__ uint8_t s_raw[];
    auto* s_x = reinterpret_cast<kernels::BlockQ8_1*>(s_raw);

    const int nb = K >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int sub_wid = lane >> 3;
    const int sub_lane = lane & 7;
    const int loc_row = wid * 4 + sub_wid; // 0..31
    const int row = static_cast<int>(blockIdx.x) * 32 + loc_row;

    const auto* x_src = reinterpret_cast<const uint32_t*>(X_q8);
    auto* x_dst = reinterpret_cast<uint32_t*>(s_x);
    const int x_words = static_cast<int>((static_cast<size_t>(M) * static_cast<size_t>(nb) * sizeof(kernels::BlockQ8_1)) >> 2);
    for (int i = tid; i < x_words; i += 256) {
        x_dst[i] = __ldg(x_src + i);
    }
    __syncthreads();

    float acc_g[MAX_M];
    float acc_u[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    if (row < FF) {
        const int n_chunks = K >> 4; // 16 bytes per chunk; 8 lanes = 128B exact cache line!
        const int4* wg4 = reinterpret_cast<const int4*>(Wg + static_cast<size_t>(row) * static_cast<size_t>(K));
        const int4* wu4 = reinterpret_cast<const int4*>(Wu + static_cast<size_t>(row) * static_cast<size_t>(K));
        for (int c = sub_lane; c < n_chunks; c += 8) {
            const int b = c >> 1;
            const int half = c & 1;
            const int4 wg = __ldg(wg4 + c);
            const int4 wu = __ldg(wu4 + c);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const kernels::BlockQ8_1& xb = s_x[m * nb + b];
                    const int* xw = reinterpret_cast<const int*>(xb.qs) + (half << 2);
                    const int x0 = xw[0], x1 = xw[1], x2 = xw[2], x3 = xw[3];
                    int32_t dpg = __dp4a(wg.x, x0, __dp4a(wg.y, x1, 0));
                    dpg = __dp4a(wg.z, x2, __dp4a(wg.w, x3, dpg));
                    int32_t dpu = __dp4a(wu.x, x0, __dp4a(wu.y, x1, 0));
                    dpu = __dp4a(wu.z, x2, __dp4a(wu.w, x3, dpu));
                    acc_g[m] = fmaf(xb.d, static_cast<float>(dpg), acc_g[m]);
                    acc_u[m] = fmaf(xb.d, static_cast<float>(dpu), acc_u[m]);
                }
            }
        }
    }

    __shared__ float s_act[MAX_M][32];
    const float wsg = (row < FF) ? __ldg(Sg + row) : 0.0f;
    const float wsu = (row < FF) ? __ldg(Su + row) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float gv = subwarp8_sum_f32(acc_g[m]) * wsg;
            const float uv = subwarp8_sum_f32(acc_u[m]) * wsu;
            if (sub_lane == 0) {
                s_act[m][loc_row] = (row < FF) ? ((gv / (1.0f + __expf(-gv))) * uv) : 0.0f;
            }
        }
    }
    __syncthreads();

    const int nb_ff = FF >> 5;
    for (int m = wid; m < M; m += 8) {
        const float val = s_act[m][lane];
        const float amax = warp_max_f32(fabsf(val));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const float qs = warp_sum_f32(static_cast<float>(q));
        const size_t dst_blk = static_cast<size_t>(m) * static_cast<size_t>(nb_ff) + static_cast<size_t>(blockIdx.x);
        out_q8[dst_blk].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            out_q8[dst_blk].d = d;
            out_q8[dst_blk].s = d * qs;
        }
    }
}

bool launch_eagle_i8_gemv_swiglu_q8_1(const int8_t* Wg, const float* Sg,
                                      const int8_t* Wu, const float* Su,
                                      const kernels::BlockQ8_1* X_q8,
                                      kernels::BlockQ8_1* out_q8,
                                      int M, int FF, int K, cudaStream_t stream) {
    if ((FF & 31) != 0 || (K & 31) != 0 || M > 8) return false;
    const size_t smem = static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * sizeof(kernels::BlockQ8_1);
    if (smem > 40u * 1024u) return false;
    const unsigned int grid = static_cast<unsigned int>(FF >> 5);
    if (M == 1)      k_eagle_i8_gemv_swiglu_q8_1<1><<<grid, 256, smem, stream>>>(Wg, Sg, Wu, Su, X_q8, out_q8, M, FF, K);
    else if (M <= 4) k_eagle_i8_gemv_swiglu_q8_1<4><<<grid, 256, smem, stream>>>(Wg, Sg, Wu, Su, X_q8, out_q8, M, FF, K);
    else             k_eagle_i8_gemv_swiglu_q8_1<8><<<grid, 256, smem, stream>>>(Wg, Sg, Wu, Su, X_q8, out_q8, M, FF, K);
    return true;
}

// Wave-11 CUDA-Graph-friendly branch latent gather: d_g_in[b, :] = d_spine_g[d_src_step[b], :]
__global__ void k_eagle_gather_spine_g(const float* __restrict__ d_spine_g,
                                       const int32_t* __restrict__ d_src_step,
                                       float* __restrict__ d_g_in,
                                       int n_br, int E) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= n_br) return;
    const int s = d_src_step[b];
    const float* src = d_spine_g + static_cast<size_t>(s) * static_cast<size_t>(E);
    float* dst = d_g_in + static_cast<size_t>(b) * static_cast<size_t>(E);
    const int e4 = E >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = static_cast<int>(threadIdx.x); i < e4; i += static_cast<int>(blockDim.x)) {
        dst4[i] = __ldg(src4 + i);
    }
}

// FP16 fallback GEMV (when SONIC_EAGLE_FP16=1)
template <int MAX_M, bool ADD_RES, bool ACC_OUT>
__global__ void k_eagle_f16_gemv(const __half* __restrict__ W,
                                 const float* __restrict__ X,
                                 const float* __restrict__ res,
                                 float* __restrict__ Y,
                                 int M, int N, int K) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    if (row >= N) return;

    const int k8 = K >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int j = lane; j < k8; j += 32) {
        const uint4 wv = __ldg(wr + j);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&wv.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&wv.y);
        const __half2 h2 = *reinterpret_cast<const __half2*>(&wv.z);
        const __half2 h3 = *reinterpret_cast<const __half2*>(&wv.w);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);

        const int k_off = j << 3;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xa = __ldg(reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + k_off));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + k_off + 4));
                acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc[m]))));
                acc[m] = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float sum = warp_sum_f32(acc[m]);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m) * N + row;
                if constexpr (ADD_RES) {
                    Y[out_idx] = sum + res[out_idx];
                } else if constexpr (ACC_OUT) {
                    Y[out_idx] += sum;
                } else {
                    Y[out_idx] = sum;
                }
            }
        }
    }
}

void launch_eagle_f16_gemv(const __half* W, const float* X, const float* res, float* Y,
                           int M, int N, int K, bool add_res, bool acc_out, cudaStream_t stream) {
    constexpr int kWarps = 8;
    const unsigned int grid = static_cast<unsigned int>((N + kWarps - 1) / kWarps);
    const unsigned int block = kWarps * 32;
    auto dispatch = [&](auto max_m_tag) {
        constexpr int MM = decltype(max_m_tag)::value;
        if (add_res)      k_eagle_f16_gemv<MM, true,  false><<<grid, block, 0, stream>>>(W, X, res,     Y, M, N, K);
        else if (acc_out) k_eagle_f16_gemv<MM, false, true ><<<grid, block, 0, stream>>>(W, X, nullptr, Y, M, N, K);
        else              k_eagle_f16_gemv<MM, false, false><<<grid, block, 0, stream>>>(W, X, nullptr, Y, M, N, K);
    };
    if (M == 1)      dispatch(std::integral_constant<int, 1>{});
    else if (M <= 4) dispatch(std::integral_constant<int, 4>{});
    else if (M <= 8) dispatch(std::integral_constant<int, 8>{});
    else             dispatch(std::integral_constant<int, 16>{});
}

__global__ void k_eagle_rope_kv_write(float* __restrict__ Q,
                                      float* __restrict__ K,
                                      const float* __restrict__ V,
                                      __half* __restrict__ kv_k,
                                      __half* __restrict__ kv_v,
                                      const int32_t* __restrict__ d_pos,
                                      int pos_scalar,
                                      int pos_offset,
                                      int M, int H, int Hkv, int max_ctx,
                                      float freq_base, bool write_main_kv, int br_sub_offset) {
    const int half = 32;
    const int i = static_cast<int>(threadIdx.x);
    if (i >= half) return;
    const int idx = static_cast<int>(blockIdx.x);
    const int total_h = H + Hkv;
    const int m = idx / total_h;
    const int h_all = idx % total_h;
    if (m >= M) return;

    const int pos = (d_pos ? d_pos[m] : pos_scalar) + pos_offset;
    const float exponent = -static_cast<float>(2 * i) / 64.0f;
    const float theta = static_cast<float>(pos) * powf(freq_base, exponent);
    float s_val = 0.0f, c_val = 0.0f;
    sincosf(theta, &s_val, &c_val);

    if (h_all < H) {
        const size_t q_off = (static_cast<size_t>(m) * H + h_all) * 64;
        const float a = Q[q_off + i];
        const float b = Q[q_off + i + 32];
        Q[q_off + i]      = a * c_val - b * s_val;
        Q[q_off + i + 32] = a * s_val + b * c_val;
    } else {
        const int kv_h = h_all - H;
        const size_t k_off = (static_cast<size_t>(m) * Hkv + kv_h) * 64;
        const float a = K[k_off + i];
        const float b = K[k_off + i + 32];
        const float ka = a * c_val - b * s_val;
        const float kb = a * s_val + b * c_val;
        K[k_off + i]      = ka;
        K[k_off + i + 32] = kb;

        if (write_main_kv) {
            if (pos >= 0 && pos < max_ctx) {
                const size_t dst = (static_cast<size_t>(pos) * Hkv + kv_h) * 64;
                kv_k[dst + i]      = __float2half(ka);
                kv_k[dst + i + 32] = __float2half(kb);
                kv_v[dst + i]      = __float2half(V[k_off + i]);
                kv_v[dst + i + 32] = __float2half(V[k_off + i + 32]);
            }
        } else {
            const size_t dst = (static_cast<size_t>(br_sub_offset + m) * Hkv + kv_h) * 64;
            kv_k[dst + i]      = __float2half(ka);
            kv_k[dst + i + 32] = __float2half(kb);
            kv_v[dst + i]      = __float2half(V[k_off + i]);
            kv_v[dst + i + 32] = __float2half(V[k_off + i + 32]);
        }
    }
}

__global__ void k_eagle_gqa_infer(const float* __restrict__ Q,
                                  const __half* __restrict__ main_k,
                                  const __half* __restrict__ main_v,
                                  const __half* __restrict__ br_k,
                                  const __half* __restrict__ br_v,
                                  const int32_t* __restrict__ d_kv_len,
                                  int kv_len_scalar,
                                  int kv_len_offset,
                                  float* __restrict__ O,
                                  kernels::BlockQ8_1* __restrict__ O_q8,
                                  int M, int H, int Hkv, int n_br_steps, float scale) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + wid;
    if (idx >= M * H) return;

    const int m = idx / H;
    const int h = idx % H;
    const int kv_h = h / (H / Hkv);
    const int kv_len = (d_kv_len ? d_kv_len[m] : kv_len_scalar) + kv_len_offset;

    const size_t q_off = (static_cast<size_t>(m) * H + h) * 64;
    const float q0 = Q[q_off + lane];
    const float q1 = Q[q_off + lane + 32];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    auto attend_slot = [&](const __half* k_ptr, const __half* v_ptr) {
        const float k0 = __half2float(k_ptr[lane]);
        const float k1 = __half2float(k_ptr[lane + 32]);
        float s = warp_sum_f32(q0 * k0 + q1 * k1) * scale;
        const float m_new = fmaxf(m_max, s);
        const float alpha = expf(m_max - m_new);
        const float p = expf(s - m_new);
        o0 = fmaf(p, __half2float(v_ptr[lane]), o0 * alpha);
        o1 = fmaf(p, __half2float(v_ptr[lane + 32]), o1 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    };

    for (int pos = 0; pos < kv_len; ++pos) {
        const size_t off = (static_cast<size_t>(pos) * Hkv + kv_h) * 64;
        attend_slot(main_k + off, main_v + off);
    }
    for (int sub = 0; sub < n_br_steps; ++sub) {
        const size_t off = (static_cast<size_t>(sub * M + m) * Hkv + kv_h) * 64;
        attend_slot(br_k + off, br_v + off);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float v0 = o0 * inv_l;
    const float v1 = o1 * inv_l;
    if (O_q8) {
        const size_t blk_base = (static_cast<size_t>(m) * H + h) * 2u;
        auto emit_blk = [&](size_t blk_idx, float val) {
            const float amax = warp_max_f32(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const float qs = warp_sum_f32(static_cast<float>(q));
            O_q8[blk_idx].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                O_q8[blk_idx].d = d;
                O_q8[blk_idx].s = d * qs;
            }
        };
        emit_blk(blk_base + 0u, v0);
        emit_blk(blk_base + 1u, v1);
    } else {
        O[q_off + lane]      = v0;
        O[q_off + lane + 32] = v1;
    }
}

// ============================================================================
// Wave-7 Algebraic Fused Draft Head (W_fused = (W_hot @ W_out) * logit_scale)
// & Precomputed Host E_proj_table Kernels
// ============================================================================

// Transpose FP16 [D, E] -> FP32 [E, D] (for optional WHT-64 rotation along D)
__global__ void k_transpose_f16_to_f32(const __half* __restrict__ src,
                                       float* __restrict__ dst,
                                       int D, int E) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(D) * static_cast<int64_t>(E);
    if (idx >= total) return;
    const int d = static_cast<int>(idx / E);
    const int e = static_cast<int>(idx % E);
    dst[static_cast<size_t>(e) * D + d] = __half2float(src[idx]);
}

// Fused rms_norm(g_in, g_norm) + f16(e_proj) + b_fc -> x_cur AND optional next attn_norm -> d_q8_e in ONE launch!
// Wave-11 fast path (E <= 1024, E % 4 == 0): issues ONE coalesced uint2 PCIe load of e_proj BEFORE
// the g_in RMS reduction so PCIe round-trip latency is 100% hidden behind block_sum_f32!
__global__ void k_rms_norm_add_f16_bias(const float* __restrict__ g_in,
                                        const float* __restrict__ g_norm,
                                        const __half* __restrict__ e_proj_f16,
                                        const int32_t* __restrict__ d_row_idx,
                                        int scalar_row_idx,
                                        const float* __restrict__ b_fc,
                                        const float* __restrict__ attn_norm,
                                        float* __restrict__ x_out,
                                        kernels::BlockQ8_1* __restrict__ q8_out,
                                        int M, int E, float eps) {
    __shared__ float smem[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;
    const float* gr = g_in + static_cast<size_t>(row) * static_cast<size_t>(E);
    const int e_row = d_row_idx ? d_row_idx[row] : ((scalar_row_idx >= 0) ? scalar_row_idx : row);
    const __half* er = e_proj_f16 + static_cast<size_t>(e_row) * static_cast<size_t>(E);
    float* xr = x_out + static_cast<size_t>(row) * static_cast<size_t>(E);

    const int tid = static_cast<int>(threadIdx.x);
    float ss_x = 0.0f;

    if (E <= 1024 && (E & 3) == 0) {
        const int e4 = E >> 2;
        float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 bf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint2  e4_raw = make_uint2(0u, 0u);
        float ss = 0.0f;
        if (tid < e4) {
            // Issue coalesced 8B PCIe load of e_proj FIRST so it overlaps with g_in RMSNorm reduction!
            e4_raw = __ldg(reinterpret_cast<const uint2*>(er) + tid);
            gv = __ldg(reinterpret_cast<const float4*>(gr) + tid);
            gn = __ldg(reinterpret_cast<const float4*>(g_norm) + tid);
            bf = __ldg(reinterpret_cast<const float4*>(b_fc) + tid);
            ss = fmaf(gv.x, gv.x, fmaf(gv.y, gv.y, fmaf(gv.z, gv.z, gv.w * gv.w)));
        }
        const float inv_rms = rsqrtf(block_sum_f32(ss, smem) / static_cast<float>(E) + eps);
        if (tid < e4) {
            __half2 h0, h1;
            memcpy(&h0, &e4_raw.x, sizeof(h0));
            memcpy(&h1, &e4_raw.y, sizeof(h1));
            const float2 ef0 = __half22float2(h0);
            const float2 ef1 = __half22float2(h1);
            float4 xv;
            xv.x = fmaf(gv.x * inv_rms, gn.x, ef0.x + bf.x);
            xv.y = fmaf(gv.y * inv_rms, gn.y, ef0.y + bf.y);
            xv.z = fmaf(gv.z * inv_rms, gn.z, ef1.x + bf.z);
            xv.w = fmaf(gv.w * inv_rms, gn.w, ef1.y + bf.w);
            reinterpret_cast<float4*>(xr)[tid] = xv;
            ss_x = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        }
    } else {
        float ss = 0.0f;
        for (int i = tid; i < E; i += static_cast<int>(blockDim.x)) {
            const float v = gr[i];
            ss = fmaf(v, v, ss);
        }
        const float inv_rms = rsqrtf(block_sum_f32(ss, smem) / static_cast<float>(E) + eps);
        for (int i = tid; i < E; i += static_cast<int>(blockDim.x)) {
            const float xv = fmaf(gr[i] * inv_rms, g_norm[i], __half2float(er[i]) + b_fc[i]);
            xr[i] = xv;
            ss_x = fmaf(xv, xv, ss_x);
        }
    }

    if (q8_out && attn_norm) {
        const float inv_rms_x = rsqrtf(block_sum_f32(ss_x, smem) / static_cast<float>(E) + eps);
        const int nb = E >> 5;
        kernels::BlockQ8_1* qrow = q8_out + static_cast<size_t>(row) * static_cast<size_t>(nb);
        const int lane = tid & 31;
        const int wid  = tid >> 5;
        for (int b = wid; b < nb; b += 8) {
            const int idx = (b << 5) + lane;
            const float val = xr[idx] * inv_rms_x * __ldg(attn_norm + idx);
            const float amax = warp_max_f32(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const float qs = warp_sum_f32(static_cast<float>(q));
            qrow[b].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                qrow[b].d = d;
                qrow[b].s = d * qs;
            }
        }
    }
}

// Chunked row-slice dequantizers for Hot-LM head (strictly <= 52 MiB temp buffer for 4096 rows!)
__device__ __forceinline__ uint32_t eagle_vq8_sign_mask4(uint32_t s4) {
    return ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
}
__device__ __forceinline__ uint32_t eagle_vq8_apply_signs(uint32_t mag_u8x4, uint32_t xmask) {
    const uint32_t neg_m = (0x80808080u - mag_u8x4) ^ 0x80808080u;
    return (xmask & neg_m) | (~xmask & mag_u8x4);
}

template <int GROUP_SIZE>
__global__ void k_dequant_hot_vq8_slice_f16(const uint32_t* __restrict__ W_cb,
                                            const uint4* __restrict__ W_codes_u4,
                                            const uint8_t* __restrict__ W_qsc,
                                            const float* __restrict__ W_row_sc,
                                            __half* __restrict__ dst_f16,
                                            int r0, int rc, int K) {
    __shared__ uint2 s_cb[256];
    for (int i = static_cast<int>(threadIdx.x); i < 256; i += static_cast<int>(blockDim.x)) {
        s_cb[i] = make_uint2(__ldg(W_cb + i), __ldg(W_cb + 256 + i));
    }
    __syncthreads();

    const int n_grp64 = K >> 6;
    const size_t total_g64 = static_cast<size_t>(rc) * static_cast<size_t>(n_grp64);
    const size_t loc_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_g >= total_g64) return;

    const size_t loc_row = loc_g / static_cast<size_t>(n_grp64);
    const size_t g64     = loc_g % static_cast<size_t>(n_grp64);
    const size_t glob_row = static_cast<size_t>(r0) + loc_row;
    const size_t glob_g   = glob_row * static_cast<size_t>(n_grp64) + g64;

    constexpr int SC_SHIFT = (GROUP_SIZE == 256) ? 2 : 1;
    const size_t n_qsc = static_cast<size_t>(K / GROUP_SIZE);
    const float sc = static_cast<float>(__ldg(W_qsc + glob_row * n_qsc + (g64 >> SC_SHIFT))) *
                     __ldg(W_row_sc + glob_row);

    const uint4 c = __ldg(W_codes_u4 + glob_g);
    const uint32_t pairs[4] = {c.x, c.y, c.z, c.w};
    __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + loc_g * 64u);

    auto emit4 = [&](int word_idx, uint32_t packed_s8x4) {
        const float v0 = static_cast<float>(static_cast<int8_t>(packed_s8x4 & 0xFFu)) * sc;
        const float v1 = static_cast<float>(static_cast<int8_t>((packed_s8x4 >> 8) & 0xFFu)) * sc;
        const float v2 = static_cast<float>(static_cast<int8_t>((packed_s8x4 >> 16) & 0xFFu)) * sc;
        const float v3 = static_cast<float>(static_cast<int8_t>((packed_s8x4 >> 24) & 0xFFu)) * sc;
        out2[word_idx * 2 + 0] = __floats2half2_rn(v0, v1);
        out2[word_idx * 2 + 1] = __floats2half2_rn(v2, v3);
    };

    #pragma unroll
    for (int pi = 0; pi < 4; ++pi) {
        const uint32_t pair = pairs[pi];
        const uint32_t c0  = pair & 0xFFFFu;
        const uint2    cb0 = s_cb[c0 & 0xFFu];
        emit4(pi * 4 + 0, eagle_vq8_apply_signs(cb0.x, eagle_vq8_sign_mask4((c0 >> 8) & 0xFu)));
        emit4(pi * 4 + 1, eagle_vq8_apply_signs(cb0.y, eagle_vq8_sign_mask4(c0 >> 12)));

        const uint32_t c1  = pair >> 16;
        const uint2    cb1 = s_cb[c1 & 0xFFu];
        emit4(pi * 4 + 2, eagle_vq8_apply_signs(cb1.x, eagle_vq8_sign_mask4((c1 >> 8) & 0xFu)));
        emit4(pi * 4 + 3, eagle_vq8_apply_signs(cb1.y, eagle_vq8_sign_mask4(c1 >> 12)));
    }
}

__global__ void k_dequant_hot_q4_g32_slice_f16(const uint4* __restrict__ W_qs,
                                               const __half* __restrict__ W_sc,
                                               __half* __restrict__ dst_f16,
                                               int r0, int rc, int K) {
    const int n_grp = K >> 5;
    const size_t total_g = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
    const size_t loc_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_g >= total_g) return;
    const size_t glob_g = static_cast<size_t>(r0) * static_cast<size_t>(n_grp) + loc_g;

    const uint4 q = __ldg(W_qs + glob_g);
    const float d = __half2float(__ldg(W_sc + glob_g));
    __half* out = dst_f16 + loc_g * 32u;
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = (w >> (b * 8)) & 0xFFu;
            out[wi * 4 + b]      = __float2half(d * static_cast<float>(static_cast<int>(bv & 0x0Fu) - 8));
            out[16 + wi * 4 + b] = __float2half(d * static_cast<float>(static_cast<int>(bv >> 4) - 8));
        }
    }
}

__global__ void k_dequant_hot_q3_g64_slice_f16(const uint4* __restrict__ W_lo2,
                                               const uint2* __restrict__ W_hi1,
                                               const uint32_t* __restrict__ W_sz,
                                               __half* __restrict__ dst_f16,
                                               int r0, int rc, int K) {
    const int n_grp = K >> 6;
    const size_t total_g = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
    const size_t loc_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_g >= total_g) return;
    const size_t glob_g = static_cast<size_t>(r0) * static_cast<size_t>(n_grp) + loc_g;

    const uint4 lo = __ldg(W_lo2 + glob_g);
    const uint2 hi = __ldg(W_hi1 + glob_g);
    const uint32_t sz_raw = __ldg(W_sz + glob_g);
    __half2 sz_h2;
    memcpy(&sz_h2, &sz_raw, sizeof(sz_h2));
    const float2 sz = __half22float2(sz_h2);

    const uint32_t lo_arr[4] = {lo.x, lo.y, lo.z, lo.w};
    const uint32_t hi_arr[2] = {hi.x, hi.y};
    __half* out = dst_f16 + loc_g * 64u;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const uint32_t lo_shift = static_cast<uint32_t>((w & 3) * 2);
        const uint32_t hi_shift = static_cast<uint32_t>(w & 7);
        const uint32_t lw = lo_arr[w >> 2];
        const uint32_t hw = hi_arr[w >> 3];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t q_lo = (lw >> (b * 8 + lo_shift)) & 3u;
            const uint32_t q_hi = (hw >> (b * 8 + hi_shift)) & 1u;
            out[w * 4 + b] = __float2half(fmaf(sz.x, static_cast<float>(q_lo | (q_hi << 2)), sz.y));
        }
    }
}

template <bool IS_LM128>
__global__ void k_dequant_hot_q2_lm_slice_f16(const uint4* __restrict__ W_qs,
                                              const __half* __restrict__ W_sc,
                                              __half* __restrict__ dst_f16,
                                              int r0, int rc, int K) {
    const int n_grp64 = K >> 6;
    const size_t total_g = static_cast<size_t>(rc) * static_cast<size_t>(n_grp64);
    const size_t loc_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (loc_g >= total_g) return;
    const size_t glob_g = static_cast<size_t>(r0) * static_cast<size_t>(n_grp64) + loc_g;

    const uint4 q = __ldg(W_qs + glob_g);
    const size_t sc_idx = IS_LM128 ? (glob_g >> 1) : glob_g;
    const float sc = __half2float(__ldg(W_sc + sc_idx));
    __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + loc_g * 64u);
    static constexpr float kLut[4] = {-10.0f, -3.0f, 3.0f, 10.0f};
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t raw = words[wi];
        const uint32_t even = raw & 0x33333333u;
        const uint32_t odd  = (raw >> 2) & 0x33333333u;
        const uint32_t sels[4] = {even, odd, even >> 16, odd >> 16};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t sel = sels[s];
            const float v0 = kLut[sel & 3u] * sc;
            const float v1 = kLut[(sel >> 4) & 3u] * sc;
            const float v2 = kLut[(sel >> 8) & 3u] * sc;
            const float v3 = kLut[(sel >> 12) & 3u] * sc;
            out2[wi * 8 + s * 2 + 0] = __floats2half2_rn(v0, v1);
            out2[wi * 8 + s * 2 + 1] = __floats2half2_rn(v2, v3);
        }
    }
}

// Quantize FP32 chunk [rc, E] directly into row-slice [r0..r0+rc) of planar SONIC_Q4_G32!
__global__ void k_quant_f32_to_q4_g32_slice(const float* __restrict__ src_f32,
                                            uint4* __restrict__ dst_qs,
                                            __half* __restrict__ dst_sc,
                                            int r0, int rc, int E) {
    const int nb = E >> 5;
    const size_t total_g = static_cast<size_t>(rc) * static_cast<size_t>(nb);
    const size_t loc_g = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(threadIdx.x >> 5);
    if (loc_g >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float v = src_f32[loc_g * 32u + static_cast<size_t>(lane)];
    const float amax = warp_max_f32(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (7.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? (__float2int_rn(fminf(fmaxf(v * inv_d, -7.0f), 7.0f)) + 8) : 8;
    const int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);

    const size_t glob_g = static_cast<size_t>(r0) * static_cast<size_t>(nb) + loc_g;
    if (lane < 16) {
        const uint8_t packed = static_cast<uint8_t>((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
        reinterpret_cast<uint8_t*>(dst_qs + glob_g)[lane] = packed;
    }
    if (lane == 0) {
        dst_sc[glob_g] = __float2half(d);
    }
}

struct EagleTop4Partial {
    float v1, v2, v3, v4;
    float lse_sum; // Online partition function sum_r exp(s_r - v1) over rows in this partial
    int32_t i1, i2, i3, i4;
    int32_t pad;   // 40-byte aligned
};

__device__ __forceinline__ void insert_top4(float val, int32_t idx,
                                            float& v1, int32_t& i1,
                                            float& v2, int32_t& i2,
                                            float& v3, int32_t& i3,
                                            float& v4, int32_t& i4) {
    if (val > v1) {
        v4 = v3; i4 = i3;
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = val; i1 = idx;
    } else if (val > v2) {
        v4 = v3; i4 = i3;
        v3 = v2; i3 = i2;
        v2 = val; i2 = idx;
    } else if (val > v3) {
        v4 = v3; i4 = i3;
        v3 = val; i3 = idx;
    } else if (val > v4) {
        v4 = val; i4 = idx;
    }
}

__device__ __forceinline__ void update_top4_lse(float val, int32_t idx,
                                                float& v1, int32_t& i1,
                                                float& v2, int32_t& i2,
                                                float& v3, int32_t& i3,
                                                float& v4, int32_t& i4,
                                                float& lse_sum) {
    if (lse_sum <= 0.0f) {
        v1 = val; i1 = idx;
        lse_sum = 1.0f;
        return;
    }
    if (val > v1) {
        lse_sum = fmaf(lse_sum, __expf(v1 - val), 1.0f);
        v4 = v3; i4 = i3;
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = val; i1 = idx;
    } else {
        lse_sum += __expf(val - v1);
        if (val > v2) {
            v4 = v3; i4 = i3;
            v3 = v2; i3 = i2;
            v2 = val; i2 = idx;
        } else if (val > v3) {
            v4 = v3; i4 = i3;
            v3 = val; i3 = idx;
        } else if (val > v4) {
            v4 = val; i4 = idx;
        }
    }
}

__device__ __forceinline__ void merge_top4_lse(
    float& av1, int32_t& ai1, float& av2, int32_t& ai2,
    float& av3, int32_t& ai3, float& av4, int32_t& ai4, float& alse,
    float  bv1, int32_t  bi1, float  bv2, int32_t  bi2,
    float  bv3, int32_t  bi3, float  bv4, int32_t  bi4, float  blse) {
    if (blse <= 0.0f) return;
    if (alse <= 0.0f) {
        av1 = bv1; ai1 = bi1;
        av2 = bv2; ai2 = bi2;
        av3 = bv3; ai3 = bi3;
        av4 = bv4; ai4 = bi4;
        alse = blse;
        return;
    }
    const float m_new = fmaxf(av1, bv1);
    alse = alse * __expf(av1 - m_new) + blse * __expf(bv1 - m_new);
    if (bv1 > -1e29f) insert_top4(bv1, bi1, av1, ai1, av2, ai2, av3, ai3, av4, ai4);
    if (bv2 > -1e29f) insert_top4(bv2, bi2, av1, ai1, av2, ai2, av3, ai3, av4, ai4);
    if (bv3 > -1e29f) insert_top4(bv3, bi3, av1, ai1, av2, ai2, av3, ai3, av4, ai4);
    if (bv4 > -1e29f) insert_top4(bv4, bi4, av1, ai1, av2, ai2, av3, ai3, av4, ai4);
}

// Wave-11 8-Lane Quarter-Warp Fused Q4_G32 Draft Head Top-4 + Exact Full-Vocab Online LSE (Stage 1)
// - 8 lanes/row (4 rows/warp x 8 warps = 32 rows/CTA): 100% active lanes for E=768 (nb=24) & E=1024 (nb=32)!
// - Exact 128-byte coalesced cache-line loads (8 x uint4 = 128 B) + conflict-free SoA smem X_q8 broadcast!
// - Zero-cost online log-sum-exp gives exact full-57,344-vocab P(top1[s]) for EAGLE-2/3 SpecTrie expansion!
// - Reads live d_prompt_bias from GPU memory so CUDA Graphs never re-capture on bias changes!
template <bool HAS_BOOST, bool USE_LDG>
__global__ void __launch_bounds__(256) k_eagle_fused_q4_top3_stage1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_sc,
    const kernels::BlockQ8_1* __restrict__ X_q8,
    const uint32_t* __restrict__ d_prompt_mask,
    const float* __restrict__ d_prompt_bias,
    EagleTop4Partial* __restrict__ partials,
    int N_fused, int E, int n_blocks_x) {
    extern __shared__ uint8_t s_dyn[];

    const int m = static_cast<int>(blockIdx.y);
    const int nb = E >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int sub_wid = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;  // 0..7
    const int qw_id = wid * 4 + sub_wid; // 0..31

    const float prompt_bias = (HAS_BOOST && d_prompt_bias) ? __ldg(d_prompt_bias) : 0.0f;

    float v1 = -1e30f, v2 = -1e30f, v3 = -1e30f, v4 = -1e30f;
    float lse_sum = 0.0f;
    int32_t i1 = 0, i2 = 1, i3 = 2, i4 = 3;

    const int total_qw = n_blocks_x * 32;
    const int start_row = static_cast<int>(blockIdx.x) * 32 + qw_id;

    if (nb <= 64) {
        // Conflict-free SoA shared memory for E <= 2048 (4-way broadcast across 4 quarter-warps, 0 bank conflicts!)
        __shared__ float s_xd[64];
        __shared__ float s_xs8[64];
        __shared__ int2  s_xq[4][64];
        if (tid < nb) {
            const kernels::BlockQ8_1* xb = X_q8 + static_cast<size_t>(m) * static_cast<size_t>(nb) + tid;
            s_xd[tid]  = __ldg(&xb->d);
            s_xs8[tid] = -8.0f * __ldg(&xb->s);
            const int2* xq2 = reinterpret_cast<const int2*>(xb->qs);
            s_xq[0][tid] = __ldg(xq2 + 0);
            s_xq[1][tid] = __ldg(xq2 + 1);
            s_xq[2][tid] = __ldg(xq2 + 2);
            s_xq[3][tid] = __ldg(xq2 + 3);
        }
        __syncthreads();

        for (int row = start_row; row < N_fused; row += total_qw) {
            uint32_t mword = 0u;
            if constexpr (HAS_BOOST) {
                if (sub_lane == 0 && prompt_bias != 0.0f) {
                    mword = __ldg(d_prompt_mask + (row >> 5));
                }
            }
            const size_t r_base = static_cast<size_t>(row) * static_cast<size_t>(nb);
            float acc = 0.0f;
            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 q = USE_LDG ? __ldg(W_qs + r_base + b) : __ldcs(W_qs + r_base + b);
                const float wd = __half2float(USE_LDG ? __ldg(W_sc + r_base + b) : __ldcs(W_sc + r_base + b));
                const int2 x01 = s_xq[0][b];
                const int2 x23 = s_xq[1][b];
                const int2 x45 = s_xq[2][b];
                const int2 x67 = s_xq[3][b];
                int32_t dp = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), x01.x, 0);
                dp = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), x01.y, dp);
                dp = __dp4a(static_cast<int>(q.z & 0x0F0F0F0Fu), x23.x, dp);
                dp = __dp4a(static_cast<int>(q.w & 0x0F0F0F0Fu), x23.y, dp);
                dp = __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x45.x, dp);
                dp = __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x45.y, dp);
                dp = __dp4a(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), x67.x, dp);
                dp = __dp4a(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), x67.y, dp);
                acc = fmaf(wd, fmaf(s_xd[b], static_cast<float>(dp), s_xs8[b]), acc);
            }
            const float sum = subwarp8_sum_f32(acc);
            if (sub_lane == 0) {
                float s = sum;
                if constexpr (HAS_BOOST) {
                    if (prompt_bias != 0.0f && ((mword >> (row & 31)) & 1u)) s += prompt_bias;
                }
                update_top4_lse(s, row, v1, i1, v2, i2, v3, i3, v4, i4, lse_sum);
            }
        }
    } else {
        auto* s_x = reinterpret_cast<kernels::BlockQ8_1*>(s_dyn);
        const auto* x_src = reinterpret_cast<const uint32_t*>(X_q8 + static_cast<size_t>(m) * static_cast<size_t>(nb));
        auto* x_dst = reinterpret_cast<uint32_t*>(s_x);
        const int x_words = static_cast<int>((static_cast<size_t>(nb) * sizeof(kernels::BlockQ8_1)) >> 2);
        for (int i = tid; i < x_words; i += 256) {
            x_dst[i] = __ldg(x_src + i);
        }
        __syncthreads();

        for (int row = start_row; row < N_fused; row += total_qw) {
            uint32_t mword = 0u;
            if constexpr (HAS_BOOST) {
                if (sub_lane == 0 && prompt_bias != 0.0f) {
                    mword = __ldg(d_prompt_mask + (row >> 5));
                }
            }
            const size_t r_base = static_cast<size_t>(row) * static_cast<size_t>(nb);
            float acc = 0.0f;
            for (int b = sub_lane; b < nb; b += 8) {
                const uint4 q = USE_LDG ? __ldg(W_qs + r_base + b) : __ldcs(W_qs + r_base + b);
                const float wd = __half2float(USE_LDG ? __ldg(W_sc + r_base + b) : __ldcs(W_sc + r_base + b));
                const kernels::BlockQ8_1& xb = s_x[b];
                const int* xw = reinterpret_cast<const int*>(xb.qs);
                int32_t dp = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), xw[0], 0);
                dp = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), xw[1], dp);
                dp = __dp4a(static_cast<int>(q.z & 0x0F0F0F0Fu), xw[2], dp);
                dp = __dp4a(static_cast<int>(q.w & 0x0F0F0F0Fu), xw[3], dp);
                dp = __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), xw[4], dp);
                dp = __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), xw[5], dp);
                dp = __dp4a(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu), xw[6], dp);
                dp = __dp4a(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu), xw[7], dp);
                acc = fmaf(wd, fmaf(xb.d, static_cast<float>(dp), -8.0f * xb.s), acc);
            }
            const float sum = subwarp8_sum_f32(acc);
            if (sub_lane == 0) {
                float s = sum;
                if constexpr (HAS_BOOST) {
                    if (prompt_bias != 0.0f && ((mword >> (row & 31)) & 1u)) s += prompt_bias;
                }
                update_top4_lse(s, row, v1, i1, v2, i2, v3, i3, v4, i4, lse_sum);
            }
        }
    }

    // Fast 1-warp (32-lane) butterfly merge across all 32 quarter-warps in this CTA!
    __shared__ EagleTop4Partial s_qw[32];
    if (sub_lane == 0) {
        s_qw[qw_id] = EagleTop4Partial{v1, v2, v3, v4, lse_sum, i1, i2, i3, i4, 0};
    }
    __syncthreads();

    if (wid == 0) {
        const EagleTop4Partial p = s_qw[lane];
        float bv1 = p.v1, bv2 = p.v2, bv3 = p.v3, bv4 = p.v4, blse = p.lse_sum;
        int32_t bi1 = p.i1, bi2 = p.i2, bi3 = p.i3, bi4 = p.i4;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov1 = __shfl_down_sync(0xFFFFFFFFu, bv1, off);
            const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, bi1, off);
            const float ov2 = __shfl_down_sync(0xFFFFFFFFu, bv2, off);
            const int32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, bi2, off);
            const float ov3 = __shfl_down_sync(0xFFFFFFFFu, bv3, off);
            const int32_t oi3 = __shfl_down_sync(0xFFFFFFFFu, bi3, off);
            const float ov4 = __shfl_down_sync(0xFFFFFFFFu, bv4, off);
            const int32_t oi4 = __shfl_down_sync(0xFFFFFFFFu, bi4, off);
            const float olse = __shfl_down_sync(0xFFFFFFFFu, blse, off);
            merge_top4_lse(bv1, bi1, bv2, bi2, bv3, bi3, bv4, bi4, blse,
                           ov1, oi1, ov2, oi2, ov3, oi3, ov4, oi4, olse);
        }
        if (lane == 0) {
            partials[m * n_blocks_x + static_cast<int>(blockIdx.x)] =
                EagleTop4Partial{bv1, bv2, bv3, bv4, blse, bi1, bi2, bi3, bi4, 0};
        }
    }
}

// Stage 2: fast 1-warp (32-lane) parallel merge of n_blocks_x block partials + exact top1_prob (~1.5 us!)
__global__ void k_eagle_fused_q4_top3_stage2(const EagleTop4Partial* __restrict__ partials,
                                             const int32_t* __restrict__ d_fused_ids,
                                             int32_t* __restrict__ d_out_packed,
                                             int32_t* __restrict__ d_next_fused_idx,
                                             int M, int kMaxM, int slot_offset, int n_blocks_x) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    float v1 = -1e30f, v2 = -1e30f, v3 = -1e30f, v4 = -1e30f;
    float lse_sum = 0.0f;
    int32_t i1 = 0, i2 = 1, i3 = 2, i4 = 3;
    const EagleTop4Partial* pm = partials + m * n_blocks_x;
    for (int b = lane; b < n_blocks_x; b += 32) {
        const EagleTop4Partial p = pm[b];
        merge_top4_lse(v1, i1, v2, i2, v3, i3, v4, i4, lse_sum,
                       p.v1, p.i1, p.v2, p.i2, p.v3, p.i3, p.v4, p.i4, p.lse_sum);
    }

    // 5-step warp butterfly merge of top-4 + online LSE across 32 lanes (ZERO shared memory, ZERO barriers!)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
        const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, i1, off);
        const float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        const int32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, i2, off);
        const float ov3 = __shfl_down_sync(0xFFFFFFFFu, v3, off);
        const int32_t oi3 = __shfl_down_sync(0xFFFFFFFFu, i3, off);
        const float ov4 = __shfl_down_sync(0xFFFFFFFFu, v4, off);
        const int32_t oi4 = __shfl_down_sync(0xFFFFFFFFu, i4, off);
        const float olse = __shfl_down_sync(0xFFFFFFFFu, lse_sum, off);
        merge_top4_lse(v1, i1, v2, i2, v3, i3, v4, i4, lse_sum,
                       ov1, oi1, ov2, oi2, ov3, oi3, ov4, oi4, olse);
    }

    if (lane == 0) {
        int32_t* out_t1  = d_out_packed;
        int32_t* out_t2  = out_t1 + kMaxM;
        int32_t* out_t3  = out_t2 + kMaxM;
        int32_t* out_t4  = out_t3 + kMaxM;
        float*   out_m12 = reinterpret_cast<float*>(out_t4 + kMaxM);
        float*   out_m13 = out_m12 + kMaxM;
        float*   out_m14 = out_m13 + kMaxM;
        float*   out_p1  = out_m14 + kMaxM;
        const int slot = slot_offset + m;
        out_t1[slot]  = d_fused_ids[i1];
        out_t2[slot]  = d_fused_ids[i2];
        out_t3[slot]  = d_fused_ids[i3];
        out_t4[slot]  = d_fused_ids[i4];
        out_m12[slot] = v1 - v2;
        out_m13[slot] = v1 - v3;
        out_m14[slot] = v1 - v4;
        out_p1[slot]  = (lse_sum > 0.0f) ? fminf(1.0f, 1.0f / lse_sum) : 0.0f;
        if (d_next_fused_idx) d_next_fused_idx[m] = i1;
    }
}

// Batched 8-lane quarter-warp DP4A Q4_G32 Top-1 + Exact Online LSE for branch continuations (M = 2..16!)
// Reads W_fused ONCE across all M branches with 100% active lanes at E=768 & E=1024!
template <int MAX_M, bool HAS_BOOST, bool USE_LDG>
__global__ void __launch_bounds__(256) k_eagle_fused_q4_top1_batch_stage1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_sc,
    const kernels::BlockQ8_1* __restrict__ X_q8,
    const uint32_t* __restrict__ d_prompt_mask,
    const float* __restrict__ d_prompt_bias,
    EagleTop4Partial* __restrict__ partials,
    int M, int N_fused, int E, int n_blocks_x) {
    extern __shared__ uint8_t s_raw[];
    auto* s_x = reinterpret_cast<kernels::BlockQ8_1*>(s_raw);

    const int nb = E >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int sub_wid = lane >> 3;
    const int sub_lane = lane & 7;
    const int qw_id = wid * 4 + sub_wid; // 0..31

    const float prompt_bias = (HAS_BOOST && d_prompt_bias) ? __ldg(d_prompt_bias) : 0.0f;

    const auto* x_src = reinterpret_cast<const uint32_t*>(X_q8);
    auto* x_dst = reinterpret_cast<uint32_t*>(s_x);
    const int x_words = static_cast<int>((static_cast<size_t>(M) * static_cast<size_t>(nb) * sizeof(kernels::BlockQ8_1)) >> 2);
    for (int i = tid; i < x_words; i += 256) {
        x_dst[i] = __ldg(x_src + i);
    }
    __syncthreads();

    float v1[MAX_M];
    float lse[MAX_M];
    int32_t i1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { v1[m] = -1e30f; lse[m] = 0.0f; i1[m] = 0; }

    const int total_qw = n_blocks_x * 32;
    const int start_row = static_cast<int>(blockIdx.x) * 32 + qw_id;

    for (int row = start_row; row < N_fused; row += total_qw) {
        uint32_t mword = 0u;
        if constexpr (HAS_BOOST) {
            if (sub_lane == 0 && prompt_bias != 0.0f) {
                mword = __ldg(d_prompt_mask + (row >> 5));
            }
        }
        const size_t r_base = static_cast<size_t>(row) * static_cast<size_t>(nb);
        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int b = sub_lane; b < nb; b += 8) {
            const uint4 q = USE_LDG ? __ldg(W_qs + r_base + b) : __ldcs(W_qs + r_base + b);
            const float wd = __half2float(USE_LDG ? __ldg(W_sc + r_base + b) : __ldcs(W_sc + r_base + b));
            const int q0 = static_cast<int>(q.x & 0x0F0F0F0Fu);
            const int q1 = static_cast<int>(q.y & 0x0F0F0F0Fu);
            const int q2 = static_cast<int>(q.z & 0x0F0F0F0Fu);
            const int q3 = static_cast<int>(q.w & 0x0F0F0F0Fu);
            const int q4 = static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu);
            const int q5 = static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu);
            const int q6 = static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu);
            const int q7 = static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const kernels::BlockQ8_1& xb = s_x[m * nb + b];
                    const int* xw = reinterpret_cast<const int*>(xb.qs);
                    int32_t dp = __dp4a(q0, xw[0], 0);
                    dp = __dp4a(q1, xw[1], dp);
                    dp = __dp4a(q2, xw[2], dp);
                    dp = __dp4a(q3, xw[3], dp);
                    dp = __dp4a(q4, xw[4], dp);
                    dp = __dp4a(q5, xw[5], dp);
                    dp = __dp4a(q6, xw[6], dp);
                    dp = __dp4a(q7, xw[7], dp);
                    acc[m] = fmaf(wd, fmaf(xb.d, static_cast<float>(dp), -8.0f * xb.s), acc[m]);
                }
            }
        }
        float bias_add = 0.0f;
        if constexpr (HAS_BOOST) {
            if (sub_lane == 0 && prompt_bias != 0.0f && ((mword >> (row & 31)) & 1u)) {
                bias_add = prompt_bias;
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float sum = subwarp8_sum_f32(acc[m]);
                if (sub_lane == 0) {
                    const float s = HAS_BOOST ? (sum + bias_add) : sum;
                    if (lse[m] <= 0.0f) {
                        v1[m] = s; i1[m] = row; lse[m] = 1.0f;
                    } else if (s > v1[m]) {
                        lse[m] = fmaf(lse[m], __expf(v1[m] - s), 1.0f);
                        v1[m] = s; i1[m] = row;
                    } else {
                        lse[m] += __expf(s - v1[m]);
                    }
                }
            }
        }
    }

    __shared__ float s_v[32][MAX_M];
    __shared__ float s_lse[32][MAX_M];
    __shared__ int32_t s_i[32][MAX_M];
    if (sub_lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            s_v[qw_id][m]   = v1[m];
            s_lse[qw_id][m] = lse[m];
            s_i[qw_id][m]   = i1[m];
        }
    }
    __syncthreads();

    if (tid < M) {
        float bv = -1e30f;
        float blse = 0.0f;
        int32_t bi = 0;
        for (int qw = 0; qw < 32; ++qw) {
            const float qlse = s_lse[qw][tid];
            if (qlse <= 0.0f) continue;
            const float qv = s_v[qw][tid];
            const int32_t qi = s_i[qw][tid];
            if (blse <= 0.0f) {
                bv = qv; bi = qi; blse = qlse;
            } else {
                const float mn = fmaxf(bv, qv);
                blse = blse * __expf(bv - mn) + qlse * __expf(qv - mn);
                if (qv > bv) { bv = qv; bi = qi; }
            }
        }
        partials[tid * n_blocks_x + static_cast<int>(blockIdx.x)] =
            EagleTop4Partial{bv, -1e30f, -1e30f, -1e30f, blse, bi, 0, 0, 0, 0};
    }
}

// ============================================================================
// cuBLAS FP16-in / FP32-out Helper Wrappers (Row-Major Semantics)
// ============================================================================

void gemm_fwd_f16_f32(cublasHandle_t h, const __half* A, const __half* B, float* C,
                      int M, int N, int K, float beta = 0.0f) {
    const float alpha = 1.0f;
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16F, K,
        A, CUDA_R_16F, K,
        &beta, C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void gemm_bwd_dx_f16_f32(cublasHandle_t h, const __half* dY, const __half* W, float* dX,
                         int M, int N, int K, float beta = 0.0f, float alpha = 1.0f) {
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        K, M, N, &alpha,
        W, CUDA_R_16F, K,
        dY, CUDA_R_16F, N,
        &beta, dX, CUDA_R_32F, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void gemm_bwd_dw_f16_f32(cublasHandle_t h, const __half* dY, const __half* X, float* dW,
                         int M, int N, int K, float beta = 1.0f) {
    const float alpha = 1.0f;
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_T,
        K, N, M, &alpha,
        X, CUDA_R_16F, K,
        dY, CUDA_R_16F, N,
        &beta, dW, CUDA_R_32F, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ============================================================================
// TRUE EAGLE-3 v3 Multi-Layer Direct-Latent Parameter Layout ("SNCE" v3)
// ============================================================================

struct ParamSlot {
    size_t count;
    bool   apply_wd;
    float  init_const;
    float  init_std;
};

struct EagleParamIndices {
    int w_fc_low  = -1;
    int w_fc_mid  = -1;
    int w_fc_high = -1;
    int g_norm    = -1;
    int w_fc_e    = -1;
    int b_fc      = -1;
    struct LayerIdx {
        int attn_norm = -1;
        int wq = -1, wk = -1, wv = -1, wo = -1;
        int ffn_norm = -1;
        int w_gate = -1, w_up = -1, w_down = -1;
    };
    std::vector<LayerIdx> layers;
    int out_norm = -1;
    int w_out    = -1;
    int total_slots = 0;
};

void build_eagle_layout(const MuseEagleConfig& cfg,
                        EagleParamIndices& idx,
                        std::vector<ParamSlot>& slots) {
    slots.clear();
    idx = EagleParamIndices{};
    const size_t D  = static_cast<size_t>(cfg.d_model);
    const size_t E  = static_cast<size_t>(cfg.d_e);
    const size_t Q  = static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(cfg.head_dim);
    const size_t KV = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim);
    const size_t FF = static_cast<size_t>(cfg.n_ff);
    const int n_layers = std::max(1, cfg.n_layers);
    const float resid_scale = 1.0f / std::sqrt(2.0f * static_cast<float>(n_layers));

    auto add = [&](size_t cnt, bool wd, float cval, float std_val) -> int {
        const int id = static_cast<int>(slots.size());
        slots.push_back(ParamSlot{cnt, wd, cval, std_val});
        return id;
    };

    const float fc_h_std = (cfg.use_multi_layer != 0)
                               ? (1.0f / std::sqrt(3.0f * static_cast<float>(D)))
                               : (1.0f / std::sqrt(static_cast<float>(D)));
    if (cfg.use_multi_layer != 0) {
        idx.w_fc_low = add(E * D, true, 0.0f, fc_h_std);
        idx.w_fc_mid = add(E * D, true, 0.0f, fc_h_std);
    }
    idx.w_fc_high = add(E * D, true,  0.0f, fc_h_std);
    idx.g_norm    = add(E,     false, 1.0f, 0.0f);
    idx.w_fc_e    = add(E * D, true,  0.0f, 0.70710678f / std::sqrt(static_cast<float>(D)));
    idx.b_fc      = add(E,     false, 0.0f, 0.0f);

    idx.layers.resize(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        auto& ly = idx.layers[static_cast<size_t>(l)];
        ly.attn_norm = add(E,      false, 1.0f, 0.0f);
        ly.wq        = add(Q * E,  true,  0.0f, 1.0f / std::sqrt(static_cast<float>(E)));
        ly.wk        = add(KV * E, true,  0.0f, 1.0f / std::sqrt(static_cast<float>(E)));
        ly.wv        = add(KV * E, true,  0.0f, 1.0f / std::sqrt(static_cast<float>(E)));
        ly.wo        = add(E * Q,  true,  0.0f, resid_scale / std::sqrt(static_cast<float>(Q)));
        ly.ffn_norm  = add(E,      false, 1.0f, 0.0f);
        ly.w_gate    = add(FF * E, true,  0.0f, 1.0f / std::sqrt(static_cast<float>(E)));
        ly.w_up      = add(FF * E, true,  0.0f, 1.0f / std::sqrt(static_cast<float>(E)));
        ly.w_down    = add(E * FF, true,  0.0f, resid_scale / std::sqrt(static_cast<float>(FF)));
    }

    idx.out_norm = add(E,     false, 1.0f, 0.0f);
    idx.w_out    = add(D * E, true,  0.0f, 1.0f / std::sqrt(static_cast<float>(E)));
    idx.total_slots = static_cast<int>(slots.size());
}

Status write_eagle_file(const std::string& path,
                        const MuseEagleConfig& cfg,
                        const std::vector<uint16_t>& weights_f16) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::Error(1, "Failed to open EAGLE output file for writing: " + path);
    }
    MuseEagleFileHeader hdr{};
    hdr.magic = SONIC_EAGLE_MAGIC;
    hdr.version = SONIC_EAGLE_VERSION;
    hdr.cfg = cfg;
    hdr.weight_format = 0u; // FP16 on disk; quantized to per-row INT8 on load()!
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(weights_f16.data()),
              static_cast<std::streamsize>(weights_f16.size() * sizeof(uint16_t)));
    if (!ofs) {
        return Status::Error(1, "Failed while writing EAGLE file payload: " + path);
    }
    return Status::Ok();
}

struct EagleHostSeqData {
    bool is_i8 = false;
    const uint16_t* h_low_f16  = nullptr;
    const uint16_t* h_mid_f16  = nullptr;
    const uint16_t* h_high_f16 = nullptr;
    const uint16_t* e_f16      = nullptr;
    const int8_t*   h_low_i8   = nullptr;
    const float*    h_low_sc   = nullptr;
    const int8_t*   h_mid_i8   = nullptr;
    const float*    h_mid_sc   = nullptr;
    const int8_t*   h_high_i8  = nullptr;
    const float*    h_high_sc  = nullptr;
    const int8_t*   e_i8       = nullptr;
    const float*    e_sc       = nullptr;
};

Status train_muse_eagle_gpu_impl(const EagleHostSeqData& host_data,
                                 const int32_t*  h_top1_hot_idx,
                                 const int32_t*  h_loss_start_t,
                                 int n_seqs,
                                 int seq_len,
                                 const void* d_hot_lm_f16,
                                 int draft_hot_k,
                                 const MuseEagleTrainOptions& opts,
                                 const std::string& out_path) {
    if (host_data.is_i8) {
        if (!host_data.h_high_i8 || !host_data.h_high_sc || !host_data.e_i8 || !host_data.e_sc) {
            return Status::Error(1, "train_muse_eagle_gpu_i8: null h_high or e pointers");
        }
    } else {
        if (!host_data.h_high_f16 || !host_data.e_f16) {
            return Status::Error(1, "train_muse_eagle_gpu: null h_high_seq_f16 or e_seq_f16");
        }
    }
    if (n_seqs <= 0 || seq_len < 4) {
        return Status::Error(1, "train_muse_eagle_gpu: require n_seqs >= 1 and seq_len >= 4");
    }
    const MuseEagleConfig& cfg = opts.cfg;
    if (cfg.head_dim != 64 || cfg.n_heads * 64 != cfg.d_e ||
        (cfg.n_heads % cfg.n_kv_heads) != 0 || cfg.n_layers < 1 || cfg.n_layers > 4) {
        return Status::Error(1, "train_muse_eagle_gpu: invalid EAGLE-3 v3 config (require head_dim=64, n_heads*64==d_e, n_layers in 1..4)");
    }

    const uint16_t* eff_h_low_f16 = host_data.h_low_f16 ? host_data.h_low_f16 : host_data.h_high_f16;
    const uint16_t* eff_h_mid_f16 = host_data.h_mid_f16 ? host_data.h_mid_f16 : host_data.h_high_f16;
    const int8_t*   eff_h_low_i8  = (host_data.h_low_i8 && host_data.h_low_sc) ? host_data.h_low_i8 : host_data.h_high_i8;
    const float*    eff_h_low_sc  = (host_data.h_low_i8 && host_data.h_low_sc) ? host_data.h_low_sc : host_data.h_high_sc;
    const int8_t*   eff_h_mid_i8  = (host_data.h_mid_i8 && host_data.h_mid_sc) ? host_data.h_mid_i8 : host_data.h_high_i8;
    const float*    eff_h_mid_sc  = (host_data.h_mid_i8 && host_data.h_mid_sc) ? host_data.h_mid_sc : host_data.h_high_sc;

    try {
        CudaStream stream;
        stream.create();
        CublasHandle cublas;
        cublas.create(stream.get());

        const int D     = cfg.d_model;
        const int E     = cfg.d_e;
        const int H     = cfg.n_heads;
        const int Hkv   = cfg.n_kv_heads;
        const int Qdim  = H * 64;
        const int KVdim = Hkv * 64;
        const int FF    = cfg.n_ff;
        const int L_dec = cfg.n_layers;
        const bool use_ml = (cfg.use_multi_layer != 0);
        const int S     = seq_len - 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool use_kl = (opts.ce_loss_weight > 0.0f && d_hot_lm_f16 != nullptr && draft_hot_k > 0);
        const float inv_kl_T = 1.0f / std::max(1e-3f, opts.kl_temperature);

        int n_rollout = std::max(1, std::min(3, opts.rollout_steps));
        if (S < 3 && n_rollout > 2) n_rollout = 2;
        if (S < 2) n_rollout = 1;
        float rollout_w[3] = {1.0f, opts.step2_weight, opts.step3_weight};
        if (n_rollout >= 3 && rollout_w[2] <= 0.0f) n_rollout = 2;
        if (n_rollout >= 2 && rollout_w[1] <= 0.0f) n_rollout = 1;

        EagleParamIndices pidx;
        std::vector<ParamSlot> layout;
        build_eagle_layout(cfg, pidx, layout);

        std::vector<size_t> offsets(static_cast<size_t>(pidx.total_slots), 0);
        size_t total_params = 0;
        for (int p = 0; p < pidx.total_slots; ++p) {
            offsets[static_cast<size_t>(p)] = total_params;
            total_params += layout[static_cast<size_t>(p)].count;
        }

        // Deterministic initialization on host
        std::vector<float> h_init(total_params, 0.0f);
        std::mt19937 rng(42u);
        for (int p = 0; p < pidx.total_slots; ++p) {
            const auto& slot = layout[static_cast<size_t>(p)];
            float* dst = h_init.data() + offsets[static_cast<size_t>(p)];
            if (slot.init_std > 0.0f) {
                std::normal_distribution<float> nd(0.0f, slot.init_std);
                for (size_t i = 0; i < slot.count; ++i) dst[i] = nd(rng);
            } else {
                std::fill(dst, dst + slot.count, slot.init_const);
            }
        }

        // Device master weights, FP16 copies, grads, AdamW moments
        CudaBuffer d_w(total_params * sizeof(float));
        CudaBuffer d_w16(total_params * sizeof(uint16_t));
        CudaBuffer d_g(total_params * sizeof(float));
        CudaBuffer d_m(total_params * sizeof(float));
        CudaBuffer d_v(total_params * sizeof(float));
        CudaBuffer d_norm_sq(sizeof(float));

        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_w.data(), h_init.data(), total_params * sizeof(float),
                                         cudaMemcpyHostToDevice, stream.get()));
        d_m.zero(stream.get());
        d_v.zero(stream.get());
        {
            const int64_t n = static_cast<int64_t>(total_params);
            k_f32_to_f16<<<static_cast<unsigned int>((n + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                d_w.as<float>(), d_w16.as<__half>(), n);
        }

        auto w_f32 = [&](int p) { return d_w.as<float>() + offsets[static_cast<size_t>(p)]; };
        auto w_f16 = [&](int p) { return d_w16.as<__half>() + offsets[static_cast<size_t>(p)]; };
        auto g_f32 = [&](int p) { return d_g.as<float>() + offsets[static_cast<size_t>(p)]; };

        // Train / Val split (honor source-disjoint opts.n_val_seqs if > 0; else hold out last 10%)
        const int n_val = (opts.n_val_seqs > 0 && opts.n_val_seqs < n_seqs)
                              ? opts.n_val_seqs
                              : ((n_seqs >= 2) ? std::max(1, n_seqs / 10) : 0);
        const int n_train = n_seqs - n_val;
        const int max_B = std::max(1, std::min(opts.batch_seqs, std::max(n_train, n_val)));
        const int max_T = max_B * S;
        const size_t TD  = static_cast<size_t>(max_T) * D;
        const size_t TE  = static_cast<size_t>(max_T) * E;
        const size_t TFF = static_cast<size_t>(max_T) * FF;

        // Shared batch inputs (multi-layer step-0 targets + shared normed e_in)
        CudaBuffer d_h_tmp16(TD * sizeof(uint16_t)); // Reused to stage h_low/mid/high -> normed FP16
        CudaBuffer d_h_tmp_i8;
        CudaBuffer d_h_tmp_sc;
        if (host_data.is_i8) {
            d_h_tmp_i8.allocate(TD * sizeof(int8_t));
            d_h_tmp_sc.allocate(static_cast<size_t>(max_T) * sizeof(float));
        }
        CudaBuffer d_hlow_n16;
        CudaBuffer d_hmid_n16;
        if (use_ml) {
            d_hlow_n16.allocate(TD * sizeof(uint16_t));
            d_hmid_n16.allocate(TD * sizeof(uint16_t));
        }
        CudaBuffer d_hhigh_n16(TD * sizeof(uint16_t));
        CudaBuffer d_en_f16(TD * sizeof(uint16_t));
        CudaBuffer d_e_proj(TE * sizeof(float)); // w_fc_e @ rms_norm(e_in) shared across all rollout steps!
        CudaBuffer d_htgt(TD * sizeof(uint16_t));
        CudaBuffer d_top1(static_cast<size_t>(max_T) * sizeof(int32_t));
        CudaBuffer d_loss_start(static_cast<size_t>(max_B) * sizeof(int32_t));
        CudaBuffer d_g0_clean(TE * sizeof(float));
        CudaBuffer d_g_in[3];
        for (int s = 0; s < n_rollout; ++s) d_g_in[s].allocate(TE * sizeof(float));

        struct LayerCache {
            CudaBuffer x_in;       // [T, E]
            CudaBuffer xa;         // [T, E]
            CudaBuffer xa_f16;     // [T, E]
            CudaBuffer xa_inv_rms; // [T]
            CudaBuffer q;          // [T, Qdim]
            CudaBuffer k;          // [T, KVdim]
            CudaBuffer v;          // [T, KVdim]
            CudaBuffer dk_acc;     // [T, KVdim] Train-Time-Test multi-step dK accumulator (post-RoPE!)
            CudaBuffer dv_acc;     // [T, KVdim] Train-Time-Test multi-step dV accumulator
            CudaBuffer P;          // [B, H, S, S]
            CudaBuffer attn_o;     // [T, Qdim]
            CudaBuffer attn_o_f16; // [T, Qdim]
            CudaBuffer x1;         // [T, E]
            CudaBuffer xf;         // [T, E]
            CudaBuffer xf_f16;     // [T, E]
            CudaBuffer xf_inv_rms; // [T]
            CudaBuffer gate;       // [T, FF]
            CudaBuffer up;         // [T, FF]
            CudaBuffer act_f16;    // [T, FF]
        };

        struct StepCache {
            CudaBuffer g_in_inv_rms; // [T]
            CudaBuffer g_n;          // [T, E]
            std::vector<LayerCache> layers;
            CudaBuffer g_out;        // [T, E]
            CudaBuffer xo;           // [T, E]
            CudaBuffer xo_f16;       // [T, E]
            CudaBuffer xo_inv_rms;   // [T]
            CudaBuffer h_pred;       // [T, D]
        };

        auto alloc_cache = [&](StepCache& c) {
            c.g_in_inv_rms.allocate(static_cast<size_t>(max_T) * sizeof(float));
            c.g_n.allocate(TE * sizeof(float));
            c.layers.resize(static_cast<size_t>(L_dec));
            for (int l = 0; l < L_dec; ++l) {
                auto& lc = c.layers[static_cast<size_t>(l)];
                lc.x_in.allocate(TE * sizeof(float));
                lc.xa.allocate(TE * sizeof(float));
                lc.xa_f16.allocate(TE * sizeof(uint16_t));
                lc.xa_inv_rms.allocate(static_cast<size_t>(max_T) * sizeof(float));
                lc.q.allocate(static_cast<size_t>(max_T) * Qdim * sizeof(float));
                lc.k.allocate(static_cast<size_t>(max_T) * KVdim * sizeof(float));
                lc.v.allocate(static_cast<size_t>(max_T) * KVdim * sizeof(float));
                lc.dk_acc.allocate(static_cast<size_t>(max_T) * KVdim * sizeof(float));
                lc.dv_acc.allocate(static_cast<size_t>(max_T) * KVdim * sizeof(float));
                lc.P.allocate(static_cast<size_t>(max_B) * H * S * S * sizeof(float));
                lc.attn_o.allocate(static_cast<size_t>(max_T) * Qdim * sizeof(float));
                lc.attn_o_f16.allocate(static_cast<size_t>(max_T) * Qdim * sizeof(uint16_t));
                lc.x1.allocate(TE * sizeof(float));
                lc.xf.allocate(TE * sizeof(float));
                lc.xf_f16.allocate(TE * sizeof(uint16_t));
                lc.xf_inv_rms.allocate(static_cast<size_t>(max_T) * sizeof(float));
                lc.gate.allocate(TFF * sizeof(float));
                lc.up.allocate(TFF * sizeof(float));
                lc.act_f16.allocate(TFF * sizeof(uint16_t));
            }
            c.g_out.allocate(TE * sizeof(float));
            c.xo.allocate(TE * sizeof(float));
            c.xo_f16.allocate(TE * sizeof(uint16_t));
            c.xo_inv_rms.allocate(static_cast<size_t>(max_T) * sizeof(float));
            c.h_pred.allocate(TD * sizeof(float));
        };

        StepCache caches[3];
        for (int s = 0; s < n_rollout; ++s) alloc_cache(caches[s]);

        // Shared backward scratch buffers
        CudaBuffer d_tmp_a(TE * sizeof(float));
        CudaBuffer d_dh_pred(TD * sizeof(float));
        CudaBuffer d_dh_pred16(TD * sizeof(uint16_t));
        CudaBuffer d_dxo(TE * sizeof(float));
        CudaBuffer d_dx_cur(TE * sizeof(float));
        CudaBuffer d_dx_cur16(TE * sizeof(uint16_t));
        CudaBuffer d_dg_in(TE * sizeof(float));
        CudaBuffer d_dg_in16(TE * sizeof(uint16_t));
        CudaBuffer d_dact(TFF * sizeof(float));
        CudaBuffer d_dgate(TFF * sizeof(float));
        CudaBuffer d_dup(TFF * sizeof(float));
        CudaBuffer d_dgate16(TFF * sizeof(uint16_t));
        CudaBuffer d_dup16(TFF * sizeof(uint16_t));
        CudaBuffer d_dxf(TE * sizeof(float));
        CudaBuffer d_dx1(TE * sizeof(float));
        CudaBuffer d_dx1_16(TE * sizeof(uint16_t));
        CudaBuffer d_dao(static_cast<size_t>(max_T) * Qdim * sizeof(float));
        CudaBuffer d_dS(static_cast<size_t>(max_B) * H * S * S * sizeof(float));
        CudaBuffer d_dq(static_cast<size_t>(max_T) * Qdim * sizeof(float));
        CudaBuffer d_dq16(static_cast<size_t>(max_T) * Qdim * sizeof(uint16_t));
        CudaBuffer d_dk16(static_cast<size_t>(max_T) * KVdim * sizeof(uint16_t));
        CudaBuffer d_dv16(static_cast<size_t>(max_T) * KVdim * sizeof(uint16_t));
        CudaBuffer d_dxa(TE * sizeof(float));
        CudaBuffer d_dx0_16(TE * sizeof(uint16_t));

        constexpr int kCeChunk = 128;
        CudaBuffer d_ce_h16;
        CudaBuffer d_ce_pred_logits;
        CudaBuffer d_ce_tgt_logits;
        CudaBuffer d_ce_dlogits16;
        if (use_kl) {
            d_ce_h16.allocate(static_cast<size_t>(kCeChunk) * D * sizeof(uint16_t));
            d_ce_pred_logits.allocate(static_cast<size_t>(kCeChunk) * draft_hot_k * sizeof(float));
            d_ce_tgt_logits.allocate(static_cast<size_t>(kCeChunk) * draft_hot_k * sizeof(float));
            d_ce_dlogits16.allocate(static_cast<size_t>(kCeChunk) * draft_hot_k * sizeof(uint16_t));
        }
        // [0]=l1, [1]=cos, [2]=kl, [3]=kl_n, [4]=top1_tgt, [5]=top2_tgt, [6]=top1_hard, [7]=hard_n, [8]=hid_n
        CudaBuffer d_metrics(12 * sizeof(float));

        // Host staging buffers
        std::vector<uint16_t> h_stage(host_data.is_i8 ? 0u : TD);
        std::vector<int8_t>   h_stage_i8(host_data.is_i8 ? TD : 0u);
        std::vector<float>    h_stage_sc(host_data.is_i8 ? static_cast<size_t>(max_T) : 0u);
        std::vector<int32_t>  h_b_top1(static_cast<size_t>(max_T), -1);
        std::vector<int32_t>  h_b_start(static_cast<size_t>(max_B), 0);

        auto upload_seq_to_f16 = [&](const uint16_t* src_f16, const int8_t* src_i8, const float* src_sc,
                                     int t_off, const std::vector<int>& seq_indices, int offset, int B,
                                     __half* dst_f16_gpu) {
            const int T = B * S;
            const size_t row_elems = static_cast<size_t>(D);
            if (host_data.is_i8) {
                for (int b = 0; b < B; ++b) {
                    const int sid = seq_indices[static_cast<size_t>(offset + b)];
                    const size_t seq_base = static_cast<size_t>(sid) * seq_len;
                    for (int t = 0; t < S; ++t) {
                        const size_t dst_row = static_cast<size_t>(b) * S + t;
                        const size_t src_row = seq_base + t + t_off;
                        std::memcpy(h_stage_i8.data() + dst_row * row_elems,
                                    src_i8 + src_row * row_elems,
                                    row_elems * sizeof(int8_t));
                        h_stage_sc[dst_row] = src_sc[src_row];
                    }
                }
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_h_tmp_i8.data(), h_stage_i8.data(),
                                                 static_cast<size_t>(T) * D * sizeof(int8_t),
                                                 cudaMemcpyHostToDevice, stream.get()));
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_h_tmp_sc.data(), h_stage_sc.data(),
                                                 static_cast<size_t>(T) * sizeof(float),
                                                 cudaMemcpyHostToDevice, stream.get()));
                const int64_t tot = static_cast<int64_t>(T) * D;
                k_dequant_i8_row_to_f16<<<static_cast<unsigned int>((tot + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                    d_h_tmp_i8.as<int8_t>(), d_h_tmp_sc.as<float>(), dst_f16_gpu, T, D);
            } else {
                for (int b = 0; b < B; ++b) {
                    const int sid = seq_indices[static_cast<size_t>(offset + b)];
                    const size_t seq_base = static_cast<size_t>(sid) * seq_len;
                    for (int t = 0; t < S; ++t) {
                        const size_t dst_row = static_cast<size_t>(b) * S + t;
                        std::memcpy(h_stage.data() + dst_row * row_elems,
                                    src_f16 + (seq_base + t + t_off) * row_elems,
                                    row_elems * sizeof(uint16_t));
                    }
                }
                SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_f16_gpu, h_stage.data(),
                                                 static_cast<size_t>(T) * D * sizeof(uint16_t),
                                                 cudaMemcpyHostToDevice, stream.get()));
            }
        };

        auto pack_and_norm_seq = [&](const uint16_t* src_f16, const int8_t* src_i8, const float* src_sc,
                                     int t_off, const std::vector<int>& seq_indices, int offset, int B,
                                     __half* dst_normed_gpu) {
            const int T = B * S;
            upload_seq_to_f16(src_f16, src_i8, src_sc, t_off, seq_indices, offset, B, d_h_tmp16.as<__half>());
            k_rms_norm_f16in_fwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, stream.get()>>>(
                d_h_tmp16.as<__half>(), nullptr, dst_normed_gpu, nullptr, T, D, cfg.rms_eps);
            // Synchronize before reusing host staging buffers
            stream.synchronize();
        };

        auto pack_batch = [&](const std::vector<int>& seq_indices, int offset, int B) {
            const int T = B * S;

            if (use_ml) {
                pack_and_norm_seq(eff_h_low_f16, eff_h_low_i8, eff_h_low_sc, 0, seq_indices, offset, B, d_hlow_n16.as<__half>());
                pack_and_norm_seq(eff_h_mid_f16, eff_h_mid_i8, eff_h_mid_sc, 0, seq_indices, offset, B, d_hmid_n16.as<__half>());
            }
            pack_and_norm_seq(host_data.h_high_f16, host_data.h_high_i8, host_data.h_high_sc, 0, seq_indices, offset, B, d_hhigh_n16.as<__half>());
            pack_and_norm_seq(host_data.e_f16,      host_data.e_i8,      host_data.e_sc,      1, seq_indices, offset, B, d_en_f16.as<__half>());

            // Pack target h_high[t+1], top1[t+1], and per-sequence loss_start_t
            upload_seq_to_f16(host_data.h_high_f16, host_data.h_high_i8, host_data.h_high_sc,
                              1, seq_indices, offset, B, d_htgt.as<__half>());
            for (int b = 0; b < B; ++b) {
                const int sid = seq_indices[static_cast<size_t>(offset + b)];
                const size_t seq_base = static_cast<size_t>(sid) * seq_len;
                h_b_start[static_cast<size_t>(b)] = h_loss_start_t ? std::max(0, h_loss_start_t[sid]) : 0;
                if (h_top1_hot_idx) {
                    for (int t = 0; t < S; ++t) {
                        h_b_top1[static_cast<size_t>(b) * S + t] = h_top1_hot_idx[seq_base + t + 1];
                    }
                }
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_loss_start.data(), h_b_start.data(),
                                             static_cast<size_t>(B) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream.get()));
            if (use_kl && h_top1_hot_idx) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_top1.data(), h_b_top1.data(),
                                                 static_cast<size_t>(T) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream.get()));
            }
            stream.synchronize();
        };

        auto count_valid_tokens = [&](int B, int min_t) -> int {
            int n_val_tok = 0;
            for (int b = 0; b < B; ++b) {
                const int eff_min = std::max(min_t, h_b_start[static_cast<size_t>(b)]);
                if (S > eff_min) n_val_tok += (S - eff_min);
            }
            return n_val_tok;
        };

        auto run_fuse_step0 = [&](int B) {
            const int T = B * S;
            // g_0_clean = w_fc_high @ h_high_n (+ w_fc_low @ h_low_n + w_fc_mid @ h_mid_n)
            gemm_fwd_f16_f32(cublas.get(), d_hhigh_n16.as<__half>(), w_f16(pidx.w_fc_high), d_g0_clean.as<float>(), T, E, D, 0.0f);
            if (use_ml) {
                gemm_fwd_f16_f32(cublas.get(), d_hlow_n16.as<__half>(), w_f16(pidx.w_fc_low), d_g0_clean.as<float>(), T, E, D, 1.0f);
                gemm_fwd_f16_f32(cublas.get(), d_hmid_n16.as<__half>(), w_f16(pidx.w_fc_mid), d_g0_clean.as<float>(), T, E, D, 1.0f);
            }
            // Shared e_proj = w_fc_e @ rms_norm(e_in) (computed ONCE across all 3 rollout steps!)
            gemm_fwd_f16_f32(cublas.get(), d_en_f16.as<__half>(), w_f16(pidx.w_fc_e), d_e_proj.as<float>(), T, E, D, 0.0f);
        };

        auto run_decoder_fwd = [&](int step_r, const float* g_in_ptr, int B) {
            StepCache& c = caches[step_r];
            const int T = B * S;
            cudaStream_t st = stream.get();
            const int64_t n_te  = static_cast<int64_t>(T) * E;
            const int64_t n_tff = static_cast<int64_t>(T) * FF;

            // x_in = rms_norm(g_in, g_norm) + e_proj + b_fc
            k_rms_norm_fwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                g_in_ptr, w_f32(pidx.g_norm), c.g_n.as<float>(), nullptr,
                c.g_in_inv_rms.as<float>(), T, E, cfg.rms_eps);
            k_add2_bias<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                c.g_n.as<float>(), d_e_proj.as<float>(), w_f32(pidx.b_fc), c.layers[0].x_in.as<float>(), T, E);

            for (int l = 0; l < L_dec; ++l) {
                const auto& li = pidx.layers[static_cast<size_t>(l)];
                auto& lc = c.layers[static_cast<size_t>(l)];
                float* x_next = (l + 1 < L_dec) ? c.layers[static_cast<size_t>(l + 1)].x_in.as<float>() : c.g_out.as<float>();

                k_rms_norm_fwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                    lc.x_in.as<float>(), w_f32(li.attn_norm), lc.xa.as<float>(), lc.xa_f16.as<__half>(),
                    lc.xa_inv_rms.as<float>(), T, E, cfg.rms_eps);

                gemm_fwd_f16_f32(cublas.get(), lc.xa_f16.as<__half>(), w_f16(li.wq), lc.q.as<float>(), T, Qdim,  E, 0.0f);
                gemm_fwd_f16_f32(cublas.get(), lc.xa_f16.as<__half>(), w_f16(li.wk), lc.k.as<float>(), T, KVdim, E, 0.0f);
                gemm_fwd_f16_f32(cublas.get(), lc.xa_f16.as<__half>(), w_f16(li.wv), lc.v.as<float>(), T, KVdim, E, 0.0f);

                {
                    const int64_t q_pairs = static_cast<int64_t>(B) * S * H * 32;
                    const int64_t k_pairs = static_cast<int64_t>(B) * S * Hkv * 32;
                    k_rope_neox_batched<<<static_cast<unsigned int>((q_pairs + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                        lc.q.as<float>(), B, S, H, 64, cfg.rope_freq_base, 1.0f);
                    k_rope_neox_batched<<<static_cast<unsigned int>((k_pairs + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                        lc.k.as<float>(), B, S, Hkv, 64, cfg.rope_freq_base, 1.0f);
                }

                {
                    const int rows = B * H * S;
                    const int wpb = 8;
                    const float* K0 = caches[0].layers[static_cast<size_t>(l)].k.as<float>();
                    const float* K1 = (step_r >= 1) ? caches[1].layers[static_cast<size_t>(l)].k.as<float>() : K0;
                    const float* K2 = (step_r >= 2) ? caches[2].layers[static_cast<size_t>(l)].k.as<float>() : K1;
                    const float* V0 = caches[0].layers[static_cast<size_t>(l)].v.as<float>();
                    const float* V1 = (step_r >= 1) ? caches[1].layers[static_cast<size_t>(l)].v.as<float>() : V0;
                    const float* V2 = (step_r >= 2) ? caches[2].layers[static_cast<size_t>(l)].v.as<float>() : V1;
                    k_train_gqa_fwd<<<static_cast<unsigned int>((rows + wpb - 1) / wpb), wpb * 32, 0, st>>>(
                        lc.q.as<float>(), K0, K1, K2, V0, V1, V2,
                        lc.attn_o.as<float>(), lc.P.as<float>(), B, S, H, Hkv, attn_scale, step_r);
                }

                k_f32_to_f16<<<static_cast<unsigned int>((static_cast<int64_t>(T) * Qdim + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    lc.attn_o.as<float>(), lc.attn_o_f16.as<__half>(), static_cast<int64_t>(T) * Qdim);
                gemm_fwd_f16_f32(cublas.get(), lc.attn_o_f16.as<__half>(), w_f16(li.wo), d_tmp_a.as<float>(), T, E, Qdim, 0.0f);
                k_add_elem<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    lc.x_in.as<float>(), d_tmp_a.as<float>(), lc.x1.as<float>(), n_te);

                k_rms_norm_fwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                    lc.x1.as<float>(), w_f32(li.ffn_norm), lc.xf.as<float>(), lc.xf_f16.as<__half>(),
                    lc.xf_inv_rms.as<float>(), T, E, cfg.rms_eps);

                gemm_fwd_f16_f32(cublas.get(), lc.xf_f16.as<__half>(), w_f16(li.w_gate), lc.gate.as<float>(), T, FF, E, 0.0f);
                gemm_fwd_f16_f32(cublas.get(), lc.xf_f16.as<__half>(), w_f16(li.w_up),   lc.up.as<float>(),   T, FF, E, 0.0f);
                k_swiglu_fwd<<<static_cast<unsigned int>((n_tff + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    lc.gate.as<float>(), lc.up.as<float>(), nullptr, lc.act_f16.as<__half>(), n_tff);
                gemm_fwd_f16_f32(cublas.get(), lc.act_f16.as<__half>(), w_f16(li.w_down), d_tmp_a.as<float>(), T, E, FF, 0.0f);
                k_add_elem<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    lc.x1.as<float>(), d_tmp_a.as<float>(), x_next, n_te);
            }

            // Output head: h_pred = w_out @ rms_norm(g_out, out_norm)
            k_rms_norm_fwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                c.g_out.as<float>(), w_f32(pidx.out_norm), c.xo.as<float>(), c.xo_f16.as<__half>(),
                c.xo_inv_rms.as<float>(), T, E, cfg.rms_eps);
            gemm_fwd_f16_f32(cublas.get(), c.xo_f16.as<__half>(), w_f16(pidx.w_out), c.h_pred.as<float>(), T, D, E, 0.0f);
        };

        auto run_loss_and_kl = [&](const StepCache& c, int B, int min_t, int n_valid_tokens,
                                   float loss_w, bool compute_grad, float* d_dh_out) {
            const int T = B * S;
            cudaStream_t st = stream.get();
            const bool want_hidden_grad = compute_grad && (opts.l1_loss_weight > 0.0f || opts.cos_loss_weight > 0.0f);
            if (!compute_grad || want_hidden_grad) {
                k_hidden_loss_bwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                    c.h_pred.as<float>(), d_htgt.as<__half>(), d_loss_start.as<int32_t>(),
                    want_hidden_grad ? d_dh_out : nullptr, d_metrics.as<float>(),
                    B, S, D, min_t, n_valid_tokens, loss_w, opts.l1_loss_weight, opts.cos_loss_weight, want_hidden_grad);
            } else if (d_dh_out) {
                SONIC_CUDA_CHECK(cudaMemsetAsync(d_dh_out, 0, static_cast<size_t>(T) * D * sizeof(float), st));
            }

            if (use_kl && n_valid_tokens > 0) {
                constexpr float kCeFp16Scale = 1024.0f;
                const float kl_gemm_alpha = (loss_w * opts.ce_loss_weight * inv_kl_T) /
                                            (static_cast<float>(n_valid_tokens) * kCeFp16Scale);
                for (int r0 = 0; r0 < T; r0 += kCeChunk) {
                    const int bc = std::min(kCeChunk, T - r0);
                    const int64_t n_elem = static_cast<int64_t>(bc) * D;
                    gemm_fwd_f16_f32(cublas.get(), d_htgt.as<__half>() + static_cast<size_t>(r0) * D,
                                     static_cast<const __half*>(d_hot_lm_f16),
                                     d_ce_tgt_logits.as<float>(), bc, draft_hot_k, D, 0.0f);
                    k_f32_to_f16<<<static_cast<unsigned int>((n_elem + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                        c.h_pred.as<float>() + static_cast<size_t>(r0) * D, d_ce_h16.as<__half>(), n_elem);
                    gemm_fwd_f16_f32(cublas.get(), d_ce_h16.as<__half>(),
                                     static_cast<const __half*>(d_hot_lm_f16),
                                     d_ce_pred_logits.as<float>(), bc, draft_hot_k, D, 0.0f);
                    k_kl_logits_bwd<<<static_cast<unsigned int>(bc), kEagleBlock, 0, st>>>(
                        d_ce_pred_logits.as<float>(), d_ce_tgt_logits.as<float>(),
                        h_top1_hot_idx ? (d_top1.as<int32_t>() + r0) : nullptr,
                        d_loss_start.as<int32_t>(),
                        d_ce_dlogits16.as<__half>(), d_metrics.as<float>() + 2,
                        bc, draft_hot_k, min_t, S, r0, inv_kl_T, kCeFp16Scale, compute_grad);
                    if (compute_grad && d_dh_out) {
                        gemm_bwd_dx_f16_f32(cublas.get(), d_ce_dlogits16.as<__half>(),
                                            static_cast<const __half*>(d_hot_lm_f16),
                                            d_dh_out + static_cast<size_t>(r0) * D,
                                            bc, draft_hot_k, D, 1.0f, kl_gemm_alpha);
                    }
                }
            }
        };

        auto run_decoder_bwd = [&](int step_r, const float* g_in_ptr,
                                   const float* d_dh_in_pred, const float* d_gout_bptt,
                                   int bptt_min_t, int B, float* d_dg_in_out) {
            StepCache& c = caches[step_r];
            const int T = B * S;
            cudaStream_t st = stream.get();
            const int64_t n_td  = static_cast<int64_t>(T) * D;
            const int64_t n_te  = static_cast<int64_t>(T) * E;
            const int64_t n_tff = static_cast<int64_t>(T) * FF;

            // h_pred = xo @ w_out^T
            k_f32_to_f16<<<static_cast<unsigned int>((n_td + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                d_dh_in_pred, d_dh_pred16.as<__half>(), n_td);
            gemm_bwd_dw_f16_f32(cublas.get(), d_dh_pred16.as<__half>(), c.xo_f16.as<__half>(), g_f32(pidx.w_out), T, D, E, 1.0f);
            gemm_bwd_dx_f16_f32(cublas.get(), d_dh_pred16.as<__half>(), w_f16(pidx.w_out), d_dxo.as<float>(), T, D, E, 0.0f);

            // xo = rms_norm(g_out, out_norm) -> d_dx_cur (= dL / d g_out)
            k_rms_norm_bwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                d_dxo.as<float>(), c.g_out.as<float>(), w_f32(pidx.out_norm), c.xo_inv_rms.as<float>(),
                d_dx_cur.as<float>(), g_f32(pidx.out_norm), T, E, false);

            // Add direct-latent BPTT gradient from step (r + 1) into d_dx_cur (= dL / d g_out)
            if (d_gout_bptt) {
                k_add_latent_bptt_f32<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_gout_bptt, d_dx_cur.as<float>(), B, S, E, bptt_min_t);
            }

            // Reverse through Transformer layers l = L_dec - 1 .. 0
            for (int l = L_dec - 1; l >= 0; --l) {
                const auto& li = pidx.layers[static_cast<size_t>(l)];
                auto& lc = c.layers[static_cast<size_t>(l)];

                k_f32_to_f16<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_dx_cur.as<float>(), d_dx_cur16.as<__half>(), n_te);
                gemm_bwd_dw_f16_f32(cublas.get(), d_dx_cur16.as<__half>(), lc.act_f16.as<__half>(), g_f32(li.w_down), T, E, FF, 1.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dx_cur16.as<__half>(), w_f16(li.w_down), d_dact.as<float>(), T, E, FF, 0.0f);

                k_swiglu_bwd<<<static_cast<unsigned int>((n_tff + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_dact.as<float>(), lc.gate.as<float>(), lc.up.as<float>(),
                    d_dgate.as<float>(), d_dup.as<float>(), n_tff);
                k_f32_to_f16<<<static_cast<unsigned int>((n_tff + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_dgate.as<float>(), d_dgate16.as<__half>(), n_tff);
                k_f32_to_f16<<<static_cast<unsigned int>((n_tff + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_dup.as<float>(), d_dup16.as<__half>(), n_tff);

                gemm_bwd_dw_f16_f32(cublas.get(), d_dgate16.as<__half>(), lc.xf_f16.as<__half>(), g_f32(li.w_gate), T, FF, E, 1.0f);
                gemm_bwd_dw_f16_f32(cublas.get(), d_dup16.as<__half>(),   lc.xf_f16.as<__half>(), g_f32(li.w_up),   T, FF, E, 1.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dgate16.as<__half>(), w_f16(li.w_gate), d_dxf.as<float>(), T, FF, E, 0.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dup16.as<__half>(),   w_f16(li.w_up),   d_dxf.as<float>(), T, FF, E, 1.0f);

                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_dx1.data(), d_dx_cur.data(), n_te * sizeof(float), cudaMemcpyDeviceToDevice, st));
                k_rms_norm_bwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                    d_dxf.as<float>(), lc.x1.as<float>(), w_f32(li.ffn_norm), lc.xf_inv_rms.as<float>(),
                    d_dx1.as<float>(), g_f32(li.ffn_norm), T, E, true);

                k_f32_to_f16<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_dx1.as<float>(), d_dx1_16.as<__half>(), n_te);
                gemm_bwd_dw_f16_f32(cublas.get(), d_dx1_16.as<__half>(), lc.attn_o_f16.as<__half>(), g_f32(li.wo), T, E, Qdim, 1.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dx1_16.as<__half>(), w_f16(li.wo), d_dao.as<float>(), T, E, Qdim, 0.0f);

                {
                    const int q_rows = B * H * S;
                    const int kv_rows = B * Hkv * S;
                    const int wpb = 8;
                    const float* K0 = caches[0].layers[static_cast<size_t>(l)].k.as<float>();
                    const float* K1 = (step_r >= 1) ? caches[1].layers[static_cast<size_t>(l)].k.as<float>() : K0;
                    const float* K2 = (step_r >= 2) ? caches[2].layers[static_cast<size_t>(l)].k.as<float>() : K1;
                    const float* V0 = caches[0].layers[static_cast<size_t>(l)].v.as<float>();
                    const float* V1 = (step_r >= 1) ? caches[1].layers[static_cast<size_t>(l)].v.as<float>() : V0;
                    const float* V2 = (step_r >= 2) ? caches[2].layers[static_cast<size_t>(l)].v.as<float>() : V1;
                    k_train_gqa_bwd_dq<<<static_cast<unsigned int>((q_rows + wpb - 1) / wpb), wpb * 32, 0, st>>>(
                        d_dao.as<float>(), lc.attn_o.as<float>(), lc.P.as<float>(),
                        K0, K1, K2, V0, V1, V2, d_dq.as<float>(), d_dS.as<float>(),
                        B, S, H, Hkv, attn_scale, step_r);

                    float* dK0 = caches[0].layers[static_cast<size_t>(l)].dk_acc.as<float>();
                    float* dK1 = (step_r >= 1) ? caches[1].layers[static_cast<size_t>(l)].dk_acc.as<float>() : nullptr;
                    float* dK2 = (step_r >= 2) ? caches[2].layers[static_cast<size_t>(l)].dk_acc.as<float>() : nullptr;
                    float* dV0 = caches[0].layers[static_cast<size_t>(l)].dv_acc.as<float>();
                    float* dV1 = (step_r >= 1) ? caches[1].layers[static_cast<size_t>(l)].dv_acc.as<float>() : nullptr;
                    float* dV2 = (step_r >= 2) ? caches[2].layers[static_cast<size_t>(l)].dv_acc.as<float>() : nullptr;
                    k_train_gqa_bwd_dkv<<<static_cast<unsigned int>((kv_rows + wpb - 1) / wpb), wpb * 32, 0, st>>>(
                        d_dao.as<float>(), lc.q.as<float>(), lc.P.as<float>(), d_dS.as<float>(),
                        dK0, dK1, dK2, dV0, dV1, dV2, B, S, H, Hkv, step_r);
                }

                // lc.dk_acc / lc.dv_acc now hold COMPLETE post-RoPE gradients from step_r AND all later steps r' > step_r!
                float* cur_dk = lc.dk_acc.as<float>();
                float* cur_dv = lc.dv_acc.as<float>();
                {
                    const int64_t q_pairs = static_cast<int64_t>(B) * S * H * 32;
                    const int64_t k_pairs = static_cast<int64_t>(B) * S * Hkv * 32;
                    k_rope_neox_batched<<<static_cast<unsigned int>((q_pairs + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                        d_dq.as<float>(), B, S, H, 64, cfg.rope_freq_base, -1.0f);
                    k_rope_neox_batched<<<static_cast<unsigned int>((k_pairs + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                        cur_dk, B, S, Hkv, 64, cfg.rope_freq_base, -1.0f);
                }

                k_f32_to_f16<<<static_cast<unsigned int>((static_cast<int64_t>(T) * Qdim + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    d_dq.as<float>(), d_dq16.as<__half>(), static_cast<int64_t>(T) * Qdim);
                k_f32_to_f16<<<static_cast<unsigned int>((static_cast<int64_t>(T) * KVdim + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    cur_dk, d_dk16.as<__half>(), static_cast<int64_t>(T) * KVdim);
                k_f32_to_f16<<<static_cast<unsigned int>((static_cast<int64_t>(T) * KVdim + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                    cur_dv, d_dv16.as<__half>(), static_cast<int64_t>(T) * KVdim);

                gemm_bwd_dw_f16_f32(cublas.get(), d_dq16.as<__half>(), lc.xa_f16.as<__half>(), g_f32(li.wq), T, Qdim,  E, 1.0f);
                gemm_bwd_dw_f16_f32(cublas.get(), d_dk16.as<__half>(), lc.xa_f16.as<__half>(), g_f32(li.wk), T, KVdim, E, 1.0f);
                gemm_bwd_dw_f16_f32(cublas.get(), d_dv16.as<__half>(), lc.xa_f16.as<__half>(), g_f32(li.wv), T, KVdim, E, 1.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dq16.as<__half>(), w_f16(li.wq), d_dxa.as<float>(), T, Qdim,  E, 0.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dk16.as<__half>(), w_f16(li.wk), d_dxa.as<float>(), T, KVdim, E, 1.0f);
                gemm_bwd_dx_f16_f32(cublas.get(), d_dv16.as<__half>(), w_f16(li.wv), d_dxa.as<float>(), T, KVdim, E, 1.0f);

                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_dx_cur.data(), d_dx1.data(), n_te * sizeof(float), cudaMemcpyDeviceToDevice, st));
                k_rms_norm_bwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                    d_dxa.as<float>(), lc.x_in.as<float>(), w_f32(li.attn_norm), lc.xa_inv_rms.as<float>(),
                    d_dx_cur.as<float>(), g_f32(li.attn_norm), T, E, true);
            }

            // Combiner backward: x_in = rms_norm(g_in, g_norm) + w_fc_e @ e_n + b_fc
            k_bias_bwd<<<static_cast<unsigned int>((E + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                d_dx_cur.as<float>(), g_f32(pidx.b_fc), T, E);
            k_f32_to_f16<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, st>>>(
                d_dx_cur.as<float>(), d_dx0_16.as<__half>(), n_te);
            gemm_bwd_dw_f16_f32(cublas.get(), d_dx0_16.as<__half>(), d_en_f16.as<__half>(), g_f32(pidx.w_fc_e), T, E, D, 1.0f);

            // Backward through g_norm -> d_dg_in_out (= dL / d g_in)
            k_rms_norm_bwd<<<static_cast<unsigned int>(T), kEagleBlock, 0, st>>>(
                d_dx_cur.as<float>(), g_in_ptr, w_f32(pidx.g_norm), c.g_in_inv_rms.as<float>(),
                d_dg_in_out, g_f32(pidx.g_norm), T, E, false);
        };

        std::vector<int> train_ids(static_cast<size_t>(n_train));
        std::iota(train_ids.begin(), train_ids.end(), 0);
        std::vector<int> val_ids(static_cast<size_t>(n_val));
        std::iota(val_ids.begin(), val_ids.end(), n_train);

        const int steps_per_epoch = (n_train + max_B - 1) / max_B;
        const int total_steps = std::max(1, opts.epochs * steps_per_epoch);
        const int warmup_steps = std::max(1, total_steps / 20);
        int global_step = 0;

        double best_val_loss = 1e30;
        std::vector<uint16_t> best_weights_f16(total_params);
        bool has_best = false;

        const float drop_p = std::clamp(opts.dropout_prob, 0.0f, 0.5f);
        const auto t_start = std::chrono::steady_clock::now();
        if (opts.verbose) {
            std::printf("[EAGLE-3 v3%s] params=%.2fM L=%d d_e=%d (%dH:%dKV ff=%d multi_layer=%d) | train=%d val=%d seq_len=%d B=%d epochs=%d lr=%.2e wd=%.3f l1_w=%.2f cos_w=%.2f kl_w=%.2f T=%.2f noise=%.3f drop=%.2f rollouts=%d (TTT-KV)\n",
                        host_data.is_i8 ? " i8" : "",
                        static_cast<double>(total_params) / 1e6, L_dec, E, H, Hkv, FF, use_ml ? 1 : 0,
                        n_train, n_val, seq_len, max_B, opts.epochs, opts.lr, opts.weight_decay,
                        opts.l1_loss_weight, opts.cos_loss_weight,
                        use_kl ? opts.ce_loss_weight : 0.0f, opts.kl_temperature, opts.input_noise_std, drop_p, n_rollout);
            std::fflush(stdout);
        }

        for (int epoch = 0; epoch < opts.epochs; ++epoch) {
            std::shuffle(train_ids.begin(), train_ids.end(), rng);
            double tr_l1 = 0.0, tr_cos = 0.0, tr_kl = 0.0, tr_kl_n = 0.0, tr_hid_n = 0.0;

            for (int off = 0; off < n_train; off += max_B) {
                const int B = std::min(max_B, n_train - off);
                const int T = B * S;
                const int64_t n_te = static_cast<int64_t>(T) * E;
                pack_batch(train_ids, off, B);

                d_g.zero(stream.get());
                d_metrics.zero(stream.get());
                for (int r = 0; r < n_rollout; ++r) {
                    for (int l = 0; l < L_dec; ++l) {
                        caches[r].layers[static_cast<size_t>(l)].dk_acc.zero(stream.get());
                        caches[r].layers[static_cast<size_t>(l)].dv_acc.zero(stream.get());
                    }
                }

                constexpr float kGradScale = 4096.0f;
                constexpr float kInvGradScale = 1.0f / kGradScale;

                // 1. Multi-layer fusion g_0 + shared e_proj
                run_fuse_step0(B);

                // Optional Gaussian noise + inverted latent dropout on g_0 (training only!)
                const uint32_t reg_seed = static_cast<uint32_t>(global_step + 1);
                if (opts.input_noise_std > 0.0f) {
                    const int64_t pairs = (n_te + 1) / 2;
                    k_add_gaussian_noise_f32<<<static_cast<unsigned int>((pairs + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                        d_g0_clean.as<float>(), d_g_in[0].as<float>(), n_te,
                        opts.input_noise_std, reg_seed);
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_g_in[0].data(), d_g0_clean.data(),
                                                     static_cast<size_t>(n_te) * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream.get()));
                }
                if (drop_p > 0.0f) {
                    k_apply_latent_dropout_f32<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                        d_g_in[0].as<float>(), n_te, drop_p, reg_seed);
                }

                // 2. TRUE EAGLE-3 Train-Time-Test 3-step direct-latent forward rollout (K0/V0 prefix + diagonal KV!)
                run_decoder_fwd(0, d_g_in[0].as<float>(), B);
                for (int r = 1; r < n_rollout; ++r) {
                    k_shift_latent_rollout_f32<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                        d_g_in[r - 1].as<float>(), caches[r - 1].g_out.as<float>(),
                        d_g_in[r].as<float>(), B, S, E, r);
                    run_decoder_fwd(r, d_g_in[r].as<float>(), B);
                }

                // 3. Exact reverse-mode BPTT across rollout steps (r = n_rollout - 1 .. 0) + Train-Time-Test dK/dV!
                for (int r = n_rollout - 1; r >= 0; --r) {
                    const int n_val_tok = count_valid_tokens(B, r);
                    run_loss_and_kl(caches[r], B, r, n_val_tok, rollout_w[r] * kGradScale, true, d_dh_pred.as<float>());
                    run_decoder_bwd(r, d_g_in[r].as<float>(), d_dh_pred.as<float>(),
                                    (r + 1 < n_rollout) ? d_dg_in.as<float>() : nullptr,
                                    r + 1, B, d_dg_in.as<float>());
                }

                // 4. Multi-layer fusion weight gradients (exact backward through inverted g_0 dropout!)
                if (drop_p > 0.0f) {
                    k_apply_latent_dropout_f32<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                        d_dg_in.as<float>(), n_te, drop_p, reg_seed);
                }
                k_f32_to_f16<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                    d_dg_in.as<float>(), d_dg_in16.as<__half>(), n_te);
                gemm_bwd_dw_f16_f32(cublas.get(), d_dg_in16.as<__half>(), d_hhigh_n16.as<__half>(), g_f32(pidx.w_fc_high), T, E, D, 1.0f);
                if (use_ml) {
                    gemm_bwd_dw_f16_f32(cublas.get(), d_dg_in16.as<__half>(), d_hlow_n16.as<__half>(), g_f32(pidx.w_fc_low), T, E, D, 1.0f);
                    gemm_bwd_dw_f16_f32(cublas.get(), d_dg_in16.as<__half>(), d_hmid_n16.as<__half>(), g_f32(pidx.w_fc_mid), T, E, D, 1.0f);
                }

                // 5. Global gradient norm + AdamW update
                ++global_step;
                float lr_now = opts.lr;
                if (global_step <= warmup_steps) {
                    const float frac = static_cast<float>(global_step) / static_cast<float>(warmup_steps);
                    lr_now = opts.lr * (0.1f + 0.9f * frac);
                } else {
                    const float prog = static_cast<float>(global_step - warmup_steps) /
                                       static_cast<float>(std::max(1, total_steps - warmup_steps));
                    const float cos_dec = 0.5f * (1.0f + std::cos(3.14159265f * std::min(1.0f, prog)));
                    lr_now = opts.lr * (0.05f + 0.95f * cos_dec);
                }

                d_norm_sq.zero(stream.get());
                {
                    const int64_t n = static_cast<int64_t>(total_params);
                    const unsigned int grid_n = static_cast<unsigned int>(std::min<int64_t>(512, (n + kEagleBlock - 1) / kEagleBlock));
                    k_grad_norm_sq<<<grid_n, kEagleBlock, 0, stream.get()>>>(
                        d_g.as<float>(), d_norm_sq.as<float>(), n, kInvGradScale);
                }

                const float beta1 = 0.9f, beta2 = 0.95f;
                const float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(global_step)));
                const float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(global_step)));
                for (int p = 0; p < pidx.total_slots; ++p) {
                    const int64_t cnt = static_cast<int64_t>(layout[static_cast<size_t>(p)].count);
                    const float wd = layout[static_cast<size_t>(p)].apply_wd ? opts.weight_decay : 0.0f;
                    k_adamw_step<<<static_cast<unsigned int>((cnt + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                        w_f32(p), w_f16(p), g_f32(p),
                        d_m.as<float>() + offsets[static_cast<size_t>(p)],
                        d_v.as<float>() + offsets[static_cast<size_t>(p)],
                        d_norm_sq.as<float>(), cnt, lr_now, wd, beta1, beta2, inv_bc1, inv_bc2, kInvGradScale, 1.0f);
                }

                float h_m[12]{};
                SONIC_CUDA_CHECK(cudaMemcpyAsync(h_m, d_metrics.data(), sizeof(h_m), cudaMemcpyDeviceToHost, stream.get()));
                stream.synchronize();
                tr_l1    += static_cast<double>(h_m[0]);
                tr_cos   += static_cast<double>(h_m[1]);
                tr_kl    += static_cast<double>(h_m[2]);
                tr_kl_n  += static_cast<double>(h_m[3]);
                tr_hid_n += static_cast<double>(h_m[8]);
            }

            // Honest multi-step validation pass (clean un-noised step-1, step-2, step-3 with exact TTT-KV!)
            double val_l1 = 0.0, val_cos = 0.0, val_htop1 = 0.0, val_hn = 0.0, val_hid_n = 0.0;
            double val_kl[3] = {0.0, 0.0, 0.0};
            double val_kl_n[3] = {0.0, 0.0, 0.0};
            double val_top1[3] = {0.0, 0.0, 0.0};
            double val_top2[3] = {0.0, 0.0, 0.0};
            if (n_val > 0) {
                for (int off = 0; off < n_val; off += max_B) {
                    const int B = std::min(max_B, n_val - off);
                    const int T = B * S;
                    const int64_t n_te = static_cast<int64_t>(T) * E;
                    pack_batch(val_ids, off, B);
                    run_fuse_step0(B);

                    for (int r = 0; r < n_rollout; ++r) {
                        const float* g_ptr = d_g0_clean.as<float>();
                        if (r > 0) {
                            const float* prev_gin = (r == 1) ? d_g0_clean.as<float>() : d_g_in[r - 1].as<float>();
                            k_shift_latent_rollout_f32<<<static_cast<unsigned int>((n_te + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream.get()>>>(
                                prev_gin, caches[r - 1].g_out.as<float>(), d_g_in[r].as<float>(), B, S, E, r);
                            g_ptr = d_g_in[r].as<float>();
                        }
                        d_metrics.zero(stream.get());
                        run_decoder_fwd(r, g_ptr, B);
                        const int n_val_tok = count_valid_tokens(B, r);
                        run_loss_and_kl(caches[r], B, r, n_val_tok, 1.0f, false, nullptr);

                        float h_m[12]{};
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(h_m, d_metrics.data(), sizeof(h_m), cudaMemcpyDeviceToHost, stream.get()));
                        stream.synchronize();
                        if (r == 0) {
                            val_l1    += static_cast<double>(h_m[0]);
                            val_cos   += static_cast<double>(h_m[1]);
                            val_htop1 += static_cast<double>(h_m[6]);
                            val_hn    += static_cast<double>(h_m[7]);
                            val_hid_n += static_cast<double>(h_m[8]);
                        }
                        val_kl[r]   += static_cast<double>(h_m[2]);
                        val_kl_n[r] += static_cast<double>(h_m[3]);
                        val_top1[r] += static_cast<double>(h_m[4]);
                        val_top2[r] += static_cast<double>(h_m[5]);
                    }
                }
            }

            const double tr_l1_avg  = (tr_hid_n > 0.0) ? (tr_l1  / tr_hid_n) : 0.0;
            const double tr_cos_avg = (tr_hid_n > 0.0) ? (tr_cos / tr_hid_n) : 0.0;
            const double tr_kl_avg  = (tr_kl_n  > 0.0) ? (tr_kl  / tr_kl_n)  : 0.0;
            const double tr_loss    = (tr_hid_n > 0.0 ? (opts.l1_loss_weight * tr_l1_avg +
                                                         opts.cos_loss_weight * (1.0 - tr_cos_avg)) : 0.0) +
                                      opts.ce_loss_weight * tr_kl_avg;

            double val_loss = tr_loss;
            if (val_hid_n > 0.0) {
                const double vl1  = val_l1 / val_hid_n;
                const double vcos = val_cos / val_hid_n;
                double kl_wsum = 0.0, w_sum = 0.0;
                for (int r = 0; r < n_rollout; ++r) {
                    if (val_kl_n[r] > 0.0) {
                        kl_wsum += static_cast<double>(rollout_w[r]) * (val_kl[r] / val_kl_n[r]);
                        w_sum += static_cast<double>(rollout_w[r]);
                    }
                }
                const double vkl_eff = (w_sum > 0.0) ? (kl_wsum / w_sum) : 0.0;
                const double vt1_s1  = (val_kl_n[0] > 0.0) ? (100.0 * val_top1[0] / val_kl_n[0]) : 0.0;
                const double vt1_s2  = (val_kl_n[1] > 0.0) ? (100.0 * val_top1[1] / val_kl_n[1]) : 0.0;
                const double vt1_s3  = (val_kl_n[2] > 0.0) ? (100.0 * val_top1[2] / val_kl_n[2]) : 0.0;
                const double vt2_s1  = (val_kl_n[0] > 0.0) ? (100.0 * val_top2[0] / val_kl_n[0]) : 0.0;
                const double vht1    = (val_hn      > 0.0) ? (100.0 * val_htop1   / val_hn)      : vt1_s1;
                val_loss = opts.l1_loss_weight * vl1 +
                           opts.cos_loss_weight * (1.0 - vcos) +
                           opts.ce_loss_weight * vkl_eff;
                if (opts.verbose) {
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    if (n_rollout >= 3) {
                        std::printf("[EAGLE-3 v3] epoch %2d/%d (%.1fs) | tr_loss=%.4f kl=%.3f | val_loss=%.4f cos=%.4f kl=%.3f val top1=[%.1f/%.1f/%.1f%%] top2=[%.1f%%] (hard=%.1f%%, n=%.0f)\n",
                                    epoch + 1, opts.epochs, sec, tr_loss, tr_kl_avg,
                                    val_loss, vcos, vkl_eff, vt1_s1, vt1_s2, vt1_s3, vt2_s1, vht1, val_hid_n);
                    } else if (n_rollout == 2) {
                        std::printf("[EAGLE-3 v3] epoch %2d/%d (%.1fs) | tr_loss=%.4f kl=%.3f | val_loss=%.4f cos=%.4f kl=%.3f val top1=[%.1f/%.1f%%] top2=[%.1f%%] (hard=%.1f%%, n=%.0f)\n",
                                    epoch + 1, opts.epochs, sec, tr_loss, tr_kl_avg,
                                    val_loss, vcos, vkl_eff, vt1_s1, vt1_s2, vt2_s1, vht1, val_hid_n);
                    } else {
                        std::printf("[EAGLE-3 v3] epoch %2d/%d (%.1fs) | tr_loss=%.4f kl=%.3f | val_loss=%.4f cos=%.4f kl=%.3f val top1=[%.1f%%] top2=[%.1f%%] (hard=%.1f%%, n=%.0f)\n",
                                    epoch + 1, opts.epochs, sec, tr_loss, tr_kl_avg,
                                    val_loss, vcos, vkl_eff, vt1_s1, vt2_s1, vht1, val_hid_n);
                    }
                    std::fflush(stdout);
                }
            } else if (opts.verbose) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                std::printf("[EAGLE-3 v3] epoch %2d/%d (%.1fs) | tr_loss=%.4f cos=%.4f kl=%.3f\n",
                            epoch + 1, opts.epochs, sec, tr_loss, tr_cos_avg, tr_kl_avg);
                std::fflush(stdout);
            }

            if (val_loss <= best_val_loss || !has_best) {
                best_val_loss = val_loss;
                SONIC_CUDA_CHECK(cudaMemcpy(best_weights_f16.data(), d_w16.data(),
                                            total_params * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                has_best = true;
            }
        }

        if (!has_best) {
            SONIC_CUDA_CHECK(cudaMemcpy(best_weights_f16.data(), d_w16.data(),
                                        total_params * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }

        return write_eagle_file(out_path, cfg, best_weights_f16);
    } catch (const std::exception& ex) {
        return Status::Error(1, std::string("train_muse_eagle_gpu failed: ") + ex.what());
    }
}

} // namespace

// ============================================================================
// Pure-CUDA TRUE EAGLE-3 v3 Multi-Layer Direct-Latent Trainers (FP16 & Half-RAM INT8)
// ============================================================================

Status train_muse_eagle_gpu(const uint16_t* h_low_seq_f16,
                            const uint16_t* h_mid_seq_f16,
                            const uint16_t* h_high_seq_f16,
                            const uint16_t* e_seq_f16,
                            const int32_t*  h_top1_hot_idx,
                            const int32_t*  h_loss_start_t,
                            int n_seqs,
                            int seq_len,
                            const void* d_hot_lm_f16,
                            int draft_hot_k,
                            const MuseEagleTrainOptions& opts,
                            const std::string& out_path) {
    EagleHostSeqData hd{};
    hd.is_i8 = false;
    hd.h_low_f16  = h_low_seq_f16;
    hd.h_mid_f16  = h_mid_seq_f16;
    hd.h_high_f16 = h_high_seq_f16;
    hd.e_f16      = e_seq_f16;
    return train_muse_eagle_gpu_impl(hd, h_top1_hot_idx, h_loss_start_t, n_seqs, seq_len,
                                     d_hot_lm_f16, draft_hot_k, opts, out_path);
}

Status train_muse_eagle_gpu_i8(const int8_t*  h_low_seq_i8,
                               const float*   h_low_seq_sc,
                               const int8_t*  h_mid_seq_i8,
                               const float*   h_mid_seq_sc,
                               const int8_t*  h_high_seq_i8,
                               const float*   h_high_seq_sc,
                               const int8_t*  e_seq_i8,
                               const float*   e_seq_sc,
                               const int32_t* h_top1_hot_idx,
                               const int32_t* h_loss_start_t,
                               int n_seqs,
                               int seq_len,
                               const void* d_hot_lm_f16,
                               int draft_hot_k,
                               const MuseEagleTrainOptions& opts,
                               const std::string& out_path) {
    EagleHostSeqData hd{};
    hd.is_i8 = true;
    hd.h_low_i8  = h_low_seq_i8;
    hd.h_low_sc  = h_low_seq_sc;
    hd.h_mid_i8  = h_mid_seq_i8;
    hd.h_mid_sc  = h_mid_seq_sc;
    hd.h_high_i8 = h_high_seq_i8;
    hd.h_high_sc = h_high_seq_sc;
    hd.e_i8      = e_seq_i8;
    hd.e_sc      = e_seq_sc;
    return train_muse_eagle_gpu_impl(hd, h_top1_hot_idx, h_loss_start_t, n_seqs, seq_len,
                                     d_hot_lm_f16, draft_hot_k, opts, out_path);
}

// ============================================================================
// SonicMuseEagle v3 L2-Cache-Resident INT8 DP4A Direct-Latent Inference
// ============================================================================

struct SonicMuseEagle::Impl {
    MuseEagleConfig cfg{};
    bool loaded = false;
    bool use_i8 = false;
    int kv_len = 0;

    struct MatrixW {
        CudaBuffer i8;
        CudaBuffer sc;
        CudaBuffer f16;
        void free() { i8.free(); sc.free(); f16.free(); }
    };

    MatrixW w_fc_low;
    MatrixW w_fc_mid;
    MatrixW w_fc_high;
    CudaBuffer g_norm;
    MatrixW w_fc_e;
    CudaBuffer b_fc;
    CudaBuffer out_norm;
    MatrixW w_out;

    struct LayerWeights {
        CudaBuffer attn_norm;
        MatrixW wq, wk, wv, wo;
        CudaBuffer ffn_norm;
        MatrixW w_gate, w_up, w_down;
        CudaBuffer kv_k;
        CudaBuffer kv_v;
        CudaBuffer br_k;
        CudaBuffer br_v;
    };
    std::vector<LayerWeights> layers;

    static constexpr int kMaxM = 16;
    static constexpr int kMaxBrDepth = 4;
    static constexpr int kTop3Blocks = 120;      // Exact 1.00 wave @ 48 regs (5 CTAs/SM x 24 SMs on RTX 4060!)
    static constexpr int kTop1BatchBlocks = 96;  // Exact 1.00/2.00/4.00 waves @ 54/90/141 regs on 24 SMs!

    // Wave-11 GPU-resident parameter block updated via ONE async H2D before cudaGraphLaunch (zero graph re-capture!)
    struct EagleDraftGraphParams {
        int32_t kv_pos;
        int32_t fi0;
        float   prompt_bias;
        int32_t pad0;
        int32_t br_src_step[kMaxM];
        int32_t br_fidx[kMaxM];
        int32_t br_kv_lens[kMaxM];
        int32_t br_pos[kMaxBrDepth * kMaxM];
    };

    // Wave-7/9/11 Fused Draft Head (W_fused = (W_hot @ W_out) * logit_scale in SONIC_Q4_G32)
    // + Precomputed Host E_proj_table (0 MiB VRAM!) + 7 KiB L1 Prompt-Token Bitmask Boost + CUDA Graphs
    static constexpr int kPromptMaskSlots = 4;
    bool fused_ready = false;
    bool fused_tried = false;
    bool use_graphs = true;
    int  n_fused = 0;
    size_t fused_q4_off_sc = 0;
    bool l2_pin_eligible = false;
    size_t l2_pin_bytes = 0;
    CudaBuffer d_w_fused_q4;
    CudaBuffer d_fused_ids;
    CudaBuffer d_fused_top3_partials;
    CudaBuffer d_next_fused_idx; // [kMaxM] GPU-resident fused index feedback for zero-sync spine/branches!
    CudaBuffer d_graph_params;   // EagleDraftGraphParams for zero-recapture Spine & Branch CUDA Graphs
    PinnedBuffer h_pin_graph_params;
    std::unordered_map<uint32_t, cudaGraphExec_t> spine_graphs;
    std::unordered_map<uint32_t, cudaGraphExec_t> branch_graphs;
    CudaBuffer d_prompt_mask;    // ((n_fused + 31) / 32) * 4 bytes (7 KiB @ 57344, L1-resident!)
    PinnedBuffer h_pin_prompt_mask; // 4-slot pinned ring for zero-sync race-free async H2D
    int prompt_mask_words = 0;
    int prompt_mask_slot = 0;
    float prompt_bias = 0.0f;
    CudaBuffer d_e_proj_f16;
    PinnedBuffer h_pin_e_proj;
    uint16_t* h_e_proj_mapped = nullptr;    // cudaHostAllocMapped (0 MiB VRAM!)
    const __half* d_e_proj_mapped = nullptr; // GPU zero-copy device pointer into h_e_proj_mapped
    size_t h_e_proj_mapped_elems = 0;
    std::vector<uint16_t> h_e_proj_f16;     // Fallback if mapped host alloc unavailable
    std::vector<int32_t>  vocab_to_fused;
    std::vector<uint16_t> w_out_f16_host;
    std::vector<uint16_t> w_fc_e_f16_host;

    void destroy_graphs() {
        for (auto& kv : spine_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        spine_graphs.clear();
        for (auto& kv : branch_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        branch_graphs.clear();
    }

    bool can_capture_graph(cudaStream_t stream) const {
        if (!use_graphs || stream == nullptr) return false;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) return false;
        return st == cudaStreamCaptureStatusNone;
    }

    void free_mapped_e_proj() {
        if (h_e_proj_mapped) {
            cudaFreeHost(h_e_proj_mapped);
            h_e_proj_mapped = nullptr;
        }
        d_e_proj_mapped = nullptr;
        h_e_proj_mapped_elems = 0;
    }

    CudaBuffer d_e_in;       // [kMaxM, d_model]
    CudaBuffer d_h_norm;     // [kMaxM, d_model]
    CudaBuffer d_e_norm;     // [kMaxM, d_model]
    CudaBuffer d_q8_d;       // [3 * kMaxM, d_model / 32] BlockQ8_1 (3 slots for fused 3-layer feature norm!)
    CudaBuffer d_q8_e;       // [kMaxM, d_e / 32] BlockQ8_1
    CudaBuffer d_q8_ff;      // [kMaxM, n_ff / 32] BlockQ8_1
    CudaBuffer d_g_in;       // [kMaxM, d_e]
    CudaBuffer d_g_n;        // [kMaxM, d_e]
    CudaBuffer d_e_proj;     // [kMaxM, d_e]
    CudaBuffer d_tmp_a;      // [kMaxM, d_e]
    CudaBuffer d_x_cur;      // [kMaxM, d_e]
    CudaBuffer d_xa;         // [kMaxM, d_e]
    CudaBuffer d_q;          // [kMaxM, Qdim]
    CudaBuffer d_k;          // [kMaxM, KVdim]
    CudaBuffer d_v;          // [kMaxM, KVdim]
    CudaBuffer d_attn_o;     // [kMaxM, Qdim]
    CudaBuffer d_x1;         // [kMaxM, d_e]
    CudaBuffer d_xf;         // [kMaxM, d_e]
    CudaBuffer d_gate;       // [kMaxM, n_ff]
    CudaBuffer d_up;         // [kMaxM, n_ff]
    CudaBuffer d_act;        // [kMaxM, n_ff]
    CudaBuffer d_xo;         // [kMaxM, d_e]
    CudaBuffer d_h_pred;     // [kMaxM, d_model]
    CudaBuffer d_spine_g;    // [16, d_e] saved direct latent g_s for spine & branching!
    CudaBuffer d_br_g_out;   // [kMaxM, d_e] branch latent output
    CudaBuffer d_pos;        // [kMaxM] int32
    CudaBuffer d_kv_lens;    // [kMaxM] int32

    CudaBuffer d_out_packed; // [8 * kMaxM] packed: top1 | top2 | top3 | top4 | m12 | m13 | m14 | top1_prob
    CudaBuffer d_lm_scratch;
    PinnedBuffer h_pin_out;

    // Optional L2 persistence window for W_fused when <= 24 MiB (cleanly reset at end of draft_tree!)
    bool set_w_fused_l2_window(cudaStream_t stream, bool enable) const {
        if (!l2_pin_eligible || l2_pin_bytes == 0 || !d_w_fused_q4.data()) return false;
        cudaStreamAttrValue attr{};
        if (enable) {
            attr.accessPolicyWindow.base_ptr = d_w_fused_q4.data();
            attr.accessPolicyWindow.num_bytes = l2_pin_bytes;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        } else {
            attr.accessPolicyWindow.base_ptr = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio = 0.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        }
        return (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess);
    }

    void gemv(const MatrixW& mw, const float* x_f32, const kernels::BlockQ8_1* x_q8,
              const float* res, float* y, int M, int N, int K,
              bool add_res, bool acc_out, cudaStream_t stream) const {
        if (use_i8) {
            launch_eagle_i8_gemv(mw.i8.as<int8_t>(), mw.sc.as<float>(), x_q8, res, y, M, N, K, add_res, acc_out, stream);
        } else {
            launch_eagle_f16_gemv(mw.f16.as<__half>(), x_f32, res, y, M, N, K, add_res, acc_out, stream);
        }
    }

    // Step-0 multi-layer target feature fusion: (h_low, h_mid, h_high) -> g_0 [M, d_e]
    // Wave-11 INT8 fast path fuses 3 RMSNorms + 3 RMW GEMVs (6 launches) into 2 launches!
    void fuse_multi_layer(const float* d_h_low,
                          const float* d_h_mid,
                          const float* d_h_high,
                          int M,
                          float* d_g0_out,
                          cudaStream_t stream) {
        const int D = cfg.d_model;
        const int E = cfg.d_e;
        const float* h_low_eff = d_h_low ? d_h_low : d_h_high;
        const float* h_mid_eff = d_h_mid ? d_h_mid : d_h_high;

        if (use_i8 && cfg.use_multi_layer != 0) {
            k_eagle_rms_norm3_to_q8_1<<<static_cast<unsigned int>(3 * M), kEagleBlock, 0, stream>>>(
                h_low_eff, h_mid_eff, d_h_high,
                d_q8_d.as<kernels::BlockQ8_1>(), M, D, cfg.rms_eps);
            launch_eagle_i8_gemv_fuse3(
                w_fc_low.i8.as<int8_t>(),  w_fc_low.sc.as<float>(),
                w_fc_mid.i8.as<int8_t>(),  w_fc_mid.sc.as<float>(),
                w_fc_high.i8.as<int8_t>(), w_fc_high.sc.as<float>(),
                d_q8_d.as<kernels::BlockQ8_1>(),
                d_g0_out, M, E, D, stream);
            return;
        }

        auto proj_h = [&](const float* src_h, const MatrixW& mw, bool acc) {
            if (use_i8) {
                kernels::rms_norm_to_q8_1(src_h, nullptr, nullptr, d_q8_d.as<kernels::BlockQ8_1>(), M, D, cfg.rms_eps, stream);
                gemv(mw, nullptr, d_q8_d.as<kernels::BlockQ8_1>(), nullptr, d_g0_out, M, E, D, false, acc, stream);
            } else {
                k_rms_norm_fwd<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                    src_h, nullptr, d_h_norm.as<float>(), nullptr, nullptr, M, D, cfg.rms_eps);
                gemv(mw, d_h_norm.as<float>(), nullptr, nullptr, d_g0_out, M, E, D, false, acc, stream);
            }
        };

        proj_h(d_h_high, w_fc_high, false);
        if (cfg.use_multi_layer != 0) {
            proj_h(h_low_eff, w_fc_low, true);
            proj_h(h_mid_eff, w_fc_mid, true);
        }
    }

    // Fast host-table E_proj lookup (skips gather + rms_norm(6656) + 6.5 MiB w_fc_e GEMV for 98.2% of tokens!)
    Status prepare_e_proj_for_tokens(InferenceModel& target,
                                     const int32_t* h_tokens,
                                     int M,
                                     cudaStream_t stream,
                                     bool& out_use_precomp_f16) {
        out_use_precomp_f16 = false;
        const uint16_t* tbl_host = h_e_proj_mapped ? h_e_proj_mapped : (h_e_proj_f16.empty() ? nullptr : h_e_proj_f16.data());
        if (fused_ready && tbl_host != nullptr && !vocab_to_fused.empty()) {
            const int v_cap = static_cast<int>(vocab_to_fused.size());
            bool all_hot = true;
            int32_t fidx[kMaxM];
            for (int m = 0; m < M; ++m) {
                const int32_t tid = h_tokens[m];
                const int32_t fi = (tid >= 0 && tid < v_cap) ? vocab_to_fused[static_cast<size_t>(tid)] : -1;
                if (fi < 0) {
                    all_hot = false;
                    break;
                }
                fidx[m] = fi;
            }
            if (all_hot) {
                const int E = cfg.d_e;
                auto* pin = h_pin_e_proj.as<uint16_t>();
                for (int m = 0; m < M; ++m) {
                    std::memcpy(pin + static_cast<size_t>(m) * E,
                                tbl_host + static_cast<size_t>(fidx[m]) * E,
                                static_cast<size_t>(E) * sizeof(uint16_t));
                }
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_e_proj_f16.data(), pin,
                                                 static_cast<size_t>(M) * E * sizeof(uint16_t),
                                                 cudaMemcpyHostToDevice, stream));
                out_use_precomp_f16 = true;
                return Status::Ok();
            }
        }
        return target.gather_normed_embeddings_gpu(h_tokens, M, d_e_in.as<float>(), stream);
    }

    // Shared chunk helper for advance_kv (token-IDs w/ fast E_proj_table) and advance_kv_f32_embd (multimodal GPU embds)
    void advance_kv_chunk(const float* d_h_low_chunk,
                          const float* d_h_mid_chunk,
                          const float* d_h_high_chunk,
                          const float* d_e_in_chunk,
                          bool use_precomp_e_f16,
                          int chunk,
                          int pos_base,
                          cudaStream_t stream) {
        int32_t h_pos[kMaxM];
        int32_t h_lens[kMaxM];
        fuse_multi_layer(d_h_low_chunk, d_h_mid_chunk, d_h_high_chunk,
                         chunk, d_g_in.as<float>(), stream);
        for (int i = 0; i < chunk; ++i) {
            h_pos[i] = pos_base + i;
            h_lens[i] = h_pos[i] + 1;
        }
        run_decoder_step(d_g_in.as<float>(), d_e_in_chunk,
                         use_precomp_e_f16, nullptr, nullptr, -1,
                         chunk, h_pos, h_lens,
                         /*write_main_kv=*/true, /*br_sub_idx=*/0,
                         /*compute_h_pred=*/false, /*stop_at_xo_q8=*/false,
                         nullptr, nullptr, stream);
    }

    // Direct-latent EAGLE-3 decoder step: (g_in [M, E], e_in or precomp/mapped e_proj_f16) -> (g_out [M, E], xo_q8 or h_pred [M, D])
    // Optional d_pos_dev/pos_offset & d_kvl_dev/kvl_offset allow CUDA Graph capture with ZERO H2D copies!
    void run_decoder_step(const float* d_g_in_ptr,
                          const float* d_e_in_ptr,
                          bool use_precomp_e_f16,
                          const __half* e_proj_f16_src,
                          const int32_t* d_e_row_idx,
                          int scalar_e_row_idx,
                          int M,
                          const int32_t* h_pos,
                          const int32_t* h_kv_lens,
                          bool write_main_kv,
                          int br_sub_idx,
                          bool compute_h_pred,
                          bool stop_at_xo_q8,
                          float* d_g_out_ptr,
                          float* d_h_pred_out,
                          cudaStream_t stream,
                          const int32_t* d_pos_dev = nullptr,
                          int pos_offset = 0,
                          const int32_t* d_kvl_dev = nullptr,
                          int kvl_offset = 0) {
        const int D     = cfg.d_model;
        const int E     = cfg.d_e;
        const int H     = cfg.n_heads;
        const int Hkv   = cfg.n_kv_heads;
        const int Qdim  = H * 64;
        const int KVdim = Hkv * 64;
        const int FF    = cfg.n_ff;
        const int L_dec = cfg.n_layers;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const int64_t n_me = static_cast<int64_t>(M) * E;

        const int32_t* d_pos_arg = d_pos_dev;
        const int32_t* d_kvl_arg = d_kvl_dev;
        const int pos_scalar = (!d_pos_arg && h_pos) ? h_pos[0] : 0;
        const int kvl_scalar = (!d_kvl_arg && h_kv_lens) ? h_kv_lens[0] : 0;
        if (!d_pos_arg && M > 1) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pos.data(), h_pos, static_cast<size_t>(M) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            d_pos_arg = d_pos.as<int32_t>();
        }
        if (!d_kvl_arg && M > 1) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_kv_lens.data(), h_kv_lens, static_cast<size_t>(M) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            d_kvl_arg = d_kv_lens.as<int32_t>();
        }

        // 1. Direct latent combiner: x_cur = rms_norm(g_in, g_norm) + w_fc_e @ rms_norm(e_in) + b_fc
        //    When precomp_e_f16 && use_i8: ALSO fuses layer-0 attn_norm -> d_q8_e in ONE launch!
        bool l0_attn_q8_ready = false;
        if (use_precomp_e_f16) {
            const bool fuse_l0_q8 = use_i8 && !layers.empty();
            k_rms_norm_add_f16_bias<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                d_g_in_ptr, g_norm.as<float>(),
                e_proj_f16_src ? e_proj_f16_src : d_e_proj_f16.as<__half>(),
                d_e_row_idx, scalar_e_row_idx,
                b_fc.as<float>(),
                fuse_l0_q8 ? layers[0].attn_norm.as<float>() : nullptr,
                d_x_cur.as<float>(),
                fuse_l0_q8 ? d_q8_e.as<kernels::BlockQ8_1>() : nullptr,
                M, E, cfg.rms_eps);
            l0_attn_q8_ready = fuse_l0_q8;
        } else {
            k_rms_norm_fwd<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                d_g_in_ptr, g_norm.as<float>(), d_g_n.as<float>(), nullptr, nullptr, M, E, cfg.rms_eps);
            if (use_i8) {
                kernels::rms_norm_to_q8_1(d_e_in_ptr, nullptr, nullptr, d_q8_d.as<kernels::BlockQ8_1>(), M, D, cfg.rms_eps, stream);
                gemv(w_fc_e, nullptr, d_q8_d.as<kernels::BlockQ8_1>(), nullptr, d_e_proj.as<float>(), M, E, D, false, false, stream);
            } else {
                k_rms_norm_fwd<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                    d_e_in_ptr, nullptr, d_e_norm.as<float>(), nullptr, nullptr, M, D, cfg.rms_eps);
                gemv(w_fc_e, d_e_norm.as<float>(), nullptr, nullptr, d_e_proj.as<float>(), M, E, D, false, false, stream);
            }
            k_add2_bias<<<static_cast<unsigned int>((n_me + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream>>>(
                d_g_n.as<float>(), d_e_proj.as<float>(), b_fc.as<float>(), d_x_cur.as<float>(), M, E);
        }

        // 2. Transformer block(s) in d_e space
        for (int l = 0; l < L_dec; ++l) {
            auto& ly = layers[static_cast<size_t>(l)];

            if (use_i8) {
                if (!(l == 0 && l0_attn_q8_ready)) {
                    kernels::rms_norm_to_q8_1(d_x_cur.as<float>(), ly.attn_norm.as<float>(), nullptr,
                                              d_q8_e.as<kernels::BlockQ8_1>(), M, E, cfg.rms_eps, stream);
                }
                launch_eagle_i8_gemv_qkv(
                    ly.wq.i8.as<int8_t>(), ly.wq.sc.as<float>(),
                    ly.wk.i8.as<int8_t>(), ly.wk.sc.as<float>(),
                    ly.wv.i8.as<int8_t>(), ly.wv.sc.as<float>(),
                    d_q8_e.as<kernels::BlockQ8_1>(),
                    d_q.as<float>(), d_k.as<float>(), d_v.as<float>(),
                    M, Qdim, KVdim, E, stream);
            } else {
                k_rms_norm_fwd<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                    d_x_cur.as<float>(), ly.attn_norm.as<float>(), d_xa.as<float>(), nullptr, nullptr, M, E, cfg.rms_eps);
                gemv(ly.wq, d_xa.as<float>(), nullptr, nullptr, d_q.as<float>(), M, Qdim,  E, false, false, stream);
                gemv(ly.wk, d_xa.as<float>(), nullptr, nullptr, d_k.as<float>(), M, KVdim, E, false, false, stream);
                gemv(ly.wv, d_xa.as<float>(), nullptr, nullptr, d_v.as<float>(), M, KVdim, E, false, false, stream);
            }

            k_eagle_rope_kv_write<<<static_cast<unsigned int>(M * (H + Hkv)), 32, 0, stream>>>(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(),
                write_main_kv ? ly.kv_k.as<__half>() : ly.br_k.as<__half>(),
                write_main_kv ? ly.kv_v.as<__half>() : ly.br_v.as<__half>(),
                d_pos_arg, pos_scalar, pos_offset, M, H, Hkv, cfg.max_context,
                cfg.rope_freq_base, write_main_kv, br_sub_idx * M);

            if (!compute_h_pred && (l + 1 == L_dec)) {
                return;
            }

            {
                const int total_warps = M * H;
                const int wpb = 8;
                const int n_br_steps = write_main_kv ? 0 : (br_sub_idx + 1);
                k_eagle_gqa_infer<<<static_cast<unsigned int>((total_warps + wpb - 1) / wpb), wpb * 32, 0, stream>>>(
                    d_q.as<float>(), ly.kv_k.as<__half>(), ly.kv_v.as<__half>(),
                    ly.br_k.as<__half>(), ly.br_v.as<__half>(),
                    d_kvl_arg, kvl_scalar, kvl_offset,
                    use_i8 ? nullptr : d_attn_o.as<float>(),
                    use_i8 ? d_q8_e.as<kernels::BlockQ8_1>() : nullptr,
                    M, H, Hkv, n_br_steps, attn_scale);
            }

            if (use_i8) {
                gemv(ly.wo, nullptr, d_q8_e.as<kernels::BlockQ8_1>(), d_x_cur.as<float>(), d_x1.as<float>(), M, E, Qdim, true, false, stream);
            } else {
                gemv(ly.wo, d_attn_o.as<float>(), nullptr, d_x_cur.as<float>(), d_x1.as<float>(), M, E, Qdim, true, false, stream);
            }

            float* x_next = ((l + 1 == L_dec) && d_g_out_ptr) ? d_g_out_ptr : d_x_cur.as<float>();
            if (use_i8) {
                kernels::rms_norm_to_q8_1(d_x1.as<float>(), ly.ffn_norm.as<float>(), nullptr,
                                          d_q8_e.as<kernels::BlockQ8_1>(), M, E, cfg.rms_eps, stream);
                // Wave-11 Fused w_gate + w_up + SwiGLU -> BlockQ8_1 (ZERO d_gate/d_up DRAM writes & -1 launch!)
                if (!launch_eagle_i8_gemv_swiglu_q8_1(
                        ly.w_gate.i8.as<int8_t>(), ly.w_gate.sc.as<float>(),
                        ly.w_up.i8.as<int8_t>(),   ly.w_up.sc.as<float>(),
                        d_q8_e.as<kernels::BlockQ8_1>(),
                        d_q8_ff.as<kernels::BlockQ8_1>(), M, FF, E, stream)) {
                    launch_eagle_i8_gemv_dual(
                        ly.w_gate.i8.as<int8_t>(), ly.w_gate.sc.as<float>(),
                        ly.w_up.i8.as<int8_t>(),   ly.w_up.sc.as<float>(),
                        d_q8_e.as<kernels::BlockQ8_1>(),
                        d_gate.as<float>(), d_up.as<float>(), M, FF, E, stream);
                    kernels::muse_swiglu_wht64_to_q8_1(d_gate.as<float>(), d_up.as<float>(), nullptr,
                                                       d_q8_ff.as<kernels::BlockQ8_1>(), M, FF, false, stream);
                }
                gemv(ly.w_down, nullptr, d_q8_ff.as<kernels::BlockQ8_1>(), d_x1.as<float>(), x_next, M, E, FF, true, false, stream);
            } else {
                k_rms_norm_fwd<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                    d_x1.as<float>(), ly.ffn_norm.as<float>(), d_xf.as<float>(), nullptr, nullptr, M, E, cfg.rms_eps);
                gemv(ly.w_gate, d_xf.as<float>(), nullptr, nullptr, d_gate.as<float>(), M, FF, E, false, false, stream);
                gemv(ly.w_up,   d_xf.as<float>(), nullptr, nullptr, d_up.as<float>(),   M, FF, E, false, false, stream);
                const int64_t n_mff = static_cast<int64_t>(M) * FF;
                k_swiglu_fwd<<<static_cast<unsigned int>((n_mff + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream>>>(
                    d_gate.as<float>(), d_up.as<float>(), d_act.as<float>(), nullptr, n_mff);
                gemv(ly.w_down, d_act.as<float>(), nullptr, d_x1.as<float>(), x_next, M, E, FF, true, false, stream);
            }
        }

        // 3. Output head: when fused_ready, stop at d_q8_e = q8_1(rms_norm(g_out, out_norm)) (skips 6.5 MiB w_out!)
        const float* g_final = d_g_out_ptr ? d_g_out_ptr : d_x_cur.as<float>();
        if (stop_at_xo_q8) {
            kernels::rms_norm_to_q8_1(g_final, out_norm.as<float>(), nullptr,
                                      d_q8_e.as<kernels::BlockQ8_1>(), M, E, cfg.rms_eps, stream);
        } else if (use_i8) {
            kernels::rms_norm_to_q8_1(g_final, out_norm.as<float>(), nullptr,
                                      d_q8_e.as<kernels::BlockQ8_1>(), M, E, cfg.rms_eps, stream);
            gemv(w_out, nullptr, d_q8_e.as<kernels::BlockQ8_1>(), nullptr, d_h_pred_out, M, D, E, false, false, stream);
        } else {
            k_rms_norm_fwd<<<static_cast<unsigned int>(M), kEagleBlock, 0, stream>>>(
                g_final, out_norm.as<float>(), d_xo.as<float>(), nullptr, nullptr, M, E, cfg.rms_eps);
            gemv(w_out, d_xo.as<float>(), nullptr, nullptr, d_h_pred_out, M, D, E, false, false, stream);
        }
    }

    // Launch Wave-11 8-Lane Quarter-Warp Fused Draft Head Top-4 / Batched Top-1 + Online LSE (ZERO host sync!)
    void launch_fused_top3_async(int M, bool need_top4, int slot_offset,
                                 int32_t* d_next_fidx_out, cudaStream_t stream,
                                 bool use_ldg = false) {
        const int E = cfg.d_e;
        const int nb = E >> 5;
        const auto* base = d_w_fused_q4.as<uint8_t>();
        const auto* w_qs = reinterpret_cast<const uint4*>(base);
        const auto* w_sc = reinterpret_cast<const __half*>(base + fused_q4_off_sc);

        const uint32_t* pmask = (prompt_bias != 0.0f && d_prompt_mask.data())
                                    ? d_prompt_mask.as<uint32_t>()
                                    : nullptr;
        const bool has_boost = (pmask != nullptr);
        const auto* d_gp = d_graph_params.as<EagleDraftGraphParams>();
        const float* d_pbias = (has_boost && d_gp) ? &d_gp->prompt_bias : nullptr;

        int blocks_x = kTop3Blocks;
        if (M == 1 || need_top4) {
            blocks_x = kTop3Blocks;
            const size_t smem = (nb <= 64) ? 0u : (static_cast<size_t>(nb) * sizeof(kernels::BlockQ8_1));
            dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(M));
            auto launch_t4 = [&](auto boost_tag, auto ldg_tag) {
                constexpr bool HB = decltype(boost_tag)::value;
                constexpr bool UL = decltype(ldg_tag)::value;
                k_eagle_fused_q4_top3_stage1<HB, UL><<<grid, 256, smem, stream>>>(
                    w_qs, w_sc, d_q8_e.as<kernels::BlockQ8_1>(),
                    HB ? pmask : nullptr, HB ? d_pbias : nullptr,
                    d_fused_top3_partials.as<EagleTop4Partial>(), n_fused, E, blocks_x);
            };
            if (has_boost && use_ldg)       launch_t4(std::true_type{},  std::true_type{});
            else if (has_boost && !use_ldg) launch_t4(std::true_type{},  std::false_type{});
            else if (!has_boost && use_ldg) launch_t4(std::false_type{}, std::true_type{});
            else                            launch_t4(std::false_type{}, std::false_type{});
        } else {
            blocks_x = kTop1BatchBlocks;
            const size_t smem = static_cast<size_t>(M) * static_cast<size_t>(nb) * sizeof(kernels::BlockQ8_1);
            auto launch_batch = [&](auto max_m_tag) {
                constexpr int MM = decltype(max_m_tag)::value;
                auto go = [&](auto boost_tag, auto ldg_tag) {
                    constexpr bool HB = decltype(boost_tag)::value;
                    constexpr bool UL = decltype(ldg_tag)::value;
                    k_eagle_fused_q4_top1_batch_stage1<MM, HB, UL><<<blocks_x, 256, smem, stream>>>(
                        w_qs, w_sc, d_q8_e.as<kernels::BlockQ8_1>(),
                        HB ? pmask : nullptr, HB ? d_pbias : nullptr,
                        d_fused_top3_partials.as<EagleTop4Partial>(), M, n_fused, E, blocks_x);
                };
                if (has_boost && use_ldg)       go(std::true_type{},  std::true_type{});
                else if (has_boost && !use_ldg) go(std::true_type{},  std::false_type{});
                else if (!has_boost && use_ldg) go(std::false_type{}, std::true_type{});
                else                            go(std::false_type{}, std::false_type{});
            };
            if (M <= 4)      launch_batch(std::integral_constant<int, 4>{});
            else if (M <= 8) launch_batch(std::integral_constant<int, 8>{});
            else             launch_batch(std::integral_constant<int, 16>{});
        }

        k_eagle_fused_q4_top3_stage2<<<static_cast<unsigned int>(M), 32, 0, stream>>>(
            d_fused_top3_partials.as<EagleTop4Partial>(),
            d_fused_ids.as<int32_t>(),
            d_out_packed.as<int32_t>(),
            d_next_fidx_out,
            M, kMaxM, slot_offset, blocks_x);
    }

    // Unpack already-transferred h_pin_out (after sync) into caller arrays (supports CUDA-Graph-captured D2H!)
    void unpack_pin_out(int count,
                        int32_t* h_top1, int32_t* h_top2, int32_t* h_top3, int32_t* h_top4,
                        float* h_margin, float* h_margin13, float* h_margin14, float* h_top1_prob) const {
        const int32_t* pin_t1  = h_pin_out.as<int32_t>();
        const int32_t* pin_t2  = pin_t1 + kMaxM;
        const int32_t* pin_t3  = pin_t2 + kMaxM;
        const int32_t* pin_t4  = pin_t3 + kMaxM;
        const float*   pin_m12 = reinterpret_cast<const float*>(pin_t4 + kMaxM);
        const float*   pin_m13 = pin_m12 + kMaxM;
        const float*   pin_m14 = pin_m13 + kMaxM;
        const float*   pin_p1  = pin_m14 + kMaxM;
        std::memcpy(h_top1, pin_t1, static_cast<size_t>(count) * sizeof(int32_t));
        if (h_top2)      std::memcpy(h_top2,      pin_t2,  static_cast<size_t>(count) * sizeof(int32_t));
        if (h_top3)      std::memcpy(h_top3,      pin_t3,  static_cast<size_t>(count) * sizeof(int32_t));
        if (h_top4)      std::memcpy(h_top4,      pin_t4,  static_cast<size_t>(count) * sizeof(int32_t));
        if (h_margin)    std::memcpy(h_margin,    pin_m12, static_cast<size_t>(count) * sizeof(float));
        if (h_margin13)  std::memcpy(h_margin13,  pin_m13, static_cast<size_t>(count) * sizeof(float));
        if (h_margin14)  std::memcpy(h_margin14,  pin_m14, static_cast<size_t>(count) * sizeof(float));
        if (h_top1_prob) std::memcpy(h_top1_prob, pin_p1,  static_cast<size_t>(count) * sizeof(float));
    }

    // Single-shot D2H readback of d_out_packed[0..count-1] (512 bytes when all 8 slots needed!)
    void readback_packed_out(int count, bool read_all_8, cudaStream_t stream,
                             int32_t* h_top1, int32_t* h_top2, int32_t* h_top3, int32_t* h_top4,
                             float* h_margin, float* h_margin13, float* h_margin14, float* h_top1_prob) {
        const bool need_full = read_all_8 || (h_top1_prob != nullptr) ||
                               (h_top2 != nullptr) || (h_top3 != nullptr) || (h_top4 != nullptr) ||
                               (h_margin != nullptr) || (h_margin13 != nullptr) || (h_margin14 != nullptr);
        const size_t copy_bytes = need_full
                                      ? (static_cast<size_t>(kMaxM) * 8u * sizeof(uint32_t))
                                      : (static_cast<size_t>(count) * sizeof(int32_t));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(h_pin_out.data(), d_out_packed.data(), copy_bytes, cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        unpack_pin_out(count, h_top1, h_top2, h_top3, h_top4,
                       h_margin, h_margin13, h_margin14, h_top1_prob);
    }

    Status project_fused_top3(int M,
                              cudaStream_t stream,
                              int32_t* h_top1,
                              int32_t* h_top2,
                              int32_t* h_top3,
                              int32_t* h_top4,
                              float* h_margin,
                              float* h_margin13,
                              float* h_margin14,
                              float* h_top1_prob,
                              bool use_ldg = false) {
        const bool need_top4 = (h_top2 != nullptr || h_top3 != nullptr || h_top4 != nullptr ||
                                h_margin != nullptr || h_margin13 != nullptr || h_margin14 != nullptr);
        launch_fused_top3_async(M, need_top4, 0, nullptr, stream, use_ldg);
        readback_packed_out(M, need_top4 || (h_top1_prob != nullptr), stream, h_top1, h_top2, h_top3, h_top4,
                            h_margin, h_margin13, h_margin14, h_top1_prob);
        return Status::Ok();
    }

    // Unfused fallback (when SONIC_EAGLE_NO_FUSE=1 or unsupported HotLmView format)
    Status project_hot_argmax(InferenceModel& target,
                              const float* d_h_in_pred,
                              int M,
                              cudaStream_t stream,
                              int32_t* h_top1,
                              int32_t* h_top2,
                              int32_t* h_top3,
                              int32_t* h_top4,
                              float* h_margin,
                              float* h_margin13,
                              float* h_margin14,
                              float* h_top1_prob) {
        const HotLmView hv = target.hot_lm_view();
        if (!hv.d_weight || !hv.d_ids || hv.n_hot <= 0) {
            return Status::Error(1, "SonicMuseEagle requires target model with VRAM-resident HotLmView");
        }
        const int n_eval = std::min(hv.n_hot, cfg.draft_hot_k);
        const int D = cfg.d_model;
        const float logit_scale = (hv.logit_scale > 0.0f)
                                      ? hv.logit_scale
                                      : ((target.config().logit_scale > 0.0f) ? target.config().logit_scale : 1.0f);

        if (hv.has_wht64) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_h_norm.data(), d_h_in_pred,
                                             static_cast<size_t>(M) * D * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream));
            kernels::fwht64_inplace_gpu(d_h_norm.as<float>(), M, D, stream);
            kernels::quantize_f32_to_q8_1(d_h_norm.as<float>(), d_q8_d.as<kernels::BlockQ8_1>(), M, D, stream);
        } else {
            kernels::quantize_f32_to_q8_1(d_h_in_pred, d_q8_d.as<kernels::BlockQ8_1>(), M, D, stream);
        }

        const auto fmt = static_cast<SonicWeightFormat>(hv.format);
        int32_t* d_t1 = d_out_packed.as<int32_t>();
        int32_t* d_t2 = d_t1 + kMaxM;
        float*   d_mg = reinterpret_cast<float*>(d_t2 + kMaxM);
        kernels::matmul_sonic_q2_lm_argmax(
            hv.d_weight, fmt, hv.d_ids, n_eval,
            d_q8_d.as<kernels::BlockQ8_1>(),
            d_t1, d_mg, d_lm_scratch.data(),
            M, D, stream,
            h_top2 ? d_t2 : nullptr,
            hv.n_hot);

        int32_t* pin_t1 = h_pin_out.as<int32_t>();
        int32_t* pin_t2 = pin_t1 + kMaxM;
        float*   pin_mg = reinterpret_cast<float*>(pin_t2 + kMaxM);
        const size_t copy_bytes = (h_top2 || h_margin || h_margin13 || h_margin14 || h_top1_prob)
                                      ? (static_cast<size_t>(kMaxM) * 3u * sizeof(uint32_t))
                                      : (static_cast<size_t>(M) * sizeof(int32_t));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(pin_t1, d_t1, copy_bytes, cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(h_top1, pin_t1, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_top2) std::memcpy(h_top2, pin_t2, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_top3) std::memcpy(h_top3, h_top2 ? pin_t2 : pin_t1, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_top4) std::memcpy(h_top4, h_top2 ? pin_t2 : pin_t1, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_margin) {
            for (int m = 0; m < M; ++m) h_margin[m] = pin_mg[m] * logit_scale;
        }
        if (h_margin13) {
            for (int m = 0; m < M; ++m) h_margin13[m] = pin_mg[m] * logit_scale;
        }
        if (h_margin14) {
            for (int m = 0; m < M; ++m) h_margin14[m] = pin_mg[m] * logit_scale;
        }
        if (h_top1_prob) {
            for (int m = 0; m < M; ++m) {
                const float m12 = pin_mg[m] * logit_scale;
                const float p = 1.0f / (1.0f + std::exp(-m12));
                h_top1_prob[m] = std::min(1.0f, std::max(0.0f, p));
            }
        }
        return Status::Ok();
    }
};

SonicMuseEagle::SonicMuseEagle() : impl_(std::make_unique<Impl>()) {}
SonicMuseEagle::~SonicMuseEagle() { unload(); }

Status SonicMuseEagle::load(const std::string& path, int max_ctx) {
    unload();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::Error(1, "SonicMuseEagle::load: cannot open " + path);
    }
    MuseEagleFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != SONIC_EAGLE_MAGIC) {
        return Status::Error(1, "SonicMuseEagle::load: invalid SNCE magic in " + path);
    }
    if (hdr.version != SONIC_EAGLE_VERSION) {
        return Status::Error(1, "SonicMuseEagle::load: version mismatch in " + path +
                                    " (expected SNCE v" + std::to_string(SONIC_EAGLE_VERSION) +
                                    ", got v" + std::to_string(hdr.version) + "; re-train with sonic-eagle-train)");
    }
    if (hdr.weight_format != 0u) {
        return Status::Error(1, "SonicMuseEagle::load: unsupported weight_format in " + path);
    }
    if (hdr.cfg.head_dim != 64 || hdr.cfg.n_heads * 64 != hdr.cfg.d_e ||
        (hdr.cfg.n_heads % hdr.cfg.n_kv_heads) != 0 || hdr.cfg.n_layers < 1 || hdr.cfg.n_layers > 4) {
        return Status::Error(1, "SonicMuseEagle::load: invalid EAGLE-3 v3 config dimensions");
    }

    MuseEagleConfig cfg = hdr.cfg;
    if (max_ctx > 0) cfg.max_context = max_ctx;

    EagleParamIndices pidx;
    std::vector<ParamSlot> layout;
    build_eagle_layout(cfg, pidx, layout);

    std::vector<size_t> offsets(static_cast<size_t>(pidx.total_slots), 0);
    size_t total_params = 0;
    for (int p = 0; p < pidx.total_slots; ++p) {
        offsets[static_cast<size_t>(p)] = total_params;
        total_params += layout[static_cast<size_t>(p)].count;
    }

    std::vector<uint16_t> raw_f16(total_params);
    ifs.read(reinterpret_cast<char*>(raw_f16.data()),
             static_cast<std::streamsize>(total_params * sizeof(uint16_t)));
    if (!ifs) {
        return Status::Error(1, "SonicMuseEagle::load: truncated weight payload in " + path);
    }

    try {
        impl_->cfg = cfg;
        const int D     = cfg.d_model;
        const int E     = cfg.d_e;
        const int H     = cfg.n_heads;
        const int Hkv   = cfg.n_kv_heads;
        const int Qdim  = H * 64;
        const int KVdim = Hkv * 64;
        const int FF    = cfg.n_ff;
        const int L_dec = cfg.n_layers;

        const char* force_fp16 = std::getenv("SONIC_EAGLE_FP16");
        const bool fp16_override = (force_fp16 != nullptr && force_fp16[0] == '1');
        impl_->use_i8 = (!fp16_override) && ((D % 32) == 0) && ((E % 32) == 0) && ((FF % 64) == 0);

        auto slice_ptr = [&](int p) -> const uint16_t* {
            return raw_f16.data() + offsets[static_cast<size_t>(p)];
        };
        auto slice_cnt = [&](int p) -> size_t {
            return layout[static_cast<size_t>(p)].count;
        };

        auto upload_f32_from_f16 = [](CudaBuffer& dst, const uint16_t* src, size_t cnt) {
            CudaBuffer tmp(cnt * sizeof(uint16_t));
            SONIC_CUDA_CHECK(cudaMemcpy(tmp.data(), src, cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
            dst.allocate(cnt * sizeof(float));
            const int64_t n = static_cast<int64_t>(cnt);
            k_f16_to_f32<<<static_cast<unsigned int>((n + kEagleBlock - 1) / kEagleBlock), kEagleBlock>>>(
                tmp.as<__half>(), dst.as<float>(), n);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        };

        auto upload_matrix = [&](Impl::MatrixW& mw, const uint16_t* src, int N, int K) {
            const size_t cnt = static_cast<size_t>(N) * static_cast<size_t>(K);
            if (impl_->use_i8) {
                CudaBuffer tmp_f16(cnt * sizeof(uint16_t));
                SONIC_CUDA_CHECK(cudaMemcpy(tmp_f16.data(), src, cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
                mw.i8.allocate(cnt * sizeof(int8_t));
                mw.sc.allocate(static_cast<size_t>(N) * sizeof(float));
                k_quant_f16_to_i8_rowwise<<<static_cast<unsigned int>(N), kEagleBlock>>>(
                    tmp_f16.as<__half>(), mw.i8.as<int8_t>(), mw.sc.as<float>(), N, K);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            } else {
                mw.f16.allocate(cnt * sizeof(uint16_t));
                SONIC_CUDA_CHECK(cudaMemcpy(mw.f16.data(), src, cnt * sizeof(uint16_t), cudaMemcpyHostToDevice));
            }
        };

        if (cfg.use_multi_layer != 0) {
            upload_matrix(impl_->w_fc_low, slice_ptr(pidx.w_fc_low), E, D);
            upload_matrix(impl_->w_fc_mid, slice_ptr(pidx.w_fc_mid), E, D);
        }
        upload_matrix(impl_->w_fc_high, slice_ptr(pidx.w_fc_high), E, D);
        upload_f32_from_f16(impl_->g_norm, slice_ptr(pidx.g_norm), slice_cnt(pidx.g_norm));
        upload_matrix(impl_->w_fc_e, slice_ptr(pidx.w_fc_e), E, D);
        upload_f32_from_f16(impl_->b_fc, slice_ptr(pidx.b_fc), slice_cnt(pidx.b_fc));

        impl_->layers.clear();
        impl_->layers.resize(static_cast<size_t>(L_dec));
        const size_t kv_bytes = static_cast<size_t>(cfg.max_context) * KVdim * sizeof(uint16_t);
        const size_t br_kv_bytes = static_cast<size_t>(Impl::kMaxBrDepth * Impl::kMaxM) * KVdim * sizeof(uint16_t);
        for (int l = 0; l < L_dec; ++l) {
            const auto& li = pidx.layers[static_cast<size_t>(l)];
            auto& ly = impl_->layers[static_cast<size_t>(l)];
            upload_f32_from_f16(ly.attn_norm, slice_ptr(li.attn_norm), slice_cnt(li.attn_norm));
            upload_matrix(ly.wq,     slice_ptr(li.wq),     Qdim,  E);
            upload_matrix(ly.wk,     slice_ptr(li.wk),     KVdim, E);
            upload_matrix(ly.wv,     slice_ptr(li.wv),     KVdim, E);
            upload_matrix(ly.wo,     slice_ptr(li.wo),     E,     Qdim);
            upload_f32_from_f16(ly.ffn_norm, slice_ptr(li.ffn_norm), slice_cnt(li.ffn_norm));
            upload_matrix(ly.w_gate, slice_ptr(li.w_gate), FF,    E);
            upload_matrix(ly.w_up,   slice_ptr(li.w_up),   FF,    E);
            upload_matrix(ly.w_down, slice_ptr(li.w_down), E,     FF);
            ly.kv_k.allocate(kv_bytes);
            ly.kv_v.allocate(kv_bytes);
            ly.br_k.allocate(br_kv_bytes);
            ly.br_v.allocate(br_kv_bytes);
        }

        upload_f32_from_f16(impl_->out_norm, slice_ptr(pidx.out_norm), slice_cnt(pidx.out_norm));
        upload_matrix(impl_->w_out, slice_ptr(pidx.w_out), D, E);

        // Retain exact host FP16 copies of w_out & w_fc_e (0 MiB VRAM!) until prepare_for_target() fuses them
        impl_->w_out_f16_host.assign(slice_ptr(pidx.w_out), slice_ptr(pidx.w_out) + slice_cnt(pidx.w_out));
        impl_->w_fc_e_f16_host.assign(slice_ptr(pidx.w_fc_e), slice_ptr(pidx.w_fc_e) + slice_cnt(pidx.w_fc_e));

        impl_->d_e_in.allocate(static_cast<size_t>(Impl::kMaxM) * D * sizeof(float));
        impl_->d_h_norm.allocate(static_cast<size_t>(Impl::kMaxM) * D * sizeof(float));
        impl_->d_e_norm.allocate(static_cast<size_t>(Impl::kMaxM) * D * sizeof(float));
        impl_->d_q8_d.allocate(static_cast<size_t>(3 * Impl::kMaxM) * (D / 32) * sizeof(kernels::BlockQ8_1));
        impl_->d_q8_e.allocate(static_cast<size_t>(Impl::kMaxM) * (E / 32) * sizeof(kernels::BlockQ8_1));
        impl_->d_q8_ff.allocate(static_cast<size_t>(Impl::kMaxM) * (FF / 32) * sizeof(kernels::BlockQ8_1));
        impl_->d_g_in.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_g_n.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_e_proj.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_e_proj_f16.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(uint16_t));
        impl_->h_pin_e_proj.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(uint16_t));
        impl_->d_tmp_a.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_x_cur.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_xa.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_q.allocate(static_cast<size_t>(Impl::kMaxM) * Qdim * sizeof(float));
        impl_->d_k.allocate(static_cast<size_t>(Impl::kMaxM) * KVdim * sizeof(float));
        impl_->d_v.allocate(static_cast<size_t>(Impl::kMaxM) * KVdim * sizeof(float));
        impl_->d_attn_o.allocate(static_cast<size_t>(Impl::kMaxM) * Qdim * sizeof(float));
        impl_->d_x1.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_xf.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_gate.allocate(static_cast<size_t>(Impl::kMaxM) * FF * sizeof(float));
        impl_->d_up.allocate(static_cast<size_t>(Impl::kMaxM) * FF * sizeof(float));
        impl_->d_act.allocate(static_cast<size_t>(Impl::kMaxM) * FF * sizeof(float));
        impl_->d_xo.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_h_pred.allocate(static_cast<size_t>(Impl::kMaxM) * D * sizeof(float));
        impl_->d_spine_g.allocate(16u * E * sizeof(float));
        impl_->d_br_g_out.allocate(static_cast<size_t>(Impl::kMaxM) * E * sizeof(float));
        impl_->d_pos.allocate(Impl::kMaxM * sizeof(int32_t));
        impl_->d_kv_lens.allocate(Impl::kMaxM * sizeof(int32_t));
        impl_->d_out_packed.allocate(static_cast<size_t>(Impl::kMaxM) * 8u * sizeof(uint32_t));
        impl_->d_lm_scratch.allocate(1024u * 1024u);
        impl_->h_pin_out.allocate(static_cast<size_t>(Impl::kMaxM) * 8u * sizeof(uint32_t));
        impl_->d_fused_top3_partials.allocate(static_cast<size_t>(Impl::kTop3Blocks) * Impl::kMaxM * sizeof(EagleTop4Partial));
        impl_->d_next_fused_idx.allocate(static_cast<size_t>(Impl::kMaxM) * sizeof(int32_t));
        impl_->d_graph_params.allocate(sizeof(Impl::EagleDraftGraphParams));
        impl_->h_pin_graph_params.allocate(sizeof(Impl::EagleDraftGraphParams));
        impl_->d_graph_params.zero(nullptr);
        std::memset(impl_->h_pin_graph_params.data(), 0, sizeof(Impl::EagleDraftGraphParams));

        const char* no_graph = std::getenv("SONIC_EAGLE_NO_GRAPH");
        impl_->use_graphs = !(no_graph != nullptr && no_graph[0] == '1');
        impl_->fused_ready = false;
        impl_->fused_tried = false;
        impl_->n_fused = 0;
        impl_->kv_len = 0;
        impl_->loaded = true;
        return Status::Ok();
    } catch (const std::exception& ex) {
        unload();
        return Status::Error(1, std::string("SonicMuseEagle::load CUDA error: ") + ex.what());
    }
}

void SonicMuseEagle::unload() {
    if (!impl_) return;
    impl_->destroy_graphs();
    impl_->w_fc_low.free();
    impl_->w_fc_mid.free();
    impl_->w_fc_high.free();
    impl_->g_norm.free();
    impl_->w_fc_e.free();
    impl_->b_fc.free();
    impl_->out_norm.free();
    impl_->w_out.free();
    impl_->layers.clear();
    impl_->d_w_fused_q4.free();
    impl_->d_fused_ids.free();
    impl_->d_fused_top3_partials.free();
    impl_->d_next_fused_idx.free();
    impl_->d_graph_params.free();
    impl_->h_pin_graph_params.free();
    impl_->d_prompt_mask.free();
    impl_->h_pin_prompt_mask.free();
    impl_->prompt_mask_words = 0;
    impl_->prompt_mask_slot = 0;
    impl_->prompt_bias = 0.0f;
    impl_->d_e_proj_f16.free();
    impl_->h_pin_e_proj.free();
    impl_->free_mapped_e_proj();
    impl_->h_e_proj_f16.clear();
    impl_->h_e_proj_f16.shrink_to_fit();
    impl_->vocab_to_fused.clear();
    impl_->vocab_to_fused.shrink_to_fit();
    impl_->w_out_f16_host.clear();
    impl_->w_out_f16_host.shrink_to_fit();
    impl_->w_fc_e_f16_host.clear();
    impl_->w_fc_e_f16_host.shrink_to_fit();
    impl_->fused_ready = false;
    impl_->fused_tried = false;
    impl_->n_fused = 0;
    impl_->fused_q4_off_sc = 0;
    impl_->l2_pin_eligible = false;
    impl_->l2_pin_bytes = 0;
    impl_->d_e_in.free();
    impl_->d_h_norm.free();
    impl_->d_e_norm.free();
    impl_->d_q8_d.free();
    impl_->d_q8_e.free();
    impl_->d_q8_ff.free();
    impl_->d_g_in.free();
    impl_->d_g_n.free();
    impl_->d_e_proj.free();
    impl_->d_tmp_a.free();
    impl_->d_x_cur.free();
    impl_->d_xa.free();
    impl_->d_q.free();
    impl_->d_k.free();
    impl_->d_v.free();
    impl_->d_attn_o.free();
    impl_->d_x1.free();
    impl_->d_xf.free();
    impl_->d_gate.free();
    impl_->d_up.free();
    impl_->d_act.free();
    impl_->d_xo.free();
    impl_->d_h_pred.free();
    impl_->d_spine_g.free();
    impl_->d_br_g_out.free();
    impl_->d_pos.free();
    impl_->d_kv_lens.free();
    impl_->d_out_packed.free();
    impl_->d_lm_scratch.free();
    impl_->h_pin_out.free();
    impl_->kv_len = 0;
    impl_->loaded = false;
}

Status SonicMuseEagle::prepare_for_target(InferenceModel& target, cudaStream_t stream) {
    if (!is_loaded()) return Status::Error(1, "SonicMuseEagle::prepare_for_target: model not loaded");
    if (impl_->fused_tried) return Status::Ok();
    impl_->fused_tried = true;

    const char* no_fuse = std::getenv("SONIC_EAGLE_NO_FUSE");
    if (no_fuse != nullptr && no_fuse[0] == '1') {
        impl_->w_out_f16_host.clear();
        impl_->w_out_f16_host.shrink_to_fit();
        impl_->w_fc_e_f16_host.clear();
        impl_->w_fc_e_f16_host.shrink_to_fit();
        return Status::Ok();
    }

    const HotLmView hv = target.hot_lm_view();
    if (!hv.d_weight || !hv.d_ids || !hv.h_ids || hv.n_hot <= 0) {
        return Status::Ok();
    }
    const auto fmt = static_cast<SonicWeightFormat>(hv.format);
    const bool fmt_ok =
        (fmt == SonicWeightFormat::RAW_F16) ||
        (fmt == SonicWeightFormat::SONIC_VQ8_256) ||
        (fmt == SonicWeightFormat::SONIC_VQ8_128) ||
        (fmt == SonicWeightFormat::SONIC_Q4_G32) ||
        (fmt == SonicWeightFormat::SONIC_Q3_G64) ||
        (fmt == SonicWeightFormat::SONIC_Q2_LM64) ||
        (fmt == SonicWeightFormat::SONIC_Q2_LM128);
    const int D = impl_->cfg.d_model;
    const int E = impl_->cfg.d_e;
    if (!fmt_ok || (E & 31) != 0 || (D & 63) != 0 ||
        impl_->w_out_f16_host.empty() || impl_->w_fc_e_f16_host.empty()) {
        return Status::Ok();
    }

    int fused_k = 57344;
    if (const char* env_k = std::getenv("SONIC_EAGLE_FUSED_K")) {
        const int parsed = std::atoi(env_k);
        if (parsed > 0) fused_k = parsed;
    }
    const int N_fused = std::min(hv.n_hot, fused_k);
    if (N_fused < 3) return Status::Ok();

    const float logit_scale = (hv.logit_scale > 0.0f)
                                  ? hv.logit_scale
                                  : ((target.config().logit_scale > 0.0f) ? target.config().logit_scale : 1.0f);

    try {
        impl_->destroy_graphs();
        const auto t0 = std::chrono::steady_clock::now();
        CublasHandle cublas;
        cublas.create(stream);

        // 1. Prepare transposed (and optionally WHT-64 rotated) W_out_T_f16 [E, D]
        CudaBuffer d_w_out_T_f16(static_cast<size_t>(E) * D * sizeof(uint16_t));
        {
            CudaBuffer d_w_out_f16(static_cast<size_t>(D) * E * sizeof(uint16_t));
            CudaBuffer d_w_out_T_f32(static_cast<size_t>(E) * D * sizeof(float));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_w_out_f16.data(), impl_->w_out_f16_host.data(),
                                             static_cast<size_t>(D) * E * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice, stream));
            const int64_t total_de = static_cast<int64_t>(D) * E;
            k_transpose_f16_to_f32<<<static_cast<unsigned int>((total_de + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream>>>(
                d_w_out_f16.as<__half>(), d_w_out_T_f32.as<float>(), D, E);
            if (hv.has_wht64) {
                kernels::fwht64_inplace_gpu(d_w_out_T_f32.as<float>(), E, D, stream);
            }
            k_f32_to_f16<<<static_cast<unsigned int>((total_de + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream>>>(
                d_w_out_T_f32.as<float>(), d_w_out_T_f16.as<__half>(), total_de);
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // 2. Allocate L2-resident SONIC_Q4_G32 W_fused [N_fused, E] + d_fused_ids [N_fused] + 7 KiB prompt mask
        size_t off_sc = 0, q4_bytes = 0;
        sonic_q4_g32_layout(N_fused, E, off_sc, q4_bytes);
        impl_->d_w_fused_q4.allocate(q4_bytes);
        impl_->fused_q4_off_sc = off_sc;
        impl_->d_fused_ids.allocate(static_cast<size_t>(N_fused) * sizeof(int32_t));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_fused_ids.data(), hv.d_ids,
                                         static_cast<size_t>(N_fused) * sizeof(int32_t),
                                         cudaMemcpyDeviceToDevice, stream));
        const int mask_words = (N_fused + 31) / 32;
        const size_t mask_bytes = static_cast<size_t>(mask_words) * sizeof(uint32_t);
        impl_->d_prompt_mask.allocate(mask_bytes);
        impl_->h_pin_prompt_mask.allocate(mask_bytes * static_cast<size_t>(Impl::kPromptMaskSlots));
        impl_->d_prompt_mask.zero(stream);
        std::memset(impl_->h_pin_prompt_mask.data(), 0, mask_bytes * static_cast<size_t>(Impl::kPromptMaskSlots));
        impl_->prompt_mask_words = mask_words;
        impl_->prompt_mask_slot = 0;
        impl_->prompt_bias = 0.0f;

        // 3. Chunked (4096-row, ~52 MiB peak!) dequant + cuBLAS GEMM + Q4_G32 quantization
        constexpr int kChunk = 4096;
        const int chunk_cap = std::min(kChunk, N_fused);
        {
            CudaBuffer d_hot_chunk_f16(static_cast<size_t>(chunk_cap) * D * sizeof(uint16_t));
            CudaBuffer d_fused_chunk_f32(static_cast<size_t>(chunk_cap) * E * sizeof(float));

            const auto* w_base = static_cast<const uint8_t*>(hv.d_weight);
            auto* q4_base = impl_->d_w_fused_q4.as<uint8_t>();
            auto* dst_qs = reinterpret_cast<uint4*>(q4_base);
            auto* dst_sc = reinterpret_cast<__half*>(q4_base + off_sc);

            size_t vq_oc = 0, vq_oq = 0, vq_orw = 0, vq_tot = 0;
            size_t q4h_osc = 0, q4h_tot = 0;
            size_t q3h_ohi = 0, q3h_osz = 0, q3h_tot = 0;
            size_t q2h_osc = 0, q2h_tot = 0;
            if (fmt == SonicWeightFormat::SONIC_VQ8_256 || fmt == SonicWeightFormat::SONIC_VQ8_128) {
                const int grp = (fmt == SonicWeightFormat::SONIC_VQ8_128) ? 128 : 256;
                sonic_vq8_layout(hv.n_hot, D, grp, vq_oc, vq_oq, vq_orw, vq_tot);
            } else if (fmt == SonicWeightFormat::SONIC_Q4_G32) {
                sonic_q4_g32_layout(hv.n_hot, D, q4h_osc, q4h_tot);
            } else if (fmt == SonicWeightFormat::SONIC_Q3_G64) {
                sonic_q3_g64_layout(hv.n_hot, D, q3h_ohi, q3h_osz, q3h_tot);
            } else if (fmt == SonicWeightFormat::SONIC_Q2_LM64) {
                sonic_q2_lm64_layout(hv.n_hot, D, q2h_osc, q2h_tot);
            } else if (fmt == SonicWeightFormat::SONIC_Q2_LM128) {
                sonic_q2_lm128_layout(hv.n_hot, D, q2h_osc, q2h_tot);
            }

            const float beta0 = 0.0f;
            for (int r0 = 0; r0 < N_fused; r0 += kChunk) {
                const int rc = std::min(kChunk, N_fused - r0);
                if (fmt == SonicWeightFormat::RAW_F16) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(
                        d_hot_chunk_f16.data(),
                        w_base + static_cast<size_t>(r0) * D * sizeof(uint16_t),
                        static_cast<size_t>(rc) * D * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, stream));
                } else if (fmt == SonicWeightFormat::SONIC_VQ8_256) {
                    const size_t tg = static_cast<size_t>(rc) * static_cast<size_t>(D >> 6);
                    k_dequant_hot_vq8_slice_f16<256><<<static_cast<unsigned int>((tg + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const uint32_t*>(w_base),
                        reinterpret_cast<const uint4*>(w_base + vq_oc),
                        w_base + vq_oq,
                        reinterpret_cast<const float*>(w_base + vq_orw),
                        d_hot_chunk_f16.as<__half>(), r0, rc, D);
                } else if (fmt == SonicWeightFormat::SONIC_VQ8_128) {
                    const size_t tg = static_cast<size_t>(rc) * static_cast<size_t>(D >> 6);
                    k_dequant_hot_vq8_slice_f16<128><<<static_cast<unsigned int>((tg + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const uint32_t*>(w_base),
                        reinterpret_cast<const uint4*>(w_base + vq_oc),
                        w_base + vq_oq,
                        reinterpret_cast<const float*>(w_base + vq_orw),
                        d_hot_chunk_f16.as<__half>(), r0, rc, D);
                } else if (fmt == SonicWeightFormat::SONIC_Q4_G32) {
                    const size_t tg = static_cast<size_t>(rc) * static_cast<size_t>(D >> 5);
                    k_dequant_hot_q4_g32_slice_f16<<<static_cast<unsigned int>((tg + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(w_base),
                        reinterpret_cast<const __half*>(w_base + q4h_osc),
                        d_hot_chunk_f16.as<__half>(), r0, rc, D);
                } else if (fmt == SonicWeightFormat::SONIC_Q3_G64) {
                    const size_t tg = static_cast<size_t>(rc) * static_cast<size_t>(D >> 6);
                    k_dequant_hot_q3_g64_slice_f16<<<static_cast<unsigned int>((tg + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(w_base),
                        reinterpret_cast<const uint2*>(w_base + q3h_ohi),
                        reinterpret_cast<const uint32_t*>(w_base + q3h_osz),
                        d_hot_chunk_f16.as<__half>(), r0, rc, D);
                } else if (fmt == SonicWeightFormat::SONIC_Q2_LM64) {
                    const size_t tg = static_cast<size_t>(rc) * static_cast<size_t>(D >> 6);
                    k_dequant_hot_q2_lm_slice_f16<false><<<static_cast<unsigned int>((tg + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(w_base),
                        reinterpret_cast<const __half*>(w_base + q2h_osc),
                        d_hot_chunk_f16.as<__half>(), r0, rc, D);
                } else if (fmt == SonicWeightFormat::SONIC_Q2_LM128) {
                    const size_t tg = static_cast<size_t>(rc) * static_cast<size_t>(D >> 6);
                    k_dequant_hot_q2_lm_slice_f16<true><<<static_cast<unsigned int>((tg + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(w_base),
                        reinterpret_cast<const __half*>(w_base + q2h_osc),
                        d_hot_chunk_f16.as<__half>(), r0, rc, D);
                }

                // W_fused_chunk [rc, E] = logit_scale * (W_hot_chunk [rc, D] @ W_out_T [E, D]^T)
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                    E, rc, D, &logit_scale,
                    d_w_out_T_f16.as<__half>(), CUDA_R_16F, D,
                    d_hot_chunk_f16.as<__half>(), CUDA_R_16F, D,
                    &beta0, d_fused_chunk_f32.as<float>(), CUDA_R_32F, E,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                const size_t q4_grp = static_cast<size_t>(rc) * static_cast<size_t>(E >> 5);
                k_quant_f32_to_q4_g32_slice<<<static_cast<unsigned int>((q4_grp + 3u) / 4u), 128, 0, stream>>>(
                    d_fused_chunk_f32.as<float>(), dst_qs, dst_sc, r0, rc, E);
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        d_w_out_T_f16.free();
        impl_->w_out.free(); // Reclaim 6.5-13.0 MiB VRAM!
        impl_->w_out_f16_host.clear();
        impl_->w_out_f16_host.shrink_to_fit();

        // 4. Precompute Zero-Copy Mapped Host E_proj_table [N_fused, E] FP16 (0 MiB VRAM!) in 512-row chunks
        const int vocab_cap = std::max(1, target.config().n_vocab);
        impl_->vocab_to_fused.assign(static_cast<size_t>(vocab_cap), -1);
        for (int i = 0; i < N_fused; ++i) {
            const int32_t vid = hv.h_ids[i];
            if (vid >= 0 && vid < vocab_cap) {
                impl_->vocab_to_fused[static_cast<size_t>(vid)] = i;
            }
        }
        const size_t ep_elems = static_cast<size_t>(N_fused) * static_cast<size_t>(E);
        const size_t ep_bytes = ep_elems * sizeof(uint16_t);
        impl_->free_mapped_e_proj();
        uint16_t* ep_host_dst = nullptr;
        {
            void* mapped_host = nullptr;
            void* mapped_dev  = nullptr;
            if (cudaHostAlloc(&mapped_host, ep_bytes, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&mapped_dev, mapped_host, 0) == cudaSuccess) {
                impl_->h_e_proj_mapped = static_cast<uint16_t*>(mapped_host);
                impl_->d_e_proj_mapped = static_cast<const __half*>(mapped_dev);
                impl_->h_e_proj_mapped_elems = ep_elems;
                ep_host_dst = impl_->h_e_proj_mapped;
            } else {
                if (mapped_host) cudaFreeHost(mapped_host);
                impl_->h_e_proj_f16.resize(ep_elems);
                ep_host_dst = impl_->h_e_proj_f16.data();
            }
        }
        {
            constexpr int kEmbChunk = 512;
            const int ecap = std::min(kEmbChunk, N_fused);
            CudaBuffer d_w_fc_e_f16(static_cast<size_t>(E) * D * sizeof(uint16_t));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_w_fc_e_f16.data(), impl_->w_fc_e_f16_host.data(),
                                             static_cast<size_t>(E) * D * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice, stream));
            CudaBuffer d_emb_f32(static_cast<size_t>(ecap) * D * sizeof(float));
            CudaBuffer d_emb_n16(static_cast<size_t>(ecap) * D * sizeof(uint16_t));
            CudaBuffer d_ep_f32(static_cast<size_t>(ecap) * E * sizeof(float));
            CudaBuffer d_ep_f16(static_cast<size_t>(ecap) * E * sizeof(uint16_t));

            for (int r0 = 0; r0 < N_fused; r0 += kEmbChunk) {
                const int rc = std::min(kEmbChunk, N_fused - r0);
                Status st = target.gather_normed_embeddings_gpu(
                    hv.h_ids + r0, rc, d_emb_f32.as<float>(), stream);
                if (!st) {
                    impl_->free_mapped_e_proj();
                    impl_->h_e_proj_f16.clear();
                    impl_->vocab_to_fused.clear();
                    break;
                }
                k_rms_norm_fwd<<<static_cast<unsigned int>(rc), kEagleBlock, 0, stream>>>(
                    d_emb_f32.as<float>(), nullptr, nullptr, d_emb_n16.as<__half>(), nullptr,
                    rc, D, impl_->cfg.rms_eps);
                gemm_fwd_f16_f32(cublas.get(), d_emb_n16.as<__half>(), d_w_fc_e_f16.as<__half>(),
                                 d_ep_f32.as<float>(), rc, E, D, 0.0f);
                const int64_t n_ep = static_cast<int64_t>(rc) * E;
                k_f32_to_f16<<<static_cast<unsigned int>((n_ep + kEagleBlock - 1) / kEagleBlock), kEagleBlock, 0, stream>>>(
                    d_ep_f32.as<float>(), d_ep_f16.as<__half>(), n_ep);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(
                    ep_host_dst + static_cast<size_t>(r0) * E,
                    d_ep_f16.data(), static_cast<size_t>(n_ep) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, stream));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        impl_->w_fc_e_f16_host.clear();
        impl_->w_fc_e_f16_host.shrink_to_fit();

        impl_->n_fused = N_fused;
        impl_->fused_ready = true;
        // Configure L2 persistence eligibility when W_fused <= 24 MiB (e.g., 23.6 MiB @ 57344x768 or 19.9 MiB @ 49152x768)
        impl_->l2_pin_eligible = false;
        impl_->l2_pin_bytes = 0;
        {
            const char* env_pin = std::getenv("SONIC_EAGLE_L2_PIN");
            const bool allow_pin = (env_pin != nullptr && env_pin[0] == '1');
            if (allow_pin && q4_bytes <= 24u * 1024u * 1024u) {
                int dev = 0;
                int max_persist = 0;
                int max_window = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev) == cudaSuccess &&
                    max_persist > 0 && max_window > 0) {
                    const size_t persist_req = std::min<size_t>(q4_bytes, static_cast<size_t>(max_persist));
                    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_req) == cudaSuccess) {
                        impl_->l2_pin_bytes = std::min<size_t>(q4_bytes, static_cast<size_t>(max_window));
                        impl_->l2_pin_eligible = (impl_->l2_pin_bytes > 0);
                    }
                }
            }
        }
        const size_t ep_used_bytes = impl_->h_e_proj_mapped
                                         ? (impl_->h_e_proj_mapped_elems * sizeof(uint16_t))
                                         : (impl_->h_e_proj_f16.size() * sizeof(uint16_t));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[SonicMuseEagle] Prepared fused Q4_G32 draft head (N=%d, %.1f MiB VRAM, freed w_out, l2_pin=%.1f MiB) + %s E_proj_table (%.1f MiB RAM) in %.1f ms.\n",
                    N_fused, static_cast<double>(q4_bytes) / (1024.0 * 1024.0),
                    impl_->l2_pin_eligible ? (static_cast<double>(impl_->l2_pin_bytes) / (1024.0 * 1024.0)) : 0.0,
                    impl_->d_e_proj_mapped ? "zero-copy mapped" : "host",
                    static_cast<double>(ep_used_bytes) / (1024.0 * 1024.0), ms);
        std::fflush(stdout);
        return Status::Ok();
    } catch (const std::exception& ex) {
        impl_->d_w_fused_q4.free();
        impl_->d_fused_ids.free();
        impl_->d_prompt_mask.free();
        impl_->h_pin_prompt_mask.free();
        impl_->prompt_mask_words = 0;
        impl_->prompt_mask_slot = 0;
        impl_->prompt_bias = 0.0f;
        impl_->free_mapped_e_proj();
        impl_->h_e_proj_f16.clear();
        impl_->vocab_to_fused.clear();
        impl_->fused_ready = false;
        impl_->n_fused = 0;
        return Status::Error(1, std::string("SonicMuseEagle::prepare_for_target failed: ") + ex.what());
    }
}

bool SonicMuseEagle::is_loaded() const { return impl_ && impl_->loaded; }
const MuseEagleConfig& SonicMuseEagle::config() const { return impl_->cfg; }
int SonicMuseEagle::kv_len() const { return impl_ ? impl_->kv_len : 0; }

Status SonicMuseEagle::set_prompt_boost(const std::vector<int32_t>& vocab_ids,
                                        float bias,
                                        cudaStream_t stream) {
    if (!is_loaded() || !impl_->fused_ready ||
        impl_->prompt_mask_words <= 0 || vocab_ids.empty() || bias <= 0.0f) {
        clear_prompt_boost();
        return Status::Ok();
    }
    try {
        const int words = impl_->prompt_mask_words;
        const size_t mask_bytes = static_cast<size_t>(words) * sizeof(uint32_t);
        const int slot = impl_->prompt_mask_slot;
        impl_->prompt_mask_slot = (slot + 1) % Impl::kPromptMaskSlots;
        auto* h_mask = impl_->h_pin_prompt_mask.as<uint32_t>() + static_cast<size_t>(slot) * words;
        std::memset(h_mask, 0, mask_bytes);

        const int v_cap = static_cast<int>(impl_->vocab_to_fused.size());
        bool any_set = false;
        for (const int32_t vid : vocab_ids) {
            if (vid >= 0 && vid < v_cap) {
                const int32_t fi = impl_->vocab_to_fused[static_cast<size_t>(vid)];
                if (fi >= 0 && fi < impl_->n_fused) {
                    h_mask[fi >> 5] |= (1u << (fi & 31));
                    any_set = true;
                }
            }
        }
        if (!any_set) {
            clear_prompt_boost();
            return Status::Ok();
        }
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_prompt_mask.data(), h_mask,
                                         mask_bytes, cudaMemcpyHostToDevice, stream));
        impl_->prompt_bias = bias;
        return Status::Ok();
    } catch (const std::exception& ex) {
        clear_prompt_boost();
        return Status::Error(1, std::string("SonicMuseEagle::set_prompt_boost failed: ") + ex.what());
    }
}

void SonicMuseEagle::clear_prompt_boost() {
    if (impl_) impl_->prompt_bias = 0.0f;
}

void SonicMuseEagle::reset_kv(cudaStream_t /*stream*/) {
    if (impl_) impl_->kv_len = 0;
}

void SonicMuseEagle::truncate_kv(int new_len, cudaStream_t /*stream*/) {
    if (!impl_) return;
    impl_->kv_len = std::max(0, std::min(new_len, impl_->cfg.max_context));
}

Status SonicMuseEagle::advance_kv(InferenceModel& target,
                                  const float* d_h_low_seq,
                                  const float* d_h_mid_seq,
                                  const float* d_h_high_seq,
                                  const int32_t* h_next_tokens,
                                  int n_tokens,
                                  int start_pos,
                                  cudaStream_t stream) {
    if (!is_loaded()) return Status::Error(1, "SonicMuseEagle::advance_kv: model not loaded");
    if (n_tokens <= 0) return Status::Ok();
    if (!d_h_high_seq || !h_next_tokens) return Status::Error(1, "SonicMuseEagle::advance_kv: null inputs");

    const int D = impl_->cfg.d_model;
    const int max_ctx = impl_->cfg.max_context;
    if (start_pos < 0) return Status::Error(1, "SonicMuseEagle::advance_kv: negative start_pos");
    if (start_pos >= max_ctx) return Status::Ok();
    if (start_pos + n_tokens > max_ctx) {
        n_tokens = max_ctx - start_pos;
    }

    try {
        for (int off = 0; off < n_tokens; off += Impl::kMaxM) {
            const int chunk = std::min(Impl::kMaxM, n_tokens - off);
            bool use_precomp = false;
            Status st = impl_->prepare_e_proj_for_tokens(
                target, h_next_tokens + off, chunk, stream, use_precomp);
            if (!st) return st;

            const size_t h_off = static_cast<size_t>(off) * static_cast<size_t>(D);
            impl_->advance_kv_chunk(
                d_h_low_seq ? (d_h_low_seq + h_off) : nullptr,
                d_h_mid_seq ? (d_h_mid_seq + h_off) : nullptr,
                d_h_high_seq + h_off,
                impl_->d_e_in.as<float>(),
                use_precomp,
                chunk, start_pos + off, stream);
        }
        impl_->kv_len = std::max(impl_->kv_len, start_pos + n_tokens);
        return Status::Ok();
    } catch (const std::exception& ex) {
        return Status::Error(1, std::string("SonicMuseEagle::advance_kv failed: ") + ex.what());
    }
}

Status SonicMuseEagle::advance_kv_f32_embd(const float* d_h_low_seq,
                                           const float* d_h_mid_seq,
                                           const float* d_h_high_seq,
                                           const float* d_next_embd_f32,
                                           int n_tokens,
                                           int start_pos,
                                           cudaStream_t stream) {
    if (!is_loaded()) return Status::Error(1, "SonicMuseEagle::advance_kv_f32_embd: model not loaded");
    if (n_tokens <= 0) return Status::Ok();
    if (!d_h_high_seq || !d_next_embd_f32) {
        return Status::Error(1, "SonicMuseEagle::advance_kv_f32_embd: null inputs");
    }

    const int D = impl_->cfg.d_model;
    const int max_ctx = impl_->cfg.max_context;
    if (start_pos < 0) return Status::Error(1, "SonicMuseEagle::advance_kv_f32_embd: negative start_pos");
    if (start_pos >= max_ctx) return Status::Ok();
    if (start_pos + n_tokens > max_ctx) {
        n_tokens = max_ctx - start_pos;
    }

    try {
        for (int off = 0; off < n_tokens; off += Impl::kMaxM) {
            const int chunk = std::min(Impl::kMaxM, n_tokens - off);
            const size_t h_off = static_cast<size_t>(off) * static_cast<size_t>(D);
            impl_->advance_kv_chunk(
                d_h_low_seq ? (d_h_low_seq + h_off) : nullptr,
                d_h_mid_seq ? (d_h_mid_seq + h_off) : nullptr,
                d_h_high_seq + h_off,
                d_next_embd_f32 + h_off,
                /*use_precomp_e_f16=*/false,
                chunk, start_pos + off, stream);
        }
        impl_->kv_len = std::max(impl_->kv_len, start_pos + n_tokens);
        return Status::Ok();
    } catch (const std::exception& ex) {
        return Status::Error(1, std::string("SonicMuseEagle::advance_kv_f32_embd failed: ") + ex.what());
    }
}

Status SonicMuseEagle::draft_tree(InferenceModel& target,
                                  const float* d_h_low_last,
                                  const float* d_h_mid_last,
                                  const float* d_h_high_last,
                                  int32_t last_tok,
                                  int kv_pos,
                                  int k_spine,
                                  int max_branches,
                                  int branch_depth,
                                  cudaStream_t stream,
                                  MuseEagleTreeOut& out) {
    out = MuseEagleTreeOut{};
    if (!is_loaded()) return Status::Error(1, "SonicMuseEagle::draft_tree: model not loaded");
    if (!d_h_high_last) return Status::Error(1, "SonicMuseEagle::draft_tree: null d_h_high_last");
    if (k_spine <= 0) return Status::Ok();

    if (!impl_->fused_tried) {
        (void)prepare_for_target(target, stream);
    }

    const int E = impl_->cfg.d_e;
    const int saved_kv_len = impl_->kv_len;
    const int max_steps = std::min(k_spine, std::min(16, impl_->cfg.max_context - kv_pos));
    if (max_steps <= 0) return Status::Ok();

    out.k_spine = max_steps;
    out.top1.resize(static_cast<size_t>(max_steps), -1);
    out.top2.resize(static_cast<size_t>(max_steps), -1);
    out.top3.resize(static_cast<size_t>(max_steps), -1);
    out.top4.resize(static_cast<size_t>(max_steps), -1);
    out.margin.resize(static_cast<size_t>(max_steps), 0.0f);
    out.margin13.resize(static_cast<size_t>(max_steps), 0.0f);
    out.margin14.resize(static_cast<size_t>(max_steps), 0.0f);
    out.top1_prob.resize(static_cast<size_t>(max_steps), 0.0f);

    struct L2PinGuard {
        const Impl* impl = nullptr;
        cudaStream_t st = nullptr;
        bool active = false;
        ~L2PinGuard() {
            if (active && impl) (void)impl->set_w_fused_l2_window(st, false);
        }
    } l2_guard;

    try {
        const bool use_fused = impl_->fused_ready;
        const bool use_l2_pin = use_fused && impl_->l2_pin_eligible &&
                                impl_->set_w_fused_l2_window(stream, true);
        if (use_l2_pin) {
            l2_guard.impl = impl_.get();
            l2_guard.st = stream;
            l2_guard.active = true;
        }

        const bool has_boost = (impl_->prompt_bias != 0.0f && impl_->d_prompt_mask.data() != nullptr);
        const bool zero_sync_spine = use_fused && (impl_->d_e_proj_mapped != nullptr) && !impl_->vocab_to_fused.empty();
        int32_t fi0 = -1;
        if (zero_sync_spine) {
            const int v_cap = static_cast<int>(impl_->vocab_to_fused.size());
            fi0 = (last_tok >= 0 && last_tok < v_cap)
                      ? impl_->vocab_to_fused[static_cast<size_t>(last_tok)]
                      : -1;
        }

        // Upload tiny 16-byte spine graph header (kv_pos, fi0, prompt_bias) ONCE per draft_tree!
        auto* h_gp = impl_->h_pin_graph_params.as<Impl::EagleDraftGraphParams>();
        auto* d_gp = impl_->d_graph_params.as<Impl::EagleDraftGraphParams>();
        if (h_gp && d_gp) {
            h_gp->kv_pos = kv_pos;
            h_gp->fi0 = fi0;
            h_gp->prompt_bias = has_boost ? impl_->prompt_bias : 0.0f;
            h_gp->pad0 = 0;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_gp, h_gp, 16u, cudaMemcpyHostToDevice, stream));
        }

        // Step 0 ONLY: fuse multi-layer target hidden states (h_low, h_mid, h_high) -> g_0 [1, E] (2 launches!)
        impl_->fuse_multi_layer(d_h_low_last, d_h_mid_last, d_h_high_last,
                                1, impl_->d_g_in.as<float>(), stream);

        const float* cur_g = impl_->d_g_in.as<float>();
        int32_t cur_tok = last_tok;

        // 1. Autoregressive Direct-Latent Spine Drafting
        //    WAVE-11 FULL SPINE CUDA GRAPH: collapses all k_spine steps + D2H copy into ONE WDDM submission!
        if (zero_sync_spine) {
            bool launched_spine_graph = false;
            if (fi0 >= 0 && d_gp != nullptr && impl_->can_capture_graph(stream)) {
                const uint32_t spine_key =
                    (static_cast<uint32_t>(max_steps) << 2) |
                    (has_boost ? 2u : 0u) |
                    (use_l2_pin ? 1u : 0u);
                auto it = impl_->spine_graphs.find(spine_key);
                cudaGraphExec_t exec = (it != impl_->spine_graphs.end()) ? it->second : nullptr;
                if (!exec) {
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                        const float* cg = impl_->d_g_in.as<float>();
                        for (int s = 0; s < max_steps; ++s) {
                            float* dst_g = impl_->d_spine_g.as<float>() + static_cast<size_t>(s) * E;
                            impl_->run_decoder_step(
                                cg, nullptr,
                                true, impl_->d_e_proj_mapped,
                                (s == 0) ? &d_gp->fi0 : impl_->d_next_fused_idx.as<int32_t>(),
                                -1,
                                1, nullptr, nullptr,
                                /*write_main_kv=*/true, /*br_sub_idx=*/0,
                                /*compute_h_pred=*/true, /*stop_at_xo_q8=*/true,
                                dst_g, impl_->d_h_pred.as<float>(), stream,
                                &d_gp->kv_pos, s,
                                &d_gp->kv_pos, s + 1);
                            impl_->launch_fused_top3_async(
                                1, /*need_top4=*/true, /*slot_offset=*/s,
                                (s + 1 < max_steps) ? impl_->d_next_fused_idx.as<int32_t>() : nullptr,
                                stream, use_l2_pin);
                            cg = dst_g;
                        }
                        const cudaError_t cpy_err = cudaMemcpyAsync(
                            impl_->h_pin_out.data(), impl_->d_out_packed.data(),
                            static_cast<size_t>(Impl::kMaxM) * 8u * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream);
                        cudaGraph_t graph = nullptr;
                        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                        if (cpy_err == cudaSuccess && end_err == cudaSuccess && graph != nullptr) {
                            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                                impl_->spine_graphs.emplace(spine_key, exec);
                            } else {
                                exec = nullptr;
                                impl_->use_graphs = false;
                            }
                            cudaGraphDestroy(graph);
                        } else {
                            if (graph) cudaGraphDestroy(graph);
                            impl_->use_graphs = false;
                        }
                    } else {
                        impl_->use_graphs = false;
                    }
                }
                if (exec) {
                    SONIC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    impl_->unpack_pin_out(max_steps,
                                          out.top1.data(), out.top2.data(), out.top3.data(), out.top4.data(),
                                          out.margin.data(), out.margin13.data(), out.margin14.data(),
                                          out.top1_prob.data());
                    launched_spine_graph = true;
                }
            }

            if (!launched_spine_graph) {
                for (int s = 0; s < max_steps; ++s) {
                    const int32_t pos = kv_pos + s;
                    const int32_t len = pos + 1;
                    float* dst_g = impl_->d_spine_g.as<float>() + static_cast<size_t>(s) * E;
                    if (s == 0 && fi0 < 0) {
                        Status st = target.gather_normed_embeddings_gpu(&last_tok, 1, impl_->d_e_in.as<float>(), stream);
                        if (!st) {
                            impl_->kv_len = saved_kv_len;
                            return st;
                        }
                        impl_->run_decoder_step(cur_g, impl_->d_e_in.as<float>(),
                                                false, nullptr, nullptr, -1,
                                                1, &pos, &len,
                                                /*write_main_kv=*/true, /*br_sub_idx=*/0,
                                                /*compute_h_pred=*/true, /*stop_at_xo_q8=*/true,
                                                dst_g, impl_->d_h_pred.as<float>(), stream);
                    } else {
                        impl_->run_decoder_step(cur_g, nullptr,
                                                true, impl_->d_e_proj_mapped,
                                                (s == 0) ? nullptr : impl_->d_next_fused_idx.as<int32_t>(),
                                                (s == 0) ? fi0 : -1,
                                                1, &pos, &len,
                                                /*write_main_kv=*/true, /*br_sub_idx=*/0,
                                                /*compute_h_pred=*/true, /*stop_at_xo_q8=*/true,
                                                dst_g, impl_->d_h_pred.as<float>(), stream);
                    }
                    impl_->launch_fused_top3_async(
                        1, /*need_top4=*/true, /*slot_offset=*/s,
                        (s + 1 < max_steps) ? impl_->d_next_fused_idx.as<int32_t>() : nullptr,
                        stream, use_l2_pin);
                    cur_g = dst_g;
                }
                // ONE single packed D2H copy + ONE single cudaStreamSynchronize for the ENTIRE spine!
                impl_->readback_packed_out(max_steps, true, stream,
                                           out.top1.data(), out.top2.data(), out.top3.data(), out.top4.data(),
                                           out.margin.data(), out.margin13.data(), out.margin14.data(),
                                           out.top1_prob.data());
            }
        } else {
            for (int s = 0; s < max_steps; ++s) {
                bool use_precomp = false;
                Status st = impl_->prepare_e_proj_for_tokens(target, &cur_tok, 1, stream, use_precomp);
                if (!st) {
                    impl_->kv_len = saved_kv_len;
                    return st;
                }
                const int32_t pos = kv_pos + s;
                const int32_t len = pos + 1;
                float* dst_g = impl_->d_spine_g.as<float>() + static_cast<size_t>(s) * E;
                impl_->run_decoder_step(cur_g, impl_->d_e_in.as<float>(),
                                        use_precomp, nullptr, nullptr, -1,
                                        1, &pos, &len,
                                        /*write_main_kv=*/true, /*br_sub_idx=*/0,
                                        /*compute_h_pred=*/true, /*stop_at_xo_q8=*/use_fused,
                                        dst_g, impl_->d_h_pred.as<float>(), stream);

                int32_t t1 = 0, t2 = -1, t3 = -1, t4 = -1;
                float m12 = 0.0f, m13 = 0.0f, m14 = 0.0f, p1 = 0.0f;
                if (use_fused) {
                    st = impl_->project_fused_top3(1, stream, &t1, &t2, &t3, &t4, &m12, &m13, &m14, &p1, use_l2_pin);
                } else {
                    st = impl_->project_hot_argmax(target, impl_->d_h_pred.as<float>(), 1, stream,
                                                   &t1, &t2, &t3, &t4, &m12, &m13, &m14, &p1);
                }
                if (!st) {
                    impl_->kv_len = saved_kv_len;
                    return st;
                }
                out.top1[static_cast<size_t>(s)] = t1;
                out.top2[static_cast<size_t>(s)] = t2;
                out.top3[static_cast<size_t>(s)] = t3;
                out.top4[static_cast<size_t>(s)] = t4;
                out.margin[static_cast<size_t>(s)] = m12;
                out.margin13[static_cast<size_t>(s)] = m13;
                out.margin14[static_cast<size_t>(s)] = m14;
                out.top1_prob[static_cast<size_t>(s)] = p1;
                cur_g = dst_g; // Direct latent recurrence!
                cur_tok = t1;
            }
        }

        // 2. Optional Batched Direct-Latent Sibling Branch Continuations (rank-2 + uncertain root rank-3!)
        const int eff_depth = std::min(branch_depth, Impl::kMaxBrDepth);
        if (eff_depth > 0 && max_branches > 0) {
            struct BrCand {
                int step;
                int rank;
                float score;
                int32_t tok;
            };
            std::vector<BrCand> cands;
            cands.reserve(static_cast<size_t>(max_steps) + 1u);
            for (int s = 0; s < max_steps; ++s) {
                if ((kv_pos + s + 1 + eff_depth) > impl_->cfg.max_context) continue;
                if (out.top2[static_cast<size_t>(s)] >= 0 &&
                    out.top2[static_cast<size_t>(s)] != out.top1[static_cast<size_t>(s)]) {
                    cands.push_back(BrCand{s, 2, out.margin[static_cast<size_t>(s)], out.top2[static_cast<size_t>(s)]});
                }
            }
            // Include uncertain root top3[0] as rank-3 branch candidate when margin13[0] < 2.5f!
            if (max_steps > 0 &&
                (kv_pos + 1 + eff_depth) <= impl_->cfg.max_context &&
                out.top3[0] >= 0 && out.top3[0] != out.top1[0] && out.top3[0] != out.top2[0] &&
                out.margin13[0] < 2.5f) {
                cands.push_back(BrCand{0, 3, out.margin13[0], out.top3[0]});
            }
            std::stable_sort(cands.begin(), cands.end(), [](const BrCand& a, const BrCand& b) {
                if (a.score != b.score) return a.score < b.score;
                if (a.step != b.step) return a.step < b.step;
                return a.rank < b.rank;
            });

            const int n_br = std::min<int>(static_cast<int>(cands.size()),
                                           std::min(max_branches, Impl::kMaxM));
            if (n_br > 0) {
                out.n_branches = n_br;
                out.branch_depth = eff_depth;
                out.br_step.resize(static_cast<size_t>(n_br));
                out.br_rank.resize(static_cast<size_t>(n_br));
                out.br_toks.assign(static_cast<size_t>(eff_depth) * static_cast<size_t>(n_br), -1);
                out.br_top1_prob.assign(static_cast<size_t>(eff_depth) * static_cast<size_t>(n_br), 0.0f);

                std::vector<int32_t> br_cur_toks(static_cast<size_t>(n_br));
                int32_t h_pos[Impl::kMaxM];
                int32_t h_lens[Impl::kMaxM];
                for (int b = 0; b < n_br; ++b) {
                    const int s = cands[static_cast<size_t>(b)].step;
                    out.br_step[static_cast<size_t>(b)] = s;
                    out.br_rank[static_cast<size_t>(b)] = cands[static_cast<size_t>(b)].rank;
                    br_cur_toks[static_cast<size_t>(b)] = cands[static_cast<size_t>(b)].tok;
                }

                // Zero-sync batched branches when zero_sync_spine && all initial branch tokens are hot!
                bool br_all_hot = zero_sync_spine;
                int32_t h_br_fidx[Impl::kMaxM];
                if (br_all_hot) {
                    const int v_cap = static_cast<int>(impl_->vocab_to_fused.size());
                    for (int b = 0; b < n_br; ++b) {
                        const int32_t tid = br_cur_toks[static_cast<size_t>(b)];
                        const int32_t fi = (tid >= 0 && tid < v_cap) ? impl_->vocab_to_fused[static_cast<size_t>(tid)] : -1;
                        if (fi < 0) { br_all_hot = false; break; }
                        h_br_fidx[b] = fi;
                    }
                }

                // WAVE-11 FULL BRANCH CUDA GRAPH: gather + all eff_depth batched steps + D2H in ONE submission!
                bool launched_br_graph = false;
                if (br_all_hot && eff_depth * n_br <= Impl::kMaxM && h_gp && d_gp && impl_->can_capture_graph(stream)) {
                    h_gp->prompt_bias = has_boost ? impl_->prompt_bias : 0.0f;
                    for (int b = 0; b < n_br; ++b) {
                        const int s = out.br_step[static_cast<size_t>(b)];
                        h_gp->br_src_step[b] = s;
                        h_gp->br_fidx[b]     = h_br_fidx[b];
                        h_gp->br_kv_lens[b]  = kv_pos + s + 1;
                        for (int sub = 0; sub < eff_depth; ++sub) {
                            h_gp->br_pos[sub * Impl::kMaxM + b] = kv_pos + s + 1 + sub;
                        }
                    }
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_gp, h_gp, sizeof(Impl::EagleDraftGraphParams),
                                                     cudaMemcpyHostToDevice, stream));

                    const uint32_t br_key =
                        (static_cast<uint32_t>(eff_depth) << 8) |
                        (static_cast<uint32_t>(n_br) << 2) |
                        (has_boost ? 2u : 0u) |
                        (use_l2_pin ? 1u : 0u);
                    auto it = impl_->branch_graphs.find(br_key);
                    cudaGraphExec_t exec = (it != impl_->branch_graphs.end()) ? it->second : nullptr;
                    if (!exec) {
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                            k_eagle_gather_spine_g<<<static_cast<unsigned int>(n_br), kEagleBlock, 0, stream>>>(
                                impl_->d_spine_g.as<float>(), d_gp->br_src_step,
                                impl_->d_g_in.as<float>(), n_br, E);
                            for (int sub = 0; sub < eff_depth; ++sub) {
                                const float* br_g_in  = ((sub & 1) == 0) ? impl_->d_g_in.as<float>() : impl_->d_br_g_out.as<float>();
                                float*       br_g_dst = ((sub & 1) == 0) ? impl_->d_br_g_out.as<float>() : impl_->d_g_in.as<float>();
                                impl_->run_decoder_step(
                                    br_g_in, nullptr,
                                    true, impl_->d_e_proj_mapped,
                                    (sub == 0) ? d_gp->br_fidx : impl_->d_next_fused_idx.as<int32_t>(),
                                    -1,
                                    n_br, nullptr, nullptr,
                                    /*write_main_kv=*/false, /*br_sub_idx=*/sub,
                                    /*compute_h_pred=*/true, /*stop_at_xo_q8=*/true,
                                    br_g_dst, impl_->d_h_pred.as<float>(), stream,
                                    d_gp->br_pos + sub * Impl::kMaxM, 0,
                                    d_gp->br_kv_lens, 0);
                                impl_->launch_fused_top3_async(
                                    n_br, /*need_top4=*/false, /*slot_offset=*/sub * n_br,
                                    (sub + 1 < eff_depth) ? impl_->d_next_fused_idx.as<int32_t>() : nullptr,
                                    stream, use_l2_pin);
                            }
                            const cudaError_t cpy_err = cudaMemcpyAsync(
                                impl_->h_pin_out.data(), impl_->d_out_packed.data(),
                                static_cast<size_t>(Impl::kMaxM) * 8u * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream);
                            cudaGraph_t graph = nullptr;
                            const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                            if (cpy_err == cudaSuccess && end_err == cudaSuccess && graph != nullptr) {
                                if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                                    impl_->branch_graphs.emplace(br_key, exec);
                                } else {
                                    exec = nullptr;
                                    impl_->use_graphs = false;
                                }
                                cudaGraphDestroy(graph);
                            } else {
                                if (graph) cudaGraphDestroy(graph);
                                impl_->use_graphs = false;
                            }
                        } else {
                            impl_->use_graphs = false;
                        }
                    }
                    if (exec) {
                        SONIC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                        impl_->unpack_pin_out(eff_depth * n_br,
                                              out.br_toks.data(), nullptr, nullptr, nullptr,
                                              nullptr, nullptr, nullptr, out.br_top1_prob.data());
                        launched_br_graph = true;
                    }
                }

                if (!launched_br_graph) {
                    for (int b = 0; b < n_br; ++b) {
                        const int s = out.br_step[static_cast<size_t>(b)];
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(
                            impl_->d_g_in.as<float>() + static_cast<size_t>(b) * E,
                            impl_->d_spine_g.as<float>() + static_cast<size_t>(s) * E,
                            static_cast<size_t>(E) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream));
                    }

                    if (br_all_hot && eff_depth * n_br <= Impl::kMaxM) {
                        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_next_fused_idx.data(), h_br_fidx,
                                                         static_cast<size_t>(n_br) * sizeof(int32_t),
                                                         cudaMemcpyHostToDevice, stream));
                        for (int sub = 0; sub < eff_depth; ++sub) {
                            for (int b = 0; b < n_br; ++b) {
                                const int s = out.br_step[static_cast<size_t>(b)];
                                h_pos[b]  = kv_pos + s + 1 + sub;
                                h_lens[b] = kv_pos + s + 1;
                            }
                            const float* br_g_in  = ((sub & 1) == 0) ? impl_->d_g_in.as<float>() : impl_->d_br_g_out.as<float>();
                            float*       br_g_dst = ((sub & 1) == 0) ? impl_->d_br_g_out.as<float>() : impl_->d_g_in.as<float>();
                            impl_->run_decoder_step(br_g_in, nullptr,
                                                    true, impl_->d_e_proj_mapped,
                                                    impl_->d_next_fused_idx.as<int32_t>(), -1,
                                                    n_br, h_pos, h_lens,
                                                    /*write_main_kv=*/false, /*br_sub_idx=*/sub,
                                                    /*compute_h_pred=*/true, /*stop_at_xo_q8=*/true,
                                                    br_g_dst, impl_->d_h_pred.as<float>(), stream);
                            impl_->launch_fused_top3_async(
                                n_br, /*need_top4=*/false, /*slot_offset=*/sub * n_br,
                                (sub + 1 < eff_depth) ? impl_->d_next_fused_idx.as<int32_t>() : nullptr,
                                stream, use_l2_pin);
                        }
                        impl_->readback_packed_out(eff_depth * n_br, true, stream,
                                                   out.br_toks.data(), nullptr, nullptr, nullptr,
                                                   nullptr, nullptr, nullptr, out.br_top1_prob.data());
                    } else {
                        for (int sub = 0; sub < eff_depth; ++sub) {
                            bool use_precomp = false;
                            Status st = impl_->prepare_e_proj_for_tokens(
                                target, br_cur_toks.data(), n_br, stream, use_precomp);
                            if (!st) {
                                impl_->kv_len = saved_kv_len;
                                return st;
                            }
                            for (int b = 0; b < n_br; ++b) {
                                const int s = out.br_step[static_cast<size_t>(b)];
                                h_pos[b]  = kv_pos + s + 1 + sub;
                                h_lens[b] = kv_pos + s + 1;
                            }
                            impl_->run_decoder_step(impl_->d_g_in.as<float>(), impl_->d_e_in.as<float>(),
                                                    use_precomp, nullptr, nullptr, -1,
                                                    n_br, h_pos, h_lens,
                                                    /*write_main_kv=*/false, /*br_sub_idx=*/sub,
                                                    /*compute_h_pred=*/true, /*stop_at_xo_q8=*/use_fused,
                                                    impl_->d_br_g_out.as<float>(), impl_->d_h_pred.as<float>(), stream);

                            int32_t* dst_br = out.br_toks.data() + static_cast<size_t>(sub) * static_cast<size_t>(n_br);
                            float*   dst_p1 = out.br_top1_prob.data() + static_cast<size_t>(sub) * static_cast<size_t>(n_br);
                            if (use_fused) {
                                st = impl_->project_fused_top3(n_br, stream, dst_br, nullptr, nullptr, nullptr,
                                                               nullptr, nullptr, nullptr, dst_p1, use_l2_pin);
                            } else {
                                st = impl_->project_hot_argmax(target, impl_->d_h_pred.as<float>(), n_br, stream,
                                                               dst_br, nullptr, nullptr, nullptr,
                                                               nullptr, nullptr, nullptr, dst_p1);
                            }
                            if (!st) {
                                impl_->kv_len = saved_kv_len;
                                return st;
                            }
                            if (sub + 1 < eff_depth) {
                                for (int b = 0; b < n_br; ++b) {
                                    br_cur_toks[static_cast<size_t>(b)] = dst_br[b];
                                }
                                SONIC_CUDA_CHECK(cudaMemcpyAsync(
                                    impl_->d_g_in.data(), impl_->d_br_g_out.data(),
                                    static_cast<size_t>(n_br) * E * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream));
                            }
                        }
                    }
                }
            }
        }

        impl_->kv_len = saved_kv_len;
        return Status::Ok();
    } catch (const std::exception& ex) {
        impl_->kv_len = saved_kv_len;
        return Status::Error(1, std::string("SonicMuseEagle::draft_tree failed: ") + ex.what());
    }
}

Status SonicMuseEagle::draft_linear(InferenceModel& target,
                                    const float* d_h_low_last,
                                    const float* d_h_mid_last,
                                    const float* d_h_high_last,
                                    int32_t last_tok,
                                    int kv_pos,
                                    int k_steps,
                                    cudaStream_t stream,
                                    std::vector<int32_t>& out_toks) {
    out_toks.clear();
    MuseEagleTreeOut tree;
    Status st = draft_tree(target, d_h_low_last, d_h_mid_last, d_h_high_last,
                           last_tok, kv_pos, k_steps, 0, 0, stream, tree);
    if (!st) return st;
    out_toks = std::move(tree.top1);
    return Status::Ok();
}

} // namespace sonic
