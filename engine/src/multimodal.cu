#include "sonic/multimodal.h"
#include "sonic/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")
#endif

namespace sonic {

namespace {

constexpr float PI_F = 3.14159265358979323846f;

inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Single-barrier block reductions (pass distinct 8-float smem slices for back-to-back calls!)
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (lane < n_warps) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        out += __shfl_xor_sync(0xFFFFFFFFu, out, off);
    }
    return __shfl_sync(0xFFFFFFFFu, out, 0);
}

__device__ __forceinline__ float block_max_abs(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (lane < n_warps) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        out = fmaxf(out, __shfl_xor_sync(0xFFFFFFFFu, out, off));
    }
    return __shfl_sync(0xFFFFFFFFu, out, 0);
}

__device__ __forceinline__ float fast_tanh_dev(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float gelu_tanh_dev(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + fast_tanh_dev(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamp_dev(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ uint2 pack_f4_to_h4(float a, float b, float c, float d) {
    const __half2 h0 = __floats2half2_rn(a, b);
    const __half2 h1 = __floats2half2_rn(c, d);
    uint2 u;
    std::memcpy(&u.x, &h0, 4);
    std::memcpy(&u.y, &h1, 4);
    return u;
}

__device__ __forceinline__ float4 unpack_h4_to_f4(uint2 u) {
    __half2 h0, h1;
    std::memcpy(&h0, &u.x, 4);
    std::memcpy(&h1, &u.y, 4);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Full-rate sm_89 IEEE-754 magic FP32 -> round-to-nearest-even int8x4 packing (avoids quarter-rate F2I!)
__device__ __forceinline__ uint32_t pack_i8x4(float a, float b, float c, float d, float inv_scale) {
    constexpr float MAGIC_ROUND = 12582912.0f; // 1.5 * 2^23
    const uint32_t ua = __float_as_uint(__fadd_rn(fminf(fmaxf(a * inv_scale, -127.0f), 127.0f), MAGIC_ROUND));
    const uint32_t ub = __float_as_uint(__fadd_rn(fminf(fmaxf(b * inv_scale, -127.0f), 127.0f), MAGIC_ROUND));
    const uint32_t uc = __float_as_uint(__fadd_rn(fminf(fmaxf(c * inv_scale, -127.0f), 127.0f), MAGIC_ROUND));
    const uint32_t ud = __float_as_uint(__fadd_rn(fminf(fmaxf(d * inv_scale, -127.0f), 127.0f), MAGIC_ROUND));
    const uint32_t ab = __byte_perm(ua, ub, 0x0040u);
    const uint32_t cd = __byte_perm(uc, ud, 0x4000u);
    return __byte_perm(ab, cd, 0x7610u);
}

// ============================================================================
// Load-Time GPU Weight Conversion Kernels (BF16/F32 -> FP16 & Per-Row INT8)
// ============================================================================

__global__ void kernel_convert_bf16_to_f16(const __nv_bfloat16* __restrict__ src,
                                           __half* __restrict__ dst,
                                           int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(__bfloat162float(src[i]));
    }
}

__global__ void kernel_convert_f32_to_f16(const float* __restrict__ src,
                                          __half* __restrict__ dst,
                                          int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i]);
    }
}

__global__ void kernel_quant_bf16_to_i8_rowwise(const __nv_bfloat16* __restrict__ src,
                                                int8_t* __restrict__ dst_i8,
                                                float* __restrict__ dst_scale,
                                                int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[8];

    const __nv_bfloat16* xr = src + static_cast<size_t>(row) * K;
    float local_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(xr[k])));
    }
    const float amax = block_max_abs(local_max, smem);
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0) dst_scale[row] = scale;

    uint32_t* yr4 = reinterpret_cast<uint32_t*>(dst_i8 + static_cast<size_t>(row) * K);
    const int K4 = K >> 2;
    for (int k4 = threadIdx.x; k4 < K4; k4 += blockDim.x) {
        const int base = k4 << 2;
        yr4[k4] = pack_i8x4(__bfloat162float(xr[base + 0]),
                            __bfloat162float(xr[base + 1]),
                            __bfloat162float(xr[base + 2]),
                            __bfloat162float(xr[base + 3]), inv);
    }
}

// ============================================================================
// Fast Fused Vision Kernels (106+ TOPS INT8 cublasLt + 1-Launch Smem FlashAttn)
// ============================================================================

// Fused GPU Bilinear Resize (when src != dst) + Scale (2*x - 1) + Patch im2col -> FP16 [N, 3*P*P]
__global__ void kernel_vit_im2col_patch_f16(
    const float* __restrict__ d_img,
    __half* __restrict__ d_patch_f16,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int P, int nx, int ny) {
    const int patch = blockIdx.x;
    if (patch >= nx * ny) return;

    const int py = patch / nx;
    const int px = patch % nx;
    const int K_patch = 3 * P * P;
    const bool exact_size = (src_w == dst_w && src_h == dst_h);
    __half* out_row = d_patch_f16 + static_cast<size_t>(patch) * K_patch;

    for (int idx = threadIdx.x; idx < K_patch; idx += blockDim.x) {
        const int kx = idx % P;
        const int t  = idx / P;
        const int ky = t % P;
        const int c  = t / P;
        const int y  = py * P + ky;
        const int x  = px * P + kx;

        float pix = 0.0f;
        if (exact_size) {
            pix = d_img[(static_cast<size_t>(y) * dst_w + x) * 3 + c];
        } else {
            const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(src_h) / static_cast<float>(dst_h) - 0.5f;
            const int y0 = max(0, min(static_cast<int>(floorf(sy)), src_h - 1));
            const int y1 = min(y0 + 1, src_h - 1);
            const float wy = clamp_dev(sy - static_cast<float>(y0), 0.0f, 1.0f);

            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(src_w) / static_cast<float>(dst_w) - 0.5f;
            const int x0 = max(0, min(static_cast<int>(floorf(sx)), src_w - 1));
            const int x1 = min(x0 + 1, src_w - 1);
            const float wx = clamp_dev(sx - static_cast<float>(x0), 0.0f, 1.0f);

            const float v00 = d_img[(static_cast<size_t>(y0) * src_w + x0) * 3 + c];
            const float v01 = d_img[(static_cast<size_t>(y0) * src_w + x1) * 3 + c];
            const float v10 = d_img[(static_cast<size_t>(y1) * src_w + x0) * 3 + c];
            const float v11 = d_img[(static_cast<size_t>(y1) * src_w + x1) * 3 + c];
            const float top = v00 * (1.0f - wx) + v01 * wx;
            const float bot = v10 * (1.0f - wx) + v11 * wx;
            pix = top * (1.0f - wy) + bot * wy;
        }
        out_row[idx] = __float2half(pix * 2.0f - 1.0f);
    }
}

// Fused 2D Position Embedding Add (FP16 table) + Layer 0 ln1 RMSNorm + QKV Input Clamp + INT8 Quant
__global__ void kernel_vit_pos_add_ln1_clamp_quant_i8(
    float* __restrict__ d_x,
    const __half* __restrict__ d_pos_f16,
    const float* __restrict__ ln1_w,
    int8_t* __restrict__ d_act_i8,
    float* __restrict__ d_x_scale,
    int N, int nx, int D, int pos_size,
    float eps, float in_min, float in_max) {
    const int p = blockIdx.x;
    if (p >= N) return;
    __shared__ float smem[16];

    const int px = p % nx;
    const int py = p / nx;
    float* xr = d_x + static_cast<size_t>(p) * D;
    int8_t* yr = d_act_i8 + static_cast<size_t>(p) * D;

    const __half* ex = d_pos_f16 ? (d_pos_f16 + static_cast<size_t>(px) * D) : nullptr;
    const __half* ey = d_pos_f16 ? (d_pos_f16 + static_cast<size_t>(pos_size + py) * D) : nullptr;

    if (D == 768 && blockDim.x == 192) {
        const int i = threadIdx.x;
        float4 x = reinterpret_cast<float4*>(xr)[i];
        if (ex) {
            const float4 fx = unpack_h4_to_f4(__ldg(reinterpret_cast<const uint2*>(ex) + i));
            const float4 fy = unpack_h4_to_f4(__ldg(reinterpret_cast<const uint2*>(ey) + i));
            x.x += fx.x + fy.x;
            x.y += fx.y + fy.y;
            x.z += fx.z + fy.z;
            x.w += fx.w + fy.w;
        }
        reinterpret_cast<float4*>(xr)[i] = x;

        const float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        const float inv_rms = rsqrtf(block_sum(ss, smem) * (1.0f / 768.0f) + eps);
        const float4 w = ln1_w ? __ldg(reinterpret_cast<const float4*>(ln1_w) + i)
                               : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float c0 = clamp_dev(x.x * inv_rms * w.x, in_min, in_max);
        const float c1 = clamp_dev(x.y * inv_rms * w.y, in_min, in_max);
        const float c2 = clamp_dev(x.z * inv_rms * w.z, in_min, in_max);
        const float c3 = clamp_dev(x.w * inv_rms * w.w, in_min, in_max);

        const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
        const float amax = block_max_abs(lmax, smem + 8);
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (i == 0) d_x_scale[p] = sc;
        reinterpret_cast<uint32_t*>(yr)[i] = pack_i8x4(c0, c1, c2, c3, inv);
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        if (ex) v += __half2float(ex[d]) + __half2float(ey[d]);
        xr[d] = v;
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(ss, smem) / static_cast<float>(D) + eps);
    float lmax = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float c = clamp_dev(xr[d] * inv_rms * (ln1_w ? ln1_w[d] : 1.0f), in_min, in_max);
        lmax = fmaxf(lmax, fabsf(c));
    }
    const float amax = block_max_abs(lmax, smem + 8);
    const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0) d_x_scale[p] = sc;
    for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
        const int b = d4 << 2;
        const float c0 = clamp_dev(xr[b + 0] * inv_rms * (ln1_w ? ln1_w[b + 0] : 1.0f), in_min, in_max);
        const float c1 = clamp_dev(xr[b + 1] * inv_rms * (ln1_w ? ln1_w[b + 1] : 1.0f), in_min, in_max);
        const float c2 = clamp_dev(xr[b + 2] * inv_rms * (ln1_w ? ln1_w[b + 2] : 1.0f), in_min, in_max);
        const float c3 = clamp_dev(xr[b + 3] * inv_rms * (ln1_w ? ln1_w[b + 3] : 1.0f), in_min, in_max);
        reinterpret_cast<uint32_t*>(yr)[d4] = pack_i8x4(c0, c1, c2, c3, inv);
    }
}

// 10-in-1 Zero-Syncthreads Fused ViT QKV INT32 Dequant + Out Clamp + Per-Head RMSNorm + 2D NeoX RoPE + [H, N, 64] Transpose!
__global__ void kernel_vit_dequant_qkv_norm_rope_transpose_hd64(
    const int32_t* __restrict__ d_qkv_i32, // [N_pad, 3 * D]
    const float* __restrict__ d_x_scale,   // [N]
    const float* __restrict__ w_qkv_scale, // [3 * D]
    const float* __restrict__ q_norm_w,    // [64]
    const float* __restrict__ k_norm_w,    // [64]
    __half* __restrict__ d_q_bh,           // [H, N, 64]
    __half* __restrict__ d_k_bh,           // [H, N, 64]
    __half* __restrict__ d_v_bh,           // [H, N, 64]
    int N, int N_pad, int nx, int H, float eps,
    float q_min, float q_max,
    float k_min, float k_max,
    float v_min, float v_max) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    if (tok >= N || h >= H) return;

    const int wid  = threadIdx.x >> 5; // 0=Q, 1=K, 2=V
    const int lane = threadIdx.x & 31;
    if (wid >= 3) return;

    const int D = H * 64;
    const int is_y = lane >> 4;
    const int i    = lane & 15;
    const int d0   = is_y * 32 + i;
    const int d1   = d0 + 16;

    const int col_base = wid * D + h * 64;
    const int32_t* src = d_qkv_i32 + static_cast<size_t>(tok) * (3 * D) + col_base;
    const float xs = __ldg(d_x_scale + tok);
    const float omin = (wid == 0) ? q_min : ((wid == 1) ? k_min : v_min);
    const float omax = (wid == 0) ? q_max : ((wid == 1) ? k_max : v_max);

    float v0 = clamp_dev(static_cast<float>(src[d0]) * xs * __ldg(w_qkv_scale + col_base + d0), omin, omax);
    float v1 = clamp_dev(static_cast<float>(src[d1]) * xs * __ldg(w_qkv_scale + col_base + d1), omin, omax);

    const float ss = warp_sum(v0 * v0 + v1 * v1);
    const float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + eps);
    const float* nw = (wid == 0) ? q_norm_w : ((wid == 1) ? k_norm_w : nullptr);

    v0 *= inv_rms * (nw ? __ldg(nw + d0) : 1.0f);
    v1 *= inv_rms * (nw ? __ldg(nw + d1) : 1.0f);

    if (wid < 2) {
        const int pos = is_y ? (tok / nx) : (tok % nx);
        const float inv_freq = powf(100.0f, -2.0f * static_cast<float>(i) / 32.0f);
        float s, c;
        __sincosf(static_cast<float>(pos) * inv_freq, &s, &c);
        const float r0 = v0 * c - v1 * s;
        const float r1 = v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }

    __half* dst = ((wid == 0) ? d_q_bh : ((wid == 1) ? d_k_bh : d_v_bh)) +
                  (static_cast<size_t>(h) * N_pad + tok) * 64;
    dst[d0] = __float2half(v0);
    dst[d1] = __float2half(v1);
}

// Generic hd != 64 fallback for ViT QKV INT32 dequant + norm + 2D RoPE + transpose
__global__ void kernel_vit_dequant_qkv_norm_rope_transpose_generic(
    const int32_t* __restrict__ d_qkv_i32,
    const float* __restrict__ d_x_scale,
    const float* __restrict__ w_qkv_scale,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    __half* __restrict__ d_q_bh,
    __half* __restrict__ d_k_bh,
    __half* __restrict__ d_v_bh,
    int N, int N_pad, int nx, int H, int hd, float eps,
    float q_min, float q_max,
    float k_min, float k_max,
    float v_min, float v_max) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    const int wid = blockIdx.z;
    if (tok >= N || h >= H || wid >= 3) return;

    __shared__ float s_vec[256];
    __shared__ float smem[8];

    const int D = H * hd;
    const int col_base = wid * D + h * hd;
    const int32_t* src = d_qkv_i32 + static_cast<size_t>(tok) * (3 * D) + col_base;
    const float xs = __ldg(d_x_scale + tok);
    const float omin = (wid == 0) ? q_min : ((wid == 1) ? k_min : v_min);
    const float omax = (wid == 0) ? q_max : ((wid == 1) ? k_max : v_max);

    float ss = 0.0f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        const float v = clamp_dev(static_cast<float>(src[d]) * xs * w_qkv_scale[col_base + d], omin, omax);
        s_vec[d] = v;
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(ss, smem) / static_cast<float>(hd) + eps);
    const float* nw = (wid == 0) ? q_norm_w : ((wid == 1) ? k_norm_w : nullptr);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        s_vec[d] *= inv_rms * (nw ? nw[d] : 1.0f);
    }
    __syncthreads();

    if (wid < 2) {
        const int rope_dim = hd >> 1;
        const int qtr = rope_dim >> 1;
        for (int idx = threadIdx.x; idx < rope_dim; idx += blockDim.x) {
            const int is_y = (idx >= qtr) ? 1 : 0;
            const int i = is_y ? (idx - qtr) : idx;
            const int d0 = is_y * rope_dim + i;
            const int d1 = d0 + qtr;
            const int pos = is_y ? (tok / nx) : (tok % nx);
            const float inv_freq = powf(100.0f, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            float s, c;
            __sincosf(static_cast<float>(pos) * inv_freq, &s, &c);
            const float v0 = s_vec[d0], v1 = s_vec[d1];
            s_vec[d0] = v0 * c - v1 * s;
            s_vec[d1] = v0 * s + v1 * c;
        }
        __syncthreads();
    }

    __half* dst = ((wid == 0) ? d_q_bh : ((wid == 1) ? d_k_bh : d_v_bh)) +
                  (static_cast<size_t>(h) * N_pad + tok) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        dst[d] = __float2half(s_vec[d]);
    }
}

// Row-wise Softmax F16 -> F16 over valid cols [0..N) with zero-padding on [N..N_pad) for 16-aligned Tensor Core P@V!
__global__ void kernel_softmax_rows_f16_padded(
    __half* __restrict__ SP, // [H, N_pad, N_pad] in-place!
    int H, int N, int N_pad) {
    const int row_id = blockIdx.x; // 0 .. H * N - 1
    if (row_id >= H * N) return;
    __shared__ float smem[16];

    const int h = row_id / N;
    const int q = row_id % N;
    __half* row = SP + (static_cast<size_t>(h) * N_pad + q) * N_pad;

    float m = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        m = fmaxf(m, __half2float(row[j]));
    }
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    m = warp_max(m);
    if (lane == 0) smem[wid] = m;
    __syncthreads();
    float row_max = (threadIdx.x < n_warps) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) {
        row_max = warp_max(row_max);
        if (lane == 0) smem[0] = row_max;
    }
    __syncthreads();
    row_max = smem[0];

    float l = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        l += expf(__half2float(row[j]) - row_max);
    }
    const float inv_sum = 1.0f / fmaxf(block_sum(l, smem + 8), 1e-20f);
    for (int j = threadIdx.x; j < N_pad; j += blockDim.x) {
        row[j] = (j < N) ? __float2half(expf(__half2float(row[j]) - row_max) * inv_sum)
                         : __float2half(0.0f);
    }
}

// Fused Transpose O_bh [H, N_pad, hd] -> [N, H * hd] + attn_out Input Clamp + Per-Token INT8 Quantization!
__global__ void kernel_vit_transpose_o_clamp_quant_i8(
    const __half* __restrict__ d_o_bh, // [H, N_pad, hd]
    int8_t* __restrict__ d_act_i8,     // [N_pad, H * hd]
    float* __restrict__ d_x_scale,     // [N_pad]
    int N, int N_pad, int H, int hd,
    float in_min, float in_max) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    __shared__ float smem[8];

    const int D = H * hd;
    int8_t* yr = d_act_i8 + static_cast<size_t>(tok) * D;

    if (D == 768 && hd == 64 && blockDim.x == 192) {
        const int i  = threadIdx.x;
        const int h  = i >> 4;   // 0..11
        const int d4 = i & 15;   // 0..15 (16 * 4 = 64)
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(
            d_o_bh + (static_cast<size_t>(h) * N_pad + tok) * 64) + d4);
        const float4 f = unpack_h4_to_f4(u);
        const float c0 = clamp_dev(f.x, in_min, in_max);
        const float c1 = clamp_dev(f.y, in_min, in_max);
        const float c2 = clamp_dev(f.z, in_min, in_max);
        const float c3 = clamp_dev(f.w, in_min, in_max);

        const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
        const float amax = block_max_abs(lmax, smem);
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (i == 0) d_x_scale[tok] = sc;
        reinterpret_cast<uint32_t*>(yr)[i] = pack_i8x4(c0, c1, c2, c3, inv);
        return;
    }

    float lmax = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int h = d / hd;
        const int c = d % hd;
        const float v = clamp_dev(__half2float(d_o_bh[(static_cast<size_t>(h) * N_pad + tok) * hd + c]), in_min, in_max);
        lmax = fmaxf(lmax, fabsf(v));
    }
    const float amax = block_max_abs(lmax, smem);
    const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0) d_x_scale[tok] = sc;
    for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
        float cv[4];
        for (int j = 0; j < 4; ++j) {
            const int d = (d4 << 2) + j;
            const int h = d / hd;
            const int c = d % hd;
            cv[j] = clamp_dev(__half2float(d_o_bh[(static_cast<size_t>(h) * N_pad + tok) * hd + c]), in_min, in_max);
        }
        reinterpret_cast<uint32_t*>(yr)[d4] = pack_i8x4(cv[0], cv[1], cv[2], cv[3], inv);
    }
}

// Fused ViT INT32 Dequant + Out Clamp + Post-RMSNorm + Residual Add (+ Optional Next Pre-RMSNorm + Clamp + INT8 Quant)
__global__ void kernel_vit_seam_res_prenorm_quant_i8(
    const int32_t* __restrict__ d_sub_i32,
    const float* __restrict__ d_x_scale_in,
    const float* __restrict__ w_sub_scale,
    const float* __restrict__ post_norm_w,
    float* __restrict__ d_x,
    const float* __restrict__ next_norm_w,
    int8_t* __restrict__ d_next_i8,
    float* __restrict__ d_x_scale_out,
    int N, int D, float eps,
    float sub_min, float sub_max,
    float next_min, float next_max) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[24];

    const int32_t* ir = d_sub_i32 + static_cast<size_t>(row) * D;
    float* xr = d_x + static_cast<size_t>(row) * D;
    const float xs = __ldg(d_x_scale_in + row);

    if (D == 768 && blockDim.x == 192) {
        const int i = threadIdx.x;
        const int4 q = __ldg(reinterpret_cast<const int4*>(ir) + i);
        const float4 ws = __ldg(reinterpret_cast<const float4*>(w_sub_scale) + i);
        const float4 p = make_float4(clamp_dev(static_cast<float>(q.x) * xs * ws.x, sub_min, sub_max),
                                     clamp_dev(static_cast<float>(q.y) * xs * ws.y, sub_min, sub_max),
                                     clamp_dev(static_cast<float>(q.z) * xs * ws.z, sub_min, sub_max),
                                     clamp_dev(static_cast<float>(q.w) * xs * ws.w, sub_min, sub_max));
        const float ss1 = p.x * p.x + p.y * p.y + p.z * p.z + p.w * p.w;
        const float inv1 = rsqrtf(block_sum(ss1, smem) * (1.0f / 768.0f) + eps);
        const float4 pw = post_norm_w ? __ldg(reinterpret_cast<const float4*>(post_norm_w) + i)
                                      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

        float4* xr4 = reinterpret_cast<float4*>(xr);
        float4 x = xr4[i];
        x.x += p.x * inv1 * pw.x;
        x.y += p.y * inv1 * pw.y;
        x.z += p.z * inv1 * pw.z;
        x.w += p.w * inv1 * pw.w;
        xr4[i] = x;

        if (d_next_i8) {
            const float ss2 = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float inv2 = rsqrtf(block_sum(ss2, smem + 8) * (1.0f / 768.0f) + eps);
            const float4 nw = next_norm_w ? __ldg(reinterpret_cast<const float4*>(next_norm_w) + i)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float c0 = clamp_dev(x.x * inv2 * nw.x, next_min, next_max);
            const float c1 = clamp_dev(x.y * inv2 * nw.y, next_min, next_max);
            const float c2 = clamp_dev(x.z * inv2 * nw.z, next_min, next_max);
            const float c3 = clamp_dev(x.w * inv2 * nw.w, next_min, next_max);

            const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
            const float amax = block_max_abs(lmax, smem + 16);
            const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (i == 0) d_x_scale_out[row] = sc;
            reinterpret_cast<uint32_t*>(d_next_i8 + static_cast<size_t>(row) * 768)[i] =
                pack_i8x4(c0, c1, c2, c3, inv);
        }
        return;
    }

    float ss1 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = clamp_dev(static_cast<float>(ir[d]) * xs * w_sub_scale[d], sub_min, sub_max);
        ss1 += v * v;
    }
    const float inv1 = rsqrtf(block_sum(ss1, smem) / static_cast<float>(D) + eps);
    float ss2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = clamp_dev(static_cast<float>(ir[d]) * xs * w_sub_scale[d], sub_min, sub_max) *
                        inv1 * (post_norm_w ? post_norm_w[d] : 1.0f);
        const float xn = xr[d] + v;
        xr[d] = xn;
        ss2 += xn * xn;
    }
    if (d_next_i8) {
        const float inv2 = rsqrtf(block_sum(ss2, smem + 8) / static_cast<float>(D) + eps);
        float lmax = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float c = clamp_dev(xr[d] * inv2 * (next_norm_w ? next_norm_w[d] : 1.0f), next_min, next_max);
            lmax = fmaxf(lmax, fabsf(c));
        }
        const float amax = block_max_abs(lmax, smem + 16);
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (threadIdx.x == 0) d_x_scale_out[row] = sc;
        for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
            const int b = d4 << 2;
            const float c0 = clamp_dev(xr[b + 0] * inv2 * (next_norm_w ? next_norm_w[b + 0] : 1.0f), next_min, next_max);
            const float c1 = clamp_dev(xr[b + 1] * inv2 * (next_norm_w ? next_norm_w[b + 1] : 1.0f), next_min, next_max);
            const float c2 = clamp_dev(xr[b + 2] * inv2 * (next_norm_w ? next_norm_w[b + 2] : 1.0f), next_min, next_max);
            const float c3 = clamp_dev(xr[b + 3] * inv2 * (next_norm_w ? next_norm_w[b + 3] : 1.0f), next_min, next_max);
            reinterpret_cast<uint32_t*>(d_next_i8 + static_cast<size_t>(row) * D)[d4] =
                pack_i8x4(c0, c1, c2, c3, inv);
        }
    }
}

// Single-Pass Register-Cached ViT Gate+Up INT32 Dequant + Out Clamp + GeGLU + Down Clamp + INT8 Quant!
__global__ void kernel_vit_dequant_geglu_clamp_quant_i8(
    const int32_t* __restrict__ d_gu_i32, // [N_pad, 2 * FFN]
    const float* __restrict__ d_x_scale_in,
    const float* __restrict__ w_gu_scale, // [2 * FFN]
    int8_t* __restrict__ d_ffn_i8,        // [N_pad, FFN]
    float* __restrict__ d_x_scale_out,
    int N, int FFN,
    float g_min, float g_max,
    float u_min, float u_max,
    float d_min, float d_max) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[8];

    const int32_t* gr = d_gu_i32 + static_cast<size_t>(row) * (2 * FFN);
    const int32_t* ur = gr + FFN;
    int8_t* dst = d_ffn_i8 + static_cast<size_t>(row) * FFN;
    const float xs = __ldg(d_x_scale_in + row);

    if (FFN == 3072 && blockDim.x == 256) {
        float4 vals[3];
        float lmax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int idx4 = u * 256 + threadIdx.x;
            const int4 qg = __ldg(reinterpret_cast<const int4*>(gr) + idx4);
            const int4 qu = __ldg(reinterpret_cast<const int4*>(ur) + idx4);
            const float4 sg = __ldg(reinterpret_cast<const float4*>(w_gu_scale) + idx4);
            const float4 su = __ldg(reinterpret_cast<const float4*>(w_gu_scale + 3072) + idx4);

            const float g0 = clamp_dev(static_cast<float>(qg.x) * xs * sg.x, g_min, g_max);
            const float g1 = clamp_dev(static_cast<float>(qg.y) * xs * sg.y, g_min, g_max);
            const float g2 = clamp_dev(static_cast<float>(qg.z) * xs * sg.z, g_min, g_max);
            const float g3 = clamp_dev(static_cast<float>(qg.w) * xs * sg.w, g_min, g_max);

            const float u0 = clamp_dev(static_cast<float>(qu.x) * xs * su.x, u_min, u_max);
            const float u1 = clamp_dev(static_cast<float>(qu.y) * xs * su.y, u_min, u_max);
            const float u2 = clamp_dev(static_cast<float>(qu.z) * xs * su.z, u_min, u_max);
            const float u3 = clamp_dev(static_cast<float>(qu.w) * xs * su.w, u_min, u_max);

            const float c0 = clamp_dev(gelu_tanh_dev(g0) * u0, d_min, d_max);
            const float c1 = clamp_dev(gelu_tanh_dev(g1) * u1, d_min, d_max);
            const float c2 = clamp_dev(gelu_tanh_dev(g2) * u2, d_min, d_max);
            const float c3 = clamp_dev(gelu_tanh_dev(g3) * u3, d_min, d_max);
            vals[u] = make_float4(c0, c1, c2, c3);
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3))));
        }
        const float amax = block_max_abs(lmax, smem);
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (threadIdx.x == 0) d_x_scale_out[row] = sc;

        uint32_t* yr4 = reinterpret_cast<uint32_t*>(dst);
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 v = vals[u];
            yr4[u * 256 + threadIdx.x] = pack_i8x4(v.x, v.y, v.z, v.w, inv);
        }
        return;
    }

    float lmax = 0.0f;
    for (int d = threadIdx.x; d < FFN; d += blockDim.x) {
        const float g = clamp_dev(static_cast<float>(gr[d]) * xs * w_gu_scale[d], g_min, g_max);
        const float u = clamp_dev(static_cast<float>(ur[d]) * xs * w_gu_scale[FFN + d], u_min, u_max);
        lmax = fmaxf(lmax, fabsf(clamp_dev(gelu_tanh_dev(g) * u, d_min, d_max)));
    }
    const float amax = block_max_abs(lmax, smem);
    const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0) d_x_scale_out[row] = sc;
    for (int d4 = threadIdx.x; d4 < (FFN >> 2); d4 += blockDim.x) {
        float cv[4];
        for (int j = 0; j < 4; ++j) {
            const int d = (d4 << 2) + j;
            const float g = clamp_dev(static_cast<float>(gr[d]) * xs * w_gu_scale[d], g_min, g_max);
            const float u = clamp_dev(static_cast<float>(ur[d]) * xs * w_gu_scale[FFN + d], u_min, u_max);
            cv[j] = clamp_dev(gelu_tanh_dev(g) * u, d_min, d_max);
        }
        reinterpret_cast<uint32_t*>(dst)[d4] = pack_i8x4(cv[0], cv[1], cv[2], cv[3], inv);
    }
}

__global__ void kernel_rmsnorm_clamp_to_f16(
    const float* __restrict__ d_x,
    const float* __restrict__ norm_w,
    __half* __restrict__ d_out_f16,
    int N, int D, float eps, float in_min, float in_max) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[8];

    const float* xr = d_x + static_cast<size_t>(row) * D;
    __half* yr = d_out_f16 + static_cast<size_t>(row) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xr[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d] * inv * (norm_w ? norm_w[d] : 1.0f);
        yr[d] = __float2half(clamp_dev(v, in_min, in_max));
    }
}

// Fused 2D Average Pool + Scale sqrt(D) + Parameter-Free Pre-Proj RMSNorm + Input Clamp -> FP16
__global__ void kernel_vit_pool2d_rmsnorm_f16(
    const float* __restrict__ d_x,
    __half* __restrict__ d_pooled_f16,
    int nx, int ny, int D, int k, float scale, float eps,
    float in_min, float in_max) {
    const int out_x = nx / k;
    const int out_y = ny / k;
    const int idx = blockIdx.x;
    if (idx >= out_x * out_y) return;
    __shared__ float smem[8];

    const int oy = idx / out_x;
    const int ox = idx % out_x;
    const float inv_area = scale / static_cast<float>(k * k);
    __half* yr = d_pooled_f16 + static_cast<size_t>(idx) * D;

    if (D == 768 && blockDim.x == 192) {
        const int i = threadIdx.x;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int dy = 0; dy < k; ++dy) {
            const int iy = oy * k + dy;
            for (int dx = 0; dx < k; ++dx) {
                const int ix = ox * k + dx;
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    d_x + (static_cast<size_t>(iy) * nx + ix) * 768) + i);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }
        sum.x *= inv_area;
        sum.y *= inv_area;
        sum.z *= inv_area;
        sum.w *= inv_area;
        const float ss = sum.x * sum.x + sum.y * sum.y + sum.z * sum.z + sum.w * sum.w;
        const float inv = rsqrtf(block_sum(ss, smem) * (1.0f / 768.0f) + eps);
        reinterpret_cast<uint2*>(yr)[i] = pack_f4_to_h4(
            clamp_dev(sum.x * inv, in_min, in_max),
            clamp_dev(sum.y * inv, in_min, in_max),
            clamp_dev(sum.z * inv, in_min, in_max),
            clamp_dev(sum.w * inv, in_min, in_max));
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int dy = 0; dy < k; ++dy) {
            for (int dx = 0; dx < k; ++dx) {
                sum += d_x[(static_cast<size_t>(oy * k + dy) * nx + (ox * k + dx)) * D + d];
            }
        }
        const float v = sum * inv_area;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int dy = 0; dy < k; ++dy) {
            for (int dx = 0; dx < k; ++dx) {
                sum += d_x[(static_cast<size_t>(oy * k + dy) * nx + (ox * k + dx)) * D + d];
            }
        }
        yr[d] = __float2half(clamp_dev(sum * inv_area * inv, in_min, in_max));
    }
}

__global__ void kernel_clamp_inplace_f32(float* x, float lo, float hi, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = clamp_dev(x[i], lo, hi);
}

// ============================================================================
// Fast Fused Audio Conformer Kernels (Single-Launch GPU Log-Mel + INT8 cublasLt)
// ============================================================================

__global__ void kernel_log_mel_512(
    const float* __restrict__ d_pcm,
    const float* __restrict__ d_hann_win,
    const float* __restrict__ d_mel_fb,
    const int32_t* __restrict__ d_mel_bnds,
    float* __restrict__ d_mel_out,
    int out_frames,
    int n_mel_bins) {
    const int t = blockIdx.x;
    if (t >= out_frames) return;

    __shared__ float s_re[512];
    __shared__ float s_im[512];

    const int tid = threadIdx.x;
    const int start = t * 160;

    const int i0 = tid;
    const int i1 = tid + 256;
    const float v0 = (i0 < 400) ? (d_pcm[start + i0] * __ldg(d_hann_win + i0)) : 0.0f;
    const float v1 = (i1 < 400) ? (d_pcm[start + i1] * __ldg(d_hann_win + i1)) : 0.0f;

    const uint32_t br0 = __brev(static_cast<uint32_t>(i0)) >> 23;
    const uint32_t br1 = __brev(static_cast<uint32_t>(i1)) >> 23;
    s_re[br0] = v0;
    s_im[br0] = 0.0f;
    s_re[br1] = v1;
    s_im[br1] = 0.0f;
    __syncthreads();

    #pragma unroll
    for (int stage = 1; stage <= 9; ++stage) {
        const int len  = 1 << stage;
        const int half = len >> 1;
        const int grp  = tid >> (stage - 1);
        const int j    = tid & (half - 1);
        const int u_idx = (grp << stage) + j;
        const int v_idx = u_idx + half;

        const float ang = -2.0f * PI_F * static_cast<float>(j) / static_cast<float>(len);
        float w_im, w_re;
        __sincosf(ang, &w_im, &w_re);

        const float u_re = s_re[u_idx], u_im = s_im[u_idx];
        const float t_re = s_re[v_idx], t_im = s_im[v_idx];
        const float v_re = t_re * w_re - t_im * w_im;
        const float v_im = t_re * w_im + t_im * w_re;

        s_re[u_idx] = u_re + v_re;
        s_im[u_idx] = u_im + v_im;
        s_re[v_idx] = u_re - v_re;
        s_im[v_idx] = u_im - v_im;
        __syncthreads();
    }

    const float re_k = s_re[tid], im_k = s_im[tid];
    const float re_nyq = (tid == 0) ? s_re[256] : 0.0f;
    const float im_nyq = (tid == 0) ? s_im[256] : 0.0f;
    __syncthreads();

    s_re[tid] = sqrtf(re_k * re_k + im_k * im_k + 1e-10f);
    if (tid == 0) {
        s_re[256] = sqrtf(re_nyq * re_nyq + im_nyq * im_nyq + 1e-10f);
    }
    __syncthreads();

    for (int m = tid; m < n_mel_bins; m += blockDim.x) {
        const int k0 = d_mel_bnds[2 * m + 0];
        const int k1 = d_mel_bnds[2 * m + 1];
        const float* fb = d_mel_fb + static_cast<size_t>(m) * 257;
        float e = 0.0f;
        for (int k = k0; k <= k1; ++k) {
            e += __ldg(fb + k) * s_re[k];
        }
        d_mel_out[static_cast<size_t>(t) * n_mel_bins + m] = logf(e + 1e-3f);
    }
}

__global__ void kernel_audio_conv0_s2_ln_relu_f16(
    const float* __restrict__ in,
    const float* __restrict__ w_t, // Transposed [9, C_out] for stride-1 coalesced loads
    const float* __restrict__ ln_w,
    __half* __restrict__ out_f16,
    int T_in, int F_in, int T_out, int F_out, int C_out, float eps) {
    if (C_out == 128 && blockDim.x == 256) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int pos  = blockIdx.x * 8 + wid;
        if (pos >= T_out * F_out) return;

        const int ot = pos / F_out;
        const int of = pos - ot * F_out;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            const int it = ot * 2 + kt - 1;
            if (it >= 0 && it < T_in) {
                #pragma unroll
                for (int kf = 0; kf < 3; ++kf) {
                    const int iff = of * 2 + kf - 1;
                    if (iff >= 0 && iff < F_in) {
                        const float iv = __ldg(in + static_cast<size_t>(it) * F_in + iff);
                        const float4 wv = __ldg(reinterpret_cast<const float4*>(w_t + (kt * 3 + kf) * 128) + lane);
                        acc.x += iv * wv.x;
                        acc.y += iv * wv.y;
                        acc.z += iv * wv.z;
                        acc.w += iv * wv.w;
                    }
                }
            }
        }

        if (ln_w) {
            const float mean = warp_sum(acc.x + acc.y + acc.z + acc.w) * (1.0f / 128.0f);
            const float d0 = acc.x - mean, d1 = acc.y - mean, d2 = acc.z - mean, d3 = acc.w - mean;
            const float inv = rsqrtf(warp_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f) + eps);
            const float4 lw = __ldg(reinterpret_cast<const float4*>(ln_w) + lane);
            acc.x = d0 * inv * lw.x;
            acc.y = d1 * inv * lw.y;
            acc.z = d2 * inv * lw.z;
            acc.w = d3 * inv * lw.w;
        }
        reinterpret_cast<uint2*>(out_f16 + static_cast<size_t>(pos) * 128)[lane] = pack_f4_to_h4(
            fmaxf(0.0f, acc.x), fmaxf(0.0f, acc.y), fmaxf(0.0f, acc.z), fmaxf(0.0f, acc.w));
        return;
    }

    const int pos = blockIdx.x;
    if (pos >= T_out * F_out) return;
    __shared__ float s_in[9];
    __shared__ float smem[16];

    const int ot = pos / F_out;
    const int of = pos % F_out;

    if (threadIdx.x < 9) {
        const int kt = threadIdx.x / 3;
        const int kf = threadIdx.x - kt * 3;
        const int it = ot * 2 + kt - 1;
        const int iff = of * 2 + kf - 1;
        s_in[threadIdx.x] = (it >= 0 && it < T_in && iff >= 0 && iff < F_in)
                                ? in[static_cast<size_t>(it) * F_in + iff]
                                : 0.0f;
    }
    __syncthreads();

    if (C_out <= 256 && blockDim.x >= static_cast<unsigned>(C_out)) {
        const int oc = threadIdx.x;
        float acc = 0.0f;
        if (oc < C_out) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                acc += s_in[k] * __ldg(w_t + k * C_out + oc);
            }
        }
        if (ln_w) {
            const float mean = block_sum((oc < C_out) ? acc : 0.0f, smem) / static_cast<float>(C_out);
            const float d = (oc < C_out) ? (acc - mean) : 0.0f;
            const float inv = rsqrtf(block_sum(d * d, smem + 8) / static_cast<float>(C_out) + eps);
            if (oc < C_out) {
                out_f16[static_cast<size_t>(pos) * C_out + oc] =
                    __float2half(fmaxf(0.0f, d * inv * __ldg(ln_w + oc)));
            }
        } else if (oc < C_out) {
            out_f16[static_cast<size_t>(pos) * C_out + oc] = __float2half(fmaxf(0.0f, acc));
        }
        return;
    }

    float sum = 0.0f;
    for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc += s_in[k] * w_t[k * C_out + oc];
        sum += acc;
    }
    const float mean = ln_w ? (block_sum(sum, smem) / static_cast<float>(C_out)) : 0.0f;
    float vsum = 0.0f;
    if (ln_w) {
        for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 9; ++k) acc += s_in[k] * w_t[k * C_out + oc];
            const float d = acc - mean;
            vsum += d * d;
        }
    }
    const float inv = ln_w ? rsqrtf(block_sum(vsum, smem + 8) / static_cast<float>(C_out) + eps) : 1.0f;
    for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) acc += s_in[k] * w_t[k * C_out + oc];
        const float y = ln_w ? ((acc - mean) * inv * ln_w[oc]) : acc;
        out_f16[static_cast<size_t>(pos) * C_out + oc] = __float2half(fmaxf(0.0f, y));
    }
}

// Coalesced 128-bit uint4 im2col for Audio conv1 ([T_in, F_in, C_in] -> [T_out * F_out, 9 * C_in] FP16)
__global__ void kernel_audio_conv1_im2col_f16(
    const __half* __restrict__ in_f16,
    __half* __restrict__ out_im2col,
    int T_in, int F_in, int C_in, int T_out, int F_out) {
    const int pos = blockIdx.x;
    if (pos >= T_out * F_out) return;

    const int ot = pos / F_out;
    const int of = pos % F_out;
    const int K_conv = 9 * C_in;
    __half* dst = out_im2col + static_cast<size_t>(pos) * K_conv;

    if ((C_in & 7) == 0) {
        const int vecs_per_k = C_in >> 3;
        const int total_vecs = 9 * vecs_per_k;
        for (int idx = threadIdx.x; idx < total_vecs; idx += blockDim.x) {
            const int k  = idx / vecs_per_k;
            const int v  = idx - k * vecs_per_k;
            const int kt = k / 3;
            const int kf = k - kt * 3;
            const int it  = ot * 2 + kt - 1;
            const int iff = of * 2 + kf - 1;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (it >= 0 && it < T_in && iff >= 0 && iff < F_in) {
                val = __ldg(reinterpret_cast<const uint4*>(
                    in_f16 + (static_cast<size_t>(it) * F_in + iff) * C_in) + v);
            }
            reinterpret_cast<uint4*>(dst)[idx] = val;
        }
        return;
    }

    for (int col = threadIdx.x; col < K_conv; col += blockDim.x) {
        const int k   = col / C_in;
        const int ic  = col - k * C_in;
        const int kt  = k / 3;
        const int kf  = k - kt * 3;
        const int it  = ot * 2 + kt - 1;
        const int iff = of * 2 + kf - 1;
        dst[col] = (it >= 0 && it < T_in && iff >= 0 && iff < F_in)
                       ? in_f16[(static_cast<size_t>(it) * F_in + iff) * C_in + ic]
                       : __float2half(0.0f);
    }
}

// Zero-Syncthreads Multi-Warp LayerNorm + ReLU + Clamp -> FP16 after Tensor Core conv1 GEMM!
__global__ void kernel_audio_conv1_ln_relu_f16(
    const float* __restrict__ in_f32,
    const float* __restrict__ ln_w,
    __half* __restrict__ out_f16,
    int n_pos, int C_out, float eps,
    float clamp_min, float clamp_max) {
    if (C_out == 32 && blockDim.x == 256) {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int pos  = blockIdx.x * 8 + wid;
        if (pos >= n_pos) return;

        float v = __ldg(in_f32 + static_cast<size_t>(pos) * 32 + lane);
        if (ln_w) {
            const float mean = warp_sum(v) * (1.0f / 32.0f);
            const float d = v - mean;
            const float inv = rsqrtf(warp_sum(d * d) * (1.0f / 32.0f) + eps);
            v = d * inv * __ldg(ln_w + lane);
        }
        v = clamp_dev(fmaxf(0.0f, v), clamp_min, clamp_max);
        out_f16[static_cast<size_t>(pos) * 32 + lane] = __float2half(v);
        return;
    }

    const int pos = blockIdx.x;
    if (pos >= n_pos) return;
    __shared__ float smem[16];

    const float* xr = in_f32 + static_cast<size_t>(pos) * C_out;
    __half* yr = out_f16 + static_cast<size_t>(pos) * C_out;

    float sum = 0.0f;
    for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) sum += xr[oc];
    const float mean = ln_w ? (block_sum(sum, smem) / static_cast<float>(C_out)) : 0.0f;
    float vsum = 0.0f;
    if (ln_w) {
        for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
            const float d = xr[oc] - mean;
            vsum += d * d;
        }
    }
    const float inv = ln_w ? rsqrtf(block_sum(vsum, smem + 8) / static_cast<float>(C_out) + eps) : 1.0f;
    for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
        const float y = ln_w ? ((xr[oc] - mean) * inv * ln_w[oc]) : xr[oc];
        yr[oc] = __float2half(clamp_dev(fmaxf(0.0f, y), clamp_min, clamp_max));
    }
}

__global__ void kernel_rmsnorm_clamp_quant_i8(
    const float* __restrict__ d_x,
    const float* __restrict__ norm_w,
    int8_t* __restrict__ d_out_i8,
    float* __restrict__ d_x_scale,
    int T, int D, float eps, float in_min, float in_max) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[16];

    const float* xr = d_x + static_cast<size_t>(t) * D;
    int8_t* yr = d_out_i8 + static_cast<size_t>(t) * D;

    if ((D == 1024 && blockDim.x == 256) || (D == 768 && blockDim.x == 192)) {
        const int i = threadIdx.x;
        const float4 v = __ldg(reinterpret_cast<const float4*>(xr) + i);
        const float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float inv_rms = rsqrtf(block_sum(ss, smem) / static_cast<float>(D) + eps);
        const float4 w = norm_w ? __ldg(reinterpret_cast<const float4*>(norm_w) + i)
                                : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float c0 = clamp_dev(v.x * inv_rms * w.x, in_min, in_max);
        const float c1 = clamp_dev(v.y * inv_rms * w.y, in_min, in_max);
        const float c2 = clamp_dev(v.z * inv_rms * w.z, in_min, in_max);
        const float c3 = clamp_dev(v.w * inv_rms * w.w, in_min, in_max);

        const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
        const float amax = block_max_abs(lmax, smem + 8);
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (i == 0) d_x_scale[t] = sc;
        reinterpret_cast<uint32_t*>(yr)[i] = pack_i8x4(c0, c1, c2, c3, inv);
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xr[d];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(ss, smem) / static_cast<float>(D) + eps);
    float lmax = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float c = clamp_dev(xr[d] * inv_rms * (norm_w ? norm_w[d] : 1.0f), in_min, in_max);
        lmax = fmaxf(lmax, fabsf(c));
    }
    const float amax = block_max_abs(lmax, smem + 8);
    const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0) d_x_scale[t] = sc;
    for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
        const int b = d4 << 2;
        const float c0 = clamp_dev(xr[b + 0] * inv_rms * (norm_w ? norm_w[b + 0] : 1.0f), in_min, in_max);
        const float c1 = clamp_dev(xr[b + 1] * inv_rms * (norm_w ? norm_w[b + 1] : 1.0f), in_min, in_max);
        const float c2 = clamp_dev(xr[b + 2] * inv_rms * (norm_w ? norm_w[b + 2] : 1.0f), in_min, in_max);
        const float c3 = clamp_dev(xr[b + 3] * inv_rms * (norm_w ? norm_w[b + 3] : 1.0f), in_min, in_max);
        reinterpret_cast<uint32_t*>(yr)[d4] = pack_i8x4(c0, c1, c2, c3, inv);
    }
}

// 2-Token Co-Resident Audio FFN Dequant + Out Clamp + SiLU + Down Clamp + INT8 Quant (grid = (T+1)/2, <=2 tokens/blk!)
__global__ void kernel_audio_dequant_silu_clamp_quant_i8(
    const int32_t* __restrict__ d_ff_i32,
    const float* __restrict__ d_x_scale_in,
    const float* __restrict__ w_up_scale,
    int8_t* __restrict__ d_ff_i8,
    float* __restrict__ d_x_scale_out,
    int T, int FFN,
    float up_min, float up_max,
    float dn_min, float dn_max) {
    const int G = gridDim.x;
    const int b = blockIdx.x;
    const int t_start = (b * T) / G;
    const int t_end   = ((b + 1) * T) / G;
    if (t_start >= t_end) return;
    __shared__ float smem[16];
    int slot = 0;

    if (FFN == 4096 && blockDim.x == 256) {
        float4 ws[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            ws[u] = __ldg(reinterpret_cast<const float4*>(w_up_scale) + u * 256 + threadIdx.x);
        }

        for (int t = t_start; t < t_end; ++t) {
            const int32_t* ir = d_ff_i32 + static_cast<size_t>(t) * 4096;
            uint32_t* yr4 = reinterpret_cast<uint32_t*>(d_ff_i8 + static_cast<size_t>(t) * 4096);
            const float xs = __ldg(d_x_scale_in + t);

            float4 vals[4];
            float lmax = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int4 q = __ldg(reinterpret_cast<const int4*>(ir) + u * 256 + threadIdx.x);
                const float c0 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(q.x) * xs * ws[u].x, up_min, up_max)), dn_min, dn_max);
                const float c1 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(q.y) * xs * ws[u].y, up_min, up_max)), dn_min, dn_max);
                const float c2 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(q.z) * xs * ws[u].z, up_min, up_max)), dn_min, dn_max);
                const float c3 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(q.w) * xs * ws[u].w, up_min, up_max)), dn_min, dn_max);
                vals[u] = make_float4(c0, c1, c2, c3);
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3))));
            }
            const float amax = block_max_abs(lmax, smem + ((slot++ & 1) << 3));
            const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (threadIdx.x == 0) d_x_scale_out[t] = sc;

            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float4 v = vals[u];
                yr4[u * 256 + threadIdx.x] = pack_i8x4(v.x, v.y, v.z, v.w, inv);
            }
        }
        return;
    }

    for (int t = t_start; t < t_end; ++t) {
        const int32_t* ir = d_ff_i32 + static_cast<size_t>(t) * FFN;
        int8_t* yr = d_ff_i8 + static_cast<size_t>(t) * FFN;
        const float xs = __ldg(d_x_scale_in + t);
        float lmax = 0.0f;
        for (int d = threadIdx.x; d < FFN; d += blockDim.x) {
            const float v = clamp_dev(silu_dev(clamp_dev(static_cast<float>(ir[d]) * xs * w_up_scale[d], up_min, up_max)), dn_min, dn_max);
            lmax = fmaxf(lmax, fabsf(v));
        }
        const float amax = block_max_abs(lmax, smem + ((slot++ & 1) << 3));
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (threadIdx.x == 0) d_x_scale_out[t] = sc;
        for (int d4 = threadIdx.x; d4 < (FFN >> 2); d4 += blockDim.x) {
            const int b4 = d4 << 2;
            const float c0 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(ir[b4 + 0]) * xs * w_up_scale[b4 + 0], up_min, up_max)), dn_min, dn_max);
            const float c1 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(ir[b4 + 1]) * xs * w_up_scale[b4 + 1], up_min, up_max)), dn_min, dn_max);
            const float c2 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(ir[b4 + 2]) * xs * w_up_scale[b4 + 2], up_min, up_max)), dn_min, dn_max);
            const float c3 = clamp_dev(silu_dev(clamp_dev(static_cast<float>(ir[b4 + 3]) * xs * w_up_scale[b4 + 3], up_min, up_max)), dn_min, dn_max);
            reinterpret_cast<uint32_t*>(yr)[d4] = pack_i8x4(c0, c1, c2, c3, inv);
        }
    }
}

// Single-Token Co-Resident Audio Seam (grid = T, 4-6 blocks/SM in 1 wave on sm_89, single-barrier smem[32])
__global__ void kernel_audio_seam_res_prenorm_quant(
    const int32_t* __restrict__ d_sub_i32,
    const float* __restrict__ d_x_scale_in,
    const float* __restrict__ w_sub_scale,
    const float* __restrict__ post_norm_w,
    bool apply_post_norm,
    float res_scale,
    const float* __restrict__ ln2_w,
    float* __restrict__ d_x,
    const float* __restrict__ next_norm_w,
    int8_t* __restrict__ d_next_i8,
    float* __restrict__ d_x_scale_out,
    __half* __restrict__ d_out_f16,
    int T, int D, float eps,
    float sub_min, float sub_max,
    float next_min, float next_max) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[32];

    const int32_t* ir = d_sub_i32 + static_cast<size_t>(t) * D;
    float* xr = d_x + static_cast<size_t>(t) * D;
    const float xs = __ldg(d_x_scale_in + t);

    if (D == 1024 && blockDim.x == 256) {
        const int i = threadIdx.x;
        const int4 q = __ldg(reinterpret_cast<const int4*>(ir) + i);
        const float4 ws = __ldg(reinterpret_cast<const float4*>(w_sub_scale) + i);
        float4 sub = make_float4(clamp_dev(static_cast<float>(q.x) * xs * ws.x, sub_min, sub_max),
                                 clamp_dev(static_cast<float>(q.y) * xs * ws.y, sub_min, sub_max),
                                 clamp_dev(static_cast<float>(q.z) * xs * ws.z, sub_min, sub_max),
                                 clamp_dev(static_cast<float>(q.w) * xs * ws.w, sub_min, sub_max));
        if (apply_post_norm) {
            const float ss = sub.x * sub.x + sub.y * sub.y + sub.z * sub.z + sub.w * sub.w;
            const float inv = rsqrtf(block_sum(ss, smem) * (1.0f / 1024.0f) + eps);
            const float4 pw = post_norm_w ? __ldg(reinterpret_cast<const float4*>(post_norm_w) + i)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            sub.x *= inv * pw.x;
            sub.y *= inv * pw.y;
            sub.z *= inv * pw.z;
            sub.w *= inv * pw.w;
        }

        float4* xr4 = reinterpret_cast<float4*>(xr);
        float4 x = xr4[i];
        x.x += res_scale * sub.x;
        x.y += res_scale * sub.y;
        x.z += res_scale * sub.z;
        x.w += res_scale * sub.w;

        if (ln2_w) {
            const float ssl = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float invl = rsqrtf(block_sum(ssl, smem + 8) * (1.0f / 1024.0f) + eps);
            const float4 lw = __ldg(reinterpret_cast<const float4*>(ln2_w) + i);
            x.x *= invl * lw.x;
            x.y *= invl * lw.y;
            x.z *= invl * lw.z;
            x.w *= invl * lw.w;
        }
        xr4[i] = x;

        if (d_out_f16) {
            __half* hf = d_out_f16 + static_cast<size_t>(t) * 1024;
            reinterpret_cast<uint2*>(hf)[i] = pack_f4_to_h4(
                clamp_dev(x.x, next_min, next_max),
                clamp_dev(x.y, next_min, next_max),
                clamp_dev(x.z, next_min, next_max),
                clamp_dev(x.w, next_min, next_max));
        }

        if (d_next_i8) {
            const float ssn = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            const float invn = rsqrtf(block_sum(ssn, smem + 16) * (1.0f / 1024.0f) + eps);
            const float4 nw = next_norm_w ? __ldg(reinterpret_cast<const float4*>(next_norm_w) + i)
                                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float c0 = clamp_dev(x.x * invn * nw.x, next_min, next_max);
            const float c1 = clamp_dev(x.y * invn * nw.y, next_min, next_max);
            const float c2 = clamp_dev(x.z * invn * nw.z, next_min, next_max);
            const float c3 = clamp_dev(x.w * invn * nw.w, next_min, next_max);
            const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
            const float amax = block_max_abs(lmax, smem + 24);
            const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (i == 0) d_x_scale_out[t] = sc;
            reinterpret_cast<uint32_t*>(d_next_i8 + static_cast<size_t>(t) * 1024)[i] =
                pack_i8x4(c0, c1, c2, c3, inv);
        }
        return;
    }

    float ss1 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = clamp_dev(static_cast<float>(ir[d]) * xs * w_sub_scale[d], sub_min, sub_max);
        ss1 += v * v;
    }
    const float inv1 = apply_post_norm ? rsqrtf(block_sum(ss1, smem) / static_cast<float>(D) + eps) : 1.0f;
    float ssl = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = clamp_dev(static_cast<float>(ir[d]) * xs * w_sub_scale[d], sub_min, sub_max);
        if (apply_post_norm) v *= inv1 * (post_norm_w ? post_norm_w[d] : 1.0f);
        const float xn = xr[d] + res_scale * v;
        xr[d] = xn;
        ssl += xn * xn;
    }
    if (ln2_w) {
        const float invl = rsqrtf(block_sum(ssl, smem + 8) / static_cast<float>(D) + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) xr[d] *= invl * ln2_w[d];
    }
    if (d_out_f16) {
        __half* hf = d_out_f16 + static_cast<size_t>(t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) hf[d] = __float2half(clamp_dev(xr[d], next_min, next_max));
    }
    if (d_next_i8) {
        float ssn = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) ssn += xr[d] * xr[d];
        const float invn = rsqrtf(block_sum(ssn, smem + 16) / static_cast<float>(D) + eps);
        float lmax = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            lmax = fmaxf(lmax, fabsf(clamp_dev(xr[d] * invn * (next_norm_w ? next_norm_w[d] : 1.0f), next_min, next_max)));
        }
        const float amax = block_max_abs(lmax, smem + 24);
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (threadIdx.x == 0) d_x_scale_out[t] = sc;
        for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
            const int b = d4 << 2;
            const float c0 = clamp_dev(xr[b + 0] * invn * (next_norm_w ? next_norm_w[b + 0] : 1.0f), next_min, next_max);
            const float c1 = clamp_dev(xr[b + 1] * invn * (next_norm_w ? next_norm_w[b + 1] : 1.0f), next_min, next_max);
            const float c2 = clamp_dev(xr[b + 2] * invn * (next_norm_w ? next_norm_w[b + 2] : 1.0f), next_min, next_max);
            const float c3 = clamp_dev(xr[b + 3] * invn * (next_norm_w ? next_norm_w[b + 3] : 1.0f), next_min, next_max);
            reinterpret_cast<uint32_t*>(d_next_i8 + static_cast<size_t>(t) * D)[d4] = pack_i8x4(c0, c1, c2, c3, inv);
        }
    }
}

// Single-Launch Fused Audio QKV INT32 Dequant + Out Clamp + Per-Dim Scale + Windowed Softcap Conformer Attention + INT8 Quant!
// Eliminates separate dequant_qkv_prescale kernel & d_a_qkv_f32_ buffer, shares key loads across 2..3 adjacent queries,
// and executes tanhf + 2*expf once per warp on lane 0 (32x fewer SFU ops!).
__global__ void kernel_audio_qkv_conformer_attn_quant_i8(
    const int32_t* __restrict__ d_qkv_i32,
    const float* __restrict__ d_x_scale_in,
    const float* __restrict__ w_qkv_scale,
    const float* __restrict__ per_dim_scale,
    int8_t* __restrict__ d_act_i8,
    float* __restrict__ d_x_scale_out,
    int T, int H, int hd,
    float q_scale, float k_scale,
    float softcap, int window,
    float q_min, float q_max,
    float k_min, float k_max,
    float v_min, float v_max,
    float wo_in_min, float wo_in_max) {
    const int G = gridDim.x;
    const int b = blockIdx.x;
    const int t_start = (b * T) / G;
    const int t_end   = ((b + 1) * T) / G;
    if (t_start >= t_end) return;

    __shared__ float smem[32];
    int slot = 0;

    const int D  = H * hd;
    const int D3 = 3 * D;

    if (H == 8 && hd == 128 && blockDim.x == 256) {
        const int i    = threadIdx.x;
        const int lane = i & 31;
        const float inv_cap = 1.0f / softcap;

        const float4 wsq = __ldg(reinterpret_cast<const float4*>(w_qkv_scale) + i);
        const float4 wsk = __ldg(reinterpret_cast<const float4*>(w_qkv_scale + 1024) + i);
        const float4 wsv = __ldg(reinterpret_cast<const float4*>(w_qkv_scale + 2048) + i);
        const float4 ps  = per_dim_scale ? __ldg(reinterpret_cast<const float4*>(per_dim_scale) + lane)
                                         : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 qmul = make_float4(q_scale * ps.x, q_scale * ps.y, q_scale * ps.z, q_scale * ps.w);

        auto load_q = [&](int qi) -> float4 {
            const float xs = __ldg(d_x_scale_in + qi);
            const int4 q = __ldg(reinterpret_cast<const int4*>(d_qkv_i32 + static_cast<size_t>(qi) * 3072) + i);
            return make_float4(
                clamp_dev(static_cast<float>(q.x) * xs * wsq.x, q_min, q_max) * qmul.x,
                clamp_dev(static_cast<float>(q.y) * xs * wsq.y, q_min, q_max) * qmul.y,
                clamp_dev(static_cast<float>(q.z) * xs * wsq.z, q_min, q_max) * qmul.z,
                clamp_dev(static_cast<float>(q.w) * xs * wsq.w, q_min, q_max) * qmul.w);
        };

        for (int q0 = t_start; q0 < t_end; q0 += 2) {
            const int cnt = min(2, t_end - q0);
            const float4 qv0 = load_q(q0);
            const float4 qv1 = (cnt >= 2) ? load_q(q0 + 1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            float m0 = -1e30f, l0 = 0.0f;
            float m1 = -1e30f, l1 = 0.0f;
            float4 out0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 out1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            const int k_lo = max(0, q0 - window);
            const int k_hi = min(T, (q0 + cnt - 1) + window + 1);

            for (int ki = k_lo; ki < k_hi; ++ki) {
                const float xsk = __ldg(d_x_scale_in + ki);
                const int32_t* kr = d_qkv_i32 + static_cast<size_t>(ki) * 3072 + 1024;
                const int4 qk = __ldg(reinterpret_cast<const int4*>(kr) + i);
                const int4 qv = __ldg(reinterpret_cast<const int4*>(kr + 1024) + i);

                const float4 kv = make_float4(
                    clamp_dev(static_cast<float>(qk.x) * xsk * wsk.x, k_min, k_max) * k_scale,
                    clamp_dev(static_cast<float>(qk.y) * xsk * wsk.y, k_min, k_max) * k_scale,
                    clamp_dev(static_cast<float>(qk.z) * xsk * wsk.z, k_min, k_max) * k_scale,
                    clamp_dev(static_cast<float>(qk.w) * xsk * wsk.w, k_min, k_max) * k_scale);
                const float4 vv = make_float4(
                    clamp_dev(static_cast<float>(qv.x) * xsk * wsv.x, v_min, v_max),
                    clamp_dev(static_cast<float>(qv.y) * xsk * wsv.y, v_min, v_max),
                    clamp_dev(static_cast<float>(qv.z) * xsk * wsv.z, v_min, v_max),
                    clamp_dev(static_cast<float>(qv.w) * xsk * wsv.w, v_min, v_max));

                if (ki <= q0 + window) {
                    const float dot = warp_sum(qv0.x * kv.x + qv0.y * kv.y + qv0.z * kv.z + qv0.w * kv.w);
                    float alpha = 0.0f, p = 0.0f;
                    if (lane == 0) {
                        const float score = softcap * tanhf(dot * inv_cap);
                        const float m_new = fmaxf(m0, score);
                        alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
                        p     = expf(score - m_new);
                        l0 = l0 * alpha + p;
                        m0 = m_new;
                    }
                    alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                    p     = __shfl_sync(0xFFFFFFFFu, p, 0);
                    out0.x = out0.x * alpha + p * vv.x;
                    out0.y = out0.y * alpha + p * vv.y;
                    out0.z = out0.z * alpha + p * vv.z;
                    out0.w = out0.w * alpha + p * vv.w;
                }

                if (cnt >= 2 && ki >= (q0 + 1) - window) {
                    const float dot = warp_sum(qv1.x * kv.x + qv1.y * kv.y + qv1.z * kv.z + qv1.w * kv.w);
                    float alpha = 0.0f, p = 0.0f;
                    if (lane == 0) {
                        const float score = softcap * tanhf(dot * inv_cap);
                        const float m_new = fmaxf(m1, score);
                        alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
                        p     = expf(score - m_new);
                        l1 = l1 * alpha + p;
                        m1 = m_new;
                    }
                    alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
                    p     = __shfl_sync(0xFFFFFFFFu, p, 0);
                    out1.x = out1.x * alpha + p * vv.x;
                    out1.y = out1.y * alpha + p * vv.y;
                    out1.z = out1.z * alpha + p * vv.z;
                    out1.w = out1.w * alpha + p * vv.w;
                }
            }

            auto store_quant = [&](int qi, const float4& ov, float l_val) {
                float inv_l = (lane == 0 && l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                inv_l = __shfl_sync(0xFFFFFFFFu, inv_l, 0);
                const float c0 = clamp_dev(ov.x * inv_l, wo_in_min, wo_in_max);
                const float c1 = clamp_dev(ov.y * inv_l, wo_in_min, wo_in_max);
                const float c2 = clamp_dev(ov.z * inv_l, wo_in_min, wo_in_max);
                const float c3 = clamp_dev(ov.w * inv_l, wo_in_min, wo_in_max);

                const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
                const float amax = block_max_abs(lmax, smem + ((slot++ & 3) << 3));
                const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                if (i == 0) d_x_scale_out[qi] = sc;
                reinterpret_cast<uint32_t*>(d_act_i8 + static_cast<size_t>(qi) * 1024)[i] =
                    pack_i8x4(c0, c1, c2, c3, inv);
            };

            store_quant(q0, out0, l0);
            if (cnt >= 2) store_quant(q0 + 1, out1, l1);
        }
        return;
    }

    extern __shared__ float dyn_o[];
    for (int qi = t_start; qi < t_end; ++qi) {
        const float xsq = d_x_scale_in[qi];
        const int k_lo = max(0, qi - window);
        const int k_hi = min(T, qi + window + 1);
        for (int h = 0; h < H; ++h) {
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                float m = -1e30f, l = 0.0f, ov = 0.0f;
                const int col_q = h * hd + d;
                for (int ki = k_lo; ki < k_hi; ++ki) {
                    const float xsk = d_x_scale_in[ki];
                    float dot = 0.0f;
                    const int32_t* qp = d_qkv_i32 + static_cast<size_t>(qi) * D3 + h * hd;
                    const int32_t* kp = d_qkv_i32 + static_cast<size_t>(ki) * D3 + D + h * hd;
                    const int32_t* vp = kp + D;
                    for (int c = 0; c < hd; ++c) {
                        const float qf = clamp_dev(static_cast<float>(qp[c]) * xsq * w_qkv_scale[h * hd + c], q_min, q_max) *
                                         q_scale * (per_dim_scale ? per_dim_scale[c] : 1.0f);
                        const float kf = clamp_dev(static_cast<float>(kp[c]) * xsk * w_qkv_scale[D + h * hd + c], k_min, k_max) *
                                         k_scale;
                        dot += qf * kf;
                    }
                    const float score = softcap * tanhf(dot / softcap);
                    const float m_new = fmaxf(m, score);
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    l = l * alpha + p;
                    m = m_new;
                    const float vf = clamp_dev(static_cast<float>(vp[d]) * xsk * w_qkv_scale[2 * D + col_q], v_min, v_max);
                    ov = ov * alpha + p * vf;
                }
                dyn_o[col_q] = clamp_dev((l > 0.0f) ? (ov / l) : 0.0f, wo_in_min, wo_in_max);
            }
        }
        __syncthreads();
        float lmax = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) lmax = fmaxf(lmax, fabsf(dyn_o[d]));
        const float amax = block_max_abs(lmax, smem + ((slot++ & 3) << 3));
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (threadIdx.x == 0) d_x_scale_out[qi] = sc;
        for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
            const int b4 = d4 << 2;
            reinterpret_cast<uint32_t*>(d_act_i8 + static_cast<size_t>(qi) * D)[d4] =
                pack_i8x4(dyn_o[b4], dyn_o[b4 + 1], dyn_o[b4 + 2], dyn_o[b4 + 3], inv);
        }
        __syncthreads();
    }
}

// 24-SM Sliding-Window Multi-Frame conv_pw1 Dequant + Out Clamp + GLU + Causal DW Conv1D + Conv RMSNorm + SiLU + INT8 Quant!
// Evaluates each src_t GLU once across 2..3 adjacent output frames instead of 5x redundant expf & int4 loads!
__global__ void kernel_audio_glu_dwconv_norm_silu_quant_i8(
    const int32_t* __restrict__ d_pw1_i32, // [T, 2 * D]
    const float* __restrict__ d_x_scale_in,
    const float* __restrict__ w_pw1_scale, // [2 * D]
    const float* __restrict__ conv_dw_t_w, // [K_dw, D]
    const float* __restrict__ conv_norm_w, // [D]
    int8_t* __restrict__ d_act_i8,         // [T, D]
    float* __restrict__ d_x_scale_out,     // [T]
    int T, int D, int K_dw, float eps,
    float pw1_out_min, float pw1_out_max,
    float pw2_in_min, float pw2_in_max) {
    const int G = gridDim.x;
    const int b = blockIdx.x;
    const int t_start = (b * T) / G;
    const int t_end   = ((b + 1) * T) / G;
    if (t_start >= t_end) return;

    __shared__ float smem[32];
    int slot = 0;

    if (D == 1024 && blockDim.x == 256 && K_dw == 5) {
        const int i = threadIdx.x;
        const float4 wsa = __ldg(reinterpret_cast<const float4*>(w_pw1_scale) + i);
        const float4 wsb = __ldg(reinterpret_cast<const float4*>(w_pw1_scale + 1024) + i);
        const float4 nw  = conv_norm_w ? __ldg(reinterpret_cast<const float4*>(conv_norm_w) + i)
                                       : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 dww[5];
        if (conv_dw_t_w) {
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                dww[k] = __ldg(reinterpret_cast<const float4*>(conv_dw_t_w + static_cast<size_t>(k) * 1024) + i);
            }
        }

        auto eval_glu = [&](int src_t) -> float4 {
            const float xs = __ldg(d_x_scale_in + src_t);
            const int32_t* row = d_pw1_i32 + static_cast<size_t>(src_t) * 2048;
            const int4 qa = __ldg(reinterpret_cast<const int4*>(row) + i);
            const int4 qb = __ldg(reinterpret_cast<const int4*>(row + 1024) + i);
            const float a0 = clamp_dev(static_cast<float>(qa.x) * xs * wsa.x, pw1_out_min, pw1_out_max);
            const float a1 = clamp_dev(static_cast<float>(qa.y) * xs * wsa.y, pw1_out_min, pw1_out_max);
            const float a2 = clamp_dev(static_cast<float>(qa.z) * xs * wsa.z, pw1_out_min, pw1_out_max);
            const float a3 = clamp_dev(static_cast<float>(qa.w) * xs * wsa.w, pw1_out_min, pw1_out_max);
            const float b0 = clamp_dev(static_cast<float>(qb.x) * xs * wsb.x, pw1_out_min, pw1_out_max);
            const float b1 = clamp_dev(static_cast<float>(qb.y) * xs * wsb.y, pw1_out_min, pw1_out_max);
            const float b2 = clamp_dev(static_cast<float>(qb.z) * xs * wsb.z, pw1_out_min, pw1_out_max);
            const float b3 = clamp_dev(static_cast<float>(qb.w) * xs * wsb.w, pw1_out_min, pw1_out_max);
            return make_float4(a0 / (1.0f + expf(-b0)),
                               a1 / (1.0f + expf(-b1)),
                               a2 / (1.0f + expf(-b2)),
                               a3 / (1.0f + expf(-b3)));
        };

        for (int f0 = t_start; f0 < t_end; f0 += 2) {
            const int cnt = min(2, t_end - f0);
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (conv_dw_t_w) {
                const int s_lo = max(0, f0 - 4);
                const int s_hi = f0 + cnt;
                for (int src_t = s_lo; src_t < s_hi; ++src_t) {
                    const float4 g = eval_glu(src_t);
                    const int k0 = src_t - f0 + 4;
                    if (k0 >= 0 && k0 < 5) {
                        acc0.x += g.x * dww[k0].x; acc0.y += g.y * dww[k0].y;
                        acc0.z += g.z * dww[k0].z; acc0.w += g.w * dww[k0].w;
                    }
                    if (cnt >= 2) {
                        const int k1 = src_t - (f0 + 1) + 4;
                        if (k1 >= 0 && k1 < 5) {
                            acc1.x += g.x * dww[k1].x; acc1.y += g.y * dww[k1].y;
                            acc1.z += g.z * dww[k1].z; acc1.w += g.w * dww[k1].w;
                        }
                    }
                }
            } else {
                acc0 = eval_glu(f0);
                if (cnt >= 2) acc1 = eval_glu(f0 + 1);
            }

            auto finish_frame = [&](int t_out, float4 acc) {
                if (conv_norm_w) {
                    const float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
                    const float inv_n = rsqrtf(block_sum(ss, smem + ((slot++ & 3) << 3)) * (1.0f / 1024.0f) + eps);
                    acc.x *= inv_n * nw.x;
                    acc.y *= inv_n * nw.y;
                    acc.z *= inv_n * nw.z;
                    acc.w *= inv_n * nw.w;
                }
                const float c0 = clamp_dev(silu_dev(acc.x), pw2_in_min, pw2_in_max);
                const float c1 = clamp_dev(silu_dev(acc.y), pw2_in_min, pw2_in_max);
                const float c2 = clamp_dev(silu_dev(acc.z), pw2_in_min, pw2_in_max);
                const float c3 = clamp_dev(silu_dev(acc.w), pw2_in_min, pw2_in_max);

                const float lmax = fmaxf(fmaxf(fabsf(c0), fabsf(c1)), fmaxf(fabsf(c2), fabsf(c3)));
                const float amax = block_max_abs(lmax, smem + ((slot++ & 3) << 3));
                const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                if (i == 0) d_x_scale_out[t_out] = sc;
                reinterpret_cast<uint32_t*>(d_act_i8 + static_cast<size_t>(t_out) * 1024)[i] =
                    pack_i8x4(c0, c1, c2, c3, inv);
            };

            finish_frame(f0, acc0);
            if (cnt >= 2) finish_frame(f0 + 1, acc1);
        }
        return;
    }

    auto eval_glu_s = [&](int src_t, int d) -> float {
        const float xs = d_x_scale_in[src_t];
        const int32_t* row = d_pw1_i32 + static_cast<size_t>(src_t) * (2 * D);
        const float a = clamp_dev(static_cast<float>(row[d]) * xs * w_pw1_scale[d], pw1_out_min, pw1_out_max);
        const float b_v = clamp_dev(static_cast<float>(row[d + D]) * xs * w_pw1_scale[d + D], pw1_out_min, pw1_out_max);
        return a / (1.0f + expf(-b_v));
    };

    for (int t = t_start; t < t_end; ++t) {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            if (conv_dw_t_w) {
                for (int k = 0; k < K_dw; ++k) {
                    const int src_t = t - (K_dw - 1) + k;
                    if (src_t >= 0 && src_t < T) acc += eval_glu_s(src_t, d) * conv_dw_t_w[static_cast<size_t>(k) * D + d];
                }
            } else {
                acc = eval_glu_s(t, d);
            }
            ss += acc * acc;
        }
        const float inv_n = conv_norm_w ? rsqrtf(block_sum(ss, smem + ((slot++ & 3) << 3)) / static_cast<float>(D) + eps) : 1.0f;
        float lmax = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            if (conv_dw_t_w) {
                for (int k = 0; k < K_dw; ++k) {
                    const int src_t = t - (K_dw - 1) + k;
                    if (src_t >= 0 && src_t < T) acc += eval_glu_s(src_t, d) * conv_dw_t_w[static_cast<size_t>(k) * D + d];
                }
            } else {
                acc = eval_glu_s(t, d);
            }
            if (conv_norm_w) acc *= inv_n * conv_norm_w[d];
            lmax = fmaxf(lmax, fabsf(clamp_dev(silu_dev(acc), pw2_in_min, pw2_in_max)));
        }
        const float amax = block_max_abs(lmax, smem + ((slot++ & 3) << 3));
        const float sc  = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (threadIdx.x == 0) d_x_scale_out[t] = sc;
        for (int d4 = threadIdx.x; d4 < (D >> 2); d4 += blockDim.x) {
            float cv[4];
            for (int u = 0; u < 4; ++u) {
                const int d = (d4 << 2) + u;
                float acc = 0.0f;
                if (conv_dw_t_w) {
                    for (int k = 0; k < K_dw; ++k) {
                        const int src_t = t - (K_dw - 1) + k;
                        if (src_t >= 0 && src_t < T) acc += eval_glu_s(src_t, d) * conv_dw_t_w[static_cast<size_t>(k) * D + d];
                    }
                } else {
                    acc = eval_glu_s(t, d);
                }
                if (conv_norm_w) acc *= inv_n * conv_norm_w[d];
                cv[u] = clamp_dev(silu_dev(acc), pw2_in_min, pw2_in_max);
            }
            reinterpret_cast<uint32_t*>(d_act_i8 + static_cast<size_t>(t) * D)[d4] =
                pack_i8x4(cv[0], cv[1], cv[2], cv[3], inv);
        }
    }
}

__global__ void kernel_audio_bias_rmsnorm_to_f16(
    const float* __restrict__ d_mid_in,
    const float* __restrict__ bias,
    __half* __restrict__ d_mid_f16,
    int T, int mid_dim, float eps,
    float out_min, float out_max,
    float in_min, float in_max) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[8];

    const float* xr = d_mid_in + static_cast<size_t>(t) * mid_dim;
    __half* yr = d_mid_f16 + static_cast<size_t>(t) * mid_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < mid_dim; d += blockDim.x) {
        float v = clamp_dev(xr[d], out_min, out_max);
        if (bias) v += bias[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(mid_dim) + eps);
    for (int d = threadIdx.x; d < mid_dim; d += blockDim.x) {
        float v = clamp_dev(xr[d], out_min, out_max);
        if (bias) v += bias[d];
        yr[d] = __float2half(clamp_dev(v * inv, in_min, in_max));
    }
}

// ============================================================================
// Fallback Kernels (kept for low-VRAM fallback when !fast_gpu_ready_)
// ============================================================================

ImageData resize_rgb_bilinear(const ImageData& src, int dst_w, int dst_h) {
    ImageData dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    for (int y = 0; y < dst_h; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(src.height) / static_cast<float>(dst_h) - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src.height - 1);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float wy = std::clamp(sy - y0, 0.0f, 1.0f);

        for (int x = 0; x < dst_w; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(src.width) / static_cast<float>(dst_w) - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src.width - 1);
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float wx = std::clamp(sx - x0, 0.0f, 1.0f);

            for (int c = 0; c < 3; ++c) {
                const float v00 = src.rgb[(static_cast<size_t>(y0) * src.width + x0) * 3 + c];
                const float v01 = src.rgb[(static_cast<size_t>(y0) * src.width + x1) * 3 + c];
                const float v10 = src.rgb[(static_cast<size_t>(y1) * src.width + x0) * 3 + c];
                const float v11 = src.rgb[(static_cast<size_t>(y1) * src.width + x1) * 3 + c];
                const float top = v00 * (1.0f - wx) + v01 * wx;
                const float bot = v10 * (1.0f - wx) + v11 * wx;
                dst.rgb[(static_cast<size_t>(y) * dst_w + x) * 3 + c] = top * (1.0f - wy) + bot * wy;
            }
        }
    }
    return dst;
}

__global__ void kernel_patch_conv2d(
    const float* __restrict__ img,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int W, int P, int nx, int ny, int c_out) {
    const int patch = blockIdx.x;
    if (patch >= nx * ny) return;
    const int py = patch / nx;
    const int px = patch % nx;
    for (int oc = threadIdx.x; oc < c_out; oc += blockDim.x) {
        float acc = 0.0f;
        const float* w_oc = weight + static_cast<size_t>(oc) * 3 * P * P;
        for (int c = 0; c < 3; ++c) {
            const float* w_c = w_oc + static_cast<size_t>(c) * P * P;
            for (int ky = 0; ky < P; ++ky) {
                const int iy = py * P + ky;
                for (int kx = 0; kx < P; ++kx) {
                    const int ix = px * P + kx;
                    const float pix = img[(static_cast<size_t>(iy) * W + ix) * 3 + c] * 2.0f - 1.0f;
                    acc += pix * w_c[ky * P + kx];
                }
            }
        }
        out[static_cast<size_t>(patch) * c_out + oc] = acc;
    }
}

__global__ void kernel_add_2d_pos_embd(
    float* __restrict__ x,
    const float* __restrict__ tbl,
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    int n_patches, int D, int pos_size) {
    const int p = blockIdx.x;
    if (p >= n_patches) return;
    const float* ex = tbl + static_cast<size_t>(pos_x[p]) * D;
    const float* ey = tbl + static_cast<size_t>(pos_size + pos_y[p]) * D;
    float* row = x + static_cast<size_t>(p) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) row[d] += ex[d] + ey[d];
}

__global__ void kernel_vit_attn(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, int H, int D, float scale) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H || qi >= N) return;
    extern __shared__ float smem[];
    float* sq = smem;
    const float* q_ptr = Q + (static_cast<size_t>(qi) * H + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sq[d] = q_ptr[d];
    __syncthreads();

    float m = -1e30f, l = 0.0f, out_val = 0.0f;
    const int d = threadIdx.x;
    const bool valid_d = (d < D);
    __shared__ float s_dot[128];
    for (int ki = 0; ki < N; ++ki) {
        const float* k_ptr = K + (static_cast<size_t>(ki) * H + h) * D;
        const float* v_ptr = V + (static_cast<size_t>(ki) * H + h) * D;
        s_dot[threadIdx.x] = valid_d ? (sq[d] * k_ptr[d]) : 0.0f;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
            __syncthreads();
        }
        const float score = s_dot[0] * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (valid_d) out_val = out_val * alpha + p * v_ptr[d];
        __syncthreads();
    }
    if (valid_d) O[(static_cast<size_t>(qi) * H + h) * D + d] = (l > 0.0f) ? (out_val / l) : 0.0f;
}

__global__ void kernel_pool2d_avg(
    const float* __restrict__ in,
    float* __restrict__ out,
    int nx, int ny, int D, int k, float scale) {
    const int out_x = nx / k;
    const int out_y = ny / k;
    const int idx = blockIdx.x;
    if (idx >= out_x * out_y) return;
    const int oy = idx / out_x;
    const int ox = idx % out_x;
    const float inv_area = scale / static_cast<float>(k * k);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int dy = 0; dy < k; ++dy) {
            for (int dx = 0; dx < k; ++dx) {
                sum += in[(static_cast<size_t>(oy * k + dy) * nx + (ox * k + dx)) * D + d];
            }
        }
        out[static_cast<size_t>(idx) * D + d] = sum * inv_area;
    }
}

__global__ void kernel_conformer_attn(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ per_dim_scale,
    float* __restrict__ O,
    int T, int H, int D, float q_scale, float k_scale, float softcap, int window) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H || qi >= T) return;
    const int d = threadIdx.x;
    const bool valid_d = (d < D);
    __shared__ float sq[128];
    if (valid_d) {
        const float ps = per_dim_scale ? per_dim_scale[d] : 1.0f;
        sq[d] = Q[(static_cast<size_t>(qi) * H + h) * D + d] * q_scale * ps;
    }
    __syncthreads();
    const int k_start = max(0, qi - window);
    const int k_end = min(T, qi + window + 1);
    float m = -1e30f, l = 0.0f, out_v = 0.0f;
    __shared__ float s_dot[128];
    for (int ki = k_start; ki < k_end; ++ki) {
        const float* kp = K + (static_cast<size_t>(ki) * H + h) * D;
        const float* vp = V + (static_cast<size_t>(ki) * H + h) * D;
        s_dot[threadIdx.x] = valid_d ? (sq[d] * kp[d] * k_scale) : 0.0f;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
            __syncthreads();
        }
        float score = softcap * tanhf(s_dot[0] / softcap);
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (valid_d) out_v = out_v * alpha + p * vp[d];
        __syncthreads();
    }
    if (valid_d) O[(static_cast<size_t>(qi) * H + h) * D + d] = (l > 0.0f) ? (out_v / l) : 0.0f;
}

__global__ void kernel_glu_half(const float* __restrict__ in, float* __restrict__ out, int T, int D) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = in + static_cast<size_t>(t) * (2 * D);
    float* dst = out + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = row[d] / (1.0f + expf(-row[d + D]));
    }
}

__global__ void kernel_causal_dw_conv1d(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int T, int D, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        const float* wd = weight + static_cast<size_t>(d) * K;
        for (int k = 0; k < K; ++k) {
            const int src_t = t - (K - 1) + k;
            if (src_t >= 0 && src_t < T) acc += in[static_cast<size_t>(src_t) * D + d] * wd[k];
        }
        out[static_cast<size_t>(t) * D + d] = acc;
    }
}

__global__ void kernel_add_bias_row(float* x, const float* bias, int T, int D) {
    const int t = blockIdx.x;
    if (t >= T) return;
    float* row = x + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) row[d] += bias[d];
}

__global__ void kernel_audio_conv2d_s2_ln_relu(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    int T_in, int F_in, int C_in,
    int T_out, int F_out, int C_out,
    float eps) {
    const int pos = blockIdx.x;
    if (pos >= T_out * F_out) return;
    const int ot = pos / F_out;
    const int of = pos % F_out;
    __shared__ float vals[128];
    const int oc = threadIdx.x;
    float acc = 0.0f;
    if (oc < C_out) {
        for (int ic = 0; ic < C_in; ++ic) {
            const float* wk = w + (static_cast<size_t>(oc) * C_in + ic) * 9;
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                const int it = ot * 2 + kt - 1;
                if (it < 0 || it >= T_in) continue;
                #pragma unroll
                for (int kf = 0; kf < 3; ++kf) {
                    const int iff = of * 2 + kf - 1;
                    if (iff < 0 || iff >= F_in) continue;
                    acc += in[(static_cast<size_t>(it) * F_in + iff) * C_in + ic] * wk[kt * 3 + kf];
                }
            }
        }
        vals[oc] = acc;
    }
    __syncthreads();
    if (ln_w && oc < C_out) {
        float mean = 0.0f;
        for (int c = 0; c < C_out; ++c) mean += vals[c];
        mean /= static_cast<float>(C_out);
        float var = 0.0f;
        for (int c = 0; c < C_out; ++c) {
            const float d = vals[c] - mean;
            var += d * d;
        }
        const float inv = rsqrtf(var / static_cast<float>(C_out) + eps);
        out[(static_cast<size_t>(ot) * F_out + of) * C_out + oc] = fmaxf(0.0f, (vals[oc] - mean) * inv * ln_w[oc]);
    } else if (oc < C_out) {
        out[(static_cast<size_t>(ot) * F_out + of) * C_out + oc] = fmaxf(0.0f, vals[oc]);
    }
}

void build_hann_and_mel_tables(int n_mel_bins,
                               std::vector<float>& win_out,
                               std::vector<float>& mel_fb_out,
                               std::vector<int32_t>& bounds_out) {
    constexpr int WIN_LEN = 400;
    constexpr int N_FFT   = 512;
    constexpr int N_FREQ  = N_FFT / 2 + 1;

    win_out.resize(WIN_LEN);
    for (int i = 0; i < WIN_LEN; ++i) {
        win_out[static_cast<size_t>(i)] =
            0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(i) / static_cast<float>(WIN_LEN)));
    }

    auto hz_to_mel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    auto mel_to_hz = [](float m) { return 700.0f * (std::pow(10.0f, m / 2595.0f) - 1.0f); };

    const float mel_min = hz_to_mel(125.0f);
    const float mel_max = hz_to_mel(7500.0f);
    std::vector<float> hz_pts(static_cast<size_t>(n_mel_bins + 2));
    for (int m = 0; m < n_mel_bins + 2; ++m) {
        hz_pts[static_cast<size_t>(m)] =
            mel_to_hz(mel_min + (mel_max - mel_min) * static_cast<float>(m) / static_cast<float>(n_mel_bins + 1));
    }

    mel_fb_out.assign(static_cast<size_t>(n_mel_bins) * N_FREQ, 0.0f);
    bounds_out.resize(static_cast<size_t>(n_mel_bins) * 2);
    for (int m = 0; m < n_mel_bins; ++m) {
        const float f_l = hz_pts[static_cast<size_t>(m)];
        const float f_c = hz_pts[static_cast<size_t>(m + 1)];
        const float f_r = hz_pts[static_cast<size_t>(m + 2)];
        int k_first = N_FREQ;
        int k_last  = -1;
        for (int k = 0; k < N_FREQ; ++k) {
            const float f = static_cast<float>(k) * 16000.0f / static_cast<float>(N_FFT);
            float w = 0.0f;
            if (f >= f_l && f <= f_c && f_c > f_l) {
                w = (f - f_l) / (f_c - f_l);
            } else if (f > f_c && f <= f_r && f_r > f_c) {
                w = (f_r - f) / (f_r - f_c);
            }
            if (w > 0.0f) {
                mel_fb_out[static_cast<size_t>(m) * N_FREQ + k] = w;
                if (k < k_first) k_first = k;
                if (k > k_last)  k_last  = k;
            }
        }
        bounds_out[static_cast<size_t>(2 * m + 0)] = k_first;
        bounds_out[static_cast<size_t>(2 * m + 1)] = k_last;
    }
}

// ============================================================================
// Muse-Glimmer / Muse-Glimmer-1.5 Zero-VRAM Streaming Vision Kernels & Helpers
// ============================================================================

struct MuseGridSize {
    int width = 0;
    int height = 0;
};

// Replicates llama.cpp / transformers get_aspect_ratio_preserving_size
inline MuseGridSize muse_glimmer_grid_size(int img_w, int img_h, int patch_hw, int max_tokens) {
    double i_nph = static_cast<double>(img_h) / static_cast<double>(patch_hw);
    double i_npw = static_cast<double>(img_w) / static_cast<double>(patch_hw);
    const double ratio = (i_nph > 0.0) ? (i_npw / i_nph) : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = { static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph)) };
    const int ws[2] = { static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw)) };
    const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);
    int best_nph = -1;
    int best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) {
                continue;
            }
            const double d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int n_tokens = nph * npw;
            const int best_n_tokens = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
        best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
    }
    return { best_npw * patch_hw, best_nph * patch_hw };
}

// Pillow-compatible separable Lanczos-3 resize (a = 3, clamped to [0, 1], matching RESIZE_ALGO_LANCZOS)
inline std::vector<float> muse_resize_lanczos3_rgb(const float* src,
                                                   int src_w, int src_h,
                                                   int dst_w, int dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        const size_t n = static_cast<size_t>(dst_w) * dst_h * 3;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = std::clamp(src[i], 0.0f, 1.0f);
        }
        return out;
    }

    auto lanczos3 = [](double x) -> double {
        if (-3.0 <= x && x < 3.0) {
            auto sinc = [](double v) -> double {
                if (v == 0.0) return 1.0;
                constexpr double PI_D = 3.141592653589793238462643383279502884;
                const double pi_v = v * PI_D;
                return std::sin(pi_v) / pi_v;
            };
            return sinc(x) * sinc(x / 3.0);
        }
        return 0.0;
    };

    auto precompute_1d = [&](int in_size, int out_size,
                             std::vector<int>& bounds,
                             std::vector<float>& weights) -> int {
        const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
        const double filterscale = (scale < 1.0) ? 1.0 : scale;
        const double support = 3.0 * filterscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        const double inv_fs = 1.0 / filterscale;

        bounds.resize(static_cast<size_t>(out_size) * 2);
        weights.assign(static_cast<size_t>(out_size) * ksize, 0.0f);
        std::vector<double> tmp(static_cast<size_t>(ksize));

        for (int xx = 0; xx < out_size; ++xx) {
            const double center = (static_cast<double>(xx) + 0.5) * scale;
            int xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > in_size) xmax = in_size;
            const int xcnt = xmax - xmin;

            double ww = 0.0;
            for (int x = 0; x < xcnt; ++x) {
                const double w = lanczos3((static_cast<double>(x + xmin) - center + 0.5) * inv_fs);
                tmp[static_cast<size_t>(x)] = w;
                ww += w;
            }
            const double inv_ww = (ww != 0.0) ? (1.0 / ww) : 0.0;
            float* kw = weights.data() + static_cast<size_t>(xx) * ksize;
            for (int x = 0; x < xcnt; ++x) {
                kw[x] = static_cast<float>(tmp[static_cast<size_t>(x)] * inv_ww);
            }
            bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
            bounds[static_cast<size_t>(xx) * 2 + 1] = xcnt;
        }
        return ksize;
    };

    std::vector<float> tmp_h;
    const float* vert_in = src;
    if (dst_w != src_w) {
        std::vector<int> bounds_h;
        std::vector<float> weights_h;
        const int ksize_h = precompute_1d(src_w, dst_w, bounds_h, weights_h);
        tmp_h.resize(static_cast<size_t>(src_h) * dst_w * 3);
        for (int yy = 0; yy < src_h; ++yy) {
            const float* src_row = src + static_cast<size_t>(yy) * src_w * 3;
            float* dst_row = tmp_h.data() + static_cast<size_t>(yy) * dst_w * 3;
            for (int xx = 0; xx < dst_w; ++xx) {
                const int xmin = bounds_h[static_cast<size_t>(xx) * 2 + 0];
                const int xcnt = bounds_h[static_cast<size_t>(xx) * 2 + 1];
                const float* k = weights_h.data() + static_cast<size_t>(xx) * ksize_h;
                const float* p = src_row + static_cast<size_t>(xmin) * 3;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (int x = 0; x < xcnt; ++x) {
                    const float w = k[x];
                    s0 += p[0] * w;
                    s1 += p[1] * w;
                    s2 += p[2] * w;
                    p += 3;
                }
                dst_row[static_cast<size_t>(xx) * 3 + 0] = std::clamp(s0, 0.0f, 1.0f);
                dst_row[static_cast<size_t>(xx) * 3 + 1] = std::clamp(s1, 0.0f, 1.0f);
                dst_row[static_cast<size_t>(xx) * 3 + 2] = std::clamp(s2, 0.0f, 1.0f);
            }
        }
        vert_in = tmp_h.data();
    }

    if (dst_h == src_h) {
        if (!tmp_h.empty()) return tmp_h;
        const size_t n = static_cast<size_t>(dst_w) * dst_h * 3;
        return std::vector<float>(vert_in, vert_in + n);
    }

    std::vector<int> bounds_v;
    std::vector<float> weights_v;
    const int ksize_v = precompute_1d(src_h, dst_h, bounds_v, weights_v);
    const size_t row_elems = static_cast<size_t>(dst_w) * 3;
    std::vector<float> out(row_elems * dst_h);
    std::vector<float> acc(row_elems);

    for (int yy = 0; yy < dst_h; ++yy) {
        const int ymin = bounds_v[static_cast<size_t>(yy) * 2 + 0];
        const int ycnt = bounds_v[static_cast<size_t>(yy) * 2 + 1];
        const float* k = weights_v.data() + static_cast<size_t>(yy) * ksize_v;
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int y = 0; y < ycnt; ++y) {
            const float* src_row = vert_in + static_cast<size_t>(ymin + y) * row_elems;
            const float w = k[y];
            for (size_t i = 0; i < row_elems; ++i) {
                acc[i] += src_row[i] * w;
            }
        }
        float* dst_row = out.data() + static_cast<size_t>(yy) * row_elems;
        for (size_t i = 0; i < row_elems; ++i) {
            dst_row[i] = std::clamp(acc[i], 0.0f, 1.0f);
        }
    }
    return out;
}

inline float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f32_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f32_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f32_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(float));
    return out;
}

inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline void host_copy_tensor_as_f32(const uint8_t* src, DType dtype, float* dst, size_t n) {
    if (dtype == DType::F32) {
        std::memcpy(dst, src, n * sizeof(float));
    } else if (dtype == DType::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = host_f16_to_f32(p[i]);
    } else if (dtype == DType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = host_bf16_to_f32(p[i]);
    } else {
        throw std::runtime_error("Unsupported non-float tensor dtype for Muse-Glimmer F32 helper");
    }
}

inline int muse_read_env_max_tokens(int default_max_tokens) {
    char buf[64]{};
#ifdef _WIN32
    const DWORD n = GetEnvironmentVariableA("SONIC_VISION_MAX_TOKENS", buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0 || n >= sizeof(buf)) return default_max_tokens;
#else
    const char* env = std::getenv("SONIC_VISION_MAX_TOKENS");
    if (!env || !*env) return default_max_tokens;
    std::strncpy(buf, env, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
#endif
    char* endp = nullptr;
    const long v = std::strtol(buf, &endp, 10);
    if (endp == buf || v <= 0) return default_max_tokens;
    return static_cast<int>(std::clamp<long>(v, 1L, 4096L));
}

// Channel-outer patch im2col [n_tok, 3 * P * P] FP16 from normalized [target_h, target_w, 3] F32
__global__ void __launch_bounds__(256) kernel_muse_im2col_f16(
    const float* __restrict__ d_norm_rgb,
    __half* __restrict__ d_patch_f16,
    int target_w, int P, int grid_w, int n_tok) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tok) return;

    const int py = tok / grid_w;
    const int px = tok % grid_w;
    const int pp = P * P;
    const int k_patch = 3 * pp;
    __half* dst = d_patch_f16 + static_cast<size_t>(tok) * static_cast<size_t>(k_patch);

    for (int idx = threadIdx.x; idx < k_patch; idx += blockDim.x) {
        const int c  = idx / pp;
        const int r  = idx - c * pp;
        const int ky = r / P;
        const int kx = r - ky * P;
        const int y  = py * P + ky;
        const int x  = px * P + kx;
        const float pix = d_norm_rgb[(static_cast<size_t>(y) * target_w + x) * 3 + c];
        dst[idx] = __float2half(pix);
    }
}

// Optional patch bias + exact align_corners=false bilinear interpolated 2D position embeddings
__global__ void __launch_bounds__(256) kernel_muse_add_bilinear_pos(
    float* __restrict__ d_x,
    const float* __restrict__ d_patch_bias,
    const float* __restrict__ d_pos_tbl, // [S * S, D]
    int n_tok, int grid_w, int grid_h, int S, int D, int swap_pos_wh) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tok) return;

    float sy = 0.0f;
    float sx = 0.0f;
    if (!swap_pos_wh) {
        const int gy = tok / grid_w;
        const int gx = tok - gy * grid_w;
        sy = (static_cast<float>(gy) + 0.5f) * static_cast<float>(S) / static_cast<float>(grid_h) - 0.5f;
        sx = (static_cast<float>(gx) + 0.5f) * static_cast<float>(S) / static_cast<float>(grid_w) - 0.5f;
    } else {
        const int py = tok / grid_h;
        const int px = tok - py * grid_h;
        sy = (static_cast<float>(py) + 0.5f) * static_cast<float>(S) / static_cast<float>(grid_w) - 0.5f;
        sx = (static_cast<float>(px) + 0.5f) * static_cast<float>(S) / static_cast<float>(grid_h) - 0.5f;
    }

    const float s_max = static_cast<float>(S - 1);
    sy = clamp_dev(sy, 0.0f, s_max);
    sx = clamp_dev(sx, 0.0f, s_max);

    const int y0 = min(max(static_cast<int>(floorf(sy)), 0), S - 1);
    const int y1 = min(y0 + 1, S - 1);
    const float wy = sy - static_cast<float>(y0);
    const float wy0 = 1.0f - wy;

    const int x0 = min(max(static_cast<int>(floorf(sx)), 0), S - 1);
    const int x1 = min(x0 + 1, S - 1);
    const float wx = sx - static_cast<float>(x0);
    const float wx0 = 1.0f - wx;

    const float w00 = wy0 * wx0;
    const float w01 = wy0 * wx;
    const float w10 = wy * wx0;
    const float w11 = wy * wx;

    const float* p00 = d_pos_tbl + static_cast<size_t>(y0 * S + x0) * D;
    const float* p01 = d_pos_tbl + static_cast<size_t>(y0 * S + x1) * D;
    const float* p10 = d_pos_tbl + static_cast<size_t>(y1 * S + x0) * D;
    const float* p11 = d_pos_tbl + static_cast<size_t>(y1 * S + x1) * D;
    float* xr = d_x + static_cast<size_t>(tok) * D;

    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* xr4 = reinterpret_cast<float4*>(xr);
        const float4* f00 = reinterpret_cast<const float4*>(p00);
        const float4* f01 = reinterpret_cast<const float4*>(p01);
        const float4* f10 = reinterpret_cast<const float4*>(p10);
        const float4* f11 = reinterpret_cast<const float4*>(p11);
        const float4* pb4 = d_patch_bias ? reinterpret_cast<const float4*>(d_patch_bias) : nullptr;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = xr4[i];
            const float4 a = __ldg(f00 + i);
            const float4 b = __ldg(f01 + i);
            const float4 c = __ldg(f10 + i);
            const float4 d = __ldg(f11 + i);
            if (pb4) {
                const float4 pb = __ldg(pb4 + i);
                v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
            }
            v.x += w00 * a.x + w01 * b.x + w10 * c.x + w11 * d.x;
            v.y += w00 * a.y + w01 * b.y + w10 * c.y + w11 * d.y;
            v.z += w00 * a.z + w01 * b.z + w10 * c.z + w11 * d.z;
            v.w += w00 * a.w + w01 * b.w + w10 * c.w + w11 * d.w;
            xr4[i] = v;
        }
        return;
    }

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d] + (d_patch_bias ? __ldg(d_patch_bias + d) : 0.0f);
        v += w00 * __ldg(p00 + d) + w01 * __ldg(p01 + d) + w10 * __ldg(p10 + d) + w11 * __ldg(p11 + d);
        xr[d] = v;
    }
}

// Gather rows dst[i, :] = src[perm[i], :]
__global__ void __launch_bounds__(256) kernel_muse_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ perm,
    float* __restrict__ dst,
    int n_tok, int D) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_tok) return;
    const int src_row = perm[i];
    const float* sr = src + static_cast<size_t>(src_row) * D;
    float* dr = dst + static_cast<size_t>(i) * D;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        const float4* sr4 = reinterpret_cast<const float4*>(sr);
        float4* dr4 = reinterpret_cast<float4*>(dr);
        for (int k = threadIdx.x; k < D4; k += blockDim.x) {
            dr4[k] = __ldg(sr4 + k);
        }
        return;
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dr[d] = sr[d];
    }
}

// Unified Residual + Optional Bias Add + Exact 2-Pass Standard LayerNorm -> F32 and/or F16
// Supports d_out_f32 == d_x safely. If both d_out_f32 and d_out_f16 are null, only updates d_x in-place.
__global__ void __launch_bounds__(256) kernel_muse_res_bias_layernorm(
    float* __restrict__ d_x,
    const float* __restrict__ d_res_add,
    const float* __restrict__ d_res_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ d_out_f32,
    __half* __restrict__ d_out_f16,
    int n_tok, int D, float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tok) return;
    __shared__ float smem[16];

    float* xr = d_x + static_cast<size_t>(tok) * D;
    const float* ar = d_res_add ? (d_res_add + static_cast<size_t>(tok) * D) : nullptr;
    const bool do_ln = (d_out_f32 != nullptr) || (d_out_f16 != nullptr);

    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* xr4 = reinterpret_cast<float4*>(xr);
        const float4* ar4 = ar ? reinterpret_cast<const float4*>(ar) : nullptr;
        const float4* rb4 = d_res_bias ? reinterpret_cast<const float4*>(d_res_bias) : nullptr;

        float sum_x = 0.0f;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = xr4[i];
            if (ar4) {
                const float4 a = ar4[i];
                v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
                if (rb4) {
                    const float4 b = __ldg(rb4 + i);
                    v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
                }
                xr4[i] = v;
            }
            if (do_ln) sum_x += v.x + v.y + v.z + v.w;
        }
        if (!do_ln) return;

        const float inv_d = 1.0f / static_cast<float>(D);
        const float mean = block_sum(sum_x, smem) * inv_d;

        float sum_sq = 0.0f;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = xr4[i];
            const float d0 = v.x - mean;
            const float d1 = v.y - mean;
            const float d2 = v.z - mean;
            const float d3 = v.w - mean;
            sum_sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        const float inv_std = rsqrtf(block_sum(sum_sq, smem + 8) * inv_d + eps);

        const float4* lw4 = ln_w ? reinterpret_cast<const float4*>(ln_w) : nullptr;
        const float4* lb4 = ln_b ? reinterpret_cast<const float4*>(ln_b) : nullptr;
        float4* of4 = d_out_f32 ? reinterpret_cast<float4*>(d_out_f32 + static_cast<size_t>(tok) * D) : nullptr;
        uint2*  oh4 = d_out_f16 ? reinterpret_cast<uint2*>(d_out_f16 + static_cast<size_t>(tok) * D) : nullptr;

        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = xr4[i];
            const float4 w = lw4 ? __ldg(lw4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 b = lb4 ? __ldg(lb4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float y0 = (v.x - mean) * inv_std * w.x + b.x;
            const float y1 = (v.y - mean) * inv_std * w.y + b.y;
            const float y2 = (v.z - mean) * inv_std * w.z + b.z;
            const float y3 = (v.w - mean) * inv_std * w.w + b.w;
            if (of4) of4[i] = make_float4(y0, y1, y2, y3);
            if (oh4) oh4[i] = pack_f4_to_h4(y0, y1, y2, y3);
        }
        return;
    }

    float sum_x = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        if (ar) {
            v += ar[d] + (d_res_bias ? __ldg(d_res_bias + d) : 0.0f);
            xr[d] = v;
        }
        if (do_ln) sum_x += v;
    }
    if (!do_ln) return;

    const float inv_d = 1.0f / static_cast<float>(D);
    const float mean = block_sum(sum_x, smem) * inv_d;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = xr[d] - mean;
        sum_sq += diff * diff;
    }
    const float inv_std = rsqrtf(block_sum(sum_sq, smem + 8) * inv_d + eps);
    float* of = d_out_f32 ? (d_out_f32 + static_cast<size_t>(tok) * D) : nullptr;
    __half* oh = d_out_f16 ? (d_out_f16 + static_cast<size_t>(tok) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float w = ln_w ? __ldg(ln_w + d) : 1.0f;
        const float b = ln_b ? __ldg(ln_b + d) : 0.0f;
        const float y = (xr[d] - mean) * inv_std * w + b;
        if (of) of[d] = y;
        if (oh) oh[d] = __float2half(y);
    }
}

// Fused Bias Add + Exact 2D Pairwise RoPE (mode = 0, 1-indexed rpos_w/rpos_h) + [H, n_tok, hd] FP16 Transpose
// Dims [0..hd/2-1] use rpos_w; dims [hd/2..hd-1] use rpos_h; pairs are (2i, 2i+1).
template <bool APPLY_ROPE>
__global__ void __launch_bounds__(128) kernel_muse_bias_rope_transpose_f16(
    const float* __restrict__ src_f32,     // [n_tok, H * hd]
    const float* __restrict__ bias_f32,    // [H * hd] (nullable)
    const int32_t* __restrict__ d_rpos_w,  // [n_tok] (1-indexed)
    const int32_t* __restrict__ d_rpos_h,  // [n_tok] (1-indexed)
    __half* __restrict__ dst_bh_f16,       // [H, n_tok, hd]
    int n_tok, int H, int hd, float rope_theta) {
    const int tok = static_cast<int>(blockIdx.x);
    const int h   = static_cast<int>(blockIdx.y);
    if (tok >= n_tok || h >= H) return;

    const int D = H * hd;
    const int half = hd >> 1;
    const int qtr  = hd >> 2;
    const int col_base = h * hd;
    const float* sr = src_f32 + static_cast<size_t>(tok) * D + col_base;
    __half* dr = dst_bh_f16 + (static_cast<size_t>(h) * n_tok + tok) * hd;

    const float pos_w = APPLY_ROPE ? static_cast<float>(__ldg(d_rpos_w + tok)) : 0.0f;
    const float pos_h = APPLY_ROPE ? static_cast<float>(__ldg(d_rpos_h + tok)) : 0.0f;
    const float inv_half = -2.0f / static_cast<float>(half);

    for (int p = threadIdx.x; p < half; p += blockDim.x) {
        const int d0 = p << 1;
        const int d1 = d0 + 1;
        float x0 = sr[d0] + (bias_f32 ? __ldg(bias_f32 + col_base + d0) : 0.0f);
        float x1 = sr[d1] + (bias_f32 ? __ldg(bias_f32 + col_base + d1) : 0.0f);
        if constexpr (APPLY_ROPE) {
            const bool is_h = (p >= qtr);
            const int pair_i = is_h ? (p - qtr) : p;
            const float pos = is_h ? pos_h : pos_w;
            const float freq = powf(rope_theta, inv_half * static_cast<float>(pair_i));
            float s, c;
            __sincosf(pos * freq, &s, &c);
            const float r0 = x0 * c - x1 * s;
            const float r1 = x0 * s + x1 * c;
            x0 = r0;
            x1 = r1;
        }
        dr[d0] = __float2half(x0);
        dr[d1] = __float2half(x1);
    }
}

// Zero-Spill Tiled Smem FlashAttention for Muse-Glimmer (Exact Contiguous Span [span_start, span_end))
// Handles both Global Attention [0, n_tok) and Block-Diagonal Sparse Windows [off, off + s) with 0 mask VRAM!
// Directly outputs transposed [n_tok, H * hd] FP16 ready for attn_out Tensor Core GEMM!
template <int HD_MAX>
__global__ void __launch_bounds__(128) kernel_muse_flash_attn_span_f16(
    const __half* __restrict__ d_q,    // [H, n_tok, hd]
    const __half* __restrict__ d_k,    // [H, n_tok, hd]
    const __half* __restrict__ d_v,    // [H, n_tok, hd]
    __half* __restrict__ d_out_f16,    // [n_tok, H * hd]
    int n_tok, int H, int hd,
    int span_start, int span_end,
    float scale) {
    static_assert(HD_MAX % 32 == 0, "HD_MAX must be a multiple of 32");
    constexpr int D_PER_LANE = HD_MAX / 32;
    constexpr int BK = 32;

    const int wid  = threadIdx.x >> 5; // 0..3 (4 query rows per CTA)
    const int lane = threadIdx.x & 31;
    const int h    = static_cast<int>(blockIdx.y);
    if (h >= H) return;

    const int q_idx = span_start + static_cast<int>(blockIdx.x) * 4 + wid;
    const bool valid_q = (q_idx < span_end);

    __shared__ __half s_k[BK][HD_MAX];
    __shared__ __half s_v[BK][HD_MAX];
    __shared__ float  s_scores[4][BK];

    float q_reg[D_PER_LANE];
    float o_reg[D_PER_LANE];
    #pragma unroll
    for (int r = 0; r < D_PER_LANE; ++r) {
        const int d = r * 32 + lane;
        if (valid_q && (HD_MAX == 96 || d < hd)) {
            q_reg[r] = __half2float(d_q[(static_cast<size_t>(h) * n_tok + q_idx) * hd + d]) * scale;
        } else {
            q_reg[r] = 0.0f;
        }
        o_reg[r] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    const __half* k_head = d_k + static_cast<size_t>(h) * n_tok * hd;
    const __half* v_head = d_v + static_cast<size_t>(h) * n_tok * hd;

    for (int k_base = span_start; k_base < span_end; k_base += BK) {
        const int bk_valid = min(BK, span_end - k_base);

        if constexpr (HD_MAX == 96) {
            for (int j = wid; j < bk_valid; j += 4) {
                const uint32_t* kr = reinterpret_cast<const uint32_t*>(k_head + static_cast<size_t>(k_base + j) * 96);
                const uint32_t* vr = reinterpret_cast<const uint32_t*>(v_head + static_cast<size_t>(k_base + j) * 96);
                uint32_t* sk = reinterpret_cast<uint32_t*>(s_k[j]);
                uint32_t* sv = reinterpret_cast<uint32_t*>(s_v[j]);
                sk[lane] = kr[lane];
                sv[lane] = vr[lane];
                if (lane < 16) {
                    sk[32 + lane] = kr[32 + lane];
                    sv[32 + lane] = vr[32 + lane];
                }
            }
        } else {
            for (int j = wid; j < bk_valid; j += 4) {
                const __half* kr = k_head + static_cast<size_t>(k_base + j) * hd;
                const __half* vr = v_head + static_cast<size_t>(k_base + j) * hd;
                #pragma unroll
                for (int r = 0; r < D_PER_LANE; ++r) {
                    const int d = r * 32 + lane;
                    if (d < hd) {
                        s_k[j][d] = kr[d];
                        s_v[j][d] = vr[d];
                    }
                }
            }
        }
        __syncthreads();

        if (valid_q) {
            for (int j = 0; j < bk_valid; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < D_PER_LANE; ++r) {
                    const int d = r * 32 + lane;
                    if (HD_MAX == 96 || d < hd) {
                        dot = fmaf(q_reg[r], __half2float(s_k[j][d]), dot);
                    }
                }
                dot = warp_sum(dot);
                if (lane == 0) s_scores[wid][j] = dot;
            }
            __syncwarp();

            const float sc = (lane < bk_valid) ? s_scores[wid][lane] : -1e30f;
            const float m_tile = warp_max(sc);
            const float m_new = fmaxf(m_i, m_tile);
            const float p_lane = (lane < bk_valid) ? expf(sc - m_new) : 0.0f;
            const float l_tile = warp_sum(p_lane);
            s_scores[wid][lane] = p_lane;
            __syncwarp();

            const float alpha = expf(m_i - m_new);
            #pragma unroll
            for (int r = 0; r < D_PER_LANE; ++r) {
                o_reg[r] *= alpha;
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;

            for (int j = 0; j < bk_valid; ++j) {
                const float pj = s_scores[wid][j];
                #pragma unroll
                for (int r = 0; r < D_PER_LANE; ++r) {
                    const int d = r * 32 + lane;
                    if (HD_MAX == 96 || d < hd) {
                        o_reg[r] = fmaf(pj, __half2float(s_v[j][d]), o_reg[r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
        __half* dst = d_out_f16 + static_cast<size_t>(q_idx) * (H * hd) + h * hd;
        #pragma unroll
        for (int r = 0; r < D_PER_LANE; ++r) {
            const int d = r * 32 + lane;
            if (HD_MAX == 96 || d < hd) {
                dst[d] = __float2half(o_reg[r] * inv_l);
            }
        }
    }
}

// Exact erff GELU helper for inline-PTX TC GEMM epilogues
__device__ __forceinline__ float muse_gelu_erf_dev(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ void muse_cp_async16_cg(void* smem_dst, const void* gmem_src) {
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 : : "r"(s_addr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void muse_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" : : : "memory");
}

__device__ __forceinline__ void muse_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" : : : "memory");
}

// Direct inline-PTX sm_89 FP16 Tensor Core GEMM reading raw Q8_0 blocks on the fly!
// Computes C[0..M-1, col_off .. col_off + N_slice - 1] (+)= A_f16[M, K] * dequant(W_q8_0[N_slice, K])^T
// - BM = 128 (8 warps = 256 threads, 4x2 warp grid, 32x32/warp -> 24 warps/SM, 2x weight reuse, 8 int8s/thread!)
// - BM = 64  (4 warps = 128 threads, 2x2 warp grid, 32x32/warp for small M <= 64)
// - cp.async.cg 16B for sA overlapped with on-the-fly Q8_0 dequant + next-tile Q8_0 register prefetch overlapped with MMA!
// - ZERO cuBLAS, ZERO global FP16 weight dequant buffer (0 bytes d_w_f16!), 0 register spills!
template <int BM, bool OUT_F16, bool APPLY_GELU, bool ACCUM_C = false>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, 3) kernel_muse_q8_0_gemm_tc_sm89(
    const __half* __restrict__ A,        // [M, K] row-major FP16
    const uint8_t* __restrict__ W_q8_0,  // [N_slice, (K/32) * 34] raw GGML Q8_0
    const float* __restrict__ d_bias,    // [N_slice] (nullable)
    void* __restrict__ C_out,            // [M, ldc] FP32 (OUT_F16=false) or FP16 (OUT_F16=true)
    int M, int N_slice, int K,
    int col_off, int ldc) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int LD_S = 40; // 32 + 8 halfs = 80B (16B-aligned, low bank conflicts)
    constexpr int N_THREADS = (BM == 128) ? 256 : 128;

    const int cta_n = static_cast<int>(blockIdx.x) * BN;
    const int cta_m = static_cast<int>(blockIdx.y) * BM;
    if (cta_m >= M || cta_n >= N_slice) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 (BM=128) or 0..1 (BM=64)
    const int warp_n = wid & 1;  // 0..1
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    __shared__ __align__(16) __half sA[BM][LD_S];
    __shared__ __align__(16) __half sB[BN][LD_S];

    float acc[2][4][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    const int n_k_blocks = K >> 5;
    if (n_k_blocks <= 0) return;

    // B-load thread assignment: 4 threads/row (8 int8s/thread) @ BM=128; 2 threads/row (16 int8s/thread) @ BM=64
    constexpr int B_ELEMS_PER_T = (BM == 128) ? 8 : 16;
    constexpr int B_U16_PER_T   = B_ELEMS_PER_T / 2;
    const int row_b = (BM == 128) ? (tid >> 2) : (tid >> 1);
    const int sub_b = (BM == 128) ? (tid & 3)  : (tid & 1);
    const int n_g   = cta_n + row_b;
    const size_t w_row_stride = static_cast<size_t>(n_k_blocks) * 34u;
    const uint8_t* w_row_base = (n_g < N_slice) ? (W_q8_0 + static_cast<size_t>(n_g) * w_row_stride) : nullptr;

    auto issue_sA_async = [&](int kb_idx) {
        const int k_base = kb_idx * BK;
        // BM * 4 uint4s = 512 (BM=128) or 256 (BM=64) -> exactly 2 cp.async16 per thread!
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * N_THREADS + tid;
            const int r   = idx >> 2;
            const int c4  = idx & 3;
            const int mg  = cta_m + r;
            __half* dst   = &sA[r][c4 * 8];
            if (mg < M) {
                muse_cp_async16_cg(dst, A + static_cast<size_t>(mg) * K + k_base + c4 * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        muse_cp_async_commit();
    };

    auto fetch_q8 = [&](int kb_idx, uint16_t& d_bits, uint16_t q16_out[B_U16_PER_T]) {
        if (w_row_base) {
            const uint8_t* blk = w_row_base + static_cast<size_t>(kb_idx) * 34u;
            d_bits = __ldg(reinterpret_cast<const uint16_t*>(blk));
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(blk + 2 + sub_b * B_ELEMS_PER_T);
            #pragma unroll
            for (int j = 0; j < B_U16_PER_T; ++j) {
                q16_out[j] = __ldg(qp + j);
            }
        } else {
            d_bits = 0u;
            #pragma unroll
            for (int j = 0; j < B_U16_PER_T; ++j) q16_out[j] = 0u;
        }
    };

    // Prologue: prefetch kb=0 Q8_0 weights & kick off kb=0 cp.async sA load
    uint16_t cur_d = 0u;
    uint16_t cur_q[B_U16_PER_T];
    issue_sA_async(0);
    fetch_q8(0, cur_d, cur_q);

    for (int kb = 0; kb < n_k_blocks; ++kb) {
        // 1) Dequantize prefetched Q8_0 -> sB (overlapped with sA cp.async in flight!)
        uint32_t* sb_dst = reinterpret_cast<uint32_t*>(&sB[row_b][sub_b * B_ELEMS_PER_T]);
        if (w_row_base) {
            __half dh;
            std::memcpy(&dh, &cur_d, 2);
            const float d_scale = __half2float(dh);
            #pragma unroll
            for (int j = 0; j < B_U16_PER_T; ++j) {
                const uint16_t pair = cur_q[j];
                const int8_t q0 = static_cast<int8_t>(pair & 0xFFu);
                const int8_t q1 = static_cast<int8_t>(pair >> 8);
                const __half2 h2 = __floats2half2_rn(d_scale * static_cast<float>(q0),
                                                     d_scale * static_cast<float>(q1));
                uint32_t u;
                std::memcpy(&u, &h2, 4);
                sb_dst[j] = u;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < B_U16_PER_T; ++j) sb_dst[j] = 0u;
        }

        muse_cp_async_wait0();
        __syncthreads();

        // 2) Prefetch NEXT tile's Q8_0 bytes into registers so DRAM fetch overlaps with 16 MMAs!
        uint16_t nxt_d = 0u;
        uint16_t nxt_q[B_U16_PER_T];
        if (kb + 1 < n_k_blocks) {
            fetch_q8(kb + 1, nxt_d, nxt_q);
        }

        // 3) 2 x 4 x 2 = 16 mma.sync.m16n8k16 per warp per BK=32 tile
        const int wm_base = warp_m * 32;
        const int wn_base = warp_n * 32;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t af[2][4];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = wm_base + wm * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t* sa0 = reinterpret_cast<const uint32_t*>(&sA[r0][ks]);
                const uint32_t* sa1 = reinterpret_cast<const uint32_t*>(&sA[r1][ks]);
                af[wm][0] = sa0[t];
                af[wm][1] = sa1[t];
                af[wm][2] = sa0[t + 4];
                af[wm][3] = sa1[t + 4];
            }
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int nb = wn_base + wn * 8 + g;
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(&sB[nb][ks]);
                const uint32_t b0 = sb[t];
                const uint32_t b1 = sb[t + 4];
                #pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(acc[wm][wn][0]), "=f"(acc[wm][wn][1]),
                          "=f"(acc[wm][wn][2]), "=f"(acc[wm][wn][3])
                        : "r"(af[wm][0]), "r"(af[wm][1]), "r"(af[wm][2]), "r"(af[wm][3]),
                          "r"(b0), "r"(b1),
                          "f"(acc[wm][wn][0]), "f"(acc[wm][wn][1]),
                          "f"(acc[wm][wn][2]), "f"(acc[wm][wn][3]));
                }
            }
        }

        __syncthreads();
        if (kb + 1 < n_k_blocks) {
            issue_sA_async(kb + 1);
            cur_d = nxt_d;
            #pragma unroll
            for (int j = 0; j < B_U16_PER_T; ++j) cur_q[j] = nxt_q[j];
        }
    }

    // 4) Epilogue: optional bias + optional erff GELU + optional ACCUM_C -> coalesced FP32 or FP16 store
    const bool aligned_pair = (((col_off & 1) == 0) && ((ldc & 1) == 0));
    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int c0 = cta_n + warp_n * 32 + wn * 8 + t * 2;
        const int c1 = c0 + 1;
        const bool v0 = (c0 < N_slice);
        const bool v1 = (c1 < N_slice);
        const float b0 = (d_bias && v0) ? __ldg(d_bias + c0) : 0.0f;
        const float b1 = (d_bias && v1) ? __ldg(d_bias + c1) : 0.0f;

        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = cta_m + warp_m * 32 + wm * 16 + g;
            const int r1 = r0 + 8;

            if (r0 < M) {
                float x0 = acc[wm][wn][0] + b0;
                float x1 = acc[wm][wn][1] + b1;
                if constexpr (APPLY_GELU) {
                    x0 = muse_gelu_erf_dev(x0);
                    x1 = muse_gelu_erf_dev(x1);
                }
                const size_t idx0 = static_cast<size_t>(r0) * ldc + col_off + c0;
                if constexpr (OUT_F16) {
                    __half* dst = static_cast<__half*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        const __half2 h2 = __floats2half2_rn(x0, x1);
                        uint32_t u;
                        std::memcpy(&u, &h2, 4);
                        *reinterpret_cast<uint32_t*>(dst + idx0) = u;
                    } else {
                        if (v0) dst[idx0] = __float2half(x0);
                        if (v1) dst[idx0 + 1] = __float2half(x1);
                    }
                } else {
                    float* dst = static_cast<float*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        if constexpr (ACCUM_C) {
                            const float2 prev = *reinterpret_cast<const float2*>(dst + idx0);
                            *reinterpret_cast<float2*>(dst + idx0) = make_float2(prev.x + x0, prev.y + x1);
                        } else {
                            *reinterpret_cast<float2*>(dst + idx0) = make_float2(x0, x1);
                        }
                    } else {
                        if (v0) dst[idx0] = ACCUM_C ? (dst[idx0] + x0) : x0;
                        if (v1) dst[idx0 + 1] = ACCUM_C ? (dst[idx0 + 1] + x1) : x1;
                    }
                }
            }

            if (r1 < M) {
                float x2 = acc[wm][wn][2] + b0;
                float x3 = acc[wm][wn][3] + b1;
                if constexpr (APPLY_GELU) {
                    x2 = muse_gelu_erf_dev(x2);
                    x3 = muse_gelu_erf_dev(x3);
                }
                const size_t idx2 = static_cast<size_t>(r1) * ldc + col_off + c0;
                if constexpr (OUT_F16) {
                    __half* dst = static_cast<__half*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        const __half2 h2 = __floats2half2_rn(x2, x3);
                        uint32_t u;
                        std::memcpy(&u, &h2, 4);
                        *reinterpret_cast<uint32_t*>(dst + idx2) = u;
                    } else {
                        if (v0) dst[idx2] = __float2half(x2);
                        if (v1) dst[idx2 + 1] = __float2half(x3);
                    }
                } else {
                    float* dst = static_cast<float*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        if constexpr (ACCUM_C) {
                            const float2 prev = *reinterpret_cast<const float2*>(dst + idx2);
                            *reinterpret_cast<float2*>(dst + idx2) = make_float2(prev.x + x2, prev.y + x3);
                        } else {
                            *reinterpret_cast<float2*>(dst + idx2) = make_float2(x2, x3);
                        }
                    } else {
                        if (v0) dst[idx2] = ACCUM_C ? (dst[idx2] + x2) : x2;
                        if (v1) dst[idx2 + 1] = ACCUM_C ? (dst[idx2 + 1] + x3) : x3;
                    }
                }
            }
        }
    }
}

// Direct inline-PTX sm_89 FP16 Tensor Core GEMM for FP16 weights (v.patch_embd K=588 & non-Q8_0 fallback)
// Handles arbitrary K (zero-pads tail K-tile cleanly!) and optional ACCUM_C with 0 cuBLAS and 0 spills!
template <bool OUT_F16, bool APPLY_GELU, bool ACCUM_C = false>
__global__ void __launch_bounds__(128, 3) kernel_muse_f16_gemm_tc_sm89(
    const __half* __restrict__ A,        // [M, K] row-major FP16
    const __half* __restrict__ B,        // [N_slice, K] row-major FP16
    const float* __restrict__ d_bias,    // [N_slice] (nullable)
    void* __restrict__ C_out,            // [M, ldc] FP32 or FP16
    int M, int N_slice, int K,
    int col_off, int ldc) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int LD_S = 40;

    const int cta_n = static_cast<int>(blockIdx.x) * BN;
    const int cta_m = static_cast<int>(blockIdx.y) * BM;
    if (cta_m >= M || cta_n >= N_slice) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __half sA[BM][LD_S];
    __shared__ __half sB[BN][LD_S];

    float acc[2][4][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            acc[wm][wn][0] = 0.0f;
            acc[wm][wn][1] = 0.0f;
            acc[wm][wn][2] = 0.0f;
            acc[wm][wn][3] = 0.0f;
        }
    }

    const int row_ld  = threadIdx.x >> 1;
    const int half_ld = threadIdx.x & 1;
    const int m_g = cta_m + row_ld;
    const int n_g = cta_n + row_ld;
    const __half* a_row_base = (m_g < M) ? (A + static_cast<size_t>(m_g) * K) : nullptr;
    const __half* b_row_base = (n_g < N_slice) ? (B + static_cast<size_t>(n_g) * K) : nullptr;
    const bool k_vec_ok = ((K & 7) == 0);

    for (int k_base = 0; k_base < K; k_base += BK) {
        const int k_col = k_base + half_ld * 16;
        const bool full_16 = (k_col + 16 <= K);

        if (a_row_base && k_vec_ok && full_16) {
            const uint4* src = reinterpret_cast<const uint4*>(a_row_base + k_col);
            uint4* dst = reinterpret_cast<uint4*>(&sA[row_ld][half_ld * 16]);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
            __half* dst = &sA[row_ld][half_ld * 16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int kk = k_col + j;
                dst[j] = (a_row_base && kk < K) ? a_row_base[kk] : __float2half(0.0f);
            }
        }

        if (b_row_base && k_vec_ok && full_16) {
            const uint4* src = reinterpret_cast<const uint4*>(b_row_base + k_col);
            uint4* dst = reinterpret_cast<uint4*>(&sB[row_ld][half_ld * 16]);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
            __half* dst = &sB[row_ld][half_ld * 16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int kk = k_col + j;
                dst[j] = (b_row_base && kk < K) ? b_row_base[kk] : __float2half(0.0f);
            }
        }

        __syncthreads();

        const int wm_base = warp_m * 32;
        const int wn_base = warp_n * 32;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t af[2][4];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = wm_base + wm * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t* sa0 = reinterpret_cast<const uint32_t*>(&sA[r0][ks]);
                const uint32_t* sa1 = reinterpret_cast<const uint32_t*>(&sA[r1][ks]);
                af[wm][0] = sa0[t];
                af[wm][1] = sa1[t];
                af[wm][2] = sa0[t + 4];
                af[wm][3] = sa1[t + 4];
            }
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int nb = wn_base + wn * 8 + g;
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(&sB[nb][ks]);
                const uint32_t b0 = sb[t];
                const uint32_t b1 = sb[t + 4];
                #pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(acc[wm][wn][0]), "=f"(acc[wm][wn][1]),
                          "=f"(acc[wm][wn][2]), "=f"(acc[wm][wn][3])
                        : "r"(af[wm][0]), "r"(af[wm][1]), "r"(af[wm][2]), "r"(af[wm][3]),
                          "r"(b0), "r"(b1),
                          "f"(acc[wm][wn][0]), "f"(acc[wm][wn][1]),
                          "f"(acc[wm][wn][2]), "f"(acc[wm][wn][3]));
                }
            }
        }
        __syncthreads();
    }

    const bool aligned_pair = (((col_off & 1) == 0) && ((ldc & 1) == 0));
    #pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int c0 = cta_n + warp_n * 32 + wn * 8 + t * 2;
        const int c1 = c0 + 1;
        const bool v0 = (c0 < N_slice);
        const bool v1 = (c1 < N_slice);
        const float b0 = (d_bias && v0) ? __ldg(d_bias + c0) : 0.0f;
        const float b1 = (d_bias && v1) ? __ldg(d_bias + c1) : 0.0f;

        #pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = cta_m + warp_m * 32 + wm * 16 + g;
            const int r1 = r0 + 8;

            if (r0 < M) {
                float x0 = acc[wm][wn][0] + b0;
                float x1 = acc[wm][wn][1] + b1;
                if constexpr (APPLY_GELU) {
                    x0 = muse_gelu_erf_dev(x0);
                    x1 = muse_gelu_erf_dev(x1);
                }
                const size_t idx0 = static_cast<size_t>(r0) * ldc + col_off + c0;
                if constexpr (OUT_F16) {
                    __half* dst = static_cast<__half*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        const __half2 h2 = __floats2half2_rn(x0, x1);
                        uint32_t u;
                        std::memcpy(&u, &h2, 4);
                        *reinterpret_cast<uint32_t*>(dst + idx0) = u;
                    } else {
                        if (v0) dst[idx0] = __float2half(x0);
                        if (v1) dst[idx0 + 1] = __float2half(x1);
                    }
                } else {
                    float* dst = static_cast<float*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        if constexpr (ACCUM_C) {
                            const float2 prev = *reinterpret_cast<const float2*>(dst + idx0);
                            *reinterpret_cast<float2*>(dst + idx0) = make_float2(prev.x + x0, prev.y + x1);
                        } else {
                            *reinterpret_cast<float2*>(dst + idx0) = make_float2(x0, x1);
                        }
                    } else {
                        if (v0) dst[idx0] = ACCUM_C ? (dst[idx0] + x0) : x0;
                        if (v1) dst[idx0 + 1] = ACCUM_C ? (dst[idx0 + 1] + x1) : x1;
                    }
                }
            }

            if (r1 < M) {
                float x2 = acc[wm][wn][2] + b0;
                float x3 = acc[wm][wn][3] + b1;
                if constexpr (APPLY_GELU) {
                    x2 = muse_gelu_erf_dev(x2);
                    x3 = muse_gelu_erf_dev(x3);
                }
                const size_t idx2 = static_cast<size_t>(r1) * ldc + col_off + c0;
                if constexpr (OUT_F16) {
                    __half* dst = static_cast<__half*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        const __half2 h2 = __floats2half2_rn(x2, x3);
                        uint32_t u;
                        std::memcpy(&u, &h2, 4);
                        *reinterpret_cast<uint32_t*>(dst + idx2) = u;
                    } else {
                        if (v0) dst[idx2] = __float2half(x2);
                        if (v1) dst[idx2 + 1] = __float2half(x3);
                    }
                } else {
                    float* dst = static_cast<float*>(C_out);
                    if (v0 && v1 && aligned_pair) {
                        if constexpr (ACCUM_C) {
                            const float2 prev = *reinterpret_cast<const float2*>(dst + idx2);
                            *reinterpret_cast<float2*>(dst + idx2) = make_float2(prev.x + x2, prev.y + x3);
                        } else {
                            *reinterpret_cast<float2*>(dst + idx2) = make_float2(x2, x3);
                        }
                    } else {
                        if (v0) dst[idx2] = ACCUM_C ? (dst[idx2] + x2) : x2;
                        if (v1) dst[idx2 + 1] = ACCUM_C ? (dst[idx2 + 1] + x3) : x3;
                    }
                }
            }
        }
    }
}

// Exact Channel-Outer Pixel-Shuffle -> FP16:
// Row-major [n_out, D * ds2]: out[o, c * ds2 + s] = x_raster[ds_perm[o * ds2 + s], c]
__global__ void __launch_bounds__(256) kernel_muse_pixel_shuffle_f16(
    const float* __restrict__ d_x_raster, // [n_tok, D]
    const int32_t* __restrict__ d_ds_perm, // [n_out * ds2]
    __half* __restrict__ d_out_f16,       // [n_out, D * ds2]
    int n_out, int D, int ds2) {
    const int o = static_cast<int>(blockIdx.x);
    if (o >= n_out) return;

    __half* dst = d_out_f16 + static_cast<size_t>(o) * static_cast<size_t>(D * ds2);
    const int32_t* perm_o = d_ds_perm + static_cast<size_t>(o) * static_cast<size_t>(ds2);

    if (ds2 == 4) {
        const float* r0 = d_x_raster + static_cast<size_t>(perm_o[0]) * D;
        const float* r1 = d_x_raster + static_cast<size_t>(perm_o[1]) * D;
        const float* r2 = d_x_raster + static_cast<size_t>(perm_o[2]) * D;
        const float* r3 = d_x_raster + static_cast<size_t>(perm_o[3]) * D;
        uint2* dst4 = reinterpret_cast<uint2*>(dst);
        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            dst4[c] = pack_f4_to_h4(__ldg(r0 + c), __ldg(r1 + c), __ldg(r2 + c), __ldg(r3 + c));
        }
        return;
    }

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        for (int s = 0; s < ds2; ++s) {
            const int src_tok = perm_o[s];
            dst[static_cast<size_t>(c) * ds2 + s] =
                __float2half(d_x_raster[static_cast<size_t>(src_tok) * D + c]);
        }
    }
}

} // namespace

// ============================================================================
// Image & Audio File Loaders
// ============================================================================

static bool decode_base64_bytes(const std::string& b64, std::vector<uint8_t>& out) {
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };
    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : b64) {
        if (c == '=' || c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
        const int v = val(c);
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

static Status decode_image_bytes(const uint8_t* data, size_t size, const std::string& label, ImageData& out) {
    if (!data || size < 2) return Status::Error(2, "Empty image data: " + label);

    if (data[0] == 'P' && data[1] == '6') {
        size_t pos = 2;
        auto skip_ws_comments = [&]() {
            while (pos < size) {
                if (data[pos] == '#') {
                    while (pos < size && data[pos] != '\n') ++pos;
                } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
                    ++pos;
                } else {
                    break;
                }
            }
        };
        auto read_int = [&](int& v) -> bool {
            skip_ws_comments();
            if (pos >= size || data[pos] < '0' || data[pos] > '9') return false;
            int val = 0;
            while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
                val = val * 10 + (data[pos] - '0');
                ++pos;
            }
            v = val;
            return true;
        };
        int w = 0, h = 0, maxv = 255;
        if (!read_int(w) || !read_int(h) || !read_int(maxv) || pos >= size) {
            return Status::Error(2, "Invalid PPM header");
        }
        ++pos; // single whitespace separator after maxv
        const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
        if (w <= 0 || h <= 0 || pos + need > size) return Status::Error(2, "Invalid PPM dimensions or truncated payload");
        out.width = w;
        out.height = h;
        out.rgb.resize(need);
        const float inv = 1.0f / static_cast<float>(std::max(1, maxv));
        for (size_t i = 0; i < need; ++i) out.rgb[i] = static_cast<float>(data[pos + i]) * inv;
        return Status::Ok();
    }

    if (data[0] == 'B' && data[1] == 'M' && size >= 54) {
        uint32_t data_off = 0;
        int32_t w = 0, h = 0;
        uint16_t bpp = 0;
        std::memcpy(&data_off, data + 10, 4);
        std::memcpy(&w, data + 18, 4);
        std::memcpy(&h, data + 22, 4);
        std::memcpy(&bpp, data + 28, 2);
        const bool top_down = (h < 0);
        h = std::abs(h);
        if (w <= 0 || h <= 0 || (bpp != 24 && bpp != 32)) {
            return Status::Error(3, "Unsupported BMP format");
        }
        const int ch = bpp / 8;
        const size_t row_stride = ((static_cast<size_t>(w) * ch) + 3) & ~size_t(3);
        if (static_cast<size_t>(data_off) + static_cast<size_t>(h) * row_stride > size) {
            return Status::Error(3, "Truncated BMP payload");
        }
        out.width = w;
        out.height = h;
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = data + data_off + static_cast<size_t>(y) * row_stride;
            const int dst_y = top_down ? y : (h - 1 - y);
            for (int x = 0; x < w; ++x) {
                const size_t o = (static_cast<size_t>(dst_y) * w + x) * 3;
                out.rgb[o + 0] = row[x * ch + 2] / 255.0f;
                out.rgb[o + 1] = row[x * ch + 1] / 255.0f;
                out.rgb[o + 2] = row[x * ch + 0] / 255.0f;
            }
        }
        return Status::Ok();
    }

#ifdef _WIN32
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IWICImagingFactory* factory = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        return Status::Error(4, "WIC factory creation failed");
    }

    IWICStream* wic_stream = nullptr;
    hr = factory->CreateStream(&wic_stream);
    if (SUCCEEDED(hr) && wic_stream) {
        hr = wic_stream->InitializeFromMemory(const_cast<BYTE*>(reinterpret_cast<const BYTE*>(data)),
                                              static_cast<DWORD>(size));
    }

    IWICBitmapDecoder* decoder = nullptr;
    if (SUCCEEDED(hr) && wic_stream) {
        hr = factory->CreateDecoderFromStream(wic_stream, nullptr, WICDecodeMetadataCacheOnLoad, &decoder);
    }
    if (FAILED(hr) || !decoder) {
        if (wic_stream) wic_stream->Release();
        factory->Release();
        return Status::Error(5, "WIC failed to decode image stream: " + label);
    }

    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    hr = decoder->GetFrame(0, &frame);
    if (SUCCEEDED(hr)) hr = factory->CreateFormatConverter(&conv);
    if (SUCCEEDED(hr)) {
        hr = conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                              nullptr, 0.0, WICBitmapPaletteTypeCustom);
    }
    if (SUCCEEDED(hr)) {
        UINT w = 0, h = 0;
        conv->GetSize(&w, &h);
        std::vector<uint8_t> raw(static_cast<size_t>(w) * h * 3);
        hr = conv->CopyPixels(nullptr, w * 3, static_cast<UINT>(raw.size()), raw.data());
        if (SUCCEEDED(hr)) {
            out.width = static_cast<int>(w);
            out.height = static_cast<int>(h);
            out.rgb.resize(raw.size());
            constexpr float INV_255 = 1.0f / 255.0f;
            for (size_t i = 0; i < raw.size(); ++i) out.rgb[i] = static_cast<float>(raw[i]) * INV_255;
        }
    }
    if (conv) conv->Release();
    if (frame) frame->Release();
    decoder->Release();
    if (wic_stream) wic_stream->Release();
    factory->Release();
    return SUCCEEDED(hr) ? Status::Ok() : Status::Error(6, "WIC pixel copy failed");
#else
    return Status::Error(4, "Unsupported image format in memory buffer (use PPM/BMP on Linux): " + label);
#endif
}

Status load_image_file(const std::string& path, ImageData& out) {
    // Support standard OpenAI Vision data URIs ("data:image/<fmt>;base64,<payload>") natively!
    if (path.rfind("data:", 0) == 0) {
        const size_t comma = path.find(',');
        if (comma == std::string::npos || path.find(";base64") == std::string::npos ||
            path.find(";base64") > comma) {
            return Status::Error(1, "Unsupported image data URI (expected base64 payload)");
        }
        std::vector<uint8_t> raw_bytes;
        if (!decode_base64_bytes(path.substr(comma + 1), raw_bytes)) {
            return Status::Error(1, "Invalid base64 image data URI");
        }
        return decode_image_bytes(raw_bytes.data(), raw_bytes.size(), "data-uri", out);
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return Status::Error(1, "Cannot open image file: " + path);

    char hdr[4] = {};
    ifs.read(hdr, 2);

    if (hdr[0] == 'P' && hdr[1] == '6') {
        ifs.seekg(2);
        auto skip_ws_comments = [&]() {
            char c = 0;
            while (ifs.get(c)) {
                if (c == '#') {
                    std::string line;
                    std::getline(ifs, line);
                } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                    ifs.unget();
                    break;
                }
            }
        };
        int w = 0, h = 0, maxv = 255;
        skip_ws_comments(); ifs >> w;
        skip_ws_comments(); ifs >> h;
        skip_ws_comments(); ifs >> maxv;
        ifs.get();
        if (w <= 0 || h <= 0) return Status::Error(2, "Invalid PPM dimensions");
        std::vector<uint8_t> raw(static_cast<size_t>(w) * h * 3);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        out.width = w;
        out.height = h;
        out.rgb.resize(raw.size());
        const float inv = 1.0f / static_cast<float>(std::max(1, maxv));
        for (size_t i = 0; i < raw.size(); ++i) out.rgb[i] = static_cast<float>(raw[i]) * inv;
        return Status::Ok();
    }

    if (hdr[0] == 'B' && hdr[1] == 'M') {
        ifs.seekg(0);
        uint8_t hbuf[54] = {};
        ifs.read(reinterpret_cast<char*>(hbuf), 54);
        uint32_t data_off = 0;
        int32_t w = 0, h = 0;
        uint16_t bpp = 0;
        std::memcpy(&data_off, hbuf + 10, 4);
        std::memcpy(&w, hbuf + 18, 4);
        std::memcpy(&h, hbuf + 22, 4);
        std::memcpy(&bpp, hbuf + 28, 2);
        const bool top_down = (h < 0);
        h = std::abs(h);
        if (w <= 0 || h <= 0 || (bpp != 24 && bpp != 32)) {
            return Status::Error(3, "Unsupported BMP format");
        }
        const int ch = bpp / 8;
        const size_t row_stride = ((static_cast<size_t>(w) * ch) + 3) & ~size_t(3);
        ifs.seekg(data_off);
        std::vector<uint8_t> row(row_stride);
        out.width = w;
        out.height = h;
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            ifs.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row_stride));
            const int dst_y = top_down ? y : (h - 1 - y);
            for (int x = 0; x < w; ++x) {
                const size_t o = (static_cast<size_t>(dst_y) * w + x) * 3;
                out.rgb[o + 0] = row[x * ch + 2] / 255.0f;
                out.rgb[o + 1] = row[x * ch + 1] / 255.0f;
                out.rgb[o + 2] = row[x * ch + 0] / 255.0f;
            }
        }
        return Status::Ok();
    }
    ifs.close();

#ifdef _WIN32
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IWICImagingFactory* factory = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        return Status::Error(4, "WIC factory creation failed");
    }

    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);

    IWICBitmapDecoder* decoder = nullptr;
    hr = factory->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ,
                                            WICDecodeMetadataCacheOnLoad, &decoder);
    if (FAILED(hr) || !decoder) {
        factory->Release();
        return Status::Error(5, "WIC failed to decode image: " + path);
    }

    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    hr = decoder->GetFrame(0, &frame);
    if (SUCCEEDED(hr)) hr = factory->CreateFormatConverter(&conv);
    if (SUCCEEDED(hr)) {
        hr = conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                              nullptr, 0.0, WICBitmapPaletteTypeCustom);
    }
    if (SUCCEEDED(hr)) {
        UINT w = 0, h = 0;
        conv->GetSize(&w, &h);
        std::vector<uint8_t> raw(static_cast<size_t>(w) * h * 3);
        hr = conv->CopyPixels(nullptr, w * 3, static_cast<UINT>(raw.size()), raw.data());
        if (SUCCEEDED(hr)) {
            out.width = static_cast<int>(w);
            out.height = static_cast<int>(h);
            out.rgb.resize(raw.size());
            constexpr float INV_255 = 1.0f / 255.0f;
            for (size_t i = 0; i < raw.size(); ++i) out.rgb[i] = static_cast<float>(raw[i]) * INV_255;
        }
    }
    if (conv) conv->Release();
    if (frame) frame->Release();
    decoder->Release();
    factory->Release();
    return SUCCEEDED(hr) ? Status::Ok() : Status::Error(6, "WIC pixel copy failed");
#else
    return Status::Error(4, "Unsupported image format (use PPM/BMP on Linux): " + path);
#endif
}

Status load_wav_file(const std::string& path, AudioData& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return Status::Error(1, "Cannot open WAV file: " + path);

    char riff[12] = {};
    ifs.read(riff, 12);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        return Status::Error(2, "Invalid WAV RIFF header");
    }

    uint16_t audio_fmt = 1, channels = 1, bits_per_sample = 16;
    uint32_t sample_rate = 16000;
    std::vector<float> raw_mono;

    while (ifs) {
        char cid[4] = {};
        uint32_t csize = 0;
        ifs.read(cid, 4);
        ifs.read(reinterpret_cast<char*>(&csize), 4);
        if (!ifs) break;

        if (std::memcmp(cid, "fmt ", 4) == 0 && csize >= 16) {
            std::vector<uint8_t> f(csize);
            ifs.read(reinterpret_cast<char*>(f.data()), csize);
            std::memcpy(&audio_fmt, f.data() + 0, 2);
            std::memcpy(&channels, f.data() + 2, 2);
            std::memcpy(&sample_rate, f.data() + 4, 4);
            std::memcpy(&bits_per_sample, f.data() + 14, 2);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            std::vector<uint8_t> d(csize);
            ifs.read(reinterpret_cast<char*>(d.data()), csize);
            const size_t bytes_per_frame = static_cast<size_t>(channels) * (bits_per_sample / 8);
            if (bytes_per_frame == 0) break;
            const size_t n_frames = csize / bytes_per_frame;
            raw_mono.resize(n_frames);
            if (channels == 1 && bits_per_sample == 16 && audio_fmt == 1) {
                const int16_t* s16 = reinterpret_cast<const int16_t*>(d.data());
                constexpr float INV_32768 = 1.0f / 32768.0f;
                for (size_t i = 0; i < n_frames; ++i) {
                    raw_mono[i] = static_cast<float>(s16[i]) * INV_32768;
                }
            } else {
                for (size_t i = 0; i < n_frames; ++i) {
                    float sum = 0.0f;
                    for (int c = 0; c < channels; ++c) {
                        const uint8_t* p = d.data() + i * bytes_per_frame + c * (bits_per_sample / 8);
                        if (audio_fmt == 3 && bits_per_sample == 32) {
                            float v = 0.0f;
                            std::memcpy(&v, p, 4);
                            sum += v;
                        } else if (bits_per_sample == 16) {
                            int16_t v = 0;
                            std::memcpy(&v, p, 2);
                            sum += static_cast<float>(v) / 32768.0f;
                        }
                    }
                    raw_mono[i] = sum / static_cast<float>(std::max<uint16_t>(1, channels));
                }
            }
            break;
        } else {
            ifs.seekg(csize + (csize & 1), std::ios::cur);
        }
    }

    if (raw_mono.empty()) return Status::Error(3, "WAV file contains no audio samples");

    out.sample_rate = 16000;
    if (sample_rate == 16000) {
        out.samples = std::move(raw_mono);
    } else {
        const double ratio = static_cast<double>(sample_rate) / 16000.0;
        const size_t dst_len = std::max<size_t>(1, static_cast<size_t>(raw_mono.size() / ratio));
        out.samples.resize(dst_len);
        for (size_t i = 0; i < dst_len; ++i) {
            const double pos = i * ratio;
            const size_t i0 = std::min(static_cast<size_t>(pos), raw_mono.size() - 1);
            const size_t i1 = std::min(i0 + 1, raw_mono.size() - 1);
            const float f = static_cast<float>(pos - i0);
            out.samples[i] = raw_mono[i0] * (1.0f - f) + raw_mono[i1] * f;
        }
    }
    return Status::Ok();
}

std::vector<float> compute_log_mel_spectrogram(const AudioData& audio, int n_mel_bins, int& out_frames) {
    constexpr int WIN_LEN = 400;
    constexpr int HOP_LEN = 160;
    constexpr int N_FFT   = 512;
    constexpr int N_FREQ  = N_FFT / 2 + 1;

    const int n_samples = static_cast<int>(audio.samples.size());
    out_frames = std::max(4, (n_samples >= WIN_LEN) ? (1 + (n_samples - WIN_LEN) / HOP_LEN) : 4);
    out_frames = ((out_frames + 3) / 4) * 4;

    std::vector<float> win, mel_fb;
    std::vector<int32_t> bounds;
    build_hann_and_mel_tables(n_mel_bins, win, mel_fb, bounds);

    std::vector<float> out(static_cast<size_t>(out_frames) * n_mel_bins, 0.0f);
    std::vector<float> re(N_FFT), im(N_FFT), power(N_FREQ);

    for (int t = 0; t < out_frames; ++t) {
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        const int start = t * HOP_LEN;
        for (int i = 0; i < WIN_LEN; ++i) {
            const int idx = start + i;
            if (idx < n_samples) re[static_cast<size_t>(i)] = audio.samples[static_cast<size_t>(idx)] * win[static_cast<size_t>(i)];
        }

        for (int i = 1, j = 0; i < N_FFT; ++i) {
            int bit = N_FFT >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                std::swap(re[static_cast<size_t>(i)], re[static_cast<size_t>(j)]);
                std::swap(im[static_cast<size_t>(i)], im[static_cast<size_t>(j)]);
            }
        }
        for (int len = 2; len <= N_FFT; len <<= 1) {
            const float ang = -2.0f * PI_F / static_cast<float>(len);
            const float w_re = std::cos(ang), w_im = std::sin(ang);
            for (int i = 0; i < N_FFT; i += len) {
                float cur_re = 1.0f, cur_im = 0.0f;
                for (int j = 0; j < len / 2; ++j) {
                    const float u_re = re[static_cast<size_t>(i + j)], u_im = im[static_cast<size_t>(i + j)];
                    const float t_re = re[static_cast<size_t>(i + j + len / 2)];
                    const float t_im = im[static_cast<size_t>(i + j + len / 2)];
                    const float v_re = t_re * cur_re - t_im * cur_im;
                    const float v_im = t_re * cur_im + t_im * cur_re;
                    re[static_cast<size_t>(i + j)] = u_re + v_re;
                    im[static_cast<size_t>(i + j)] = u_im + v_im;
                    re[static_cast<size_t>(i + j + len / 2)] = u_re - v_re;
                    im[static_cast<size_t>(i + j + len / 2)] = u_im - v_im;
                    const float nr = cur_re * w_re - cur_im * w_im;
                    cur_im = cur_re * w_im + cur_im * w_re;
                    cur_re = nr;
                }
            }
        }
        for (int k = 0; k < N_FREQ; ++k) {
            power[static_cast<size_t>(k)] =
                std::sqrt(re[static_cast<size_t>(k)] * re[static_cast<size_t>(k)] +
                          im[static_cast<size_t>(k)] * im[static_cast<size_t>(k)] + 1e-10f);
        }
        for (int m = 0; m < n_mel_bins; ++m) {
            const int k0 = bounds[static_cast<size_t>(2 * m + 0)];
            const int k1 = bounds[static_cast<size_t>(2 * m + 1)];
            const float* fb = mel_fb.data() + static_cast<size_t>(m) * N_FREQ;
            float e = 0.0f;
            for (int k = k0; k <= k1; ++k) e += fb[k] * power[static_cast<size_t>(k)];
            out[static_cast<size_t>(t) * n_mel_bins + m] = std::log(e + 1e-3f);
        }
    }
    return out;
}

// ============================================================================
// Gemma4Multimodal Implementation
// ============================================================================

void Gemma4Multimodal::destroy_graphs() {
    for (auto& kv : v_graphs_) {
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    v_graphs_.clear();
    for (auto& kv : a_graphs_) {
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    a_graphs_.clear();
}

void Gemma4Multimodal::destroy_lt_plans() {
    for (auto& kv : lt_i8_plans_) {
        if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
        if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
        if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
    }
    lt_i8_plans_.clear();
    if (cublas_lt_) {
        cublasLtDestroy(cublas_lt_);
        cublas_lt_ = nullptr;
    }
}

void Gemma4Multimodal::unload() {
    destroy_graphs();
    destroy_lt_plans();
    if (out_pool_) {
        out_pool_->clear();
        out_pool_.reset();
    }
    d_weight_pool_.free();
    fast_gpu_ready_ = false;
    v_layers_gpu_.clear();
    a_layers_gpu_.clear();

    d_v_img_in_.free();
    d_v_scratch_.free();
    v_scratch_N_ = 0;
    v_scratch_nout_ = 0;

    d_a_pcm_in_.free();
    d_a_scratch_.free();
    a_scratch_frames_ = 0;

    h_img_pinned_.free();
    h_pcm_pinned_.free();

    f16_w_scratch_.free();
    f16_x_scratch_.free();
    host_stage_.free();

    d_cublas_ws_.free();
    cublas_.destroy();
    capture_stream_.destroy();
    gguf_.close();

    has_vision_ = false;
    has_audio_ = false;
    is_muse_glimmer_ = false;
    muse_swap_pos_wh_ = false;
    muse_stream_host_ = false;
}

Gemma4Multimodal::ClampRange Gemma4Multimodal::read_clamp(const std::string& prefix) const {
    ClampRange r;
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".input_min")) {
        std::memcpy(&r.in_min, p, sizeof(float));
        r.has_in = true;
    }
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".input_max")) {
        std::memcpy(&r.in_max, p, sizeof(float));
        r.has_in = true;
    }
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".output_min")) {
        std::memcpy(&r.out_min, p, sizeof(float));
        r.has_out = true;
    }
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".output_max")) {
        std::memcpy(&r.out_max, p, sizeof(float));
        r.has_out = true;
    }
    return r;
}

const Gemma4Multimodal::LtI8Plan& Gemma4Multimodal::get_or_tune_lt_i8(
    int M, int N, int K,
    const void* sample_a, const void* sample_b, void* sample_c,
    cudaStream_t tune_stream) {
    const uint64_t key = (static_cast<uint64_t>(M) << 32) |
                         (static_cast<uint64_t>(N) << 16) |
                         static_cast<uint64_t>(K);
    auto& plan = lt_i8_plans_[key];
    if (plan.valid) return plan;

    SONIC_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    SONIC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    SONIC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));

    SONIC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8I, K, N, K));
    SONIC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8I, K, M, K));
    SONIC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_32I, N, M, N));

    cublasLtMatmulPreference_t pref = nullptr;
    SONIC_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    // Zero workspace enforces single-kernel non-Split-K IMMA Tensor Core launches (1 graph node per GEMM!)
    const size_t ws_bytes = 0;
    SONIC_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(cublas_lt_, plan.op_desc, plan.a_desc, plan.b_desc,
                                   plan.c_desc, plan.c_desc, pref, 16, heurs, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    std::vector<cublasLtMatmulAlgo_t> cands;
    for (int i = 0; i < std::min(returned, 8); ++i) {
        if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize == 0) {
            cands.push_back(heurs[i].algo);
        }
    }

    if (!cands.empty()) {
        plan.algo = cands[0];
        plan.has_algo = true;

        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cands.size() > 1 && sample_a && sample_b && sample_c && tune_stream &&
            cudaStreamIsCapturing(tune_stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
            const int32_t ia = 1, ib = 0;
            float best_ms = 1e30f;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            const size_t mat_bytes = align256(static_cast<size_t>(N) * K);
            const size_t pool_span = (d_weight_pool_.size() > mat_bytes + 256)
                                         ? (d_weight_pool_.size() - mat_bytes)
                                         : 0;
            for (const auto& cand_algo : cands) {
                if (cublasLtMatmul(cublas_lt_, plan.op_desc, &ia,
                                   sample_a, plan.a_desc, sample_b, plan.b_desc, &ib,
                                   sample_c, plan.c_desc, sample_c, plan.c_desc,
                                   &cand_algo, nullptr, 0,
                                   tune_stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(ev0, tune_stream);
                for (int r = 0; r < 8; ++r) {
                    const void* a_ptr = (pool_span > 0)
                                            ? static_cast<const void*>(d_weight_pool_.as<uint8_t>() +
                                                                       ((static_cast<size_t>(r + 1) * 19ULL * 1024 * 1024) % pool_span & ~255ULL))
                                            : sample_a;
                    cublasLtMatmul(cublas_lt_, plan.op_desc, &ia,
                                   a_ptr, plan.a_desc, sample_b, plan.b_desc, &ib,
                                   sample_c, plan.c_desc, sample_c, plan.c_desc,
                                   &cand_algo, nullptr, 0, tune_stream);
                }
                cudaEventRecord(ev1, tune_stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    plan.algo = cand_algo;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
    }
    plan.valid = true;
    return plan;
}

void Gemma4Multimodal::launch_gemm_i8(const int8_t* w_i8, const int8_t* x_i8, int32_t* y_i32,
                                      int M, int N, int K, cudaStream_t s) {
    const int32_t ia = 1, ib = 0;
    const auto& plan = get_or_tune_lt_i8(M, N, K, w_i8, x_i8, y_i32, s);
    if (plan.has_algo) {
        cublasStatus_t st = cublasLtMatmul(
            cublas_lt_, plan.op_desc, &ia,
            w_i8, plan.a_desc, x_i8, plan.b_desc, &ib,
            y_i32, plan.c_desc, y_i32, plan.c_desc,
            &plan.algo, d_cublas_ws_.data(), d_cublas_ws_.size(), s);
        if (st == CUBLAS_STATUS_SUCCESS) return;
    }
    cublas_.set_stream(s);
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &ia,
        w_i8, CUDA_R_8I, K,
        x_i8, CUDA_R_8I, K,
        &ib,
        y_i32, CUDA_R_32I, N,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

Status Gemma4Multimodal::load(const std::string& mmproj_gguf_path) {
    unload();
    Status st = gguf_.open(mmproj_gguf_path);
    if (!st) return st;

    const std::string proj_type = gguf_.get_str("clip.vision.projector_type", "");
    if (proj_type == "muse-glimmer-1.5" || proj_type == "muse-glimmer") {
        is_muse_glimmer_   = true;
        muse_swap_pos_wh_  = (proj_type == "muse-glimmer");
        muse_stream_host_  = true;
        has_vision_        = true;
        has_audio_         = false;

        proj_dim_           = static_cast<int>(gguf_.get_u32("clip.vision.projection_dim", 6656));
        v_img_size_         = static_cast<int>(gguf_.get_u32("clip.vision.image_size", 896));
        v_patch_size_       = static_cast<int>(gguf_.get_u32("clip.vision.patch_size", 14));
        v_embd_             = static_cast<int>(gguf_.get_u32("clip.vision.embedding_length", 1536));
        v_ffn_              = static_cast<int>(gguf_.get_u32("clip.vision.feed_forward_length", 8960));
        v_layers_           = static_cast<int>(gguf_.get_u32("clip.vision.block_count", 50));
        v_heads_            = static_cast<int>(gguf_.get_u32("clip.vision.attention.head_count", 16));
        v_merge_            = static_cast<int>(gguf_.get_u32("clip.vision.spatial_merge_size", 2));
        v_eps_              = gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
        muse_sparse_factor_ = 4;
        muse_rope_theta_    = 10000.0f;
        muse_max_tokens_    = 1024;

        v_img_mean_[0] = v_img_mean_[1] = v_img_mean_[2] = 0.5f;
        v_img_std_[0]  = v_img_std_[1]  = v_img_std_[2]  = 0.5f;
        if (const GGUFValue* mv = gguf_.find_kv("clip.vision.image_mean"); mv && mv->arr_f32.size() >= 3) {
            for (int c = 0; c < 3; ++c) v_img_mean_[c] = mv->arr_f32[static_cast<size_t>(c)];
        }
        if (const GGUFValue* sv = gguf_.find_kv("clip.vision.image_std"); sv && sv->arr_f32.size() >= 3) {
            for (int c = 0; c < 3; ++c) v_img_std_[c] = sv->arr_f32[static_cast<size_t>(c)];
        }

        if (v_patch_size_ <= 0 || v_merge_ <= 0 || v_heads_ <= 0 || v_embd_ <= 0 ||
            (v_embd_ % v_heads_) != 0 || (v_embd_ / v_heads_) > 128 || v_layers_ <= 0) {
            unload();
            return Status::Error(2, "Invalid Muse-Glimmer vision hyperparameters in mmproj");
        }

        auto require_tensor = [&](const std::string& name) -> const TensorMeta* {
            return gguf_.find_tensor(name);
        };
        const char* top_req[] = {
            "v.patch_embd.weight", "v.position_embd.weight",
            "v.pre_ln.weight", "v.pre_ln.bias",
            "v.post_ln.weight", "v.post_ln.bias",
            "mm.0.weight", "mm.1.weight", "mm.2.weight"
        };
        for (const char* tname : top_req) {
            if (!require_tensor(tname)) {
                unload();
                return Status::Error(3, std::string("Missing required Muse-Glimmer mmproj tensor: ") + tname);
            }
        }
        const TensorMeta* pos_tm = gguf_.find_tensor("v.position_embd.weight");
        const int pos_n = static_cast<int>(pos_tm->dims[1]);
        const int pos_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pos_n))));
        if (static_cast<int>(pos_tm->dims[0]) != v_embd_ || pos_side * pos_side != pos_n || pos_side <= 0) {
            unload();
            return Status::Error(3, "Invalid v.position_embd.weight shape in Muse-Glimmer mmproj");
        }
        for (int il = 0; il < v_layers_; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            const char* blk_req[] = {
                "ln1.weight", "ln1.bias",
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
                "ln2.weight", "ln2.bias",
                "ffn_up.weight", "ffn_down.weight"
            };
            for (const char* suffix : blk_req) {
                if (!require_tensor(p + suffix)) {
                    unload();
                    return Status::Error(3, "Missing required Muse-Glimmer block tensor: " + p + suffix);
                }
            }
        }

        // ZERO PERSISTENT VRAM & ZERO cuBLAS: keep 1.96 GiB Q8_0 GGUF mmap'd in host RAM
        // and never load CUDA 13.5 cuBLAS/cuBLASLt fatbins (~200-350 MiB VRAM)!
        out_pool_ = std::make_shared<CudaBufferPool>();
        return Status::Ok();
    }

    has_vision_ = gguf_.get_bool("clip.has_vision_encoder", false);
    has_audio_  = gguf_.get_bool("clip.has_audio_encoder", false);
    proj_dim_   = static_cast<int>(gguf_.get_u32("clip.vision.projection_dim",
                                   gguf_.get_u32("clip.audio.projection_dim", 2560)));

    v_img_size_   = static_cast<int>(gguf_.get_u32("clip.vision.image_size", 224));
    v_patch_size_ = static_cast<int>(gguf_.get_u32("clip.vision.patch_size", 16));
    v_embd_       = static_cast<int>(gguf_.get_u32("clip.vision.embedding_length", 768));
    v_ffn_        = static_cast<int>(gguf_.get_u32("clip.vision.feed_forward_length", 3072));
    v_layers_     = static_cast<int>(gguf_.get_u32("clip.vision.block_count", 16));
    v_heads_      = static_cast<int>(gguf_.get_u32("clip.vision.attention.head_count", 12));
    v_merge_      = static_cast<int>(gguf_.get_u32("clip.vision.spatial_merge_size", 2));
    v_eps_        = gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

    a_mel_bins_ = static_cast<int>(gguf_.get_u32("clip.audio.num_mel_bins", 128));
    a_embd_     = static_cast<int>(gguf_.get_u32("clip.audio.embedding_length", 1024));
    a_ffn_      = static_cast<int>(gguf_.get_u32("clip.audio.feed_forward_length", 4096));
    a_layers_   = static_cast<int>(gguf_.get_u32("clip.audio.block_count", 12));
    a_heads_    = static_cast<int>(gguf_.get_u32("clip.audio.attention.head_count", 8));
    a_eps_      = gguf_.get_f32("clip.audio.attention.layer_norm_epsilon", 1e-6f);

    try {
        capture_stream_.create(cudaStreamNonBlocking);
        cublas_.create(capture_stream_.get());
        SONIC_CUBLAS_CHECK(cublasLtCreate(&cublas_lt_));
        d_cublas_ws_.allocate(512ULL * 1024);
        SONIC_CUBLAS_CHECK(cublasSetWorkspace(cublas_.get(), d_cublas_ws_.data(), d_cublas_ws_.size()));

        out_pool_ = std::make_shared<CudaBufferPool>();
        out_pool_->release(CudaBuffer(524288ULL));
        out_pool_->release(CudaBuffer(524288ULL));

        // Pass 1: Compute unified GPU weight arena size (~456 MiB vs 946 MiB raw GGUF!)
        size_t pool_bytes = 0;
        auto req_elems = [&](uint64_t nelems, size_t elem_size) {
            pool_bytes += align256(static_cast<size_t>(nelems) * elem_size);
        };
        auto req_tensor = [&](const std::string& name, size_t dst_elem_size, bool with_row_scales = false) -> const TensorMeta* {
            const TensorMeta* tm = gguf_.find_tensor(name);
            if (!tm) return nullptr;
            req_elems(tm->nelements(), dst_elem_size);
            if (with_row_scales) {
                req_elems(tm->dims[1], sizeof(float));
            }
            return tm;
        };

        if (has_vision_) {
            req_tensor("v.patch_embd.weight", sizeof(__half));
            if (const TensorMeta* pos_tm = gguf_.find_tensor("v.position_embd.weight")) {
                const int raw_pos = static_cast<int>(pos_tm->dims[1]);
                v_pos_size_ = std::min(raw_pos, 256); // Up to 4096x4096 px, saves 29.25 MiB VRAM!
                req_elems(static_cast<uint64_t>(2) * v_pos_size_ * v_embd_, sizeof(__half));
            }
            req_tensor("mm.input_projection.weight", sizeof(__half));
            for (int il = 0; il < v_layers_; ++il) {
                const std::string p = "v.blk." + std::to_string(il) + ".";
                req_elems(static_cast<uint64_t>(3) * v_embd_ * v_embd_, sizeof(int8_t)); // w_qkv_i8
                req_elems(static_cast<uint64_t>(3) * v_embd_, sizeof(float));            // w_qkv_scale
                req_tensor(p + "attn_out.weight", sizeof(int8_t), true);
                req_elems(static_cast<uint64_t>(2) * v_ffn_ * v_embd_, sizeof(int8_t));  // w_gate_up_i8
                req_elems(static_cast<uint64_t>(2) * v_ffn_, sizeof(float));             // w_gate_up_scale
                req_tensor(p + "ffn_down.weight", sizeof(int8_t), true);
                req_tensor(p + "ln1.weight", sizeof(float));
                req_tensor(p + "attn_q_norm.weight", sizeof(float));
                req_tensor(p + "attn_k_norm.weight", sizeof(float));
                req_tensor(p + "attn_post_norm.weight", sizeof(float));
                req_tensor(p + "ln2.weight", sizeof(float));
                req_tensor(p + "ffn_post_norm.weight", sizeof(float));
            }
        }

        if (has_audio_) {
            req_elems(400, sizeof(float));
            req_elems(static_cast<uint64_t>(a_mel_bins_) * 257, sizeof(float));
            req_elems(static_cast<uint64_t>(a_mel_bins_) * 2, sizeof(int32_t));

            if (const TensorMeta* c0 = req_tensor("a.conv1d.0.weight", sizeof(float))) {
                a_conv0_cout_ = static_cast<int>(c0->dims[3]);
            }
            req_tensor("a.conv1d.0.norm.weight", sizeof(float));
            if (const TensorMeta* c1 = req_tensor("a.conv1d.1.weight", sizeof(__half))) {
                a_conv1_cin_  = static_cast<int>(c1->dims[2]);
                a_conv1_cout_ = static_cast<int>(c1->dims[3]);
            }
            req_tensor("a.conv1d.1.norm.weight", sizeof(float));
            req_tensor("a.input_projection.weight", sizeof(__half));

            for (int il = 0; il < a_layers_; ++il) {
                const std::string p = "a.blk." + std::to_string(il) + ".";
                req_tensor(p + "ffn_norm.weight", sizeof(float));
                req_tensor(p + "ffn_up.weight", sizeof(int8_t), true);
                req_tensor(p + "ffn_down.weight", sizeof(int8_t), true);
                req_tensor(p + "ffn_post_norm.weight", sizeof(float));

                req_tensor(p + "attn_pre_norm.weight", sizeof(float));
                req_elems(static_cast<uint64_t>(3) * a_embd_ * a_embd_, sizeof(int8_t));
                req_elems(static_cast<uint64_t>(3) * a_embd_, sizeof(float));
                req_tensor(p + "per_dim_scale.weight", sizeof(float));
                req_tensor(p + "attn_out.weight", sizeof(int8_t), true);
                req_tensor(p + "attn_post_norm.weight", sizeof(float));

                req_tensor(p + "norm_conv.weight", sizeof(float));
                req_tensor(p + "conv_pw1.weight", sizeof(int8_t), true);
                req_tensor(p + "conv_dw.weight", sizeof(float));
                req_tensor(p + "conv_norm.weight", sizeof(float));
                req_tensor(p + "conv_pw2.weight", sizeof(int8_t), true);

                req_tensor(p + "ffn_norm_1.weight", sizeof(float));
                req_tensor(p + "ffn_up_1.weight", sizeof(int8_t), true);
                req_tensor(p + "ffn_down_1.weight", sizeof(int8_t), true);
                req_tensor(p + "ffn_post_norm_1.weight", sizeof(float));
                req_tensor(p + "ln2.weight", sizeof(float));
            }

            if (const TensorMeta* op = req_tensor("a.pre_encode.out.weight", sizeof(__half))) {
                a_has_pre_out_ = true;
                a_mid_dim_ = static_cast<int>(op->dims[1]);
                req_tensor("a.pre_encode.out.bias", sizeof(float));
            } else {
                a_has_pre_out_ = false;
                a_mid_dim_ = a_embd_;
            }
            req_tensor("mm.a.input_projection.weight", sizeof(__half));
        }

        const auto gi = query_gpu_memory_info(0);
        bool preloaded = false;
        if (pool_bytes > 0 && gi.free_bytes > pool_bytes + 128ULL * 1024 * 1024) {
            try {
            d_weight_pool_.allocate(pool_bytes);
            uint8_t* cursor = d_weight_pool_.as<uint8_t>();
            auto carve = [&](size_t nbytes) -> void* {
                void* p = cursor;
                cursor += align256(nbytes);
                return p;
            };

            // Batched double-buffered 32 MiB pinned ring buffer (~28 WDDM syncs total instead of ~470!)
            constexpr size_t STAGE_CHUNK = 32ULL * 1024 * 1024;
            PinnedBuffer h_stage[2];
            h_stage[0].allocate(STAGE_CHUNK);
            h_stage[1].allocate(STAGE_CHUNK);
            CudaBuffer d_raw_tmp(64ULL * 1024 * 1024);
            CudaEvent stage_ev[2];
            stage_ev[0].create();
            stage_ev[1].create();
            int stage_idx = 0;
            size_t stage_used = 0;

            cudaStream_t s = capture_stream_.get();

            auto stage_h2d = [&](void* d_dst, const void* h_src, size_t nbytes) {
                size_t off = 0;
                while (off < nbytes) {
                    size_t avail = STAGE_CHUNK - stage_used;
                    if (avail < 256) {
                        stage_ev[stage_idx].record(s);
                        stage_idx ^= 1;
                        stage_ev[stage_idx].synchronize();
                        stage_used = 0;
                        avail = STAGE_CHUNK;
                    }
                    const size_t chunk = std::min(avail, nbytes - off);
                    uint8_t* hp = h_stage[stage_idx].as<uint8_t>() + stage_used;
                    std::memcpy(hp, static_cast<const uint8_t*>(h_src) + off, chunk);
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<uint8_t*>(d_dst) + off,
                        hp, chunk, cudaMemcpyHostToDevice, s));
                    stage_used = align256(stage_used + chunk);
                    if (stage_used >= STAGE_CHUNK) {
                        stage_ev[stage_idx].record(s);
                        stage_idx ^= 1;
                        stage_ev[stage_idx].synchronize();
                        stage_used = 0;
                    }
                    off += chunk;
                }
            };

            auto upload_f32 = [&](const std::string& name) -> const float* {
                const TensorMeta* tm = gguf_.find_tensor(name);
                if (!tm) return nullptr;
                float* dst = static_cast<float*>(carve(static_cast<size_t>(tm->nbytes)));
                stage_h2d(dst, gguf_.tensor_data(*tm), static_cast<size_t>(tm->nbytes));
                return dst;
            };

            auto upload_to_f16_into = [&](const std::string& name, __half* dst) {
                const TensorMeta* tm = gguf_.find_tensor(name);
                if (!tm) throw std::runtime_error("Missing mmproj tensor: " + name);
                const int64_t nel = static_cast<int64_t>(tm->nelements());
                if (tm->dtype == DType::F16) {
                    stage_h2d(dst, gguf_.tensor_data(*tm), static_cast<size_t>(tm->nbytes));
                } else {
                    if (tm->nbytes > d_raw_tmp.size()) {
                        SONIC_CUDA_CHECK(cudaStreamSynchronize(s));
                        d_raw_tmp.allocate(static_cast<size_t>(tm->nbytes));
                    }
                    stage_h2d(d_raw_tmp.data(), gguf_.tensor_data(*tm), static_cast<size_t>(tm->nbytes));
                    const int blocks = static_cast<int>((nel + 255) / 256);
                    if (tm->dtype == DType::BF16) {
                        kernel_convert_bf16_to_f16<<<blocks, 256, 0, s>>>(
                            d_raw_tmp.as<__nv_bfloat16>(), dst, nel);
                    } else if (tm->dtype == DType::F32) {
                        kernel_convert_f32_to_f16<<<blocks, 256, 0, s>>>(
                            d_raw_tmp.as<float>(), dst, nel);
                    } else {
                        kernels::dequantize_to_f16(d_raw_tmp.data(), tm->dtype, dst,
                                                   static_cast<int>(nel / tm->dims[0]),
                                                   static_cast<int>(tm->dims[0]), s);
                    }
                }
            };

            auto upload_to_f16 = [&](const std::string& name) -> const __half* {
                const TensorMeta* tm = gguf_.find_tensor(name);
                if (!tm) return nullptr;
                __half* dst = static_cast<__half*>(carve(static_cast<size_t>(tm->nelements()) * sizeof(__half)));
                upload_to_f16_into(name, dst);
                return dst;
            };

            auto upload_to_i8_into = [&](const std::string& name, int8_t* dst_i8, float* dst_sc) {
                const TensorMeta* tm = gguf_.find_tensor(name);
                if (!tm) throw std::runtime_error("Missing mmproj tensor: " + name);
                const int K = static_cast<int>(tm->dims[0]);
                const int N = static_cast<int>(tm->dims[1]);
                if (tm->nbytes > d_raw_tmp.size()) {
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(s));
                    d_raw_tmp.allocate(static_cast<size_t>(tm->nbytes));
                }
                stage_h2d(d_raw_tmp.data(), gguf_.tensor_data(*tm), static_cast<size_t>(tm->nbytes));
                if (tm->dtype == DType::BF16) {
                    kernel_quant_bf16_to_i8_rowwise<<<N, 256, 0, s>>>(
                        d_raw_tmp.as<__nv_bfloat16>(), dst_i8, dst_sc, N, K);
                } else {
                    throw std::runtime_error("Unexpected non-BF16 linear tensor: " + name);
                }
            };

            auto upload_linear_i8 = [&](const std::string& prefix) -> LinearI8 {
                const std::string wname = prefix + ".weight";
                const TensorMeta* tm = gguf_.find_tensor(wname);
                if (!tm) throw std::runtime_error("Missing mmproj tensor: " + wname);
                LinearI8 out;
                int8_t* wi8 = static_cast<int8_t*>(carve(static_cast<size_t>(tm->nelements()) * sizeof(int8_t)));
                float*  wsc = static_cast<float*>(carve(static_cast<size_t>(tm->dims[1]) * sizeof(float)));
                upload_to_i8_into(wname, wi8, wsc);
                out.w_i8 = wi8;
                out.w_scale = wsc;
                out.clamp = read_clamp(prefix);
                return out;
            };

            if (has_vision_) {
                d_v_patch_w_f16_ = upload_to_f16("v.patch_embd.weight");
                if (const TensorMeta* pos_tm = gguf_.find_tensor("v.position_embd.weight")) {
                    const int raw_pos = static_cast<int>(pos_tm->dims[1]);
                    const float* src = reinterpret_cast<const float*>(gguf_.tensor_data(*pos_tm));
                    std::vector<__half> pos_f16(static_cast<size_t>(2) * v_pos_size_ * v_embd_);
                    for (int axis = 0; axis < 2; ++axis) {
                        for (int r = 0; r < v_pos_size_; ++r) {
                            const float* sr = src + (static_cast<size_t>(axis) * raw_pos + r) * v_embd_;
                            __half* dr = pos_f16.data() + (static_cast<size_t>(axis) * v_pos_size_ + r) * v_embd_;
                            for (int d = 0; d < v_embd_; ++d) dr[d] = __float2half(sr[d]);
                        }
                    }
                    __half* dst_pos = static_cast<__half*>(carve(pos_f16.size() * sizeof(__half)));
                    stage_h2d(dst_pos, pos_f16.data(), pos_f16.size() * sizeof(__half));
                    d_v_pos_w_f16_ = dst_pos;
                }
                d_v_mm_proj_f16_ = upload_to_f16("mm.input_projection.weight");
                v_mm_proj_clamp_ = read_clamp("mm.input_projection");

                v_layers_gpu_.resize(static_cast<size_t>(v_layers_));
                for (int il = 0; il < v_layers_; ++il) {
                    const std::string p = "v.blk." + std::to_string(il) + ".";
                    auto& L = v_layers_gpu_[static_cast<size_t>(il)];

                    const size_t dd = static_cast<size_t>(v_embd_) * v_embd_;
                    int8_t* w_qkv = static_cast<int8_t*>(carve(3 * dd * sizeof(int8_t)));
                    float*  s_qkv = static_cast<float*>(carve(static_cast<size_t>(3 * v_embd_) * sizeof(float)));
                    upload_to_i8_into(p + "attn_q.weight", w_qkv, s_qkv);
                    upload_to_i8_into(p + "attn_k.weight", w_qkv + dd, s_qkv + v_embd_);
                    upload_to_i8_into(p + "attn_v.weight", w_qkv + 2 * dd, s_qkv + 2 * v_embd_);
                    L.w_qkv_i8    = w_qkv;
                    L.w_qkv_scale = s_qkv;

                    L.attn_out = upload_linear_i8(p + "attn_out");

                    const size_t fd = static_cast<size_t>(v_ffn_) * v_embd_;
                    int8_t* w_gu = static_cast<int8_t*>(carve(2 * fd * sizeof(int8_t)));
                    float*  s_gu = static_cast<float*>(carve(static_cast<size_t>(2 * v_ffn_) * sizeof(float)));
                    upload_to_i8_into(p + "ffn_gate.weight", w_gu, s_gu);
                    upload_to_i8_into(p + "ffn_up.weight", w_gu + fd, s_gu + v_ffn_);
                    L.w_gate_up_i8    = w_gu;
                    L.w_gate_up_scale = s_gu;

                    L.ffn_down = upload_linear_i8(p + "ffn_down");

                    L.ln1_w            = upload_f32(p + "ln1.weight");
                    L.q_norm_w         = upload_f32(p + "attn_q_norm.weight");
                    L.k_norm_w         = upload_f32(p + "attn_k_norm.weight");
                    L.attn_post_norm_w = upload_f32(p + "attn_post_norm.weight");
                    L.ln2_w            = upload_f32(p + "ln2.weight");
                    L.ffn_post_norm_w  = upload_f32(p + "ffn_post_norm.weight");

                    L.q_clamp    = read_clamp(p + "attn_q");
                    L.k_clamp    = read_clamp(p + "attn_k");
                    L.v_clamp    = read_clamp(p + "attn_v");
                    L.gate_clamp = read_clamp(p + "ffn_gate");
                    L.up_clamp   = read_clamp(p + "ffn_up");

                    L.qkv_same_in = (L.q_clamp.in_min == L.k_clamp.in_min && L.q_clamp.in_min == L.v_clamp.in_min &&
                                     L.q_clamp.in_max == L.k_clamp.in_max && L.q_clamp.in_max == L.v_clamp.in_max);
                    L.gu_same_in  = (L.gate_clamp.in_min == L.up_clamp.in_min &&
                                     L.gate_clamp.in_max == L.up_clamp.in_max);
                }
            }

            if (has_audio_) {
                std::vector<float> h_win, h_mel;
                std::vector<int32_t> h_bnds;
                build_hann_and_mel_tables(a_mel_bins_, h_win, h_mel, h_bnds);

                float* dw = static_cast<float*>(carve(h_win.size() * sizeof(float)));
                float* dm = static_cast<float*>(carve(h_mel.size() * sizeof(float)));
                int32_t* db = static_cast<int32_t*>(carve(h_bnds.size() * sizeof(int32_t)));
                stage_h2d(dw, h_win.data(), h_win.size() * sizeof(float));
                stage_h2d(dm, h_mel.data(), h_mel.size() * sizeof(float));
                stage_h2d(db, h_bnds.data(), h_bnds.size() * sizeof(int32_t));
                d_hann_win_   = dw;
                d_mel_fb_     = dm;
                d_mel_bounds_ = db;

                if (const TensorMeta* c0_tm = gguf_.find_tensor("a.conv1d.0.weight")) {
                    const int cout = static_cast<int>(c0_tm->dims[3]);
                    const float* src = reinterpret_cast<const float*>(gguf_.tensor_data(*c0_tm));
                    std::vector<float> trans(static_cast<size_t>(9) * cout);
                    for (int oc = 0; oc < cout; ++oc) {
                        for (int k = 0; k < 9; ++k) {
                            trans[static_cast<size_t>(k) * cout + oc] = src[static_cast<size_t>(oc) * 9 + k];
                        }
                    }
                    float* dst_c0 = static_cast<float*>(carve(trans.size() * sizeof(float)));
                    stage_h2d(dst_c0, trans.data(), trans.size() * sizeof(float));
                    d_a_conv0_w_t_ = dst_c0;
                }
                d_a_conv0_nw_ = upload_f32("a.conv1d.0.norm.weight");

                if (const TensorMeta* c1_tm = gguf_.find_tensor("a.conv1d.1.weight")) {
                    const int cin  = static_cast<int>(c1_tm->dims[2]);
                    const int cout = static_cast<int>(c1_tm->dims[3]);
                    const float* src = reinterpret_cast<const float*>(gguf_.tensor_data(*c1_tm));
                    std::vector<__half> perm_f16(static_cast<size_t>(cout) * 9 * cin);
                    for (int oc = 0; oc < cout; ++oc) {
                        for (int k = 0; k < 9; ++k) {
                            for (int ic = 0; ic < cin; ++ic) {
                                perm_f16[static_cast<size_t>(oc) * (9 * cin) + static_cast<size_t>(k) * cin + ic] =
                                    __float2half(src[(static_cast<size_t>(oc) * cin + ic) * 9 + k]);
                            }
                        }
                    }
                    __half* dst_c1 = static_cast<__half*>(carve(perm_f16.size() * sizeof(__half)));
                    stage_h2d(dst_c1, perm_f16.data(), perm_f16.size() * sizeof(__half));
                    d_a_conv1_w_f16_ = dst_c1;
                }
                d_a_conv1_nw_ = upload_f32("a.conv1d.1.norm.weight");

                d_a_in_proj_f16_ = upload_to_f16("a.input_projection.weight");
                a_in_proj_clamp_ = read_clamp("a.input_projection");

                a_layers_gpu_.resize(static_cast<size_t>(a_layers_));
                for (int il = 0; il < a_layers_; ++il) {
                    const std::string p = "a.blk." + std::to_string(il) + ".";
                    auto& L = a_layers_gpu_[static_cast<size_t>(il)];

                    L.ffn_norm_w      = upload_f32(p + "ffn_norm.weight");
                    L.ffn_up          = upload_linear_i8(p + "ffn_up");
                    L.ffn_down        = upload_linear_i8(p + "ffn_down");
                    L.ffn_post_norm_w = upload_f32(p + "ffn_post_norm.weight");

                    L.attn_pre_norm_w = upload_f32(p + "attn_pre_norm.weight");
                    const size_t dd = static_cast<size_t>(a_embd_) * a_embd_;
                    int8_t* w_qkv = static_cast<int8_t*>(carve(3 * dd * sizeof(int8_t)));
                    float*  s_qkv = static_cast<float*>(carve(static_cast<size_t>(3 * a_embd_) * sizeof(float)));
                    upload_to_i8_into(p + "attn_q.weight", w_qkv, s_qkv);
                    upload_to_i8_into(p + "attn_k.weight", w_qkv + dd, s_qkv + a_embd_);
                    upload_to_i8_into(p + "attn_v.weight", w_qkv + 2 * dd, s_qkv + 2 * a_embd_);
                    L.w_qkv_i8    = w_qkv;
                    L.w_qkv_scale = s_qkv;
                    L.q_clamp     = read_clamp(p + "attn_q");
                    L.k_clamp     = read_clamp(p + "attn_k");
                    L.v_clamp     = read_clamp(p + "attn_v");
                    L.qkv_same_in = (L.q_clamp.in_min == L.k_clamp.in_min && L.q_clamp.in_min == L.v_clamp.in_min &&
                                     L.q_clamp.in_max == L.k_clamp.in_max && L.q_clamp.in_max == L.v_clamp.in_max);

                    L.per_dim_scale_w  = upload_f32(p + "per_dim_scale.weight");
                    L.attn_out         = upload_linear_i8(p + "attn_out");
                    L.attn_post_norm_w = upload_f32(p + "attn_post_norm.weight");

                    L.norm_conv_w = upload_f32(p + "norm_conv.weight");
                    L.conv_pw1    = upload_linear_i8(p + "conv_pw1");

                    if (const TensorMeta* dw_tm = gguf_.find_tensor(p + "conv_dw.weight")) {
                        const int K_dw = static_cast<int>(dw_tm->dims[0]);
                        const int D_dw = static_cast<int>(dw_tm->dims[1]);
                        L.conv_dw_k = K_dw;
                        const float* src = reinterpret_cast<const float*>(gguf_.tensor_data(*dw_tm));
                        std::vector<float> trans(static_cast<size_t>(K_dw) * D_dw);
                        for (int d = 0; d < D_dw; ++d) {
                            for (int k = 0; k < K_dw; ++k) {
                                trans[static_cast<size_t>(k) * D_dw + d] = src[static_cast<size_t>(d) * K_dw + k];
                            }
                        }
                        float* dst_dw = static_cast<float*>(carve(trans.size() * sizeof(float)));
                        stage_h2d(dst_dw, trans.data(), trans.size() * sizeof(float));
                        L.conv_dw_t_w = dst_dw;
                    }
                    L.conv_norm_w = upload_f32(p + "conv_norm.weight");
                    L.conv_pw2    = upload_linear_i8(p + "conv_pw2");

                    L.ffn_norm_1_w      = upload_f32(p + "ffn_norm_1.weight");
                    L.ffn_up_1          = upload_linear_i8(p + "ffn_up_1");
                    L.ffn_down_1        = upload_linear_i8(p + "ffn_down_1");
                    L.ffn_post_norm_1_w = upload_f32(p + "ffn_post_norm_1.weight");
                    L.ln2_w             = upload_f32(p + "ln2.weight");
                }

                if (a_has_pre_out_) {
                    d_a_pre_out_f16_  = upload_to_f16("a.pre_encode.out.weight");
                    d_a_pre_out_bias_ = upload_f32("a.pre_encode.out.bias");
                    a_pre_out_clamp_  = read_clamp("a.pre_encode.out");
                }
                d_a_mm_proj_f16_ = upload_to_f16("mm.a.input_projection.weight");
                a_mm_proj_clamp_ = read_clamp("mm.a.input_projection");
            }

            SONIC_CUDA_CHECK(cudaStreamSynchronize(s));
            // Free 64 MiB GPU raw staging & 64 MiB pinned staging immediately before scratch/graph allocation!
            d_raw_tmp.free();
            h_stage[0].free();
            h_stage[1].free();
            stage_ev[0].destroy();
            stage_ev[1].destroy();

            // Preallocate persistent scratch, auto-tune all 9 cublasLt INT8 shapes, and pre-capture default CUDA Graphs!
            if (has_vision_) {
                const int nx = v_img_size_ / v_patch_size_;
                const int ny = v_img_size_ / v_patch_size_;
                const int N  = nx * ny;
                const int N_pad = (N + 15) & ~15;
                const int km = (nx % v_merge_ == 0 && ny % v_merge_ == 0) ? v_merge_ : 1;
                const int n_out = (nx / km) * (ny / km);
                const size_t max_img_bytes = static_cast<size_t>(std::max(v_img_size_ * v_img_size_, 512 * 512)) * 3 * sizeof(float);
                h_img_pinned_.allocate(static_cast<size_t>(v_img_size_) * v_img_size_ * 3 * sizeof(float));
                d_v_img_in_.allocate(max_img_bytes);
                ensure_vision_scratch(N, n_out);

                const float fa = 1.0f, fb = 0.0f;
                const __half ha = __float2half(1.0f), hb = __float2half(0.0f);
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, v_embd_, N_pad, 3 * v_patch_size_ * v_patch_size_,
                    &fa, d_v_patch_w_f16_, CUDA_R_16F, 3 * v_patch_size_ * v_patch_size_,
                    d_v_patch_f16_, CUDA_R_16F, 3 * v_patch_size_ * v_patch_size_,
                    &fb, d_v_x_, CUDA_R_32F, v_embd_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, proj_dim_, (n_out + 15) & ~15, v_embd_,
                    &fa, d_v_mm_proj_f16_, CUDA_R_16F, v_embd_,
                    d_v_patch_f16_, CUDA_R_16F, v_embd_,
                    &fb, d_v_graph_out_, CUDA_R_32F, proj_dim_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                const int hd_w = v_embd_ / v_heads_;
                SONIC_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, N_pad, N_pad, hd_w,
                    &ha, d_v_k_bh_, CUDA_R_16F, hd_w, static_cast<long long>(N_pad) * hd_w,
                    d_v_q_bh_, CUDA_R_16F, hd_w, static_cast<long long>(N_pad) * hd_w,
                    &hb, d_v_attn_p_, CUDA_R_16F, N_pad, static_cast<long long>(N_pad) * N_pad,
                    v_heads_, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                SONIC_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas_.get(), CUBLAS_OP_N, CUBLAS_OP_N, hd_w, N_pad, N_pad,
                    &ha, d_v_v_bh_, CUDA_R_16F, hd_w, static_cast<long long>(N_pad) * hd_w,
                    d_v_attn_p_, CUDA_R_16F, N_pad, static_cast<long long>(N_pad) * N_pad,
                    &hb, d_v_o_f16_, CUDA_R_16F, hd_w, static_cast<long long>(N_pad) * hd_w,
                    v_heads_, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                if (v_layers_ > 0) {
                    const auto& L0 = v_layers_gpu_[0];
                    get_or_tune_lt_i8(N_pad, 3 * v_embd_, v_embd_, L0.w_qkv_i8, d_v_act_i8_, d_v_i32_, s);
                    get_or_tune_lt_i8(N_pad, v_embd_, v_embd_, L0.attn_out.w_i8, d_v_act_i8_, d_v_i32_, s);
                    get_or_tune_lt_i8(N_pad, 2 * v_ffn_, v_embd_, L0.w_gate_up_i8, d_v_act_i8_, d_v_i32_, s);
                    get_or_tune_lt_i8(N_pad, v_embd_, v_ffn_, L0.ffn_down.w_i8, d_v_act_i8_, d_v_i32_, s);
                }

                // Pre-capture default 224x224 Vision CUDA Graph so first call has 0ms capture overhead!
                const uint64_t gkey = (static_cast<uint64_t>(v_img_size_) << 48) ^
                                      (static_cast<uint64_t>(v_img_size_) << 32) ^
                                      (static_cast<uint64_t>(nx) << 16) ^
                                      static_cast<uint64_t>(ny);
                auto& cg = v_graphs_[gkey];
                SONIC_CUDA_CHECK(cudaStreamSynchronize(s));
                SONIC_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
                record_vision_body(v_img_size_, v_img_size_, v_img_size_, v_img_size_,
                                   nx, ny, N, N_pad, km, n_out, s);
                SONIC_CUDA_CHECK(cudaStreamEndCapture(s, &cg.graph));
                SONIC_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                SONIC_CUDA_CHECK(cudaGraphLaunch(cg.exec, s));
            }

            if (has_audio_) {
                ensure_audio_scratch(208, 33600);
                // Tune & pre-capture standard 2.0s 16kHz (n_frames = 200 -> T = 50) Audio CUDA Graph!
                const int nf_def = 200;
                const int t1 = (nf_def + 1) / 2;
                const int f1 = (a_mel_bins_ + 1) / 2;
                const int T  = (t1 + 1) / 2;
                const int f2 = (f1 + 1) / 2;
                const int T_pad = (T + 15) & ~15;
                const int m_conv1_pad = (T * f2 + 15) & ~15;
                const int k_conv1 = 9 * a_conv1_cin_;

                const float fa = 1.0f, fb = 0.0f;
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, a_conv1_cout_, m_conv1_pad, k_conv1,
                    &fa, d_a_conv1_w_f16_, CUDA_R_16F, k_conv1,
                    d_a_im2col_f16_, CUDA_R_16F, k_conv1,
                    &fb, d_a_conv1_f32_, CUDA_R_32F, a_conv1_cout_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, a_embd_, T_pad, f2 * a_conv1_cout_,
                    &fa, d_a_in_proj_f16_, CUDA_R_16F, f2 * a_conv1_cout_,
                    d_a_cur_f16_, CUDA_R_16F, f2 * a_conv1_cout_,
                    &fb, d_a_x_, CUDA_R_32F, a_embd_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, proj_dim_, T_pad, a_mid_dim_,
                    &fa, d_a_mm_proj_f16_, CUDA_R_16F, a_mid_dim_,
                    d_a_mid_f16_, CUDA_R_16F, a_mid_dim_,
                    &fb, d_a_graph_out_, CUDA_R_32F, proj_dim_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                if (a_layers_ > 0) {
                    const auto& L0 = a_layers_gpu_[0];
                    get_or_tune_lt_i8(T, a_ffn_, a_embd_, L0.ffn_up.w_i8, d_a_act_i8_, d_a_i32_, s);
                    get_or_tune_lt_i8(T, a_embd_, a_ffn_, L0.ffn_down.w_i8, d_a_act_i8_, d_a_i32_, s);
                    get_or_tune_lt_i8(T, 3 * a_embd_, a_embd_, L0.w_qkv_i8, d_a_act_i8_, d_a_i32_, s);
                    get_or_tune_lt_i8(T, 2 * a_embd_, a_embd_, L0.conv_pw1.w_i8, d_a_act_i8_, d_a_i32_, s);
                    get_or_tune_lt_i8(T, a_embd_, a_embd_, L0.attn_out.w_i8, d_a_act_i8_, d_a_i32_, s);
                }

                auto& cg = a_graphs_[nf_def];
                SONIC_CUDA_CHECK(cudaStreamSynchronize(s));
                SONIC_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
                record_audio_body(nf_def, t1, f1, T, f2, T_pad, s);
                SONIC_CUDA_CHECK(cudaStreamEndCapture(s, &cg.graph));
                SONIC_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
                SONIC_CUDA_CHECK(cudaGraphLaunch(cg.exec, s));
            }

            SONIC_CUDA_CHECK(cudaStreamSynchronize(s));
            preloaded = true;
            } catch (...) {
                destroy_graphs();
                for (auto& kv : lt_i8_plans_) {
                    if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
                    if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
                    if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
                    if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
                }
                lt_i8_plans_.clear();
                d_weight_pool_.free();
                v_layers_gpu_.clear();
                a_layers_gpu_.clear();
                d_v_img_in_.free();
                d_v_scratch_.free();
                v_scratch_N_ = 0;
                v_scratch_nout_ = 0;
                d_a_pcm_in_.free();
                d_a_scratch_.free();
                a_scratch_frames_ = 0;
                preloaded = false;
            }
        }
        if (preloaded) {
            fast_gpu_ready_ = true;
        } else {
            f16_w_scratch_.allocate(16ULL * 1024 * 1024);
            f16_x_scratch_.allocate(8ULL * 1024 * 1024);
            host_stage_.allocate(16ULL * 1024 * 1024);
            fast_gpu_ready_ = false;
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(10, e.what());
    }
    return Status::Ok();
}

void Gemma4Multimodal::ensure_vision_scratch(int N, int n_out) {
    if (N <= v_scratch_N_ && n_out <= v_scratch_nout_ && d_v_scratch_) return;
    destroy_graphs();

    const int N_pad     = (N + 15) & ~15;
    const int n_out_pad = (n_out + 15) & ~15;
    const int K_patch   = 3 * v_patch_size_ * v_patch_size_;
    const int D         = v_embd_;
    const int FFN       = v_ffn_;
    const int H         = v_heads_;
    const int max_act_k = std::max(D, FFN);
    const int max_i32_n = std::max(3 * D, 2 * FFN);

    size_t total = 0;
    const size_t b_patch = align256(static_cast<size_t>(std::max(N_pad, n_out_pad)) * std::max(K_patch, D) * sizeof(__half)); total += b_patch;
    const size_t b_x     = align256(static_cast<size_t>(N_pad) * D * sizeof(float));          total += b_x;
    const size_t b_i8    = align256(static_cast<size_t>(N_pad) * max_act_k * sizeof(int8_t)); total += b_i8;
    const size_t b_xsc   = align256(static_cast<size_t>(N_pad) * sizeof(float));              total += b_xsc;
    const size_t b_i32   = align256(static_cast<size_t>(N_pad) * max_i32_n * sizeof(int32_t)); total += b_i32;
    const size_t b_qbh   = align256(static_cast<size_t>(N_pad) * D * sizeof(__half));         total += b_qbh;
    const size_t b_kbh   = align256(static_cast<size_t>(N_pad) * D * sizeof(__half));         total += b_kbh;
    const size_t b_vbh   = align256(static_cast<size_t>(N_pad) * D * sizeof(__half));         total += b_vbh;
    const size_t b_attns = 256;                                                                total += b_attns;
    const size_t b_attnp = align256(static_cast<size_t>(H) * N_pad * N_pad * sizeof(__half));  total += b_attnp;
    const size_t b_of16  = align256(static_cast<size_t>(N_pad) * D * sizeof(__half));         total += b_of16;
    const size_t b_out   = align256(static_cast<size_t>(n_out_pad) * proj_dim_ * sizeof(float)); total += b_out;

    d_v_scratch_.allocate(total);
    d_v_scratch_.zero(capture_stream_.get());
    SONIC_CUDA_CHECK(cudaStreamSynchronize(capture_stream_.get()));

    uint8_t* p = d_v_scratch_.as<uint8_t>();
    auto next = [&](size_t nb) -> void* { void* r = p; p += nb; return r; };

    d_v_patch_f16_ = static_cast<__half*>(next(b_patch));
    d_v_x_         = static_cast<float*>(next(b_x));
    d_v_act_i8_    = static_cast<int8_t*>(next(b_i8));
    d_v_x_scale_   = static_cast<float*>(next(b_xsc));
    d_v_i32_       = static_cast<int32_t*>(next(b_i32));
    d_v_q_bh_      = static_cast<__half*>(next(b_qbh));
    d_v_k_bh_      = static_cast<__half*>(next(b_kbh));
    d_v_v_bh_      = static_cast<__half*>(next(b_vbh));
    d_v_attn_s_    = static_cast<float*>(next(b_attns));
    d_v_attn_p_    = static_cast<__half*>(next(b_attnp));
    d_v_o_f16_     = static_cast<__half*>(next(b_of16));
    d_v_graph_out_ = static_cast<float*>(next(b_out));

    v_scratch_N_ = N;
    v_scratch_nout_ = n_out;
}

void Gemma4Multimodal::ensure_audio_scratch(int n_frames, int max_samples) {
    const size_t pcm_bytes = align256(static_cast<size_t>(max_samples) * sizeof(float));
    if (h_pcm_pinned_.size() < pcm_bytes) h_pcm_pinned_.allocate(pcm_bytes);
    if (d_a_pcm_in_.size() < pcm_bytes) {
        for (auto& kv : a_graphs_) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        a_graphs_.clear();
        d_a_pcm_in_.allocate(pcm_bytes);
    }

    if (n_frames <= a_scratch_frames_ && d_a_scratch_) return;
    for (auto& kv : a_graphs_) {
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    a_graphs_.clear();

    const int t1 = (n_frames + 1) / 2;
    const int f1 = (a_mel_bins_ + 1) / 2;
    const int T  = (t1 + 1) / 2;
    const int T_pad = (T + 15) & ~15;
    const int D = a_embd_;
    const int max_act_k = std::max(D, a_ffn_);
    const int max_i32_n = std::max({a_ffn_, 3 * D, 2 * D});

    size_t total = 0;
    const int m_conv1_pad = (T * ((f1 + 1) / 2) + 15) & ~15;
    const int f2_sc = (f1 + 1) / 2;
    const size_t b_mel  = align256(static_cast<size_t>(n_frames) * a_mel_bins_ * sizeof(float));          total += b_mel;
    const size_t b_h1   = align256(static_cast<size_t>(t1) * f1 * a_conv0_cout_ * sizeof(__half));        total += b_h1;
    const size_t b_im2  = align256(static_cast<size_t>(m_conv1_pad) * 9 * a_conv1_cin_ * sizeof(__half)); total += b_im2;
    const size_t b_c1f  = align256(static_cast<size_t>(m_conv1_pad) * a_conv1_cout_ * sizeof(float));     total += b_c1f;
    const size_t b_cur  = align256(static_cast<size_t>(T_pad) * std::max(D, f2_sc * a_conv1_cout_) * sizeof(__half)); total += b_cur;
    const size_t b_x    = align256(static_cast<size_t>(T_pad) * D * sizeof(float));                       total += b_x;
    const size_t b_i8   = align256(static_cast<size_t>(T_pad) * max_act_k * sizeof(int8_t));              total += b_i8;
    const size_t b_xsc  = align256(static_cast<size_t>(T_pad) * sizeof(float));                           total += b_xsc;
    const size_t b_i32  = align256(static_cast<size_t>(T_pad) * max_i32_n * sizeof(int32_t));             total += b_i32;
    const size_t b_midf = align256(static_cast<size_t>(T_pad) * a_mid_dim_ * sizeof(float));              total += b_midf;
    const size_t b_midh = align256(static_cast<size_t>(T_pad) * a_mid_dim_ * sizeof(__half));             total += b_midh;
    const size_t b_out  = align256(static_cast<size_t>(T_pad) * proj_dim_ * sizeof(float));               total += b_out;

    d_a_scratch_.allocate(total);
    d_a_scratch_.zero(capture_stream_.get());
    SONIC_CUDA_CHECK(cudaStreamSynchronize(capture_stream_.get()));

    uint8_t* p = d_a_scratch_.as<uint8_t>();
    auto next = [&](size_t nb) -> void* { void* r = p; p += nb; return r; };

    d_a_mel_        = static_cast<float*>(next(b_mel));
    d_a_h1_f16_     = static_cast<__half*>(next(b_h1));
    d_a_im2col_f16_ = static_cast<__half*>(next(b_im2));
    d_a_conv1_f32_  = static_cast<float*>(next(b_c1f));
    d_a_cur_f16_    = static_cast<__half*>(next(b_cur));
    d_a_x_          = static_cast<float*>(next(b_x));
    d_a_act_i8_     = static_cast<int8_t*>(next(b_i8));
    d_a_x_scale_    = static_cast<float*>(next(b_xsc));
    d_a_i32_        = static_cast<int32_t*>(next(b_i32));
    d_a_qkv_f32_    = nullptr;
    d_a_mid_f32_    = static_cast<float*>(next(b_midf));
    d_a_mid_f16_    = static_cast<__half*>(next(b_midh));
    d_a_graph_out_  = static_cast<float*>(next(b_out));

    a_scratch_frames_ = n_frames;
}

void Gemma4Multimodal::record_vision_body(int src_w, int src_h, int dst_w, int dst_h,
                                          int nx, int ny, int N, int N_pad,
                                          int k_merge, int n_out, cudaStream_t s) {
    const int P   = v_patch_size_;
    const int D   = v_embd_;
    const int FFN = v_ffn_;
    const int H   = v_heads_;
    const int hd  = D / H;
    const int K_patch = 3 * P * P;
    const int n_out_pad = (n_out + 15) & ~15;
    const int row_threads = (D == 768) ? 192 : 256;

    cublas_.set_stream(s);
    const float f_alpha = 1.0f, f_beta = 0.0f;

    // 0. GPU Bilinear Resize (when src != dst) + Scale (2*x - 1) + Patch im2col -> d_v_patch_f16_
    kernel_vit_im2col_patch_f16<<<N, 256, 0, s>>>(
        d_v_img_in_.as<float>(), d_v_patch_f16_,
        src_w, src_h, dst_w, dst_h, P, nx, ny);

    // 1. Patch Conv2D as Aligned Tensor Core GEMM (N_pad % 16 == 0!) -> d_v_x_ [N, D]
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
        D, N_pad, K_patch,
        &f_alpha,
        d_v_patch_w_f16_, CUDA_R_16F, K_patch,
        d_v_patch_f16_, CUDA_R_16F, K_patch,
        &f_beta,
        d_v_x_, CUDA_R_32F, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 2. Add 2D Position Embeddings + Layer 0 ln1 RMSNorm + QKV Input Clamp + INT8 Quant -> d_v_act_i8_
    const auto& L0 = v_layers_gpu_[0];
    kernel_vit_pos_add_ln1_clamp_quant_i8<<<N, row_threads, 0, s>>>(
        d_v_x_, d_v_pos_w_f16_, L0.ln1_w, d_v_act_i8_, d_v_x_scale_,
        N, nx, D, v_pos_size_, v_eps_,
        L0.q_clamp.has_in ? L0.q_clamp.in_min : -1e30f,
        L0.q_clamp.has_in ? L0.q_clamp.in_max : 1e30f);

    // 3. 16 Vision Transformer Layers (106+ TOPS INT8 cublasLt + 60 TFLOP/s 16-Aligned Batched FP16 TC Attention!)
    const __half h_alpha = __float2half(1.0f), h_beta = __float2half(0.0f);
    for (int il = 0; il < v_layers_; ++il) {
        const auto& L = v_layers_gpu_[static_cast<size_t>(il)];

        if (L.qkv_same_in) {
            launch_gemm_i8(L.w_qkv_i8, d_v_act_i8_, d_v_i32_, N_pad, 3 * D, D, s);
        } else {
            const size_t dd = static_cast<size_t>(D) * D;
            const ClampRange qc[3] = {L.q_clamp, L.k_clamp, L.v_clamp};
            const int32_t ia = 1, ib = 0;
            for (int m = 0; m < 3; ++m) {
                kernel_rmsnorm_clamp_quant_i8<<<N, row_threads, 0, s>>>(
                    d_v_x_, L.ln1_w, d_v_act_i8_, d_v_x_scale_, N, D, v_eps_,
                    qc[m].has_in ? qc[m].in_min : -1e30f,
                    qc[m].has_in ? qc[m].in_max : 1e30f);
                cublas_.set_stream(s);
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                    D, N_pad, D,
                    &ia,
                    L.w_qkv_i8 + static_cast<size_t>(m) * dd, CUDA_R_8I, D,
                    d_v_act_i8_, CUDA_R_8I, D,
                    &ib,
                    d_v_i32_ + static_cast<size_t>(m) * D, CUDA_R_32I, 3 * D,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }

        // Fused QKV Dequant + Out Clamp + Per-Head RMSNorm + 2D NeoX RoPE + [H, N_pad, hd] Transpose
        if (hd == 64) {
            dim3 qgrid(static_cast<unsigned>(N), static_cast<unsigned>(H));
            kernel_vit_dequant_qkv_norm_rope_transpose_hd64<<<qgrid, 96, 0, s>>>(
                d_v_i32_, d_v_x_scale_, L.w_qkv_scale, L.q_norm_w, L.k_norm_w,
                d_v_q_bh_, d_v_k_bh_, d_v_v_bh_,
                N, N_pad, nx, H, v_eps_,
                L.q_clamp.has_out ? L.q_clamp.out_min : -1e30f, L.q_clamp.has_out ? L.q_clamp.out_max : 1e30f,
                L.k_clamp.has_out ? L.k_clamp.out_min : -1e30f, L.k_clamp.has_out ? L.k_clamp.out_max : 1e30f,
                L.v_clamp.has_out ? L.v_clamp.out_min : -1e30f, L.v_clamp.has_out ? L.v_clamp.out_max : 1e30f);
        } else {
            dim3 qgrid(static_cast<unsigned>(N), static_cast<unsigned>(H), 3u);
            kernel_vit_dequant_qkv_norm_rope_transpose_generic<<<qgrid, 128, 0, s>>>(
                d_v_i32_, d_v_x_scale_, L.w_qkv_scale, L.q_norm_w, L.k_norm_w,
                d_v_q_bh_, d_v_k_bh_, d_v_v_bh_,
                N, N_pad, nx, H, hd, v_eps_,
                L.q_clamp.has_out ? L.q_clamp.out_min : -1e30f, L.q_clamp.has_out ? L.q_clamp.out_max : 1e30f,
                L.k_clamp.has_out ? L.k_clamp.out_min : -1e30f, L.k_clamp.has_out ? L.k_clamp.out_max : 1e30f,
                L.v_clamp.has_out ? L.v_clamp.out_min : -1e30f, L.v_clamp.has_out ? L.v_clamp.out_max : 1e30f);
        }

        // 16-Aligned 60 TFLOP/s FP16 Tensor Core Batched Attention + Fused Transpose+Clamp+INT8 Quant!
        const float wo_in_min = L.attn_out.clamp.has_in ? L.attn_out.clamp.in_min : -1e30f;
        const float wo_in_max = L.attn_out.clamp.has_in ? L.attn_out.clamp.in_max : 1e30f;
        cublas_.set_stream(s);
        const long long stride_qkv = static_cast<long long>(N_pad) * hd;
        const long long stride_sp  = static_cast<long long>(N_pad) * N_pad;
        SONIC_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
            N_pad, N_pad, hd,
            &h_alpha,
            d_v_k_bh_, CUDA_R_16F, hd, stride_qkv,
            d_v_q_bh_, CUDA_R_16F, hd, stride_qkv,
            &h_beta,
            d_v_attn_p_, CUDA_R_16F, N_pad, stride_sp,
            H, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        kernel_softmax_rows_f16_padded<<<H * N, 128, 0, s>>>(
            d_v_attn_p_, H, N, N_pad);

        SONIC_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas_.get(), CUBLAS_OP_N, CUBLAS_OP_N,
            hd, N_pad, N_pad,
            &h_alpha,
            d_v_v_bh_, CUDA_R_16F, hd, stride_qkv,
            d_v_attn_p_, CUDA_R_16F, N_pad, stride_sp,
            &h_beta,
            d_v_o_f16_, CUDA_R_16F, hd, stride_qkv,
            H, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        kernel_vit_transpose_o_clamp_quant_i8<<<N, row_threads, 0, s>>>(
            d_v_o_f16_, d_v_act_i8_, d_v_x_scale_, N, N_pad, H, hd, wo_in_min, wo_in_max);

        // attn_out GEMM + Seam (Out Clamp + Post-Norm + Residual Add + ln2 + Gate/Up Clamp + INT8 Quant)
        launch_gemm_i8(L.attn_out.w_i8, d_v_act_i8_, d_v_i32_, N_pad, D, D, s);
        kernel_vit_seam_res_prenorm_quant_i8<<<N, row_threads, 0, s>>>(
            d_v_i32_, d_v_x_scale_, L.attn_out.w_scale,
            L.attn_post_norm_w, d_v_x_,
            L.ln2_w, d_v_act_i8_, d_v_x_scale_,
            N, D, v_eps_,
            L.attn_out.clamp.has_out ? L.attn_out.clamp.out_min : -1e30f,
            L.attn_out.clamp.has_out ? L.attn_out.clamp.out_max : 1e30f,
            L.gate_clamp.has_in ? L.gate_clamp.in_min : -1e30f,
            L.gate_clamp.has_in ? L.gate_clamp.in_max : 1e30f);

        // Fused Gate + Up GEMM ([2 * FFN, D])
        if (L.gu_same_in) {
            launch_gemm_i8(L.w_gate_up_i8, d_v_act_i8_, d_v_i32_, N_pad, 2 * FFN, D, s);
        } else {
            const size_t fd = static_cast<size_t>(FFN) * D;
            const int32_t ia = 1, ib = 0;
            cublas_.set_stream(s);
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                FFN, N_pad, D,
                &ia, L.w_gate_up_i8, CUDA_R_8I, D, d_v_act_i8_, CUDA_R_8I, D,
                &ib, d_v_i32_, CUDA_R_32I, 2 * FFN,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            kernel_rmsnorm_clamp_quant_i8<<<N, row_threads, 0, s>>>(
                d_v_x_, L.ln2_w, d_v_act_i8_, d_v_x_scale_, N, D, v_eps_,
                L.up_clamp.has_in ? L.up_clamp.in_min : -1e30f,
                L.up_clamp.has_in ? L.up_clamp.in_max : 1e30f);
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                FFN, N_pad, D,
                &ia, L.w_gate_up_i8 + fd, CUDA_R_8I, D, d_v_act_i8_, CUDA_R_8I, D,
                &ib, d_v_i32_ + FFN, CUDA_R_32I, 2 * FFN,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        // Fused Gate/Up Dequant + Out Clamp + GeGLU + Down Input Clamp + INT8 Quant
        kernel_vit_dequant_geglu_clamp_quant_i8<<<N, 256, 0, s>>>(
            d_v_i32_, d_v_x_scale_, L.w_gate_up_scale,
            d_v_act_i8_, d_v_x_scale_, N, FFN,
            L.gate_clamp.has_out ? L.gate_clamp.out_min : -1e30f,
            L.gate_clamp.has_out ? L.gate_clamp.out_max : 1e30f,
            L.up_clamp.has_out ? L.up_clamp.out_min : -1e30f,
            L.up_clamp.has_out ? L.up_clamp.out_max : 1e30f,
            L.ffn_down.clamp.has_in ? L.ffn_down.clamp.in_min : -1e30f,
            L.ffn_down.clamp.has_in ? L.ffn_down.clamp.in_max : 1e30f);

        // ffn_down GEMM + Seam
        launch_gemm_i8(L.ffn_down.w_i8, d_v_act_i8_, d_v_i32_, N_pad, D, FFN, s);

        const bool has_next = (il + 1 < v_layers_);
        const auto* NL = has_next ? &v_layers_gpu_[static_cast<size_t>(il + 1)] : nullptr;
        kernel_vit_seam_res_prenorm_quant_i8<<<N, row_threads, 0, s>>>(
            d_v_i32_, d_v_x_scale_, L.ffn_down.w_scale,
            L.ffn_post_norm_w, d_v_x_,
            has_next ? NL->ln1_w : nullptr,
            has_next ? d_v_act_i8_ : nullptr,
            has_next ? d_v_x_scale_ : nullptr,
            N, D, v_eps_,
            L.ffn_down.clamp.has_out ? L.ffn_down.clamp.out_min : -1e30f,
            L.ffn_down.clamp.has_out ? L.ffn_down.clamp.out_max : 1e30f,
            (has_next && NL->q_clamp.has_in) ? NL->q_clamp.in_min : -1e30f,
            (has_next && NL->q_clamp.has_in) ? NL->q_clamp.in_max : 1e30f);
    }

    // 4. Fused 2D Average Pool + sqrt(D) + Pre-Proj RMSNorm + Input Clamp -> d_v_patch_f16_
    kernel_vit_pool2d_rmsnorm_f16<<<n_out, row_threads, 0, s>>>(
        d_v_x_, d_v_patch_f16_, nx, ny, D, k_merge, std::sqrt(static_cast<float>(D)), v_eps_,
        v_mm_proj_clamp_.has_in ? v_mm_proj_clamp_.in_min : -1e30f,
        v_mm_proj_clamp_.has_in ? v_mm_proj_clamp_.in_max : 1e30f);

    // 5. Final Multimodal Input Projection [n_out_pad, D] -> [n_out_pad, proj_dim_] F32 (16-aligned Tensor Cores!)
    cublas_.set_stream(s);
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
        proj_dim_, n_out_pad, D,
        &f_alpha,
        d_v_mm_proj_f16_, CUDA_R_16F, D,
        d_v_patch_f16_, CUDA_R_16F, D,
        &f_beta,
        d_v_graph_out_, CUDA_R_32F, proj_dim_,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (v_mm_proj_clamp_.has_out) {
        const int64_t nel = static_cast<int64_t>(n_out) * proj_dim_;
        kernel_clamp_inplace_f32<<<static_cast<int>((nel + 255) / 256), 256, 0, s>>>(
            d_v_graph_out_, v_mm_proj_clamp_.out_min, v_mm_proj_clamp_.out_max, nel);
    }
}

void Gemma4Multimodal::record_audio_body(int n_frames, int t1, int f1, int T, int f2, int T_pad, cudaStream_t s) {
    const int D   = a_embd_;
    const int FFN = a_ffn_;
    const int H   = a_heads_;
    const int hd  = D / H;
    const float q_scale = (1.0f / std::sqrt(static_cast<float>(hd))) / std::log(2.0f);
    const float k_scale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);

    cublas_.set_stream(s);
    const float f_alpha = 1.0f, f_beta = 0.0f;

    auto gemm_i8 = [&](const int8_t* w_i8, int N, int K) {
        launch_gemm_i8(w_i8, d_a_act_i8_, d_a_i32_, T, N, K, s);
    };

    // 1. Single-launch GPU 512-pt FFT + 128-bin Mel Filterbank + log(e + 1e-3f)
    kernel_log_mel_512<<<n_frames, 256, 0, s>>>(
        d_a_pcm_in_.as<float>(), d_hann_win_, d_mel_fb_, d_mel_bounds_,
        d_a_mel_, n_frames, a_mel_bins_);

    // 2. 2x Stride-2 Conv2D + LayerNorm + ReLU Subsampling (8-Warp Zero-Barrier Conv0 + Tensor Core Conv1 GEMM!)
    const int n_conv0_pos = t1 * f1;
    const int conv0_grid  = (a_conv0_cout_ == 128) ? ((n_conv0_pos + 7) / 8) : n_conv0_pos;
    const int conv0_blk   = (a_conv0_cout_ == 128) ? 256 : 128;
    kernel_audio_conv0_s2_ln_relu_f16<<<conv0_grid, conv0_blk, 0, s>>>(
        d_a_mel_, d_a_conv0_w_t_, d_a_conv0_nw_, d_a_h1_f16_,
        n_frames, a_mel_bins_, t1, f1, a_conv0_cout_, a_eps_);

    const int n_conv1_pos = T * f2;
    const int m_conv1_pad = (n_conv1_pos + 15) & ~15;
    const int k_conv1     = 9 * a_conv1_cin_;
    kernel_audio_conv1_im2col_f16<<<n_conv1_pos, 160, 0, s>>>(
        d_a_h1_f16_, d_a_im2col_f16_, t1, f1, a_conv1_cin_, T, f2);

    cublas_.set_stream(s);
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
        a_conv1_cout_, m_conv1_pad, k_conv1,
        &f_alpha,
        d_a_conv1_w_f16_, CUDA_R_16F, k_conv1,
        d_a_im2col_f16_, CUDA_R_16F, k_conv1,
        &f_beta,
        d_a_conv1_f32_, CUDA_R_32F, a_conv1_cout_,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    const int conv1_ln_grid = (a_conv1_cout_ == 32) ? ((n_conv1_pos + 7) / 8) : n_conv1_pos;
    kernel_audio_conv1_ln_relu_f16<<<conv1_ln_grid, 256, 0, s>>>(
        d_a_conv1_f32_, d_a_conv1_nw_, d_a_cur_f16_,
        n_conv1_pos, a_conv1_cout_, a_eps_,
        a_in_proj_clamp_.has_in ? a_in_proj_clamp_.in_min : -1e30f,
        a_in_proj_clamp_.has_in ? a_in_proj_clamp_.in_max : 1e30f);

    // 3. Initial Audio Input Projection [T_pad, f2*c2] -> d_a_x_ [T_pad, D] (16-aligned Tensor Cores!)
    cublas_.set_stream(s);
    SONIC_CUBLAS_CHECK(cublasGemmEx(
        cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
        D, T_pad, f2 * a_conv1_cout_,
        &f_alpha,
        d_a_in_proj_f16_, CUDA_R_16F, f2 * a_conv1_cout_,
        d_a_cur_f16_, CUDA_R_16F, f2 * a_conv1_cout_,
        &f_beta,
        d_a_x_, CUDA_R_32F, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (a_in_proj_clamp_.has_out) {
        const int64_t nel = static_cast<int64_t>(T) * D;
        kernel_clamp_inplace_f32<<<static_cast<int>((nel + 255) / 256), 256, 0, s>>>(
            d_a_x_, a_in_proj_clamp_.out_min, a_in_proj_clamp_.out_max, nel);
    }

    if (a_layers_ > 0) {
        const auto& L0 = a_layers_gpu_[0];
        kernel_rmsnorm_clamp_quant_i8<<<T, 256, 0, s>>>(
            d_a_x_, L0.ffn_norm_w, d_a_act_i8_, d_a_x_scale_,
            T, D, a_eps_,
            L0.ffn_up.clamp.has_in ? L0.ffn_up.clamp.in_min : -1e30f,
            L0.ffn_up.clamp.has_in ? L0.ffn_up.clamp.in_max : 1e30f);
    }

    // 4. 12 Audio Conformer Layers (Co-Resident Single-Barrier Seam + 2-Token FFN/ConformerAttn/DWConv!)
    const int ffn_grid  = std::max(1, (T + 1) / 2);
    const int seam_grid = std::max(1, T);
    const int span_grid = std::max(1, (T + 1) / 2);
    const size_t dyn_attn_smem = (H == 8 && hd == 128) ? 0 : (static_cast<size_t>(D) * sizeof(float));
    for (int il = 0; il < a_layers_; ++il) {
        const auto& L = a_layers_gpu_[static_cast<size_t>(il)];

        // --- Half-Step FFN 1 ---
        gemm_i8(L.ffn_up.w_i8, FFN, D);
        kernel_audio_dequant_silu_clamp_quant_i8<<<ffn_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.ffn_up.w_scale,
            d_a_act_i8_, d_a_x_scale_, T, FFN,
            L.ffn_up.clamp.has_out ? L.ffn_up.clamp.out_min : -1e30f,
            L.ffn_up.clamp.has_out ? L.ffn_up.clamp.out_max : 1e30f,
            L.ffn_down.clamp.has_in ? L.ffn_down.clamp.in_min : -1e30f,
            L.ffn_down.clamp.has_in ? L.ffn_down.clamp.in_max : 1e30f);

        gemm_i8(L.ffn_down.w_i8, D, FFN);
        kernel_audio_seam_res_prenorm_quant<<<seam_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.ffn_down.w_scale,
            L.ffn_post_norm_w, L.ffn_post_norm_w != nullptr, 0.5f, nullptr,
            d_a_x_, L.attn_pre_norm_w, d_a_act_i8_, d_a_x_scale_, nullptr,
            T, D, a_eps_,
            L.ffn_down.clamp.has_out ? L.ffn_down.clamp.out_min : -1e30f,
            L.ffn_down.clamp.has_out ? L.ffn_down.clamp.out_max : 1e30f,
            L.q_clamp.has_in ? L.q_clamp.in_min : -1e30f,
            L.q_clamp.has_in ? L.q_clamp.in_max : 1e30f);

        // --- Local Self-Attention (window=12, softcap=50) ---
        if (L.qkv_same_in) {
            gemm_i8(L.w_qkv_i8, 3 * D, D);
        } else {
            const size_t dd = static_cast<size_t>(D) * D;
            const ClampRange qc[3] = {L.q_clamp, L.k_clamp, L.v_clamp};
            const int32_t ia = 1, ib = 0;
            for (int m = 0; m < 3; ++m) {
                kernel_rmsnorm_clamp_quant_i8<<<T, 256, 0, s>>>(
                    d_a_x_, L.attn_pre_norm_w, d_a_act_i8_, d_a_x_scale_,
                    T, D, a_eps_,
                    qc[m].has_in ? qc[m].in_min : -1e30f,
                    qc[m].has_in ? qc[m].in_max : 1e30f);
                cublas_.set_stream(s);
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                    D, T_pad, D,
                    &ia,
                    L.w_qkv_i8 + static_cast<size_t>(m) * dd, CUDA_R_8I, D,
                    d_a_act_i8_, CUDA_R_8I, D,
                    &ib,
                    d_a_i32_ + static_cast<size_t>(m) * D, CUDA_R_32I, 3 * D,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }

        kernel_audio_qkv_conformer_attn_quant_i8<<<span_grid, 256, dyn_attn_smem, s>>>(
            d_a_i32_, d_a_x_scale_, L.w_qkv_scale, L.per_dim_scale_w,
            d_a_act_i8_, d_a_x_scale_,
            T, H, hd, q_scale, k_scale, 50.0f, 12,
            L.q_clamp.has_out ? L.q_clamp.out_min : -1e30f, L.q_clamp.has_out ? L.q_clamp.out_max : 1e30f,
            L.k_clamp.has_out ? L.k_clamp.out_min : -1e30f, L.k_clamp.has_out ? L.k_clamp.out_max : 1e30f,
            L.v_clamp.has_out ? L.v_clamp.out_min : -1e30f, L.v_clamp.has_out ? L.v_clamp.out_max : 1e30f,
            L.attn_out.clamp.has_in ? L.attn_out.clamp.in_min : -1e30f,
            L.attn_out.clamp.has_in ? L.attn_out.clamp.in_max : 1e30f);

        gemm_i8(L.attn_out.w_i8, D, D);
        kernel_audio_seam_res_prenorm_quant<<<seam_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.attn_out.w_scale,
            L.attn_post_norm_w, L.attn_post_norm_w != nullptr, 1.0f, nullptr,
            d_a_x_, L.norm_conv_w, d_a_act_i8_, d_a_x_scale_, nullptr,
            T, D, a_eps_,
            L.attn_out.clamp.has_out ? L.attn_out.clamp.out_min : -1e30f,
            L.attn_out.clamp.has_out ? L.attn_out.clamp.out_max : 1e30f,
            L.conv_pw1.clamp.has_in ? L.conv_pw1.clamp.in_min : -1e30f,
            L.conv_pw1.clamp.has_in ? L.conv_pw1.clamp.in_max : 1e30f);

        // --- Sliding-Window Fused Conformer Depthwise Convolution Module ---
        gemm_i8(L.conv_pw1.w_i8, 2 * D, D);
        kernel_audio_glu_dwconv_norm_silu_quant_i8<<<span_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.conv_pw1.w_scale,
            L.conv_dw_t_w, L.conv_norm_w,
            d_a_act_i8_, d_a_x_scale_, T, D, L.conv_dw_k, a_eps_,
            L.conv_pw1.clamp.has_out ? L.conv_pw1.clamp.out_min : -1e30f,
            L.conv_pw1.clamp.has_out ? L.conv_pw1.clamp.out_max : 1e30f,
            L.conv_pw2.clamp.has_in ? L.conv_pw2.clamp.in_min : -1e30f,
            L.conv_pw2.clamp.has_in ? L.conv_pw2.clamp.in_max : 1e30f);

        gemm_i8(L.conv_pw2.w_i8, D, D);
        kernel_audio_seam_res_prenorm_quant<<<seam_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.conv_pw2.w_scale,
            nullptr, false, 1.0f, nullptr,
            d_a_x_, L.ffn_norm_1_w, d_a_act_i8_, d_a_x_scale_, nullptr,
            T, D, a_eps_,
            L.conv_pw2.clamp.has_out ? L.conv_pw2.clamp.out_min : -1e30f,
            L.conv_pw2.clamp.has_out ? L.conv_pw2.clamp.out_max : 1e30f,
            L.ffn_up_1.clamp.has_in ? L.ffn_up_1.clamp.in_min : -1e30f,
            L.ffn_up_1.clamp.has_in ? L.ffn_up_1.clamp.in_max : 1e30f);

        // --- Half-Step FFN 2 + ln2 ---
        gemm_i8(L.ffn_up_1.w_i8, FFN, D);
        kernel_audio_dequant_silu_clamp_quant_i8<<<ffn_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.ffn_up_1.w_scale,
            d_a_act_i8_, d_a_x_scale_, T, FFN,
            L.ffn_up_1.clamp.has_out ? L.ffn_up_1.clamp.out_min : -1e30f,
            L.ffn_up_1.clamp.has_out ? L.ffn_up_1.clamp.out_max : 1e30f,
            L.ffn_down_1.clamp.has_in ? L.ffn_down_1.clamp.in_min : -1e30f,
            L.ffn_down_1.clamp.has_in ? L.ffn_down_1.clamp.in_max : 1e30f);

        gemm_i8(L.ffn_down_1.w_i8, D, FFN);
        const bool has_next = (il + 1 < a_layers_);
        const auto* NL = has_next ? &a_layers_gpu_[static_cast<size_t>(il + 1)] : nullptr;
        const float tail_min = has_next
                                   ? (NL->ffn_up.clamp.has_in ? NL->ffn_up.clamp.in_min : -1e30f)
                                   : (a_has_pre_out_ && a_pre_out_clamp_.has_in ? a_pre_out_clamp_.in_min : -1e30f);
        const float tail_max = has_next
                                   ? (NL->ffn_up.clamp.has_in ? NL->ffn_up.clamp.in_max : 1e30f)
                                   : (a_has_pre_out_ && a_pre_out_clamp_.has_in ? a_pre_out_clamp_.in_max : 1e30f);

        kernel_audio_seam_res_prenorm_quant<<<seam_grid, 256, 0, s>>>(
            d_a_i32_, d_a_x_scale_, L.ffn_down_1.w_scale,
            L.ffn_post_norm_1_w, L.ffn_post_norm_1_w != nullptr, 0.5f, L.ln2_w,
            d_a_x_,
            has_next ? NL->ffn_norm_w : nullptr,
            has_next ? d_a_act_i8_ : nullptr,
            has_next ? d_a_x_scale_ : nullptr,
            (!has_next && a_has_pre_out_) ? d_a_cur_f16_ : nullptr,
            T, D, a_eps_,
            L.ffn_down_1.clamp.has_out ? L.ffn_down_1.clamp.out_min : -1e30f,
            L.ffn_down_1.clamp.has_out ? L.ffn_down_1.clamp.out_max : 1e30f,
            tail_min, tail_max);
    }

    // 5. Output Head: 1024 -> 1536 (+ bias) -> Pre-Proj RMSNorm -> 2560 (16-aligned Tensor Cores!)
    cublas_.set_stream(s);
    if (a_has_pre_out_) {
        SONIC_CUBLAS_CHECK(cublasGemmEx(
            cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
            a_mid_dim_, T_pad, D,
            &f_alpha,
            d_a_pre_out_f16_, CUDA_R_16F, D,
            d_a_cur_f16_, CUDA_R_16F, D,
            &f_beta,
            d_a_mid_f32_, CUDA_R_32F, a_mid_dim_,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        kernel_audio_bias_rmsnorm_to_f16<<<T, 256, 0, s>>>(
            d_a_mid_f32_, d_a_pre_out_bias_, d_a_mid_f16_,
            T, a_mid_dim_, a_eps_,
            a_pre_out_clamp_.has_out ? a_pre_out_clamp_.out_min : -1e30f,
            a_pre_out_clamp_.has_out ? a_pre_out_clamp_.out_max : 1e30f,
            a_mm_proj_clamp_.has_in ? a_mm_proj_clamp_.in_min : -1e30f,
            a_mm_proj_clamp_.has_in ? a_mm_proj_clamp_.in_max : 1e30f);
    } else {
        kernel_rmsnorm_clamp_to_f16<<<T, 256, 0, s>>>(
            d_a_x_, nullptr, d_a_mid_f16_, T, D, a_eps_,
            a_mm_proj_clamp_.has_in ? a_mm_proj_clamp_.in_min : -1e30f,
            a_mm_proj_clamp_.has_in ? a_mm_proj_clamp_.in_max : 1e30f);
    }

    SONIC_CUBLAS_CHECK(cublasGemmEx(
        cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
        proj_dim_, T_pad, a_mid_dim_,
        &f_alpha,
        d_a_mm_proj_f16_, CUDA_R_16F, a_mid_dim_,
        d_a_mid_f16_, CUDA_R_16F, a_mid_dim_,
        &f_beta,
        d_a_graph_out_, CUDA_R_32F, proj_dim_,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (a_mm_proj_clamp_.has_out) {
        const int64_t nel = static_cast<int64_t>(T) * proj_dim_;
        kernel_clamp_inplace_f32<<<static_cast<int>((nel + 255) / 256), 256, 0, s>>>(
            d_a_graph_out_, a_mm_proj_clamp_.out_min, a_mm_proj_clamp_.out_max, nel);
    }
}

Status Gemma4Multimodal::encode_image_file(const std::string& image_path,
                                           cudaStream_t stream,
                                           MultimodalEmbeddings& out) {
    ImageData img;
    Status st = load_image_file(image_path, img);
    if (!st) return st;
    return encode_image(img, stream, out);
}

Status Gemma4Multimodal::encode_image(const ImageData& img,
                                      cudaStream_t stream,
                                      MultimodalEmbeddings& out) {
    if (!has_vision_) return Status::Error(1, "Vision encoder not loaded in mmproj");
    if (img.width <= 0 || img.height <= 0 || img.rgb.empty()) {
        return Status::Error(2, "Invalid empty ImageData");
    }
    if (is_muse_glimmer_) return encode_image_muse_glimmer(img, stream, out);
    if (!fast_gpu_ready_) return encode_image_fallback(img, stream, out);

    const auto t0 = std::chrono::steady_clock::now();
    try {
        const int dst_w = v_img_size_;
        const int dst_h = v_img_size_;
        const int P     = v_patch_size_;
        const int nx    = dst_w / P;
        const int ny    = dst_h / P;
        const int N     = nx * ny;
        const int N_pad = (N + 15) & ~15;
        const int k_merge = (nx % v_merge_ == 0 && ny % v_merge_ == 0) ? v_merge_ : 1;
        const int n_out = (nx / k_merge) * (ny / k_merge);

        ensure_vision_scratch(N, n_out);

        const size_t img_bytes = img.rgb.size() * sizeof(float);
        if (h_img_pinned_.size() < img_bytes) h_img_pinned_.allocate(img_bytes);
        if (d_v_img_in_.size() < img_bytes) {
            for (auto& kv : v_graphs_) {
                if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
                if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
            }
            v_graphs_.clear();
            d_v_img_in_.allocate(img_bytes);
        }

        std::memcpy(h_img_pinned_.data(), img.rgb.data(), img_bytes);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_img_in_.data(), h_img_pinned_.data(),
                                         img_bytes, cudaMemcpyHostToDevice, stream));

        const uint64_t gkey = (static_cast<uint64_t>(static_cast<uint16_t>(img.width)) << 48) ^
                              (static_cast<uint64_t>(static_cast<uint16_t>(img.height)) << 32) ^
                              (static_cast<uint64_t>(static_cast<uint16_t>(nx)) << 16) ^
                              static_cast<uint64_t>(static_cast<uint16_t>(ny));
        auto& cg = v_graphs_[gkey];
        if (!cg.exec) {
            cudaStream_t cs = capture_stream_.get();
            if (v_layers_ > 0) {
                const auto& L0 = v_layers_gpu_[0];
                get_or_tune_lt_i8(N_pad, 3 * v_embd_, v_embd_, L0.w_qkv_i8, d_v_act_i8_, d_v_i32_, cs);
                get_or_tune_lt_i8(N_pad, v_embd_, v_embd_, L0.attn_out.w_i8, d_v_act_i8_, d_v_i32_, cs);
                get_or_tune_lt_i8(N_pad, 2 * v_ffn_, v_embd_, L0.w_gate_up_i8, d_v_act_i8_, d_v_i32_, cs);
                get_or_tune_lt_i8(N_pad, v_embd_, v_ffn_, L0.ffn_down.w_i8, d_v_act_i8_, d_v_i32_, cs);
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(cs));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
            record_vision_body(img.width, img.height, dst_w, dst_h, nx, ny, N, N_pad, k_merge, n_out, cs);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(cs, &cg.graph));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
        }
        SONIC_CUDA_CHECK(cudaGraphLaunch(cg.exec, stream));

        const size_t out_bytes = static_cast<size_t>(n_out) * proj_dim_ * sizeof(float);
        out.d_embeddings.allocate(out_bytes, out_pool_);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out.d_embeddings.data(), d_v_graph_out_,
                                         out_bytes, cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out.n_tokens = n_out;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

Status Gemma4Multimodal::encode_audio_file(const std::string& wav_path,
                                           cudaStream_t stream,
                                           MultimodalEmbeddings& out) {
    AudioData audio;
    Status st = load_wav_file(wav_path, audio);
    if (!st) return st;
    return encode_audio(audio, stream, out);
}

Status Gemma4Multimodal::encode_audio(const AudioData& audio,
                                      cudaStream_t stream,
                                      MultimodalEmbeddings& out) {
    if (!has_audio_) return Status::Error(1, "Audio encoder not loaded in mmproj");
    if (audio.samples.empty()) return Status::Error(2, "Empty audio samples");
    if (!fast_gpu_ready_) return encode_audio_fallback(audio, stream, out);

    const auto t0 = std::chrono::steady_clock::now();
    try {
        constexpr int WIN_LEN = 400;
        constexpr int HOP_LEN = 160;

        const int n_samples = static_cast<int>(audio.samples.size());
        int n_frames = std::max(4, (n_samples >= WIN_LEN) ? (1 + (n_samples - WIN_LEN) / HOP_LEN) : 4);
        n_frames = ((n_frames + 3) / 4) * 4;

        const int max_needed_samples = (n_frames - 1) * HOP_LEN + WIN_LEN;
        const int copy_samples = std::max(n_samples, max_needed_samples);
        ensure_audio_scratch(n_frames, copy_samples);

        float* h_pcm = h_pcm_pinned_.as<float>();
        std::memcpy(h_pcm, audio.samples.data(), static_cast<size_t>(n_samples) * sizeof(float));
        if (max_needed_samples > n_samples) {
            std::memset(h_pcm + n_samples, 0,
                        static_cast<size_t>(max_needed_samples - n_samples) * sizeof(float));
        }

        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_a_pcm_in_.data(), h_pcm,
                                         static_cast<size_t>(max_needed_samples) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));

        const int t1 = (n_frames + 1) / 2;
        const int f1 = (a_mel_bins_ + 1) / 2;
        const int T  = (t1 + 1) / 2;
        const int f2 = (f1 + 1) / 2;
        const int T_pad = (T + 15) & ~15;

        auto& cg = a_graphs_[n_frames];
        if (!cg.exec) {
            cudaStream_t cs = capture_stream_.get();
            if (a_layers_ > 0) {
                const auto& L0 = a_layers_gpu_[0];
                get_or_tune_lt_i8(T, a_ffn_, a_embd_, L0.ffn_up.w_i8, d_a_act_i8_, d_a_i32_, cs);
                get_or_tune_lt_i8(T, a_embd_, a_ffn_, L0.ffn_down.w_i8, d_a_act_i8_, d_a_i32_, cs);
                get_or_tune_lt_i8(T, 3 * a_embd_, a_embd_, L0.w_qkv_i8, d_a_act_i8_, d_a_i32_, cs);
                get_or_tune_lt_i8(T, 2 * a_embd_, a_embd_, L0.conv_pw1.w_i8, d_a_act_i8_, d_a_i32_, cs);
                get_or_tune_lt_i8(T, a_embd_, a_embd_, L0.attn_out.w_i8, d_a_act_i8_, d_a_i32_, cs);
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(cs));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
            record_audio_body(n_frames, t1, f1, T, f2, T_pad, cs);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(cs, &cg.graph));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
        }
        SONIC_CUDA_CHECK(cudaGraphLaunch(cg.exec, stream));

        const size_t out_bytes = static_cast<size_t>(T) * proj_dim_ * sizeof(float);
        out.d_embeddings.allocate(out_bytes, out_pool_);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(out.d_embeddings.data(), d_a_graph_out_,
                                         out_bytes, cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out.n_tokens = T;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }

    const auto t_end = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    return Status::Ok();
}

// ============================================================================
// Low-VRAM Streaming Fallback (!fast_gpu_ready_)
// ============================================================================

void Gemma4Multimodal::clippable_matmul_fallback(const std::string& weight_name,
                                                 const float* d_x,
                                                 float* d_y,
                                                 int M, int N, int K,
                                                 CudaBuffer& w_tmp,
                                                 CudaBuffer& x_tmp,
                                                 cudaStream_t stream) {
    const TensorMeta* tm = gguf_.find_tensor(weight_name);
    if (!tm) throw std::runtime_error("Missing mmproj tensor: " + weight_name);
    const uint8_t* host_w = gguf_.tensor_data(*tm);

    std::string prefix = weight_name;
    if (prefix.size() > 7 && prefix.substr(prefix.size() - 7) == ".weight") {
        prefix.resize(prefix.size() - 7);
    }
    ClampRange cr = read_clamp(prefix);

    const float* x_in = d_x;
    if (cr.has_in) {
        x_tmp.allocate(static_cast<size_t>(M) * K * sizeof(float));
        kernels::clamp_f32(d_x, x_tmp.as<float>(), cr.in_min, cr.in_max,
                           static_cast<int64_t>(M) * K, stream);
        x_in = x_tmp.as<float>();
    }

    w_tmp.allocate(static_cast<size_t>(tm->nbytes));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (tm->nbytes <= host_stage_.size()) {
        std::memcpy(host_stage_.data(), host_w, static_cast<size_t>(tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(w_tmp.data(), host_stage_.data(), static_cast<size_t>(tm->nbytes),
                                         cudaMemcpyHostToDevice, stream));
    } else {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(w_tmp.data(), host_w, static_cast<size_t>(tm->nbytes),
                                         cudaMemcpyHostToDevice, stream));
    }

    kernels::MatmulWorkspace ws;
    ws.cublas = cublas_.get();
    ws.f16_weight_scratch = f16_w_scratch_.data();
    ws.f16_weight_scratch_bytes = f16_w_scratch_.size();
    ws.f16_input_scratch = f16_x_scratch_.data();
    ws.f16_input_scratch_bytes = f16_x_scratch_.size();

    kernels::matmul(w_tmp.data(), tm->dtype, x_in, d_y, M, N, K, ws, stream);

    if (cr.has_out) {
        kernels::clamp_f32(d_y, d_y, cr.out_min, cr.out_max, static_cast<int64_t>(M) * N, stream);
    }
}

Status Gemma4Multimodal::encode_image_fallback(const ImageData& img,
                                               cudaStream_t stream,
                                               MultimodalEmbeddings& out) {
    const auto t0 = std::chrono::steady_clock::now();
    ImageData resized = (img.width == v_img_size_ && img.height == v_img_size_)
                            ? img
                            : resize_rgb_bilinear(img, v_img_size_, v_img_size_);

    const int P = v_patch_size_;
    const int nx = resized.width / P;
    const int ny = resized.height / P;
    const int N = nx * ny;
    const int D = v_embd_;
    const int H = v_heads_;
    const int hd = D / H;

    CudaBuffer d_img(resized.rgb.size() * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_img.data(), resized.rgb.data(),
                                     resized.rgb.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    const TensorMeta* pw_tm = gguf_.find_tensor("v.patch_embd.weight");
    if (!pw_tm) return Status::Error(2, "Missing v.patch_embd.weight");
    CudaBuffer d_pw(static_cast<size_t>(pw_tm->nbytes));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pw.data(), gguf_.tensor_data(*pw_tm),
                                     static_cast<size_t>(pw_tm->nbytes), cudaMemcpyHostToDevice, stream));

    CudaBuffer d_x(static_cast<size_t>(N) * D * sizeof(float));
    kernel_patch_conv2d<<<N, 256, 0, stream>>>(
        d_img.as<float>(), d_pw.as<float>(), d_x.as<float>(), resized.width, P, nx, ny, D);

    std::vector<int32_t> h_px(static_cast<size_t>(N)), h_py(static_cast<size_t>(N));
    for (int py = 0; py < ny; ++py) {
        for (int px = 0; px < nx; ++px) {
            h_px[static_cast<size_t>(py * nx + px)] = px;
            h_py[static_cast<size_t>(py * nx + px)] = py;
        }
    }
    CudaBuffer d_px(static_cast<size_t>(N) * sizeof(int32_t)), d_py(static_cast<size_t>(N) * sizeof(int32_t));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_px.data(), h_px.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_py.data(), h_py.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (const TensorMeta* pos_tm = gguf_.find_tensor("v.position_embd.weight")) {
        CudaBuffer d_pos_tbl(static_cast<size_t>(pos_tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pos_tbl.data(), gguf_.tensor_data(*pos_tm),
                                         static_cast<size_t>(pos_tm->nbytes), cudaMemcpyHostToDevice, stream));
        kernel_add_2d_pos_embd<<<N, 256, 0, stream>>>(
            d_x.as<float>(), d_pos_tbl.as<float>(), d_px.as<int32_t>(), d_py.as<int32_t>(),
            N, D, static_cast<int>(pos_tm->dims[1]));
    }

    CudaBuffer d_norm(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_q(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_k(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_v(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_o(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_proj(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_gate(static_cast<size_t>(N) * v_ffn_ * sizeof(float));
    CudaBuffer d_up(static_cast<size_t>(N) * v_ffn_ * sizeof(float));
    CudaBuffer w_tmp, x_tmp, norm_w;

    auto load_norm = [&](const std::string& name) -> const float* {
        const TensorMeta* tm = gguf_.find_tensor(name);
        if (!tm) return nullptr;
        norm_w.allocate(static_cast<size_t>(tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(norm_w.data(), gguf_.tensor_data(*tm),
                                         static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice, stream));
        return norm_w.as<float>();
    };

    try {
        for (int il = 0; il < v_layers_; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ln1.weight"), d_norm.as<float>(), N, D, v_eps_, 1.0f, stream);
            clippable_matmul_fallback(p + "attn_q.weight", d_norm.as<float>(), d_q.as<float>(), N, D, D, w_tmp, x_tmp, stream);
            clippable_matmul_fallback(p + "attn_k.weight", d_norm.as<float>(), d_k.as<float>(), N, D, D, w_tmp, x_tmp, stream);
            clippable_matmul_fallback(p + "attn_v.weight", d_norm.as<float>(), d_v.as<float>(), N, D, D, w_tmp, x_tmp, stream);

            kernels::rms_norm(d_q.as<float>(), load_norm(p + "attn_q_norm.weight"), d_q.as<float>(), N * H, hd, v_eps_, 1.0f, stream);
            kernels::rms_norm(d_k.as<float>(), load_norm(p + "attn_k_norm.weight"), d_k.as<float>(), N * H, hd, v_eps_, 1.0f, stream);
            kernels::rms_norm(d_v.as<float>(), nullptr, d_v.as<float>(), N * H, hd, v_eps_, 1.0f, stream);

            kernels::rope_inplace(d_q.as<float>(), d_px.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, 0, stream);
            kernels::rope_inplace(d_q.as<float>(), d_py.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, hd / 2, stream);
            kernels::rope_inplace(d_k.as<float>(), d_px.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, 0, stream);
            kernels::rope_inplace(d_k.as<float>(), d_py.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, hd / 2, stream);

            dim3 agrid(static_cast<unsigned>(H), static_cast<unsigned>(N));
            kernel_vit_attn<<<agrid, hd, static_cast<size_t>(hd) * sizeof(float), stream>>>(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_o.as<float>(), N, H, hd, 1.0f);

            clippable_matmul_fallback(p + "attn_out.weight", d_o.as<float>(), d_proj.as<float>(), N, D, D, w_tmp, x_tmp, stream);
            kernels::rms_norm(d_proj.as<float>(), load_norm(p + "attn_post_norm.weight"), d_proj.as<float>(), N, D, v_eps_, 1.0f, stream);
            kernels::add_f32(d_x.as<float>(), d_proj.as<float>(), d_x.as<float>(), static_cast<int64_t>(N) * D, stream);

            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ln2.weight"), d_norm.as<float>(), N, D, v_eps_, 1.0f, stream);
            clippable_matmul_fallback(p + "ffn_gate.weight", d_norm.as<float>(), d_gate.as<float>(), N, v_ffn_, D, w_tmp, x_tmp, stream);
            clippable_matmul_fallback(p + "ffn_up.weight", d_norm.as<float>(), d_up.as<float>(), N, v_ffn_, D, w_tmp, x_tmp, stream);
            kernels::geglu_f32(d_gate.as<float>(), d_up.as<float>(), d_gate.as<float>(), static_cast<int64_t>(N) * v_ffn_, stream);
            clippable_matmul_fallback(p + "ffn_down.weight", d_gate.as<float>(), d_proj.as<float>(), N, D, v_ffn_, w_tmp, x_tmp, stream);
            kernels::rms_norm(d_proj.as<float>(), load_norm(p + "ffn_post_norm.weight"), d_proj.as<float>(), N, D, v_eps_, 1.0f, stream);
            kernels::add_f32(d_x.as<float>(), d_proj.as<float>(), d_x.as<float>(), static_cast<int64_t>(N) * D, stream);
        }

        const int k_merge = (nx % v_merge_ == 0 && ny % v_merge_ == 0) ? v_merge_ : 1;
        const int n_out = (nx / k_merge) * (ny / k_merge);
        CudaBuffer d_pooled(static_cast<size_t>(n_out) * D * sizeof(float));
        kernel_pool2d_avg<<<n_out, 256, 0, stream>>>(
            d_x.as<float>(), d_pooled.as<float>(), nx, ny, D, k_merge, std::sqrt(static_cast<float>(D)));
        kernels::rms_norm(d_pooled.as<float>(), nullptr, d_pooled.as<float>(), n_out, D, v_eps_, 1.0f, stream);

        out.d_embeddings.allocate(static_cast<size_t>(n_out) * proj_dim_ * sizeof(float), out_pool_);
        clippable_matmul_fallback("mm.input_projection.weight", d_pooled.as<float>(), out.d_embeddings.as<float>(),
                                  n_out, proj_dim_, D, w_tmp, x_tmp, stream);
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out.n_tokens = n_out;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }
    const auto t1 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

// ============================================================================
// Muse-Glimmer / Muse-Glimmer-1.5 Zero-cuBLAS, Sub-45 MiB Transient VRAM ViT
// ============================================================================

Status Gemma4Multimodal::encode_image_muse_glimmer(const ImageData& img,
                                                   cudaStream_t stream,
                                                   MultimodalEmbeddings& out) {
    if (!is_muse_glimmer_ || !has_vision_) {
        return Status::Error(1, "Muse-Glimmer vision encoder not loaded");
    }
    if (img.width <= 0 || img.height <= 0 ||
        img.rgb.size() < static_cast<size_t>(img.width) * img.height * 3) {
        return Status::Error(2, "Invalid ImageData for Muse-Glimmer vision encoder");
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        const int P   = v_patch_size_;
        const int ds  = v_merge_;
        const int ds2 = ds * ds;
        const int D   = v_embd_;
        const int FFN = v_ffn_;
        const int H   = v_heads_;
        const int hd  = D / H;
        const int patch_hw = P * ds;
        const int max_tokens = muse_read_env_max_tokens(muse_max_tokens_);

        // Step A: Aspect-ratio preserving grid size + separable Lanczos-3 resize + mean/std normalize
        const MuseGridSize target = muse_glimmer_grid_size(img.width, img.height, patch_hw, max_tokens);
        const int target_w = target.width;
        const int target_h = target.height;
        const int grid_w   = target_w / P;
        const int grid_h   = target_h / P;
        const int n_tok    = grid_w * grid_h;
        const int n_out    = (grid_w / ds) * (grid_h / ds);
        if (n_tok <= 0 || n_out <= 0 || (grid_w % ds) != 0 || (grid_h % ds) != 0) {
            return Status::Error(3, "Invalid Muse-Glimmer resized patch grid dimensions");
        }

        std::vector<float> norm_rgb = muse_resize_lanczos3_rgb(
            img.rgb.data(), img.width, img.height, target_w, target_h);
        const float inv_std[3] = {
            (v_img_std_[0] != 0.0f) ? (1.0f / v_img_std_[0]) : 1.0f,
            (v_img_std_[1] != 0.0f) ? (1.0f / v_img_std_[1]) : 1.0f,
            (v_img_std_[2] != 0.0f) ? (1.0f / v_img_std_[2]) : 1.0f
        };
        const size_t n_pix = static_cast<size_t>(target_w) * target_h;
        for (size_t i = 0; i < n_pix; ++i) {
            norm_rgb[i * 3 + 0] = (norm_rgb[i * 3 + 0] - v_img_mean_[0]) * inv_std[0];
            norm_rgb[i * 3 + 1] = (norm_rgb[i * 3 + 1] - v_img_mean_[1]) * inv_std[1];
            norm_rgb[i * 3 + 2] = (norm_rgb[i * 3 + 2] - v_img_mean_[2]) * inv_std[2];
        }

        // Step C (Host precompute): Exact sp_perm, inv_perm, 1-indexed rpos_w/rpos_h, sp_slens, ds_perm
        const TensorMeta* pos_tm = gguf_.find_tensor("v.position_embd.weight");
        const int n_per_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pos_tm->dims[1]))));
        const int win = n_per_side;
        const int nwin_h = (grid_h + win - 1) / win;
        const int nwin_w = (grid_w + win - 1) / win;

        std::vector<int32_t> sp_perm;
        sp_perm.reserve(static_cast<size_t>(n_tok));
        std::vector<int> sp_slens;
        for (int wy = 0; wy < nwin_h; ++wy) {
            for (int wx = 0; wx < nwin_w; ++wx) {
                int cnt = 0;
                for (int hh = 0; hh < win; ++hh) {
                    for (int ww = 0; ww < win; ++ww) {
                        const int gy = wy * win + hh;
                        const int gx = wx * win + ww;
                        if (gy < grid_h && gx < grid_w) {
                            sp_perm.push_back(gy * grid_w + gx);
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) sp_slens.push_back(cnt);
            }
        }

        std::vector<int32_t> rpos_w(static_cast<size_t>(n_tok));
        std::vector<int32_t> rpos_h(static_cast<size_t>(n_tok));
        std::vector<int32_t> inv_perm(static_cast<size_t>(n_tok));
        for (int i = 0; i < n_tok; ++i) {
            const int orig = sp_perm[static_cast<size_t>(i)];
            rpos_w[static_cast<size_t>(i)] = (orig % grid_w) + 1;
            rpos_h[static_cast<size_t>(i)] = (orig / grid_w) + 1;
            inv_perm[static_cast<size_t>(orig)] = i;
        }

        std::vector<int32_t> ds_perm;
        ds_perm.reserve(static_cast<size_t>(n_out) * ds2);
        for (int oy = 0; oy < grid_h / ds; ++oy) {
            for (int ox = 0; ox < grid_w / ds; ++ox) {
                for (int ry = 0; ry < ds; ++ry) {
                    for (int rx = 0; rx < ds; ++rx) {
                        ds_perm.push_back((oy * ds + ry) * grid_w + (ox * ds + rx));
                    }
                }
            }
        }

        struct LayerTensors {
            const TensorMeta* w_q = nullptr;    const TensorMeta* b_q = nullptr;
            const TensorMeta* w_k = nullptr;    const TensorMeta* b_k = nullptr;
            const TensorMeta* w_v = nullptr;    const TensorMeta* b_v = nullptr;
            const TensorMeta* w_o = nullptr;    const TensorMeta* b_o = nullptr;
            const TensorMeta* w_up = nullptr;   const TensorMeta* b_up = nullptr;
            const TensorMeta* w_dn = nullptr;   const TensorMeta* b_dn = nullptr;
            const TensorMeta* ln1_w = nullptr;  const TensorMeta* ln1_b = nullptr;
            const TensorMeta* ln2_w = nullptr;  const TensorMeta* ln2_b = nullptr;
        };

        std::vector<LayerTensors> layers(static_cast<size_t>(v_layers_));
        for (int il = 0; il < v_layers_; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            auto& lm = layers[static_cast<size_t>(il)];
            lm.w_q   = gguf_.find_tensor(p + "attn_q.weight");   lm.b_q   = gguf_.find_tensor(p + "attn_q.bias");
            lm.w_k   = gguf_.find_tensor(p + "attn_k.weight");   lm.b_k   = gguf_.find_tensor(p + "attn_k.bias");
            lm.w_v   = gguf_.find_tensor(p + "attn_v.weight");   lm.b_v   = gguf_.find_tensor(p + "attn_v.bias");
            lm.w_o   = gguf_.find_tensor(p + "attn_out.weight"); lm.b_o   = gguf_.find_tensor(p + "attn_out.bias");
            lm.w_up  = gguf_.find_tensor(p + "ffn_up.weight");   lm.b_up  = gguf_.find_tensor(p + "ffn_up.bias");
            lm.w_dn  = gguf_.find_tensor(p + "ffn_down.weight"); lm.b_dn  = gguf_.find_tensor(p + "ffn_down.bias");
            lm.ln1_w = gguf_.find_tensor(p + "ln1.weight");      lm.ln1_b = gguf_.find_tensor(p + "ln1.bias");
            lm.ln2_w = gguf_.find_tensor(p + "ln2.weight");      lm.ln2_b = gguf_.find_tensor(p + "ln2.bias");
        }

        const TensorMeta* mm0_w = gguf_.find_tensor("mm.0.weight");
        const TensorMeta* mm0_b = gguf_.find_tensor("mm.0.bias");
        const TensorMeta* mm1_w = gguf_.find_tensor("mm.1.weight");
        const TensorMeta* mm1_b = gguf_.find_tensor("mm.1.bias");
        const TensorMeta* mm2_w = gguf_.find_tensor("mm.2.weight");
        const TensorMeta* mm2_b = gguf_.find_tensor("mm.2.bias");

        // Pack offsets for the 10 tiny F32 norm/bias vectors per layer (~92 KiB total!)
        const size_t vec_off_ln1w = 0;
        const size_t vec_off_ln1b = align256(vec_off_ln1w + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_ln2w = align256(vec_off_ln1b + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_ln2b = align256(vec_off_ln2w + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_bq   = align256(vec_off_ln2b + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_bk   = align256(vec_off_bq   + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_bv   = align256(vec_off_bk   + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_bo   = align256(vec_off_bv   + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_bup  = align256(vec_off_bo   + static_cast<size_t>(D) * sizeof(float));
        const size_t vec_off_bdn  = align256(vec_off_bup  + static_cast<size_t>(FFN) * sizeof(float));
        const size_t layer_vec_bytes = align256(vec_off_bdn + static_cast<size_t>(D) * sizeof(float));

        // Sub-45 MiB Total Peak Transient VRAM at n_tok = 1024 with 1.0x Single-Pass K-Split FFN:
        //   2 x 8.0 MiB GPU ping-pong (16.0 MiB) + d_x/d_x2/d_norm_f16 (15.0 MiB) + d_shared (9.0 MiB) = ~40.2 MiB!
        //   4 x 8.0 MiB HOST pinned slots (0 bytes VRAM!) filled by 4 parallel CPU threads overlapped with PCIe + TC!
        constexpr size_t STAGE_SLOT_BYTES = 8ULL * 1024 * 1024;
        const size_t x_bytes        = static_cast<size_t>(n_tok) * D * sizeof(float);
        const size_t norm_f16_bytes = static_cast<size_t>(n_tok) * D * sizeof(__half);
        const size_t qkv_bytes      = static_cast<size_t>(3) * n_tok * D * sizeof(__half);

        // Check if exact K-split FFN applies (Q8_0 or F16 weights, FFN multiple of 32):
        //   Y_ffn = sum_p W_down[:, k0..k0+kc] @ gelu_erf(W_up[k0..k0+kc, :] @ X_norm)
        //   At FFN=8960, D=1536: 2 chunks of 4480 -> H_p is 8.75 MiB <= 9.0 MiB qkv_bytes @ n_tok=1024
        //   (and 35.0 MiB <= 36.0 MiB @ n_tok=4096!), transferring 100% of weights EXACTLY ONCE (saves 1.46 GiB PCIe!)
        bool can_ksplit_ffn = (v_layers_ > 0) && ((FFN & 31) == 0);
        for (int il = 0; il < v_layers_ && can_ksplit_ffn; ++il) {
            const DType dt_u = layers[static_cast<size_t>(il)].w_up->dtype;
            const DType dt_d = layers[static_cast<size_t>(il)].w_dn->dtype;
            if ((dt_u != DType::Q8_0 && dt_u != DType::F16) ||
                (dt_d != DType::Q8_0 && dt_d != DType::F16)) {
                can_ksplit_ffn = false;
            }
        }

        int ffn_k_chunks = 1;
        int ffn_k_chunk_sz = FFN;
        int ffn_m_tile = n_tok;
        size_t shared_bytes = std::max(qkv_bytes, norm_rgb.size() * sizeof(float));
        if (can_ksplit_ffn) {
            size_t max_up_row_b = 0;
            size_t max_dn_k_num = 34u;
            size_t max_dn_k_den = 32u;
            for (int il = 0; il < v_layers_; ++il) {
                const TensorMeta* up_l = layers[static_cast<size_t>(il)].w_up;
                const TensorMeta* dn_l = layers[static_cast<size_t>(il)].w_dn;
                max_up_row_b = std::max(max_up_row_b, static_cast<size_t>(up_l->nbytes) / static_cast<size_t>(FFN));
                if (dn_l->dtype == DType::F16) {
                    max_dn_k_num = 2u;
                    max_dn_k_den = 1u;
                }
            }
            const size_t max_w_b = STAGE_SLOT_BYTES - 256u;
            const int k_align = ((FFN & 63) == 0) ? 64 : 32;

            ffn_k_chunks = 1;
            while (ffn_k_chunks < 32) {
                int kc = (FFN + ffn_k_chunks - 1) / ffn_k_chunks;
                kc = ((kc + k_align - 1) / k_align) * k_align;
                kc = std::min(kc, FFN);
                const size_t h_bytes  = static_cast<size_t>(n_tok) * kc * sizeof(__half);
                const size_t up_bytes = static_cast<size_t>(kc) * max_up_row_b;
                const size_t dn_bytes = static_cast<size_t>(D) * (static_cast<size_t>(kc) / max_dn_k_den) * max_dn_k_num;
                if (h_bytes <= shared_bytes && up_bytes <= max_w_b && dn_bytes <= max_w_b) {
                    ffn_k_chunk_sz = kc;
                    break;
                }
                ++ffn_k_chunks;
            }
            ffn_k_chunks = (FFN + ffn_k_chunk_sz - 1) / ffn_k_chunk_sz;
            // Verify final chunk fits across all layers; if not, fall back to M-tiled path
            const size_t final_h  = static_cast<size_t>(n_tok) * ffn_k_chunk_sz * sizeof(__half);
            const size_t final_up = static_cast<size_t>(ffn_k_chunk_sz) * max_up_row_b;
            const size_t final_dn = static_cast<size_t>(D) * (static_cast<size_t>(ffn_k_chunk_sz) / max_dn_k_den) * max_dn_k_num;
            if (final_h > shared_bytes || final_up > max_w_b || final_dn > max_w_b) {
                can_ksplit_ffn = false;
            }
        }
        if (!can_ksplit_ffn) {
            const int ffn_m_from_qkv = std::max(64, static_cast<int>(qkv_bytes / (static_cast<size_t>(FFN) * sizeof(__half))) & ~63);
            ffn_m_tile = std::min(n_tok, std::max(512, ffn_m_from_qkv));
            shared_bytes = std::max(shared_bytes, static_cast<size_t>(ffn_m_tile) * FFN * sizeof(__half));
        }

        CudaStream copy_stream;
        copy_stream.create(cudaStreamNonBlocking);

        // 4 host pinned slots (0 bytes VRAM!) + 2 GPU staging slots (16.0 MiB VRAM!)
        PinnedBuffer h_stage[4];
        for (int s = 0; s < 4; ++s) {
            h_stage[s].allocate(STAGE_SLOT_BYTES);
        }
        CudaBuffer d_stage[2];
        CudaEvent  ev_h2d_done[2];
        CudaEvent  ev_comp_done[2];
        for (int s = 0; s < 2; ++s) {
            d_stage[s].allocate(STAGE_SLOT_BYTES);
            ev_h2d_done[s].create(cudaEventDisableTiming);
            ev_comp_done[s].create(cudaEventDisableTiming);
        }

        CudaBuffer d_x(x_bytes);
        CudaBuffer d_x2(x_bytes);
        CudaBuffer d_norm_f16(norm_f16_bytes);
        CudaBuffer d_shared(shared_bytes);
        CudaBuffer d_layer_vec(std::max(layer_vec_bytes, static_cast<size_t>(D) * 4 * sizeof(float)));
        CudaBuffer d_w_f16_fallback; // Lazily allocated (<= 4 MiB) ONLY if a checkpoint has non-Q8_0/F16 weights!

        // Pack all 5 small index arrays into ONE tiny contiguous GPU buffer (~20 KiB @ n_tok=1024)
        const size_t idx_off_sp    = 0;
        const size_t idx_off_inv   = align256(idx_off_sp  + static_cast<size_t>(n_tok) * sizeof(int32_t));
        const size_t idx_off_rw    = align256(idx_off_inv + static_cast<size_t>(n_tok) * sizeof(int32_t));
        const size_t idx_off_rh    = align256(idx_off_rw  + static_cast<size_t>(n_tok) * sizeof(int32_t));
        const size_t idx_off_ds    = align256(idx_off_rh  + static_cast<size_t>(n_tok) * sizeof(int32_t));
        const size_t idx_tot_bytes = align256(idx_off_ds  + static_cast<size_t>(n_out) * ds2 * sizeof(int32_t));
        CudaBuffer d_idx_buf(idx_tot_bytes);
        {
            std::vector<uint8_t> h_idx(idx_tot_bytes, 0);
            std::memcpy(h_idx.data() + idx_off_sp,  sp_perm.data(),  static_cast<size_t>(n_tok) * sizeof(int32_t));
            std::memcpy(h_idx.data() + idx_off_inv, inv_perm.data(), static_cast<size_t>(n_tok) * sizeof(int32_t));
            std::memcpy(h_idx.data() + idx_off_rw,  rpos_w.data(),   static_cast<size_t>(n_tok) * sizeof(int32_t));
            std::memcpy(h_idx.data() + idx_off_rh,  rpos_h.data(),   static_cast<size_t>(n_tok) * sizeof(int32_t));
            std::memcpy(h_idx.data() + idx_off_ds,  ds_perm.data(),  static_cast<size_t>(n_out) * ds2 * sizeof(int32_t));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_idx_buf.data(), h_idx.data(), idx_tot_bytes,
                                             cudaMemcpyHostToDevice, stream));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        const int32_t* d_sp_perm  = reinterpret_cast<const int32_t*>(d_idx_buf.as<uint8_t>() + idx_off_sp);
        const int32_t* d_inv_perm = reinterpret_cast<const int32_t*>(d_idx_buf.as<uint8_t>() + idx_off_inv);
        const int32_t* d_rpos_w   = reinterpret_cast<const int32_t*>(d_idx_buf.as<uint8_t>() + idx_off_rw);
        const int32_t* d_rpos_h   = reinterpret_cast<const int32_t*>(d_idx_buf.as<uint8_t>() + idx_off_rh);
        const int32_t* d_ds_perm  = reinterpret_cast<const int32_t*>(d_idx_buf.as<uint8_t>() + idx_off_ds);

        // Step B: Patch Conv3D (pt=2 -> w0 + w1) via direct sm_89 FP16 TC + Bilinear Pos Embd + sp_perm + v.pre_ln
        // Reuses d_stage[0..1], d_shared, d_layer_vec -> ZERO extra transient VRAM!
        {
            const int k_patch = 3 * P * P;
            const TensorMeta* pw0_tm = gguf_.find_tensor("v.patch_embd.weight");
            const TensorMeta* pw1_tm = gguf_.find_tensor("v.patch_embd.weight.1");
            const TensorMeta* pb_tm  = gguf_.find_tensor("v.patch_embd.bias");
            const size_t n_pw = static_cast<size_t>(D) * k_patch;

            std::vector<float> h_pw(n_pw);
            host_copy_tensor_as_f32(gguf_.tensor_data(*pw0_tm), pw0_tm->dtype, h_pw.data(), n_pw);
            if (pw1_tm) {
                std::vector<float> h_pw1(n_pw);
                host_copy_tensor_as_f32(gguf_.tensor_data(*pw1_tm), pw1_tm->dtype, h_pw1.data(), n_pw);
                for (size_t i = 0; i < n_pw; ++i) h_pw[i] += h_pw1[i];
            }

            const size_t pw_f32_bytes = n_pw * sizeof(float);
            const size_t pw_f16_bytes = n_pw * sizeof(__half);
            if (pw_f32_bytes <= STAGE_SLOT_BYTES) {
                std::memcpy(h_stage[1].data(), h_pw.data(), pw_f32_bytes);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage[1].data(), h_stage[1].data(), pw_f32_bytes,
                                                 cudaMemcpyHostToDevice, stream));
                kernel_convert_f32_to_f16<<<static_cast<int>((n_pw + 255) / 256), 256, 0, stream>>>(
                    d_stage[1].as<float>(), d_stage[0].as<__half>(), static_cast<int64_t>(n_pw));
            } else {
                CudaBuffer d_pw_tmp(pw_f32_bytes);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pw_tmp.data(), h_pw.data(), pw_f32_bytes,
                                                 cudaMemcpyHostToDevice, stream));
                kernel_convert_f32_to_f16<<<static_cast<int>((n_pw + 255) / 256), 256, 0, stream>>>(
                    d_pw_tmp.as<float>(), d_stage[0].as<__half>(), static_cast<int64_t>(n_pw));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_shared.data(), norm_rgb.data(), norm_rgb.size() * sizeof(float),
                                             cudaMemcpyHostToDevice, stream));
            const size_t patch_f16_bytes = static_cast<size_t>(n_tok) * k_patch * sizeof(__half);
            CudaBuffer d_patch_overflow;
            __half* d_patch_f16 = nullptr;
            if (patch_f16_bytes <= STAGE_SLOT_BYTES && pw_f16_bytes <= STAGE_SLOT_BYTES) {
                d_patch_f16 = d_stage[1].as<__half>();
            } else {
                d_patch_overflow.allocate(patch_f16_bytes);
                d_patch_f16 = d_patch_overflow.as<__half>();
            }
            kernel_muse_im2col_f16<<<n_tok, 256, 0, stream>>>(
                d_shared.as<float>(), d_patch_f16, target_w, P, grid_w, n_tok);

            const dim3 pgrid(static_cast<unsigned>((D + 63) / 64), static_cast<unsigned>((n_tok + 63) / 64));
            kernel_muse_f16_gemm_tc_sm89<false, false, false><<<pgrid, 128, 0, stream>>>(
                d_patch_f16, d_stage[0].as<__half>(), nullptr, d_x2.data(),
                n_tok, D, k_patch, 0, D);

            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            const size_t n_pos_elems = static_cast<size_t>(n_per_side) * n_per_side * D;
            const size_t pos_bytes = n_pos_elems * sizeof(float);
            CudaBuffer d_pos_overflow;
            float* d_pos_tbl = nullptr;
            if (pos_bytes <= STAGE_SLOT_BYTES) {
                host_copy_tensor_as_f32(gguf_.tensor_data(*pos_tm), pos_tm->dtype, h_stage[0].as<float>(), n_pos_elems);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_stage[0].data(), h_stage[0].data(), pos_bytes,
                                                 cudaMemcpyHostToDevice, stream));
                d_pos_tbl = d_stage[0].as<float>();
            } else {
                std::vector<float> h_pos(n_pos_elems);
                host_copy_tensor_as_f32(gguf_.tensor_data(*pos_tm), pos_tm->dtype, h_pos.data(), n_pos_elems);
                d_pos_overflow.allocate(pos_bytes);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pos_overflow.data(), h_pos.data(), pos_bytes,
                                                 cudaMemcpyHostToDevice, stream));
                d_pos_tbl = d_pos_overflow.as<float>();
            }

            const TensorMeta* pre_w = gguf_.find_tensor("v.pre_ln.weight");
            const TensorMeta* pre_b = gguf_.find_tensor("v.pre_ln.bias");
            float* h_vec = h_stage[1].as<float>();
            host_copy_tensor_as_f32(gguf_.tensor_data(*pre_w), pre_w->dtype, h_vec, static_cast<size_t>(D));
            host_copy_tensor_as_f32(gguf_.tensor_data(*pre_b), pre_b->dtype, h_vec + D, static_cast<size_t>(D));
            if (pb_tm) {
                host_copy_tensor_as_f32(gguf_.tensor_data(*pb_tm), pb_tm->dtype, h_vec + 2 * D, static_cast<size_t>(D));
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_layer_vec.data(), h_vec,
                                             static_cast<size_t>(pb_tm ? 3 : 2) * D * sizeof(float),
                                             cudaMemcpyHostToDevice, stream));

            const float* d_pre_w = d_layer_vec.as<float>();
            const float* d_pre_b = d_pre_w + D;
            const float* d_pb    = pb_tm ? (d_pre_w + 2 * D) : nullptr;

            kernel_muse_add_bilinear_pos<<<n_tok, 256, 0, stream>>>(
                d_x2.as<float>(), d_pb, d_pos_tbl,
                n_tok, grid_w, grid_h, n_per_side, D, muse_swap_pos_wh_ ? 1 : 0);

            kernel_muse_gather_rows_f32<<<n_tok, 256, 0, stream>>>(
                d_x2.as<float>(), d_sp_perm, d_x.as<float>(), n_tok, D);

            kernel_muse_res_bias_layernorm<<<n_tok, 256, 0, stream>>>(
                d_x.as<float>(), nullptr, nullptr, d_pre_w, d_pre_b,
                d_x.as<float>(), nullptr, n_tok, D, v_eps_);

            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Pre-pack all 50 layers' tiny norm/bias vectors (~4.5 MiB host RAM) so background threads have stable pointers
        std::vector<uint8_t> h_all_vecs(static_cast<size_t>(v_layers_) * layer_vec_bytes, 0);
        for (int il = 0; il < v_layers_; ++il) {
            const auto& lm = layers[static_cast<size_t>(il)];
            uint8_t* p = h_all_vecs.data() + static_cast<size_t>(il) * layer_vec_bytes;
            host_copy_tensor_as_f32(gguf_.tensor_data(*lm.ln1_w), lm.ln1_w->dtype, reinterpret_cast<float*>(p + vec_off_ln1w), static_cast<size_t>(D));
            host_copy_tensor_as_f32(gguf_.tensor_data(*lm.ln1_b), lm.ln1_b->dtype, reinterpret_cast<float*>(p + vec_off_ln1b), static_cast<size_t>(D));
            host_copy_tensor_as_f32(gguf_.tensor_data(*lm.ln2_w), lm.ln2_w->dtype, reinterpret_cast<float*>(p + vec_off_ln2w), static_cast<size_t>(D));
            host_copy_tensor_as_f32(gguf_.tensor_data(*lm.ln2_b), lm.ln2_b->dtype, reinterpret_cast<float*>(p + vec_off_ln2b), static_cast<size_t>(D));
            if (lm.b_q)  host_copy_tensor_as_f32(gguf_.tensor_data(*lm.b_q),  lm.b_q->dtype,  reinterpret_cast<float*>(p + vec_off_bq),  static_cast<size_t>(D));
            if (lm.b_k)  host_copy_tensor_as_f32(gguf_.tensor_data(*lm.b_k),  lm.b_k->dtype,  reinterpret_cast<float*>(p + vec_off_bk),  static_cast<size_t>(D));
            if (lm.b_v)  host_copy_tensor_as_f32(gguf_.tensor_data(*lm.b_v),  lm.b_v->dtype,  reinterpret_cast<float*>(p + vec_off_bv),  static_cast<size_t>(D));
            if (lm.b_o)  host_copy_tensor_as_f32(gguf_.tensor_data(*lm.b_o),  lm.b_o->dtype,  reinterpret_cast<float*>(p + vec_off_bo),  static_cast<size_t>(D));
            if (lm.b_up) host_copy_tensor_as_f32(gguf_.tensor_data(*lm.b_up), lm.b_up->dtype, reinterpret_cast<float*>(p + vec_off_bup), static_cast<size_t>(FFN));
            if (lm.b_dn) host_copy_tensor_as_f32(gguf_.tensor_data(*lm.b_dn), lm.b_dn->dtype, reinterpret_cast<float*>(p + vec_off_bdn), static_cast<size_t>(D));
        }

        // Balanced 64-aligned row slicing plan for <= 8.0 MiB streaming slots
        struct RowSlicePlan {
            int n_slices = 1;
            int rows_per_slice = 0;
            size_t row_bytes = 0;
        };
        auto plan_slices = [&](const TensorMeta* tm, size_t reserve_bytes = 0) -> RowSlicePlan {
            const int N = static_cast<int>(tm->dims[1]);
            const int K = static_cast<int>(tm->dims[0]);
            const size_t w_bytes = static_cast<size_t>(tm->nbytes);
            const size_t row_b = w_bytes / static_cast<size_t>(N);
            size_t max_w_bytes = (STAGE_SLOT_BYTES > reserve_bytes + 256)
                                     ? (STAGE_SLOT_BYTES - reserve_bytes - 256)
                                     : (STAGE_SLOT_BYTES / 2);
            if (tm->dtype != DType::Q8_0 && tm->dtype != DType::F16) {
                const size_t max_rows_f16 = (4ULL * 1024 * 1024) / (static_cast<size_t>(K) * sizeof(__half));
                max_w_bytes = std::min(max_w_bytes, std::max<size_t>(1, max_rows_f16) * row_b);
            }
            const int max_r = std::max(1, static_cast<int>(max_w_bytes / row_b));
            if (max_r >= N) {
                return {1, N, row_b};
            }
            const int n_sl = (N + max_r - 1) / max_r;
            int rps = (N + n_sl - 1) / n_sl;
            if (rps >= 64) {
                const int r64 = ((rps + 63) & ~63);
                if (static_cast<size_t>(r64) * row_b <= max_w_bytes) rps = r64;
                else rps = (max_r & ~63);
            }
            rps = std::max(1, rps);
            const int actual_sl = (N + rps - 1) / rps;
            return {actual_sl, rps, row_b};
        };

        // 3-Stage Async Pipeline (4-thread CPU mmap->pinned copy || PCIe copy_stream DMA || sm_89 TC compute!)
        struct HostCopyJob {
            const uint8_t* src = nullptr;
            int n_rows = 1;
            size_t row_copy_bytes = 0;
            size_t src_row_stride = 0;
            const uint8_t* extra_src = nullptr;
            size_t extra_bytes = 0;
            size_t extra_off = 0;
            size_t total_bytes = 0;
        };

        class HostStagePipeline {
        public:
            HostStagePipeline(const std::vector<HostCopyJob>& jobs,
                              PinnedBuffer (&h_slots)[4],
                              CudaBuffer (&d_slots)[2],
                              CudaEvent (&ev_h2d)[2],
                              CudaEvent (&ev_comp)[2],
                              cudaStream_t copy_st)
                : jobs_(jobs), h_slots_(h_slots), d_slots_(d_slots),
                  ev_h2d_(ev_h2d), ev_comp_(ev_comp), copy_st_(copy_st) {
                const unsigned hw = std::thread::hardware_concurrency();
                n_copy_threads_ = std::clamp<int>(static_cast<int>(hw >= 8 ? 4 : (hw >= 4 ? 2 : 1)), 1, 4);
                for (int w = 1; w < n_copy_threads_; ++w) {
                    copy_workers_.emplace_back([this, w]() { copy_worker_loop(w); });
                }
                producer_ = std::thread([this]() { producer_loop(); });
            }

            ~HostStagePipeline() {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stop_ = true;
                }
                cv_.notify_all();
                if (producer_.joinable()) producer_.join();
                {
                    std::lock_guard<std::mutex> lk(copy_mu_);
                    copy_stop_ = true;
                }
                copy_cv_.notify_all();
                for (auto& th : copy_workers_) {
                    if (th.joinable()) th.join();
                }
            }

            // Enqueues H2D DMA of `job_idx` into GPU slot `job_idx & 1` on copy_stream (non-blocking w.r.t. stream!)
            int submit_dma(int job_idx) {
                if (job_idx < 0 || job_idx >= static_cast<int>(jobs_.size())) return -1;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() { return filled_up_to_ > job_idx || stop_; });
                }
                const int dslot = job_idx & 1;
                if (gpu_slot_job_[dslot] >= 0) {
                    ev_h2d_[dslot].synchronize();
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        dma_done_up_to_ = std::max(dma_done_up_to_, gpu_slot_job_[dslot] + 1);
                    }
                    cv_.notify_all();
                    ev_comp_[dslot].wait_on(copy_st_);
                }
                const auto& jb = jobs_[static_cast<size_t>(job_idx)];
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_slots_[dslot].data(),
                                                 h_slots_[job_idx & 3].data(),
                                                 jb.total_bytes,
                                                 cudaMemcpyHostToDevice,
                                                 copy_st_));
                ev_h2d_[dslot].record(copy_st_);
                gpu_slot_job_[dslot] = job_idx;
                return dslot;
            }

            void mark_compute_done(int dslot, cudaStream_t comp_st) {
                ev_comp_[dslot].record(comp_st);
            }

            void drain(cudaStream_t comp_st) {
                SONIC_CUDA_CHECK(cudaStreamSynchronize(comp_st));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(copy_st_));
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    dma_done_up_to_ = static_cast<int>(jobs_.size());
                }
                cv_.notify_all();
            }

        private:
            void run_copy_shard(const HostCopyJob& jb, uint8_t* dst, int tid, int n_th) {
                if (jb.n_rows == 1) {
                    const size_t total = jb.row_copy_bytes;
                    const size_t b0 = (total * static_cast<size_t>(tid)) / static_cast<size_t>(n_th);
                    const size_t b1 = (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_th);
                    if (b1 > b0) std::memcpy(dst + b0, jb.src + b0, b1 - b0);
                } else {
                    const int r0 = (jb.n_rows * tid) / n_th;
                    const int r1 = (jb.n_rows * (tid + 1)) / n_th;
                    for (int r = r0; r < r1; ++r) {
                        std::memcpy(dst + static_cast<size_t>(r) * jb.row_copy_bytes,
                                    jb.src + static_cast<size_t>(r) * jb.src_row_stride,
                                    jb.row_copy_bytes);
                    }
                }
            }

            void copy_worker_loop(int wid) {
                uint64_t seen_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(copy_mu_);
                    copy_cv_.wait(lk, [&]() { return copy_stop_ || copy_gen_ > seen_gen; });
                    if (copy_stop_) break;
                    seen_gen = copy_gen_;
                    const HostCopyJob jb = active_copy_job_;
                    uint8_t* dst = active_copy_dst_;
                    const int n_th = n_copy_threads_;
                    lk.unlock();

                    run_copy_shard(jb, dst, wid, n_th);

                    if (copy_done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_th - 1) {
                        std::lock_guard<std::mutex> dlk(copy_mu_);
                        copy_done_cv_.notify_one();
                    }
                }
            }

            void execute_job_parallel(const HostCopyJob& jb, uint8_t* dst) {
                const size_t payload = static_cast<size_t>(jb.n_rows) * jb.row_copy_bytes;
                if (n_copy_threads_ > 1 && payload >= 512ULL * 1024u) {
                    {
                        std::lock_guard<std::mutex> lk(copy_mu_);
                        active_copy_job_ = jb;
                        active_copy_dst_ = dst;
                        copy_done_count_.store(0, std::memory_order_relaxed);
                        ++copy_gen_;
                    }
                    copy_cv_.notify_all();
                    run_copy_shard(jb, dst, 0, n_copy_threads_);
                    std::unique_lock<std::mutex> lk(copy_mu_);
                    copy_done_cv_.wait(lk, [&]() {
                        return copy_done_count_.load(std::memory_order_acquire) == n_copy_threads_ - 1;
                    });
                } else {
                    run_copy_shard(jb, dst, 0, 1);
                }
                if (jb.extra_src && jb.extra_bytes > 0) {
                    std::memcpy(dst + jb.extra_off, jb.extra_src, jb.extra_bytes);
                }
            }

            void producer_loop() {
                const int n_jobs = static_cast<int>(jobs_.size());
                int j = 0;
                while (j < n_jobs) {
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [&]() { return stop_ || (j - dma_done_up_to_) < 4; });
                        if (stop_) break;
                    }
                    execute_job_parallel(jobs_[static_cast<size_t>(j)], h_slots_[j & 3].as<uint8_t>());
                    ++j;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        filled_up_to_ = j;
                    }
                    cv_.notify_all();
                }
            }

            const std::vector<HostCopyJob>& jobs_;
            PinnedBuffer (&h_slots_)[4];
            CudaBuffer (&d_slots_)[2];
            CudaEvent (&ev_h2d_)[2];
            CudaEvent (&ev_comp_)[2];
            cudaStream_t copy_st_;

            int gpu_slot_job_[2] = {-1, -1};
            std::mutex mu_;
            std::condition_variable cv_;
            int filled_up_to_ = 0;
            int dma_done_up_to_ = 0;
            bool stop_ = false;
            std::thread producer_;

            int n_copy_threads_ = 1;
            std::mutex copy_mu_;
            std::condition_variable copy_cv_;
            std::condition_variable copy_done_cv_;
            uint64_t copy_gen_ = 0;
            bool copy_stop_ = false;
            HostCopyJob active_copy_job_{};
            uint8_t* active_copy_dst_ = nullptr;
            std::atomic<int> copy_done_count_{0};
            std::vector<std::thread> copy_workers_;
        };

        auto launch_tc_gemm_slice = [&](const void* d_w_slice, DType w_dtype,
                                        const __half* d_a_f16, const float* d_bias_slice,
                                        void* d_c_out, int M, int nr, int K,
                                        int col_off, int ldc,
                                        bool out_f16, bool apply_gelu, bool accum_c = false) {
            if (w_dtype == DType::Q8_0 && (K & 31) == 0) {
                if (M > 64) {
                    const dim3 grid(static_cast<unsigned>((nr + 63) / 64), static_cast<unsigned>((M + 127) / 128));
                    if (out_f16 && apply_gelu) {
                        kernel_muse_q8_0_gemm_tc_sm89<128, true, true, false><<<grid, 256, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    } else if (out_f16) {
                        kernel_muse_q8_0_gemm_tc_sm89<128, true, false, false><<<grid, 256, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    } else if (accum_c) {
                        kernel_muse_q8_0_gemm_tc_sm89<128, false, false, true><<<grid, 256, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    } else {
                        kernel_muse_q8_0_gemm_tc_sm89<128, false, false, false><<<grid, 256, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    }
                } else {
                    const dim3 grid(static_cast<unsigned>((nr + 63) / 64), static_cast<unsigned>((M + 63) / 64));
                    if (out_f16 && apply_gelu) {
                        kernel_muse_q8_0_gemm_tc_sm89<64, true, true, false><<<grid, 128, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    } else if (out_f16) {
                        kernel_muse_q8_0_gemm_tc_sm89<64, true, false, false><<<grid, 128, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    } else if (accum_c) {
                        kernel_muse_q8_0_gemm_tc_sm89<64, false, false, true><<<grid, 128, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    } else {
                        kernel_muse_q8_0_gemm_tc_sm89<64, false, false, false><<<grid, 128, 0, stream>>>(
                            d_a_f16, static_cast<const uint8_t*>(d_w_slice), d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                    }
                }
            } else {
                const __half* d_w_f16_ptr = nullptr;
                if (w_dtype == DType::F16) {
                    d_w_f16_ptr = static_cast<const __half*>(d_w_slice);
                } else {
                    const size_t need_f16 = static_cast<size_t>(nr) * K * sizeof(__half);
                    if (d_w_f16_fallback.size() < need_f16) d_w_f16_fallback.allocate(need_f16);
                    kernels::dequantize_to_f16(d_w_slice, w_dtype, d_w_f16_fallback.data(), nr, K, stream);
                    d_w_f16_ptr = d_w_f16_fallback.as<__half>();
                }
                const dim3 grid(static_cast<unsigned>((nr + 63) / 64), static_cast<unsigned>((M + 63) / 64));
                if (out_f16 && apply_gelu) {
                    kernel_muse_f16_gemm_tc_sm89<true, true, false><<<grid, 128, 0, stream>>>(
                        d_a_f16, d_w_f16_ptr, d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                } else if (out_f16) {
                    kernel_muse_f16_gemm_tc_sm89<true, false, false><<<grid, 128, 0, stream>>>(
                        d_a_f16, d_w_f16_ptr, d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                } else if (accum_c) {
                    kernel_muse_f16_gemm_tc_sm89<false, false, true><<<grid, 128, 0, stream>>>(
                        d_a_f16, d_w_f16_ptr, d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                } else {
                    kernel_muse_f16_gemm_tc_sm89<false, false, false><<<grid, 128, 0, stream>>>(
                        d_a_f16, d_w_f16_ptr, d_bias_slice, d_c_out, M, nr, K, col_off, ldc);
                }
            }
        };

        auto append_row_slice_jobs = [&](std::vector<HostCopyJob>& jobs,
                                         const TensorMeta* tm,
                                         const uint8_t* extra0 = nullptr,
                                         size_t extra0_bytes = 0) {
            const RowSlicePlan plan = plan_slices(tm, extra0 ? extra0_bytes : 0u);
            const int N = static_cast<int>(tm->dims[1]);
            const uint8_t* base = gguf_.tensor_data(*tm);
            for (int si = 0; si < plan.n_slices; ++si) {
                const int r0 = si * plan.rows_per_slice;
                const int nr = std::min(plan.rows_per_slice, N - r0);
                HostCopyJob jb;
                jb.src = base + static_cast<size_t>(r0) * plan.row_bytes;
                jb.n_rows = 1;
                jb.row_copy_bytes = static_cast<size_t>(nr) * plan.row_bytes;
                jb.total_bytes = jb.row_copy_bytes;
                if (si == 0 && extra0 && extra0_bytes > 0) {
                    jb.extra_src = extra0;
                    jb.extra_bytes = extra0_bytes;
                    jb.extra_off = align256(jb.row_copy_bytes);
                    jb.total_bytes = jb.extra_off + extra0_bytes;
                }
                jobs.push_back(jb);
            }
        };

        // Step D: 50-Layer 3-Stage Async Streaming ViT (4-thread CPU || PCIe DMA || BM=128 sm_89 Q8_0 TC!)
        {
            std::vector<HostCopyJob> vit_jobs;
            vit_jobs.reserve(static_cast<size_t>(v_layers_) * 10u);
            for (int il = 0; il < v_layers_; ++il) {
                const auto& lm = layers[static_cast<size_t>(il)];
                const uint8_t* vec_ptr = h_all_vecs.data() + static_cast<size_t>(il) * layer_vec_bytes;
                append_row_slice_jobs(vit_jobs, lm.w_q, vec_ptr, layer_vec_bytes);
                append_row_slice_jobs(vit_jobs, lm.w_k);
                append_row_slice_jobs(vit_jobs, lm.w_v);
                append_row_slice_jobs(vit_jobs, lm.w_o);
                if (can_ksplit_ffn) {
                    const size_t up_row_b = static_cast<size_t>(lm.w_up->nbytes) / static_cast<size_t>(FFN);
                    const size_t dn_row_b = static_cast<size_t>(lm.w_dn->nbytes) / static_cast<size_t>(D);
                    const size_t dn_k_num = (lm.w_dn->dtype == DType::Q8_0) ? 34u : 2u;
                    const size_t dn_k_den = (lm.w_dn->dtype == DType::Q8_0) ? 32u : 1u;
                    const uint8_t* up_base = gguf_.tensor_data(*lm.w_up);
                    const uint8_t* dn_base = gguf_.tensor_data(*lm.w_dn);
                    for (int p = 0; p < ffn_k_chunks; ++p) {
                        const int k0 = p * ffn_k_chunk_sz;
                        const int kc = std::min(ffn_k_chunk_sz, FFN - k0);
                        HostCopyJob ju;
                        ju.src = up_base + static_cast<size_t>(k0) * up_row_b;
                        ju.n_rows = 1;
                        ju.row_copy_bytes = static_cast<size_t>(kc) * up_row_b;
                        ju.total_bytes = ju.row_copy_bytes;
                        vit_jobs.push_back(ju);

                        HostCopyJob jd;
                        jd.src = dn_base + (static_cast<size_t>(k0) / dn_k_den) * dn_k_num;
                        jd.n_rows = D;
                        jd.row_copy_bytes = (static_cast<size_t>(kc) / dn_k_den) * dn_k_num;
                        jd.src_row_stride = dn_row_b;
                        jd.total_bytes = static_cast<size_t>(D) * jd.row_copy_bytes;
                        vit_jobs.push_back(jd);
                    }
                } else {
                    for (int m0 = 0; m0 < n_tok; m0 += ffn_m_tile) {
                        append_row_slice_jobs(vit_jobs, lm.w_up);
                        append_row_slice_jobs(vit_jobs, lm.w_dn);
                    }
                }
            }

            HostStagePipeline pipe(vit_jobs, h_stage, d_stage, ev_h2d_done, ev_comp_done, copy_stream.get());
            const int total_vit_jobs = static_cast<int>(vit_jobs.size());
            int cur_job = 0;
            int cur_dslot = (total_vit_jobs > 0) ? pipe.submit_dma(0) : -1;

            auto consume_job_and_prefetch_next = [&](int& out_job_idx, int& out_dslot) {
                out_job_idx = cur_job;
                out_dslot = cur_dslot;
                ev_h2d_done[out_dslot].wait_on(stream);
                ++cur_job;
                cur_dslot = (cur_job < total_vit_jobs) ? pipe.submit_dma(cur_job) : -1;
            };

            auto run_pipe_sliced_linear = [&](const TensorMeta* tm, const float* d_bias_full,
                                              const __half* d_a_f16, void* d_c_out,
                                              int M, int N, int K,
                                              bool out_f16, bool apply_gelu,
                                              size_t first_reserve = 0u,
                                              int already_job = -1, int already_dslot = -1) {
                const RowSlicePlan plan = plan_slices(tm, first_reserve);
                for (int si = 0; si < plan.n_slices; ++si) {
                    int j_idx = already_job;
                    int dslot = already_dslot;
                    if (si > 0 || j_idx < 0) {
                        consume_job_and_prefetch_next(j_idx, dslot);
                    }
                    const int r0 = si * plan.rows_per_slice;
                    const int nr = std::min(plan.rows_per_slice, N - r0);
                    const float* d_b_sl = d_bias_full ? (d_bias_full + r0) : nullptr;
                    launch_tc_gemm_slice(d_stage[dslot].data(), tm->dtype, d_a_f16, d_b_sl,
                                         d_c_out, M, nr, K, r0, N, out_f16, apply_gelu, false);
                    pipe.mark_compute_done(dslot, stream);
                }
            };

            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
            __half* d_q_bh = d_shared.as<__half>();
            __half* d_k_bh = d_q_bh + static_cast<size_t>(n_tok) * D;
            __half* d_v_bh = d_k_bh + static_cast<size_t>(n_tok) * D;
            __half* d_ffn_f16 = d_shared.as<__half>();

            const uint8_t* dvp = d_layer_vec.as<uint8_t>();
            const float* d_ln1w = reinterpret_cast<const float*>(dvp + vec_off_ln1w);
            const float* d_ln1b = reinterpret_cast<const float*>(dvp + vec_off_ln1b);
            const float* d_ln2w = reinterpret_cast<const float*>(dvp + vec_off_ln2w);
            const float* d_ln2b = reinterpret_cast<const float*>(dvp + vec_off_ln2b);
            const float* d_bq_p = reinterpret_cast<const float*>(dvp + vec_off_bq);
            const float* d_bk_p = reinterpret_cast<const float*>(dvp + vec_off_bk);
            const float* d_bv_p = reinterpret_cast<const float*>(dvp + vec_off_bv);
            const float* d_bo_p = reinterpret_cast<const float*>(dvp + vec_off_bo);
            const float* d_bup_p = reinterpret_cast<const float*>(dvp + vec_off_bup);
            const float* d_bdn_p = reinterpret_cast<const float*>(dvp + vec_off_bdn);

            for (int il = 0; il < v_layers_; ++il) {
                const auto& lm = layers[static_cast<size_t>(il)];
                const float* d_bq  = lm.b_q  ? d_bq_p  : nullptr;
                const float* d_bk  = lm.b_k  ? d_bk_p  : nullptr;
                const float* d_bv  = lm.b_v  ? d_bv_p  : nullptr;
                const float* d_bo  = lm.b_o  ? d_bo_p  : nullptr;
                const float* d_bup = lm.b_up ? d_bup_p : nullptr;
                const float* d_bdn = lm.b_dn ? d_bdn_p : nullptr;

                // Acquire layer Q slice 0 (+ 92 KiB layer norms/biases) & prefetch next slice immediately
                int q0_job = -1, q0_slot = -1;
                consume_job_and_prefetch_next(q0_job, q0_slot);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_layer_vec.data(),
                                                 d_stage[q0_slot].as<uint8_t>() + vit_jobs[static_cast<size_t>(q0_job)].extra_off,
                                                 layer_vec_bytes, cudaMemcpyDeviceToDevice, stream));

                // 1) Pre-attention LayerNorm -> d_norm_f16 [n_tok, D]
                kernel_muse_res_bias_layernorm<<<n_tok, 256, 0, stream>>>(
                    d_x.as<float>(), nullptr, nullptr, d_ln1w, d_ln1b,
                    nullptr, d_norm_f16.as<__half>(), n_tok, D, v_eps_);

                // 2) Q, K, V projections + bias + exact 2D pairwise RoPE + [H, n_tok, hd] FP16 transpose
                const dim3 rope_grid(static_cast<unsigned>(n_tok), static_cast<unsigned>(H));
                run_pipe_sliced_linear(lm.w_q, nullptr, d_norm_f16.as<__half>(), d_x2.data(),
                                       n_tok, D, D, false, false, layer_vec_bytes, q0_job, q0_slot);
                kernel_muse_bias_rope_transpose_f16<true><<<rope_grid, 128, 0, stream>>>(
                    d_x2.as<float>(), d_bq, d_rpos_w, d_rpos_h, d_q_bh, n_tok, H, hd, muse_rope_theta_);

                run_pipe_sliced_linear(lm.w_k, nullptr, d_norm_f16.as<__half>(), d_x2.data(),
                                       n_tok, D, D, false, false);
                kernel_muse_bias_rope_transpose_f16<true><<<rope_grid, 128, 0, stream>>>(
                    d_x2.as<float>(), d_bk, d_rpos_w, d_rpos_h, d_k_bh, n_tok, H, hd, muse_rope_theta_);

                run_pipe_sliced_linear(lm.w_v, nullptr, d_norm_f16.as<__half>(), d_x2.data(),
                                       n_tok, D, D, false, false);
                kernel_muse_bias_rope_transpose_f16<false><<<rope_grid, 128, 0, stream>>>(
                    d_x2.as<float>(), d_bv, nullptr, nullptr, d_v_bh, n_tok, H, hd, muse_rope_theta_);

                // 3) Exact Global or Block-Diagonal Sparse Window FlashAttention -> d_norm_f16 [n_tok, D]
                const bool is_global = (il == v_layers_ - 1) || (((il + 1) % muse_sparse_factor_) == 0);
                auto launch_attn_span = [&](int s_start, int s_end) {
                    const int span_len = s_end - s_start;
                    if (span_len <= 0) return;
                    const dim3 agrid(static_cast<unsigned>((span_len + 3) / 4), static_cast<unsigned>(H));
                    if (hd == 96) {
                        kernel_muse_flash_attn_span_f16<96><<<agrid, 128, 0, stream>>>(
                            d_q_bh, d_k_bh, d_v_bh, d_norm_f16.as<__half>(),
                            n_tok, H, hd, s_start, s_end, attn_scale);
                    } else {
                        kernel_muse_flash_attn_span_f16<128><<<agrid, 128, 0, stream>>>(
                            d_q_bh, d_k_bh, d_v_bh, d_norm_f16.as<__half>(),
                            n_tok, H, hd, s_start, s_end, attn_scale);
                    }
                };
                if (is_global || sp_slens.size() <= 1) {
                    launch_attn_span(0, n_tok);
                } else {
                    int off = 0;
                    for (int slen : sp_slens) {
                        launch_attn_span(off, off + slen);
                        off += slen;
                    }
                }

                // 4) Attention output projection + residual + bias + ln2 -> d_norm_f16
                run_pipe_sliced_linear(lm.w_o, nullptr, d_norm_f16.as<__half>(), d_x2.data(),
                                       n_tok, D, D, false, false);
                kernel_muse_res_bias_layernorm<<<n_tok, 256, 0, stream>>>(
                    d_x.as<float>(), d_x2.as<float>(), d_bo, d_ln2w, d_ln2b,
                    nullptr, d_norm_f16.as<__half>(), n_tok, D, v_eps_);

                // 5) 1.0x Single-Pass K-Split FFN (0 extra VRAM, full M=n_tok TC, fused bias + erff GELU!)
                if (can_ksplit_ffn) {
                    for (int p = 0; p < ffn_k_chunks; ++p) {
                        const int k0 = p * ffn_k_chunk_sz;
                        const int kc = std::min(ffn_k_chunk_sz, FFN - k0);
                        int ju = -1, su = -1;
                        consume_job_and_prefetch_next(ju, su);
                        launch_tc_gemm_slice(d_stage[su].data(), lm.w_up->dtype,
                                             d_norm_f16.as<__half>(), d_bup ? (d_bup + k0) : nullptr,
                                             d_ffn_f16, n_tok, kc, D, 0, kc, true, true, false);
                        pipe.mark_compute_done(su, stream);

                        int jd = -1, sd = -1;
                        consume_job_and_prefetch_next(jd, sd);
                        launch_tc_gemm_slice(d_stage[sd].data(), lm.w_dn->dtype,
                                             d_ffn_f16, nullptr,
                                             d_x2.data(), n_tok, D, kc, 0, D, false, false, (p > 0));
                        pipe.mark_compute_done(sd, stream);
                    }
                } else {
                    for (int m0 = 0; m0 < n_tok; m0 += ffn_m_tile) {
                        const int mc = std::min(ffn_m_tile, n_tok - m0);
                        run_pipe_sliced_linear(lm.w_up, d_bup,
                                               d_norm_f16.as<__half>() + static_cast<size_t>(m0) * D,
                                               d_ffn_f16, mc, FFN, D, true, true);
                        run_pipe_sliced_linear(lm.w_dn, nullptr,
                                               d_ffn_f16,
                                               d_x2.as<float>() + static_cast<size_t>(m0) * D,
                                               mc, D, FFN, false, false);
                    }
                }

                // Residual add + ffn_down bias into d_x
                kernel_muse_res_bias_layernorm<<<n_tok, 256, 0, stream>>>(
                    d_x.as<float>(), d_x2.as<float>(), d_bdn,
                    nullptr, nullptr, nullptr, nullptr, n_tok, D, v_eps_);
            }
            pipe.drain(stream);
        }

        // Step E: v.post_ln -> inv_perm -> Channel-Outer Pixel-Shuffle -> mm.0/1/2 Adapter MLP (3-stage pipeline!)
        {
            const TensorMeta* post_w = gguf_.find_tensor("v.post_ln.weight");
            const TensorMeta* post_b = gguf_.find_tensor("v.post_ln.bias");

            float* h_post = h_stage[0].as<float>();
            host_copy_tensor_as_f32(gguf_.tensor_data(*post_w), post_w->dtype, h_post, static_cast<size_t>(D));
            host_copy_tensor_as_f32(gguf_.tensor_data(*post_b), post_b->dtype, h_post + D, static_cast<size_t>(D));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_layer_vec.data(), h_post,
                                             static_cast<size_t>(D) * 2 * sizeof(float),
                                             cudaMemcpyHostToDevice, stream));

            kernel_muse_res_bias_layernorm<<<n_tok, 256, 0, stream>>>(
                d_x.as<float>(), nullptr, nullptr,
                d_layer_vec.as<float>(), d_layer_vec.as<float>() + D,
                d_x.as<float>(), nullptr, n_tok, D, v_eps_);

            kernel_muse_gather_rows_f32<<<n_tok, 256, 0, stream>>>(
                d_x.as<float>(), d_inv_perm, d_x2.as<float>(), n_tok, D);

            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            d_x.free();
            d_norm_f16.free();
            d_shared.free();

            const int mm0_k = static_cast<int>(mm0_w->dims[0]);
            const int mm0_n = static_cast<int>(mm0_w->dims[1]);
            const int mm1_k = static_cast<int>(mm1_w->dims[0]);
            const int mm1_n = static_cast<int>(mm1_w->dims[1]);
            const int mm2_k = static_cast<int>(mm2_w->dims[0]);
            const int mm2_n = static_cast<int>(mm2_w->dims[1]);
            if (mm0_k != D * ds2 || mm1_k != mm0_n || mm2_k != mm1_n || mm2_n != proj_dim_) {
                return Status::Error(5, "Muse-Glimmer adapter MLP (mm.0/1/2) dimension mismatch");
            }

            CudaBuffer d_mm_a(static_cast<size_t>(n_out) * std::max(mm0_k, mm2_k) * sizeof(__half));
            CudaBuffer d_mm_b(static_cast<size_t>(n_out) * std::max(mm0_n, mm1_n) * sizeof(__half));

            kernel_muse_pixel_shuffle_f16<<<n_out, 256, 0, stream>>>(
                d_x2.as<float>(), d_ds_perm, d_mm_a.as<__half>(), n_out, D, ds2);
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            d_x2.free();

            auto upload_opt_bias = [&](const TensorMeta* b_tm, int N) -> const float* {
                if (!b_tm) return nullptr;
                const size_t nb = static_cast<size_t>(N) * sizeof(float);
                if (d_layer_vec.size() < nb) d_layer_vec.allocate(nb);
                std::vector<float> hb(static_cast<size_t>(N));
                host_copy_tensor_as_f32(gguf_.tensor_data(*b_tm), b_tm->dtype, hb.data(), static_cast<size_t>(N));
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_layer_vec.data(), hb.data(), nb, cudaMemcpyHostToDevice, stream));
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                return d_layer_vec.as<float>();
            };

            std::vector<HostCopyJob> mm_jobs;
            append_row_slice_jobs(mm_jobs, mm0_w);
            append_row_slice_jobs(mm_jobs, mm1_w);
            append_row_slice_jobs(mm_jobs, mm2_w);

            HostStagePipeline mm_pipe(mm_jobs, h_stage, d_stage, ev_h2d_done, ev_comp_done, copy_stream.get());
            const int total_mm_jobs = static_cast<int>(mm_jobs.size());
            int cur_j = 0;
            int cur_s = (total_mm_jobs > 0) ? mm_pipe.submit_dma(0) : -1;

            auto run_mm_linear = [&](const TensorMeta* w_tm, const TensorMeta* b_tm,
                                     const __half* d_in_f16, void* d_out_ptr,
                                     int M, int N, int K, bool out_f16, bool apply_gelu) {
                const float* d_b = upload_opt_bias(b_tm, N);
                const RowSlicePlan plan = plan_slices(w_tm);
                for (int si = 0; si < plan.n_slices; ++si) {
                    const int dslot = cur_s;
                    ev_h2d_done[dslot].wait_on(stream);
                    ++cur_j;
                    cur_s = (cur_j < total_mm_jobs) ? mm_pipe.submit_dma(cur_j) : -1;
                    const int r0 = si * plan.rows_per_slice;
                    const int nr = std::min(plan.rows_per_slice, N - r0);
                    launch_tc_gemm_slice(d_stage[dslot].data(), w_tm->dtype, d_in_f16,
                                         d_b ? (d_b + r0) : nullptr, d_out_ptr, M, nr, K, r0, N,
                                         out_f16, apply_gelu, false);
                    mm_pipe.mark_compute_done(dslot, stream);
                }
            };

            run_mm_linear(mm0_w, mm0_b, d_mm_a.as<__half>(), d_mm_b.data(), n_out, mm0_n, mm0_k, true, true);
            run_mm_linear(mm1_w, mm1_b, d_mm_b.as<__half>(), d_mm_a.data(), n_out, mm1_n, mm1_k, true, true);

            const size_t out_bytes = static_cast<size_t>(n_out) * proj_dim_ * sizeof(float);
            out.d_embeddings.allocate(out_bytes, nullptr);
            run_mm_linear(mm2_w, mm2_b, d_mm_a.as<__half>(), out.d_embeddings.data(), n_out, mm2_n, mm2_k, false, false);
            mm_pipe.drain(stream);
        }

        // Synchronize before RAII frees ALL transient GPU & pinned buffers (0.00 MiB persistent VRAM!)
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        copy_stream.synchronize();

        out.n_tokens = n_out;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

Status Gemma4Multimodal::encode_audio_fallback(const AudioData& audio,
                                               cudaStream_t stream,
                                               MultimodalEmbeddings& out) {
    const auto t0 = std::chrono::steady_clock::now();
    int n_frames = 0;
    std::vector<float> mel = compute_log_mel_spectrogram(audio, a_mel_bins_, n_frames);

    auto run_conv2d_s2_gpu = [&](const CudaBuffer& d_in, int T_in, int F_in, int C_in,
                                 const std::string& w_name, const std::string& n_name,
                                 int& T_out, int& F_out, int& C_out, CudaBuffer& d_out) {
        const TensorMeta* w_tm = gguf_.find_tensor(w_name);
        if (!w_tm) throw std::runtime_error("Missing audio conv tensor: " + w_name);
        C_out = static_cast<int>(w_tm->dims[3]);
        T_out = (T_in + 1) / 2;
        F_out = (F_in + 1) / 2;

        CudaBuffer d_w(static_cast<size_t>(w_tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_w.data(), gguf_.tensor_data(*w_tm),
                                         static_cast<size_t>(w_tm->nbytes), cudaMemcpyHostToDevice, stream));
        CudaBuffer d_nw;
        const float* nw_ptr = nullptr;
        if (const TensorMeta* n_tm = gguf_.find_tensor(n_name)) {
            d_nw.allocate(static_cast<size_t>(n_tm->nbytes));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_nw.data(), gguf_.tensor_data(*n_tm),
                                             static_cast<size_t>(n_tm->nbytes), cudaMemcpyHostToDevice, stream));
            nw_ptr = d_nw.as<float>();
        }
        d_out.allocate(static_cast<size_t>(T_out) * F_out * C_out * sizeof(float));
        kernel_audio_conv2d_s2_ln_relu<<<T_out * F_out, (C_out <= 32) ? 32 : 128, 0, stream>>>(
            d_in.as<float>(), d_w.as<float>(), nw_ptr, d_out.as<float>(),
            T_in, F_in, C_in, T_out, F_out, C_out, a_eps_);
    };

    try {
        CudaBuffer d_mel(mel.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_mel.data(), mel.data(), mel.size() * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
        int t1 = 0, f1 = 0, c1 = 0;
        CudaBuffer d_h1;
        run_conv2d_s2_gpu(d_mel, n_frames, a_mel_bins_, 1, "a.conv1d.0.weight", "a.conv1d.0.norm.weight", t1, f1, c1, d_h1);
        int T = 0, f2 = 0, c2 = 0;
        CudaBuffer d_cur;
        run_conv2d_s2_gpu(d_h1, t1, f1, c1, "a.conv1d.1.weight", "a.conv1d.1.norm.weight", T, f2, c2, d_cur);

        const int D = a_embd_;
        const int H = a_heads_;
        const int hd = D / H;

        CudaBuffer d_x(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer w_tmp, x_tmp, norm_w, pds_w;
        clippable_matmul_fallback("a.input_projection.weight", d_cur.as<float>(), d_x.as<float>(), T, D, f2 * c2, w_tmp, x_tmp, stream);

        CudaBuffer d_q(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_k(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_v(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_o(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_ff(static_cast<size_t>(T) * a_ffn_ * sizeof(float));
        CudaBuffer d_pw1(static_cast<size_t>(T) * 2 * D * sizeof(float));
        CudaBuffer d_glu(static_cast<size_t>(T) * D * sizeof(float));

        auto load_norm = [&](const std::string& name) -> const float* {
            const TensorMeta* tm = gguf_.find_tensor(name);
            if (!tm) return nullptr;
            norm_w.allocate(static_cast<size_t>(tm->nbytes));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(norm_w.data(), gguf_.tensor_data(*tm),
                                             static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice, stream));
            return norm_w.as<float>();
        };

        const float q_scale = (1.0f / std::sqrt(static_cast<float>(hd))) / std::log(2.0f);
        const float k_scale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);

        for (int il = 0; il < a_layers_; ++il) {
            const std::string p = "a.blk." + std::to_string(il) + ".";
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ffn_norm.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul_fallback(p + "ffn_up.weight", d_cur.as<float>(), d_ff.as<float>(), T, a_ffn_, D, w_tmp, x_tmp, stream);
            kernels::silu_f32(d_ff.as<float>(), d_ff.as<float>(), static_cast<int64_t>(T) * a_ffn_, stream);
            clippable_matmul_fallback(p + "ffn_down.weight", d_ff.as<float>(), d_cur.as<float>(), T, D, a_ffn_, w_tmp, x_tmp, stream);
            if (const float* pn = load_norm(p + "ffn_post_norm.weight")) {
                kernels::rms_norm(d_cur.as<float>(), pn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::add_scaled_f32(d_x.as<float>(), d_cur.as<float>(), d_x.as<float>(), 0.5f, static_cast<int64_t>(T) * D, stream);

            kernels::rms_norm(d_x.as<float>(), load_norm(p + "attn_pre_norm.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul_fallback(p + "attn_q.weight", d_cur.as<float>(), d_q.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            clippable_matmul_fallback(p + "attn_k.weight", d_cur.as<float>(), d_k.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            clippable_matmul_fallback(p + "attn_v.weight", d_cur.as<float>(), d_v.as<float>(), T, D, D, w_tmp, x_tmp, stream);

            const float* pds = nullptr;
            if (const TensorMeta* pdm = gguf_.find_tensor(p + "per_dim_scale.weight")) {
                pds_w.allocate(static_cast<size_t>(pdm->nbytes));
                SONIC_CUDA_CHECK(cudaMemcpyAsync(pds_w.data(), gguf_.tensor_data(*pdm),
                                                 static_cast<size_t>(pdm->nbytes), cudaMemcpyHostToDevice, stream));
                pds = pds_w.as<float>();
            }
            dim3 agrid(static_cast<unsigned>(H), static_cast<unsigned>(T));
            kernel_conformer_attn<<<agrid, hd, 0, stream>>>(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), pds, d_o.as<float>(),
                T, H, hd, q_scale, k_scale, 50.0f, 12);

            clippable_matmul_fallback(p + "attn_out.weight", d_o.as<float>(), d_cur.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            if (const float* pn = load_norm(p + "attn_post_norm.weight")) {
                kernels::rms_norm(d_cur.as<float>(), pn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::add_f32(d_x.as<float>(), d_cur.as<float>(), d_x.as<float>(), static_cast<int64_t>(T) * D, stream);

            kernels::rms_norm(d_x.as<float>(), load_norm(p + "norm_conv.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul_fallback(p + "conv_pw1.weight", d_cur.as<float>(), d_pw1.as<float>(), T, 2 * D, D, w_tmp, x_tmp, stream);
            kernel_glu_half<<<T, 256, 0, stream>>>(d_pw1.as<float>(), d_glu.as<float>(), T, D);

            if (const TensorMeta* dw = gguf_.find_tensor(p + "conv_dw.weight")) {
                w_tmp.allocate(static_cast<size_t>(dw->nbytes));
                SONIC_CUDA_CHECK(cudaMemcpyAsync(w_tmp.data(), gguf_.tensor_data(*dw),
                                                 static_cast<size_t>(dw->nbytes), cudaMemcpyHostToDevice, stream));
                kernel_causal_dw_conv1d<<<T, 256, 0, stream>>>(
                    d_glu.as<float>(), w_tmp.as<float>(), d_cur.as<float>(), T, D, static_cast<int>(dw->dims[0]));
            }
            if (const float* cn = load_norm(p + "conv_norm.weight")) {
                kernels::rms_norm(d_cur.as<float>(), cn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::silu_f32(d_cur.as<float>(), d_cur.as<float>(), static_cast<int64_t>(T) * D, stream);
            clippable_matmul_fallback(p + "conv_pw2.weight", d_cur.as<float>(), d_glu.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            kernels::add_f32(d_x.as<float>(), d_glu.as<float>(), d_x.as<float>(), static_cast<int64_t>(T) * D, stream);

            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ffn_norm_1.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul_fallback(p + "ffn_up_1.weight", d_cur.as<float>(), d_ff.as<float>(), T, a_ffn_, D, w_tmp, x_tmp, stream);
            kernels::silu_f32(d_ff.as<float>(), d_ff.as<float>(), static_cast<int64_t>(T) * a_ffn_, stream);
            clippable_matmul_fallback(p + "ffn_down_1.weight", d_ff.as<float>(), d_cur.as<float>(), T, D, a_ffn_, w_tmp, x_tmp, stream);
            if (const float* pn = load_norm(p + "ffn_post_norm_1.weight")) {
                kernels::rms_norm(d_cur.as<float>(), pn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::add_scaled_f32(d_x.as<float>(), d_cur.as<float>(), d_x.as<float>(), 0.5f, static_cast<int64_t>(T) * D, stream);

            if (const float* ln2 = load_norm(p + "ln2.weight")) {
                kernels::rms_norm(d_x.as<float>(), ln2, d_x.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
        }

        int mid_dim = D;
        CudaBuffer d_mid;
        if (const TensorMeta* op = gguf_.find_tensor("a.pre_encode.out.weight")) {
            mid_dim = static_cast<int>(op->dims[1]);
            d_mid.allocate(static_cast<size_t>(T) * mid_dim * sizeof(float));
            clippable_matmul_fallback("a.pre_encode.out.weight", d_x.as<float>(), d_mid.as<float>(), T, mid_dim, D, w_tmp, x_tmp, stream);
            if (const float* b = load_norm("a.pre_encode.out.bias")) {
                kernel_add_bias_row<<<T, 256, 0, stream>>>(d_mid.as<float>(), b, T, mid_dim);
            }
        } else {
            d_mid = std::move(d_x);
        }

        kernels::rms_norm(d_mid.as<float>(), nullptr, d_mid.as<float>(), T, mid_dim, a_eps_, 1.0f, stream);
        out.d_embeddings.allocate(static_cast<size_t>(T) * proj_dim_ * sizeof(float), out_pool_);
        clippable_matmul_fallback("mm.a.input_projection.weight", d_mid.as<float>(), out.d_embeddings.as<float>(),
                                  T, proj_dim_, mid_dim, w_tmp, x_tmp, stream);
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out.n_tokens = T;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }
    const auto t_end = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    return Status::Ok();
}

} // namespace sonic
