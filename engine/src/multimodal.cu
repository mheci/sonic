#include "sonic/multimodal.h"
#include "sonic/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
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

} // namespace

// ============================================================================
// Image & Audio File Loaders
// ============================================================================

Status load_image_file(const std::string& path, ImageData& out) {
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
