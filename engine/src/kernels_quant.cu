#include "sonic/kernels.h"
#include "sonic/cuda_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

namespace sonic::kernels {

namespace {

// ============================================================================
// Device helper: warp shuffle sum
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float load_half_unaligned(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ void decode_q4k_scale_min(const uint8_t* scales, int j,
                                                     uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m  = scales[j + 4] & 63u;
    } else {
        sc = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
        m  = (scales[j + 4] >> 4)    | ((scales[j]     >> 6) << 4);
    }
}

// ============================================================================
// Warp-specialized GEMV kernels (M = 1..8 tokens per call, 4 warps = 4 rows/block)
// Weight W is [N rows x K cols] in GGML block layout.
// ============================================================================

template <int MAX_M>
__global__ void kernel_gemv_q4_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 8; // K / 256
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;

    // Lane l (0..31) reads uint32_t word l of qs[128]:
    // group g = l / 8 (0..3), byte offset in group = (l & 7) * 4
    const int g = lane >> 3;
    const int byte_in_g = (lane & 7) << 2;
    const int elem_lo = (g << 6) + byte_in_g;
    const int elem_hi = elem_lo + 32;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 144;
        const float d    = __half2float(*reinterpret_cast<const __half*>(blk));
        const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
        const uint8_t* scales = blk + 4;

        uint8_t sc0, m0, sc1, m1;
        decode_q4k_scale_min(scales, 2 * g,     sc0, m0);
        decode_q4k_scale_min(scales, 2 * g + 1, sc1, m1);

        const float d1 = d * static_cast<float>(sc0);
        const float dm1 = dmin * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1);
        const float dm2 = dmin * static_cast<float>(m1);

        // Coalesced 128-byte warp load of qs (144 % 4 == 0, offset 16 % 4 == 0)
        const uint32_t q4 = reinterpret_cast<const uint32_t*>(blk + 16)[lane];

        const float w_lo0 = d1 * static_cast<float>((q4 >>  0) & 0xFu) - dm1;
        const float w_lo1 = d1 * static_cast<float>((q4 >>  8) & 0xFu) - dm1;
        const float w_lo2 = d1 * static_cast<float>((q4 >> 16) & 0xFu) - dm1;
        const float w_lo3 = d1 * static_cast<float>((q4 >> 24) & 0xFu) - dm1;

        const float w_hi0 = d2 * static_cast<float>((q4 >>  4) & 0xFu) - dm2;
        const float w_hi1 = d2 * static_cast<float>((q4 >> 12) & 0xFu) - dm2;
        const float w_hi2 = d2 * static_cast<float>((q4 >> 20) & 0xFu) - dm2;
        const float w_hi3 = d2 * static_cast<float>((q4 >> 28) & 0xFu) - dm2;

        const int k_base = b << 8;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float* xm = X + static_cast<size_t>(m) * K + k_base;
                const float4 xlo = *reinterpret_cast<const float4*>(xm + elem_lo);
                const float4 xhi = *reinterpret_cast<const float4*>(xm + elem_hi);
                acc[m] += w_lo0 * xlo.x + w_lo1 * xlo.y + w_lo2 * xlo.z + w_lo3 * xlo.w +
                          w_hi0 * xhi.x + w_hi1 * xhi.y + w_hi2 * xhi.z + w_hi3 * xhi.w;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * N + row] = sum;
            }
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_q6_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;
    const int is = lane >> 4; // 0 or 1

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float    d  = load_half_unaligned(blk + 208);

        const int k_base = b << 8;

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql_h = ql + half_idx * 64;
            const uint8_t* qh_h = qh + half_idx * 32;
            const int8_t*  sc_h = sc + half_idx * 8;

            const uint8_t ql0 = ql_h[lane];
            const uint8_t ql1 = ql_h[lane + 32];
            const uint8_t qhv = qh_h[lane];

            const int q1 = static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;

            const float w1 = d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1);
            const float w2 = d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2);
            const float w3 = d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3);
            const float w4 = d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4);

            const int off = k_base + half_idx * 128 + lane;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float* xm = X + static_cast<size_t>(m) * K + off;
                    acc[m] += w1 * xm[0] + w2 * xm[32] + w3 * xm[64] + w4 * xm[96];
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * N + row] = sum;
            }
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_q4_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 5; // K / 32
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 18;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Each lane handles 1 block at a time (32 blocks per warp iteration)
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 18;
        const float d = load_half_unaligned(blk);
        const uint8_t* qs = blk + 2;
        const int k_base = b << 5;

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float* xm = X + static_cast<size_t>(m) * K + k_base;
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = qs[j];
                    const float v0 = static_cast<float>(static_cast<int>(q & 0xFu) - 8);
                    const float v1 = static_cast<float>(static_cast<int>(q >> 4) - 8);
                    s += v0 * xm[j] + v1 * xm[j + 16];
                }
                acc[m] += d * s;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_q8_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
        const float d = load_half_unaligned(blk);
        const int8_t q = static_cast<int8_t>(blk[2 + lane]);
        const float w = d * static_cast<float>(q);
        const int k_idx = (b << 5) + lane;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                acc[m] += w * X[static_cast<size_t>(m) * K + k_idx];
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_bf16(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const __nv_bfloat16* row_ptr = W + static_cast<size_t>(row) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int K4 = K >> 2;
    for (int i = lane; i < K4; i += 32) {
        const uint2 w_pack = reinterpret_cast<const uint2*>(row_ptr)[i];
        __nv_bfloat162 b0, b1;
        memcpy(&b0, &w_pack.x, sizeof(b0));
        memcpy(&b1, &w_pack.y, sizeof(b1));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K)[i];
                acc[m] += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
            }
        }
    }

    for (int k = (K4 << 2) + lane; k < K; k += 32) {
        const float w = __bfloat162float(row_ptr[k]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] += w * X[static_cast<size_t>(m) * K + k];
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_f16(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const __half* row_ptr = W + static_cast<size_t>(row) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int K4 = K >> 2;
    for (int i = lane; i < K4; i += 32) {
        const uint2 w_pack = reinterpret_cast<const uint2*>(row_ptr)[i];
        __half2 h0, h1;
        memcpy(&h0, &w_pack.x, sizeof(h0));
        memcpy(&h1, &w_pack.y, sizeof(h1));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K)[i];
                acc[m] += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
            }
        }
    }
    for (int k = (K4 << 2) + lane; k < K; k += 32) {
        const float w = __half2float(row_ptr[k]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] += w * X[static_cast<size_t>(m) * K + k];
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const float* row_ptr = W + static_cast<size_t>(row) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int K4 = K >> 2;
    for (int i = lane; i < K4; i += 32) {
        const float4 wv = reinterpret_cast<const float4*>(row_ptr)[i];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K)[i];
                acc[m] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    for (int k = (K4 << 2) + lane; k < K; k += 32) {
        const float w = row_ptr[k];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] += w * X[static_cast<size_t>(m) * K + k];
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

template <int MAX_M>
__global__ void kernel_gemv_fp8(
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const __nv_fp8_e4m3* row_ptr = W + static_cast<size_t>(row) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        const float w = static_cast<float>(row_ptr[k]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] += w * X[static_cast<size_t>(m) * K + k];
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

// ============================================================================
// Fast Dequantization Kernels (Q4_K / Q6_K / Q4_0 / Q8_0 / BF16 / F16 / F32 / FP8 -> F16 or F32)
// ============================================================================

template <typename OutT>
__device__ __forceinline__ OutT cast_out(float v);

template <>
__device__ __forceinline__ float cast_out<float>(float v) { return v; }

template <>
__device__ __forceinline__ __half cast_out<__half>(float v) { return __float2half(v); }

template <typename OutT>
__global__ void kernel_dequant_q4_k(
    const uint8_t* __restrict__ src,
    OutT* __restrict__ dst,
    int N, int K, float scale) {
    const int n_blocks = K >> 8;
    const int blk_global = blockIdx.x;
    const int total_blocks = N * n_blocks;
    if (blk_global >= total_blocks) return;

    const int lane = threadIdx.x; // 0..31 -> handles 8 elements (4 lo + 4 hi)
    const uint8_t* blk = src + static_cast<size_t>(blk_global) * 144;
    const float d    = __half2float(*reinterpret_cast<const __half*>(blk)) * scale;
    const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2)) * scale;
    const uint8_t* scales = blk + 4;

    const int g = lane >> 3;
    const int byte_in_g = (lane & 7) << 2;
    const int elem_lo = (g << 6) + byte_in_g;
    const int elem_hi = elem_lo + 32;

    uint8_t sc0, m0, sc1, m1;
    decode_q4k_scale_min(scales, 2 * g,     sc0, m0);
    decode_q4k_scale_min(scales, 2 * g + 1, sc1, m1);

    const float d1 = d * static_cast<float>(sc0);
    const float dm1 = dmin * static_cast<float>(m0);
    const float d2 = d * static_cast<float>(sc1);
    const float dm2 = dmin * static_cast<float>(m1);

    const uint32_t q4 = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
    OutT* out = dst + static_cast<size_t>(blk_global) * 256;

    out[elem_lo + 0] = cast_out<OutT>(d1 * static_cast<float>((q4 >>  0) & 0xFu) - dm1);
    out[elem_lo + 1] = cast_out<OutT>(d1 * static_cast<float>((q4 >>  8) & 0xFu) - dm1);
    out[elem_lo + 2] = cast_out<OutT>(d1 * static_cast<float>((q4 >> 16) & 0xFu) - dm1);
    out[elem_lo + 3] = cast_out<OutT>(d1 * static_cast<float>((q4 >> 24) & 0xFu) - dm1);

    out[elem_hi + 0] = cast_out<OutT>(d2 * static_cast<float>((q4 >>  4) & 0xFu) - dm2);
    out[elem_hi + 1] = cast_out<OutT>(d2 * static_cast<float>((q4 >> 12) & 0xFu) - dm2);
    out[elem_hi + 2] = cast_out<OutT>(d2 * static_cast<float>((q4 >> 20) & 0xFu) - dm2);
    out[elem_hi + 3] = cast_out<OutT>(d2 * static_cast<float>((q4 >> 28) & 0xFu) - dm2);
}

template <typename OutT>
__global__ void kernel_dequant_q6_k(
    const uint8_t* __restrict__ src,
    OutT* __restrict__ dst,
    int N, int K, float scale) {
    const int n_blocks = K >> 8;
    const int blk_global = blockIdx.x;
    if (blk_global >= N * n_blocks) return;

    const int lane = threadIdx.x; // 0..31
    const int is = lane >> 4;
    const uint8_t* blk = src + static_cast<size_t>(blk_global) * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float    d  = load_half_unaligned(blk + 208) * scale;
    OutT* out = dst + static_cast<size_t>(blk_global) * 256;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql_h = ql + h * 64;
        const uint8_t* qh_h = qh + h * 32;
        const int8_t*  sc_h = sc + h * 8;
        const uint8_t ql0 = ql_h[lane];
        const uint8_t ql1 = ql_h[lane + 32];
        const uint8_t qhv = qh_h[lane];

        const int q1 = static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;

        const int base = h * 128 + lane;
        out[base +  0] = cast_out<OutT>(d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1));
        out[base + 32] = cast_out<OutT>(d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2));
        out[base + 64] = cast_out<OutT>(d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3));
        out[base + 96] = cast_out<OutT>(d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4));
    }
}

template <typename OutT>
__global__ void kernel_dequant_q4_0(
    const uint8_t* __restrict__ src,
    OutT* __restrict__ dst,
    int total_blocks, float scale) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const uint8_t* blk = src + static_cast<size_t>(b) * 18;
    const float d = load_half_unaligned(blk) * scale;
    const uint8_t* qs = blk + 2;
    OutT* out = dst + static_cast<size_t>(b) * 32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = qs[j];
        out[j]      = cast_out<OutT>(d * static_cast<float>(static_cast<int>(q & 0xFu) - 8));
        out[j + 16] = cast_out<OutT>(d * static_cast<float>(static_cast<int>(q >> 4) - 8));
    }
}

template <typename OutT>
__global__ void kernel_dequant_q8_0(
    const uint8_t* __restrict__ src,
    OutT* __restrict__ dst,
    int total_blocks, float scale) {
    const int b = blockIdx.x;
    if (b >= total_blocks) return;
    const int lane = threadIdx.x;
    const uint8_t* blk = src + static_cast<size_t>(b) * 34;
    const float d = load_half_unaligned(blk) * scale;
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    dst[static_cast<size_t>(b) * 32 + lane] = cast_out<OutT>(d * static_cast<float>(q));
}

template <typename InT, typename OutT>
__global__ void kernel_cast_linear(const InT* __restrict__ src, OutT* __restrict__ dst,
                                   int64_t n, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    if constexpr (std::is_same_v<InT, float>) {
        v = src[i];
    } else if constexpr (std::is_same_v<InT, __half>) {
        v = __half2float(src[i]);
    } else if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
        v = __bfloat162float(src[i]);
    } else if constexpr (std::is_same_v<InT, __nv_fp8_e4m3>) {
        v = static_cast<float>(src[i]);
    }
    dst[i] = cast_out<OutT>(v * scale);
}

template <typename OutT>
void launch_dequant(const void* src, DType dtype, OutT* dst, int N, int K, float scale, cudaStream_t stream) {
    const int64_t nelem = static_cast<int64_t>(N) * K;
    if (nelem <= 0) return;

    switch (dtype) {
        case DType::Q4_K: {
            const int total_blocks = N * (K / 256);
            kernel_dequant_q4_k<OutT><<<total_blocks, 32, 0, stream>>>(
                static_cast<const uint8_t*>(src), dst, N, K, scale);
            break;
        }
        case DType::Q6_K: {
            const int total_blocks = N * (K / 256);
            kernel_dequant_q6_k<OutT><<<total_blocks, 32, 0, stream>>>(
                static_cast<const uint8_t*>(src), dst, N, K, scale);
            break;
        }
        case DType::Q4_0: {
            const int total_blocks = static_cast<int>(nelem / 32);
            kernel_dequant_q4_0<OutT><<<(total_blocks + 255) / 256, 256, 0, stream>>>(
                static_cast<const uint8_t*>(src), dst, total_blocks, scale);
            break;
        }
        case DType::Q8_0: {
            const int total_blocks = static_cast<int>(nelem / 32);
            kernel_dequant_q8_0<OutT><<<total_blocks, 32, 0, stream>>>(
                static_cast<const uint8_t*>(src), dst, total_blocks, scale);
            break;
        }
        case DType::BF16:
            kernel_cast_linear<__nv_bfloat16, OutT><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), dst, nelem, scale);
            break;
        case DType::F16:
            kernel_cast_linear<__half, OutT><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                static_cast<const __half*>(src), dst, nelem, scale);
            break;
        case DType::F32:
            kernel_cast_linear<float, OutT><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                static_cast<const float*>(src), dst, nelem, scale);
            break;
        case DType::FP8_E4M3:
            kernel_cast_linear<__nv_fp8_e4m3, OutT><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                static_cast<const __nv_fp8_e4m3*>(src), dst, nelem, scale);
            break;
        default:
            break;
    }
}

// Gather rows kernel from GPU-resident table
__global__ void kernel_get_rows_q6_k(
    const uint8_t* __restrict__ table,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int n_rows, int K, float scale) {
    const int row_out = blockIdx.x;
    const int blk_in_row = blockIdx.y;
    const int n_blocks = K >> 8;
    if (row_out >= n_rows || blk_in_row >= n_blocks) return;

    const int32_t tok = ids[row_out];
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* blk = table + static_cast<size_t>(tok) * row_bytes + static_cast<size_t>(blk_in_row) * 210;

    const int lane = threadIdx.x;
    const int is = lane >> 4;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float    d  = load_half_unaligned(blk + 208) * scale;
    float* dst = out + static_cast<size_t>(row_out) * K + static_cast<size_t>(blk_in_row) * 256;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql_h = ql + h * 64;
        const uint8_t* qh_h = qh + h * 32;
        const int8_t*  sc_h = sc + h * 8;
        const uint8_t ql0 = ql_h[lane];
        const uint8_t ql1 = ql_h[lane + 32];
        const uint8_t qhv = qh_h[lane];

        const int q1 = static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;

        const int base = h * 128 + lane;
        dst[base +  0] = d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1);
        dst[base + 32] = d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2);
        dst[base + 64] = d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3);
        dst[base + 96] = d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4);
    }
}

__global__ void kernel_get_rows_q4_k(
    const uint8_t* __restrict__ table,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int n_rows, int K, float scale) {
    const int row_out = blockIdx.x;
    const int blk_in_row = blockIdx.y;
    const int n_blocks = K >> 8;
    if (row_out >= n_rows || blk_in_row >= n_blocks) return;

    const int32_t tok = ids[row_out];
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* blk = table + static_cast<size_t>(tok) * row_bytes + static_cast<size_t>(blk_in_row) * 144;

    const int lane = threadIdx.x;
    const float d    = __half2float(*reinterpret_cast<const __half*>(blk)) * scale;
    const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2)) * scale;
    const uint8_t* scales = blk + 4;

    const int g = lane >> 3;
    const int byte_in_g = (lane & 7) << 2;
    const int elem_lo = (g << 6) + byte_in_g;
    const int elem_hi = elem_lo + 32;

    uint8_t sc0, m0, sc1, m1;
    decode_q4k_scale_min(scales, 2 * g,     sc0, m0);
    decode_q4k_scale_min(scales, 2 * g + 1, sc1, m1);

    const float d1 = d * static_cast<float>(sc0);
    const float dm1 = dmin * static_cast<float>(m0);
    const float d2 = d * static_cast<float>(sc1);
    const float dm2 = dmin * static_cast<float>(m1);

    const uint32_t q4 = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
    float* dst = out + static_cast<size_t>(row_out) * K + static_cast<size_t>(blk_in_row) * 256;

    dst[elem_lo + 0] = d1 * static_cast<float>((q4 >>  0) & 0xFu) - dm1;
    dst[elem_lo + 1] = d1 * static_cast<float>((q4 >>  8) & 0xFu) - dm1;
    dst[elem_lo + 2] = d1 * static_cast<float>((q4 >> 16) & 0xFu) - dm1;
    dst[elem_lo + 3] = d1 * static_cast<float>((q4 >> 24) & 0xFu) - dm1;

    dst[elem_hi + 0] = d2 * static_cast<float>((q4 >>  4) & 0xFu) - dm2;
    dst[elem_hi + 1] = d2 * static_cast<float>((q4 >> 12) & 0xFu) - dm2;
    dst[elem_hi + 2] = d2 * static_cast<float>((q4 >> 20) & 0xFu) - dm2;
    dst[elem_hi + 3] = d2 * static_cast<float>((q4 >> 28) & 0xFu) - dm2;
}

template <typename InT>
__global__ void kernel_get_rows_linear(
    const InT* __restrict__ table,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int n_rows, int K, float scale) {
    const int row_out = blockIdx.x;
    if (row_out >= n_rows) return;
    const int32_t tok = ids[row_out];
    const InT* src = table + static_cast<size_t>(tok) * K;
    float* dst = out + static_cast<size_t>(row_out) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = 0.0f;
        if constexpr (std::is_same_v<InT, float>) v = src[i];
        else if constexpr (std::is_same_v<InT, __half>) v = __half2float(src[i]);
        else if constexpr (std::is_same_v<InT, __nv_bfloat16>) v = __bfloat162float(src[i]);
        dst[i] = v * scale;
    }
}

// Fast M=1 specialized Q4_K GEMV: 2 output rows per warp (reusing float4 X loads in registers!)
__global__ void kernel_gemv_q4_k_m1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1 < N);

    const int n_blocks = K >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* rp0 = W + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* rp1 = has_row1 ? (rp0 + row_bytes) : rp0;

    const int g = lane >> 3;
    const int byte_in_g = (lane & 7) << 2;
    const int elem_lo = (g << 6) + byte_in_g;
    const int elem_hi = elem_lo + 32;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = X + (b << 8);
        const float4 xlo = __ldg(reinterpret_cast<const float4*>(xb + elem_lo));
        const float4 xhi = __ldg(reinterpret_cast<const float4*>(xb + elem_hi));
        const float sum_xlo = xlo.x + xlo.y + xlo.z + xlo.w;
        const float sum_xhi = xhi.x + xhi.y + xhi.z + xhi.w;

        // Row 0
        {
            const uint8_t* blk = rp0 + static_cast<size_t>(b) * 144;
            const __half2 dd = __ldg(reinterpret_cast<const __half2*>(blk));
            const float2 ddf = __half22float2(dd);
            uint8_t sc0, m0, sc1, m1;
            decode_q4k_scale_min(blk + 4, 2 * g,     sc0, m0);
            decode_q4k_scale_min(blk + 4, 2 * g + 1, sc1, m1);
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);

            const float dot_lo = static_cast<float>((q4 >>  0) & 0xFu) * xlo.x +
                                 static_cast<float>((q4 >>  8) & 0xFu) * xlo.y +
                                 static_cast<float>((q4 >> 16) & 0xFu) * xlo.z +
                                 static_cast<float>((q4 >> 24) & 0xFu) * xlo.w;
            const float dot_hi = static_cast<float>((q4 >>  4) & 0xFu) * xhi.x +
                                 static_cast<float>((q4 >> 12) & 0xFu) * xhi.y +
                                 static_cast<float>((q4 >> 20) & 0xFu) * xhi.z +
                                 static_cast<float>((q4 >> 28) & 0xFu) * xhi.w;
            acc0 += (ddf.x * static_cast<float>(sc0)) * dot_lo - (ddf.y * static_cast<float>(m0)) * sum_xlo +
                    (ddf.x * static_cast<float>(sc1)) * dot_hi - (ddf.y * static_cast<float>(m1)) * sum_xhi;
        }
        // Row 1 (reusing xlo, xhi, sum_xlo, sum_xhi!)
        if (has_row1) {
            const uint8_t* blk = rp1 + static_cast<size_t>(b) * 144;
            const __half2 dd = __ldg(reinterpret_cast<const __half2*>(blk));
            const float2 ddf = __half22float2(dd);
            uint8_t sc0, m0, sc1, m1;
            decode_q4k_scale_min(blk + 4, 2 * g,     sc0, m0);
            decode_q4k_scale_min(blk + 4, 2 * g + 1, sc1, m1);
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);

            const float dot_lo = static_cast<float>((q4 >>  0) & 0xFu) * xlo.x +
                                 static_cast<float>((q4 >>  8) & 0xFu) * xlo.y +
                                 static_cast<float>((q4 >> 16) & 0xFu) * xlo.z +
                                 static_cast<float>((q4 >> 24) & 0xFu) * xlo.w;
            const float dot_hi = static_cast<float>((q4 >>  4) & 0xFu) * xhi.x +
                                 static_cast<float>((q4 >> 12) & 0xFu) * xhi.y +
                                 static_cast<float>((q4 >> 20) & 0xFu) * xhi.z +
                                 static_cast<float>((q4 >> 28) & 0xFu) * xhi.w;
            acc1 += (ddf.x * static_cast<float>(sc0)) * dot_lo - (ddf.y * static_cast<float>(m0)) * sum_xlo +
                    (ddf.x * static_cast<float>(sc1)) * dot_hi - (ddf.y * static_cast<float>(m1)) * sum_xhi;
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) Y[row0] = acc0;
    if (has_row1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) Y[row0 + 1] = acc1;
    }
}

// Fast M=1 specialized Q6_K GEMV: 2 output rows per warp + __ldg()
__global__ void kernel_gemv_q6_k_m1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1 < N);

    const int n_blocks = K >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* rp0 = W + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* rp1 = has_row1 ? (rp0 + row_bytes) : rp0;
    const int is = lane >> 4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const int k_base = b << 8;
        const uint8_t* blk0 = rp0 + static_cast<size_t>(b) * 210;
        const uint8_t* blk1 = rp1 + static_cast<size_t>(b) * 210;
        const float d0 = __half2float(__ldg(reinterpret_cast<const __half*>(blk0 + 208)));
        const float d1 = has_row1 ? __half2float(__ldg(reinterpret_cast<const __half*>(blk1 + 208))) : 0.0f;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float* xm = X + k_base + h * 128 + lane;
            const float x0 = __ldg(xm +  0);
            const float x1 = __ldg(xm + 32);
            const float x2 = __ldg(xm + 64);
            const float x3 = __ldg(xm + 96);

            {
                const uint8_t* ql_h = blk0 + h * 64;
                const uint8_t* qh_h = blk0 + 128 + h * 32;
                const int8_t*  sc_h = reinterpret_cast<const int8_t*>(blk0 + 192) + h * 8;
                const uint8_t ql0 = __ldg(ql_h + lane);
                const uint8_t ql1 = __ldg(ql_h + lane + 32);
                const uint8_t qhv = __ldg(qh_h + lane);
                const float q1 = static_cast<float>(static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
                const float q2 = static_cast<float>(static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
                const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
                const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
                acc0 += d0 * (static_cast<float>(__ldg(sc_h + is + 0)) * q1 * x0 +
                              static_cast<float>(__ldg(sc_h + is + 2)) * q2 * x1 +
                              static_cast<float>(__ldg(sc_h + is + 4)) * q3 * x2 +
                              static_cast<float>(__ldg(sc_h + is + 6)) * q4 * x3);
            }
            if (has_row1) {
                const uint8_t* ql_h = blk1 + h * 64;
                const uint8_t* qh_h = blk1 + 128 + h * 32;
                const int8_t*  sc_h = reinterpret_cast<const int8_t*>(blk1 + 192) + h * 8;
                const uint8_t ql0 = __ldg(ql_h + lane);
                const uint8_t ql1 = __ldg(ql_h + lane + 32);
                const uint8_t qhv = __ldg(qh_h + lane);
                const float q1 = static_cast<float>(static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
                const float q2 = static_cast<float>(static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
                const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
                const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
                acc1 += d1 * (static_cast<float>(__ldg(sc_h + is + 0)) * q1 * x0 +
                              static_cast<float>(__ldg(sc_h + is + 2)) * q2 * x1 +
                              static_cast<float>(__ldg(sc_h + is + 4)) * q3 * x2 +
                              static_cast<float>(__ldg(sc_h + is + 6)) * q4 * x3);
            }
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) Y[row0] = acc0;
    if (has_row1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) Y[row0 + 1] = acc1;
    }
}

template <int MAX_M>
void dispatch_gemv(const void* W, DType w_dtype, const float* X, float* Y,
                   int M, int N, int K, cudaStream_t stream) {
    if constexpr (MAX_M == 1) {
        if (w_dtype == DType::Q4_K) {
            const int blocks = (N + 7) / 8; // 4 warps * 2 rows = 8 rows/block
            kernel_gemv_q4_k_m1<<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, N, K);
            return;
        }
        if (w_dtype == DType::Q6_K) {
            const int blocks = (N + 7) / 8;
            kernel_gemv_q6_k_m1<<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, N, K);
            return;
        }
    }
    const int blocks = (N + 3) / 4;
    const int threads = 128; // 4 warps -> 4 output rows per block
    switch (w_dtype) {
        case DType::Q4_K:
            kernel_gemv_q4_k<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K);
            break;
        case DType::Q6_K:
            kernel_gemv_q6_k<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K);
            break;
        case DType::Q4_0:
            kernel_gemv_q4_0<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K);
            break;
        case DType::Q8_0:
            kernel_gemv_q8_0<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t*>(W), X, Y, M, N, K);
            break;
        case DType::BF16:
            kernel_gemv_bf16<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(W), X, Y, M, N, K);
            break;
        case DType::F16:
            kernel_gemv_f16<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const __half*>(W), X, Y, M, N, K);
            break;
        case DType::F32:
            kernel_gemv_f32<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const float*>(W), X, Y, M, N, K);
            break;
        case DType::FP8_E4M3:
            kernel_gemv_fp8<MAX_M><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_fp8_e4m3*>(W), X, Y, M, N, K);
            break;
        default:
            break;
    }
}

} // namespace

void dequantize_to_f32(const void* src, DType dtype, float* dst, int N, int K, cudaStream_t stream) {
    launch_dequant<float>(src, dtype, dst, N, K, 1.0f, stream);
}

void dequantize_to_f16(const void* src, DType dtype, void* dst_f16, int N, int K, cudaStream_t stream) {
    launch_dequant<__half>(src, dtype, static_cast<__half*>(dst_f16), N, K, 1.0f, stream);
}

void dequant_rows_f32(const void* raw_rows, DType dtype, float* out, int n_rows, int K,
                      float scale, cudaStream_t stream) {
    launch_dequant<float>(raw_rows, dtype, out, n_rows, K, scale, stream);
}

void get_rows_f32(const void* table, DType dtype, const int32_t* d_ids, float* out,
                  int n_rows, int K, float scale, cudaStream_t stream) {
    if (n_rows <= 0) return;
    if (dtype == DType::Q6_K) {
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(K / 256));
        kernel_get_rows_q6_k<<<grid, 32, 0, stream>>>(
            static_cast<const uint8_t*>(table), d_ids, out, n_rows, K, scale);
    } else if (dtype == DType::Q4_K) {
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(K / 256));
        kernel_get_rows_q4_k<<<grid, 32, 0, stream>>>(
            static_cast<const uint8_t*>(table), d_ids, out, n_rows, K, scale);
    } else if (dtype == DType::BF16) {
        kernel_get_rows_linear<__nv_bfloat16><<<n_rows, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(table), d_ids, out, n_rows, K, scale);
    } else if (dtype == DType::F16) {
        kernel_get_rows_linear<__half><<<n_rows, 256, 0, stream>>>(
            static_cast<const __half*>(table), d_ids, out, n_rows, K, scale);
    } else if (dtype == DType::F32) {
        kernel_get_rows_linear<float><<<n_rows, 256, 0, stream>>>(
            static_cast<const float*>(table), d_ids, out, n_rows, K, scale);
    }
}

void matmul(const void* W,
            DType w_dtype,
            const float* X,
            float* Y,
            int M,
            int N,
            int K,
            const MatmulWorkspace& ws,
            cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    // Fast path 1: Warp-specialized vectorized GEMV for decode (M=1) and speculative verify (M=2..8)
    if (M == 1) {
        dispatch_gemv<1>(W, w_dtype, X, Y, 1, N, K, stream);
        return;
    }
    if (M <= 4) {
        dispatch_gemv<4>(W, w_dtype, X, Y, M, N, K, stream);
        return;
    }
    if (M <= 8 || !ws.cublas || !ws.f16_weight_scratch || !ws.f16_input_scratch) {
        // Chunk by 8 tokens if cuBLAS workspace isn't provided
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int bm = std::min(8, M - m0);
            dispatch_gemv<8>(W, w_dtype,
                             X + static_cast<size_t>(m0) * K,
                             Y + static_cast<size_t>(m0) * N,
                             bm, N, K, stream);
        }
        return;
    }

    // Fast path 2: Prefill GEMM via tiled F16 dequant + cuBLAS Tensor Core GEMM!
    // Convert X [M, K] F32 -> F16 (or process in M-chunks if input exceeds scratch)
    const int max_m_chunk = std::max(1, static_cast<int>(ws.f16_input_scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))));
    const int max_n_chunk = std::max(1, static_cast<int>(ws.f16_weight_scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))));
    const size_t row_bytes_w = tensor_nbytes(w_dtype, static_cast<uint64_t>(K));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    SONIC_CUBLAS_CHECK(cublasSetStream(ws.cublas, stream));

    for (int m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int bm = std::min(max_m_chunk, M - m0);
        const float* x_chunk = X + static_cast<size_t>(m0) * K;
        __half* x_f16 = static_cast<__half*>(ws.f16_input_scratch);
        launch_dequant<__half>(x_chunk, DType::F32, x_f16, bm, K, 1.0f, stream);

        for (int n0 = 0; n0 < N; n0 += max_n_chunk) {
            const int bn = std::min(max_n_chunk, N - n0);
            const void* w_src = static_cast<const uint8_t*>(W) + static_cast<size_t>(n0) * row_bytes_w;

            const void* w_mat = ws.f16_weight_scratch;
            cudaDataType_t w_cuda_dt = CUDA_R_16F;

            if (w_dtype == DType::F16) {
                w_mat = w_src;
            } else {
                launch_dequant<__half>(w_src, w_dtype, static_cast<__half*>(ws.f16_weight_scratch), bn, K, 1.0f, stream);
            }

            // Column-major: Y_col[bn x bm] = W_col[K x bn]^T @ X_col[K x bm]
            // ldc = N so output lands directly in row-major Y[m0..m0+bm, n0..n0+bn]!
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                ws.cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                bn, bm, K,
                &alpha,
                w_mat, w_cuda_dt, K,
                x_f16, CUDA_R_16F, K,
                &beta,
                Y + static_cast<size_t>(m0) * N + n0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

} // namespace sonic::kernels
