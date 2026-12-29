#include "sonic/kernels.h"
#include "sonic/cuda_utils.h"
#include "sonic/ggml_iq_dequant.h"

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

__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float gelu_tanh_inline(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void decode_q4k_scale_min_pair(const uint8_t* scales, int g,
                                                          uint8_t& sc0, uint8_t& m0,
                                                          uint8_t& sc1, uint8_t& m1) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(scales);
    const uint32_t u0 = __ldg(u + 0);
    const uint32_t u1 = __ldg(u + 1);
    const int sh = (g & 1) << 4;
    if (g < 2) {
        sc0 = static_cast<uint8_t>((u0 >> sh) & 63u);
        m0  = static_cast<uint8_t>((u1 >> sh) & 63u);
        sc1 = static_cast<uint8_t>((u0 >> (sh + 8)) & 63u);
        m1  = static_cast<uint8_t>((u1 >> (sh + 8)) & 63u);
    } else {
        const uint32_t u2 = __ldg(u + 2);
        sc0 = static_cast<uint8_t>(((u2 >> sh) & 0x0Fu) | (((u0 >> (sh + 6)) & 3u) << 4));
        m0  = static_cast<uint8_t>(((u2 >> (sh + 4)) & 0x0Fu) | (((u1 >> (sh + 6)) & 3u) << 4));
        sc1 = static_cast<uint8_t>(((u2 >> (sh + 8)) & 0x0Fu) | (((u0 >> (sh + 14)) & 3u) << 4));
        m1  = static_cast<uint8_t>(((u2 >> (sh + 12)) & 0x0Fu) | (((u1 >> (sh + 14)) & 3u) << 4));
    }
}

__device__ __forceinline__ void decode_q4k_scale_min(const uint8_t* scales, int j,
                                                     uint8_t& sc, uint8_t& m);

// ============================================================================
// BlockQ8_1 Activation Quantization & Fused RMSNorm -> BlockQ8_1
// ============================================================================
__global__ void kernel_quantize_q8_1(
    const float* __restrict__ X,
    BlockQ8_1* __restrict__ out,
    int total_blocks) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + wid;
    if (b >= total_blocks) return;

    const float v = __ldg(X + static_cast<size_t>(b) * 32 + lane);
    const float amax = warp_reduce_max(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
    const int sumi = warp_reduce_sum_i32(q);

    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, qb, 1);
    const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, qb, 2);
    const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, qb, 3);

    BlockQ8_1& dst = out[b];
    if ((lane & 3) == 0) {
        reinterpret_cast<uint32_t*>(dst.qs)[lane >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) {
        *reinterpret_cast<float2*>(&dst.d) = make_float2(d, d * static_cast<float>(sumi));
    }
}

__global__ void kernel_rms_norm_to_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out_f32,
    BlockQ8_1* __restrict__ out_q8,
    int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const float* xr = x + static_cast<size_t>(row) * K;
    float* yr = out_f32 ? (out_f32 + static_cast<size_t>(row) * K) : nullptr;
    const int n_blocks = K >> 5;
    BlockQ8_1* qrow = out_q8 + static_cast<size_t>(row) * n_blocks;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5; // 0..7 (8 warps = 256 threads)

    float ss = 0.0f;
    const int K4 = K >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) {
        const float4 v = __ldg(xr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    // Single-barrier parallel warp reduction (eliminates 2nd __syncthreads() across 85+ calls/step!)
    const float t = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
    const float inv_rms = rsqrtf(t / static_cast<float>(K) + eps);

    for (int b = wid; b < n_blocks; b += 8) {
        const int idx = (b << 5) + lane;
        const float val = __ldg(xr + idx) * inv_rms * (weight ? __ldg(weight + idx) : 1.0f);
        if (yr) yr[idx] = val;

        const float amax = warp_reduce_max(fabsf(val));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_reduce_sum_i32(q);

        const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, qb, 1);
        const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, qb, 2);
        const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, qb, 3);

        BlockQ8_1& dst = qrow[b];
        if ((lane & 3) == 0) {
            reinterpret_cast<uint32_t*>(dst.qs)[lane >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) {
            *reinterpret_cast<float2*>(&dst.d) = make_float2(d, d * static_cast<float>(sumi));
        }
    }
}

// ============================================================================
// sm_89 DP4A Q4_K x Q8_1 GEMV (M=1, 2 rows/warp) & Multi-Token GEMM (M=2..8, 1 weight load!)
// ============================================================================
__global__ void kernel_gemv_q4_k_dp4a_m1(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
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

    const int g = lane >> 3;      // 0..3
    const int w = lane & 7;       // 0..7 (4-byte int32 word within 32-byte sub-block)

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const BlockQ8_1* qx = X + (b << 3);
        const BlockQ8_1& bx0 = qx[2 * g];
        const BlockQ8_1& bx1 = qx[2 * g + 1];
        const int x_lo = __ldg(reinterpret_cast<const int*>(bx0.qs) + w);
        const int x_hi = __ldg(reinterpret_cast<const int*>(bx1.qs) + w);
        const float dx0 = __ldg(&bx0.d);
        const float dx1 = __ldg(&bx1.d);
        const float sx0 = (w == 0) ? __ldg(&bx0.s) : 0.0f;
        const float sx1 = (w == 0) ? __ldg(&bx1.s) : 0.0f;

        // Row 0
        {
            const uint8_t* blk = rp0 + static_cast<size_t>(b) * 144;
            const float2 dd = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
            uint8_t sc0, m0, sc1, m1;
            decode_q4k_scale_min_pair(blk + 4, g, sc0, m0, sc1, m1);
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
            const int sumi0 = __dp4a(static_cast<int>(q4 & 0x0F0F0F0Fu), x_lo, 0);
            const int sumi1 = __dp4a(static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu), x_hi, 0);
            acc0 += dd.x * (dx0 * static_cast<float>(static_cast<int>(sc0) * sumi0) +
                            dx1 * static_cast<float>(static_cast<int>(sc1) * sumi1))
                  - dd.y * (static_cast<float>(m0) * sx0 + static_cast<float>(m1) * sx1);
        }
        // Row 1
        if (has_row1) {
            const uint8_t* blk = rp1 + static_cast<size_t>(b) * 144;
            const float2 dd = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
            uint8_t sc0, m0, sc1, m1;
            decode_q4k_scale_min_pair(blk + 4, g, sc0, m0, sc1, m1);
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
            const int sumi0 = __dp4a(static_cast<int>(q4 & 0x0F0F0F0Fu), x_lo, 0);
            const int sumi1 = __dp4a(static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu), x_hi, 0);
            acc1 += dd.x * (dx0 * static_cast<float>(static_cast<int>(sc0) * sumi0) +
                            dx1 * static_cast<float>(static_cast<int>(sc1) * sumi1))
                  - dd.y * (static_cast<float>(m0) * sx0 + static_cast<float>(m1) * sx1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) Y[row0] = acc0;
    if (has_row1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) Y[row0 + 1] = acc1;
    }
}

template <int MAX_M, bool EXACT = false>
__global__ void kernel_gemv_q4_k_dp4a_m(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 8;
    const int q8_stride = K >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* rp = W + static_cast<size_t>(row) * row_bytes;

    const int g = lane >> 3;
    const int w = lane & 7;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        // Load weight block ONCE from GDDR6 for all M tokens!
        const uint8_t* blk = rp + static_cast<size_t>(b) * 144;
        const float2 dd = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
        uint8_t sc0, m0, sc1, m1;
        decode_q4k_scale_min_pair(blk + 4, g, sc0, m0, sc1, m1);
        const float d1 = dd.x * static_cast<float>(sc0);
        const float d2 = dd.x * static_cast<float>(sc1);
        const float dm1 = dd.y * static_cast<float>(m0);
        const float dm2 = dd.y * static_cast<float>(m1);

        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
        const int v_lo = static_cast<int>(q4 & 0x0F0F0F0Fu);
        const int v_hi = static_cast<int>((q4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT || m < M) {
                const BlockQ8_1* qx = X + static_cast<size_t>(m) * q8_stride + (b << 3);
                const BlockQ8_1& bx0 = qx[2 * g];
                const BlockQ8_1& bx1 = qx[2 * g + 1];
                const int sumi0 = __dp4a(v_lo, __ldg(reinterpret_cast<const int*>(bx0.qs) + w), 0);
                const int sumi1 = __dp4a(v_hi, __ldg(reinterpret_cast<const int*>(bx1.qs) + w), 0);
                acc[m] += d1 * __ldg(&bx0.d) * static_cast<float>(sumi0)
                        + d2 * __ldg(&bx1.d) * static_cast<float>(sumi1);
                if (w == 0) {
                    acc[m] -= (dm1 * __ldg(&bx0.s) + dm2 * __ldg(&bx1.s));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT || m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

// Fused FFN Gate + Up + GeGLU (Q4_K x Q8_1) for M = 1..8!
template <int MAX_M, bool EXACT = false>
__global__ void kernel_gate_up_geglu_q4_k_dp4a(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 8;
    const int q8_stride = K >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* rpg = W_gate + static_cast<size_t>(row) * row_bytes;
    const uint8_t* rpu = W_up   + static_cast<size_t>(row) * row_bytes;

    const int g = lane >> 3;
    const int w = lane & 7;

    float ag[MAX_M], au[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bg = rpg + static_cast<size_t>(b) * 144;
        const uint8_t* bu = rpu + static_cast<size_t>(b) * 144;

        const float2 ddg = __half22float2(__ldg(reinterpret_cast<const __half2*>(bg)));
        const float2 ddu = __half22float2(__ldg(reinterpret_cast<const __half2*>(bu)));
        uint8_t scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
        decode_q4k_scale_min_pair(bg + 4, g, scg0, mg0, scg1, mg1);
        decode_q4k_scale_min_pair(bu + 4, g, scu0, mu0, scu1, mu1);

        const uint32_t qg = __ldg(reinterpret_cast<const uint32_t*>(bg + 16) + lane);
        const uint32_t qu = __ldg(reinterpret_cast<const uint32_t*>(bu + 16) + lane);
        const int vg_lo = static_cast<int>(qg & 0x0F0F0F0Fu);
        const int vg_hi = static_cast<int>((qg >> 4) & 0x0F0F0F0Fu);
        const int vu_lo = static_cast<int>(qu & 0x0F0F0F0Fu);
        const int vu_hi = static_cast<int>((qu >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT || m < M) {
                const BlockQ8_1* qx = X + static_cast<size_t>(m) * q8_stride + (b << 3);
                const BlockQ8_1& bx0 = qx[2 * g];
                const BlockQ8_1& bx1 = qx[2 * g + 1];
                const int x_lo = __ldg(reinterpret_cast<const int*>(bx0.qs) + w);
                const int x_hi = __ldg(reinterpret_cast<const int*>(bx1.qs) + w);
                const float dx0 = __ldg(&bx0.d);
                const float dx1 = __ldg(&bx1.d);

                ag[m] += ddg.x * (dx0 * static_cast<float>(static_cast<int>(scg0) * __dp4a(vg_lo, x_lo, 0)) +
                                  dx1 * static_cast<float>(static_cast<int>(scg1) * __dp4a(vg_hi, x_hi, 0)));
                au[m] += ddu.x * (dx0 * static_cast<float>(static_cast<int>(scu0) * __dp4a(vu_lo, x_lo, 0)) +
                                  dx1 * static_cast<float>(static_cast<int>(scu1) * __dp4a(vu_hi, x_hi, 0)));
                if (w == 0) {
                    const float sx0 = __ldg(&bx0.s);
                    const float sx1 = __ldg(&bx1.s);
                    ag[m] -= ddg.y * (static_cast<float>(mg0) * sx0 + static_cast<float>(mg1) * sx1);
                    au[m] -= ddu.y * (static_cast<float>(mu0) * sx0 + static_cast<float>(mu1) * sx1);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT || m < M) {
            const float sg = warp_reduce_sum(ag[m]);
            const float su = warp_reduce_sum(au[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * N + row] = gelu_tanh_inline(sg) * su;
            }
        }
    }
}

// ============================================================================
// sm_89 DP4A Q6_K x Q8_1 GEMV (M=1, 2 rows/warp) & Multi-Token GEMM (M=2..8)
// ============================================================================
__global__ void kernel_gemv_q6_k_dp4a_m1(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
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

    // 32 lanes cover all 256 elements: 2 halves * 2 ql-halves * 8 words (4 bytes/word = 8 elems/lane)
    const int h  = lane >> 4;        // 0 or 1
    const int q  = (lane >> 3) & 1;  // 0 or 1
    const int k  = lane & 7;         // 0..7
    const int is = k >> 2;           // 0 or 1
    const int q8_lo = h * 4 + q;
    const int q8_hi = h * 4 + q + 2;
    const int ql_off = h * 64 + q * 32 + k * 4;
    const int qh_off = 128 + h * 32 + k * 4;
    const int sc_lo_off = 192 + h * 8 + q * 2 + is;
    const int sc_hi_off = 192 + h * 8 + (q + 2) * 2 + is;
    const int sh_lo = 2 * q;
    const int sh_hi = 2 * q + 4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const BlockQ8_1* qx = X + (b << 3);
        const BlockQ8_1& bx_lo = qx[q8_lo];
        const BlockQ8_1& bx_hi = qx[q8_hi];
        const int x_lo = __ldg(reinterpret_cast<const int*>(bx_lo.qs) + k);
        const int x_hi = __ldg(reinterpret_cast<const int*>(bx_hi.qs) + k);
        const float dx_lo = __ldg(&bx_lo.d);
        const float dx_hi = __ldg(&bx_hi.d);
        const int xsum_lo = __dp4a(0x01010101, x_lo, 0);
        const int xsum_hi = __dp4a(0x01010101, x_hi, 0);

        // Row 0
        {
            const uint8_t* blk = rp0 + static_cast<size_t>(b) * 210;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
            const uint32_t ql4 = load_u32_align2(blk + ql_off);
            const uint32_t qh4 = load_u32_align2(blk + qh_off);
            const uint32_t a_lo = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4);
            const uint32_t a_hi = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4);
            const int dot_lo = __dp4a(static_cast<int>(a_lo), x_lo, 0) - 32 * xsum_lo;
            const int dot_hi = __dp4a(static_cast<int>(a_hi), x_hi, 0) - 32 * xsum_hi;
            const int sc_lo = static_cast<int>(static_cast<int8_t>(__ldg(blk + sc_lo_off)));
            const int sc_hi = static_cast<int>(static_cast<int8_t>(__ldg(blk + sc_hi_off)));
            acc0 += d * (dx_lo * static_cast<float>(sc_lo * dot_lo) +
                         dx_hi * static_cast<float>(sc_hi * dot_hi));
        }
        // Row 1
        if (has_row1) {
            const uint8_t* blk = rp1 + static_cast<size_t>(b) * 210;
            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
            const uint32_t ql4 = load_u32_align2(blk + ql_off);
            const uint32_t qh4 = load_u32_align2(blk + qh_off);
            const uint32_t a_lo = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4);
            const uint32_t a_hi = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4);
            const int dot_lo = __dp4a(static_cast<int>(a_lo), x_lo, 0) - 32 * xsum_lo;
            const int dot_hi = __dp4a(static_cast<int>(a_hi), x_hi, 0) - 32 * xsum_hi;
            const int sc_lo = static_cast<int>(static_cast<int8_t>(__ldg(blk + sc_lo_off)));
            const int sc_hi = static_cast<int>(static_cast<int8_t>(__ldg(blk + sc_hi_off)));
            acc1 += d * (dx_lo * static_cast<float>(sc_lo * dot_lo) +
                         dx_hi * static_cast<float>(sc_hi * dot_hi));
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) Y[row0] = acc0;
    if (has_row1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) Y[row0 + 1] = acc1;
    }
}

template <int MAX_M, bool EXACT = false>
__global__ void kernel_gemv_q6_k_dp4a_m(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int n_blocks = K >> 8;
    const int q8_stride = K >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* rp = W + static_cast<size_t>(row) * row_bytes;

    const int h  = lane >> 4;
    const int q  = (lane >> 3) & 1;
    const int k  = lane & 7;
    const int is = k >> 2;
    const int q8_lo = h * 4 + q;
    const int q8_hi = h * 4 + q + 2;
    const int ql_off = h * 64 + q * 32 + k * 4;
    const int qh_off = 128 + h * 32 + k * 4;
    const int sc_lo_off = 192 + h * 8 + q * 2 + is;
    const int sc_hi_off = 192 + h * 8 + (q + 2) * 2 + is;
    const int sh_lo = 2 * q;
    const int sh_hi = 2 * q + 4;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        // Load Q6_K weight block ONCE for all M tokens!
        const uint8_t* blk = rp + static_cast<size_t>(b) * 210;
        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
        const uint32_t ql4 = load_u32_align2(blk + ql_off);
        const uint32_t qh4 = load_u32_align2(blk + qh_off);
        const int a_lo = static_cast<int>((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4));
        const int a_hi = static_cast<int>(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4));
        const int sc_lo = static_cast<int>(static_cast<int8_t>(__ldg(blk + sc_lo_off)));
        const int sc_hi = static_cast<int>(static_cast<int8_t>(__ldg(blk + sc_hi_off)));

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT || m < M) {
                const BlockQ8_1* qx = X + static_cast<size_t>(m) * q8_stride + (b << 3);
                const BlockQ8_1& bx_lo = qx[q8_lo];
                const BlockQ8_1& bx_hi = qx[q8_hi];
                const int x_lo = __ldg(reinterpret_cast<const int*>(bx_lo.qs) + k);
                const int x_hi = __ldg(reinterpret_cast<const int*>(bx_hi.qs) + k);
                const int dot_lo = __dp4a(a_lo, x_lo, 0) - 32 * __dp4a(0x01010101, x_lo, 0);
                const int dot_hi = __dp4a(a_hi, x_hi, 0) - 32 * __dp4a(0x01010101, x_hi, 0);
                acc[m] += d * (__ldg(&bx_lo.d) * static_cast<float>(sc_lo * dot_lo) +
                               __ldg(&bx_hi.d) * static_cast<float>(sc_hi * dot_hi));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT || m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
        }
    }
}

// ============================================================================
// Row-wise BF16 -> FP8_E4M3 Quantization & 1-Load-Per-Lane FP8 GEMV (MTP 262k LM Head!)
// ============================================================================
__global__ void kernel_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    float* __restrict__ row_scales,
    int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const __nv_bfloat16* sr = src + static_cast<size_t>(row) * K;
    __nv_fp8_e4m3* dr = dst + static_cast<size_t>(row) * K;

    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) {
        amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(sr + k))));
    }
    amax = warp_reduce_max(amax);
    const float sc = (amax > 1e-8f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (lane == 0) row_scales[row] = sc;

    for (int k = lane; k < K; k += 32) {
        dr[k] = __nv_fp8_e4m3(__bfloat162float(__ldg(sr + k)) * inv_sc);
    }
}

// Ultra-fast M=1 FP8_E4M3 x F32 row-scaled GEMV (2 rows/warp, 8 FP8 elems/lane via uint2 -> 0 loops for K=256!)
__global__ void kernel_gemv_fp8_rowwise_m1(
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + wid) * 2;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1 < N);

    const __nv_fp8_e4m3* rp0 = W + static_cast<size_t>(row0) * K;
    const __nv_fp8_e4m3* rp1 = has_row1 ? (rp0 + K) : rp0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int K8 = K >> 3;
    for (int i = lane; i < K8; i += 32) {
        const float4 xa = __ldg(reinterpret_cast<const float4*>(X) + 2 * i);
        const float4 xb = __ldg(reinterpret_cast<const float4*>(X) + 2 * i + 1);
        {
            const uint2 wp = __ldg(reinterpret_cast<const uint2*>(rp0) + i);
            __nv_fp8x4_e4m3 p0, p1;
            memcpy(&p0, &wp.x, 4);
            memcpy(&p1, &wp.y, 4);
            const float4 f0 = static_cast<float4>(p0);
            const float4 f1 = static_cast<float4>(p1);
            acc0 += f0.x * xa.x + f0.y * xa.y + f0.z * xa.z + f0.w * xa.w +
                    f1.x * xb.x + f1.y * xb.y + f1.z * xb.z + f1.w * xb.w;
        }
        if (has_row1) {
            const uint2 wp = __ldg(reinterpret_cast<const uint2*>(rp1) + i);
            __nv_fp8x4_e4m3 p0, p1;
            memcpy(&p0, &wp.x, 4);
            memcpy(&p1, &wp.y, 4);
            const float4 f0 = static_cast<float4>(p0);
            const float4 f1 = static_cast<float4>(p1);
            acc1 += f0.x * xa.x + f0.y * xa.y + f0.z * xa.z + f0.w * xa.w +
                    f1.x * xb.x + f1.y * xb.y + f1.z * xb.z + f1.w * xb.w;
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) Y[row0] = acc0 * __ldg(row_scales + row0);
    if (has_row1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) Y[row0 + 1] = acc1 * __ldg(row_scales + row0 + 1);
    }
}

// Zero-barrier L1-resident 128-bit uint4 BF16 x F32 exact GEMM for M=2..16!
// Loads W (uint4) for ROWS_PER_WARP rows into registers (2x MLP) and shares each L1-cached
// float4 X load across all ROWS_PER_WARP rows, preserving 100% exact F32 input precision.
template <int MAX_M, int ROWS_PER_WARP, bool EXACT = false>
__global__ void kernel_gemv_bf16_vec(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int row0 = (blockIdx.x * warps_per_block + warp_id) * ROWS_PER_WARP;
    if (row0 >= N) return;

    const __nv_bfloat16* rps[ROWS_PER_WARP];
    bool has_row[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        has_row[r] = (row0 + r < N);
        rps[r] = has_row[r] ? (W + static_cast<size_t>(row0 + r) * K) : (W + static_cast<size_t>(row0) * K);
    }

    float acc[ROWS_PER_WARP][MAX_M];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[r][m] = 0.0f;
    }

    const int K8 = K >> 3;
    for (int i = lane; i < K8; i += 32) {
        float2 f0[ROWS_PER_WARP], f1[ROWS_PER_WARP], f2[ROWS_PER_WARP], f3[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (has_row[r]) {
                const uint4 wp = __ldg(reinterpret_cast<const uint4*>(rps[r]) + i);
                __nv_bfloat162 b0, b1, b2, b3;
                memcpy(&b0, &wp.x, 4); memcpy(&b1, &wp.y, 4);
                memcpy(&b2, &wp.z, 4); memcpy(&b3, &wp.w, 4);
                f0[r] = __bfloat1622float2(b0);
                f1[r] = __bfloat1622float2(b1);
                f2[r] = __bfloat1622float2(b2);
                f3[r] = __bfloat1622float2(b3);
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT || m < M) {
                const float4* xm4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);
                const float4 xa = __ldg(xm4 + 2 * i);
                const float4 xb = __ldg(xm4 + 2 * i + 1);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (has_row[r]) {
                        acc[r][m] += f0[r].x * xa.x + f0[r].y * xa.y + f1[r].x * xa.z + f1[r].y * xa.w +
                                     f2[r].x * xb.x + f2[r].y * xb.y + f3[r].x * xb.z + f3[r].y * xb.w;
                    }
                }
            }
        }
    }

    for (int k = (K8 << 3) + lane; k < K; k += 32) {
        float wv[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wv[r] = has_row[r] ? __bfloat162float(__ldg(rps[r] + k)) : 0.0f;
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT || m < M) {
                const float xv = __ldg(X + static_cast<size_t>(m) * K + k);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (has_row[r]) acc[r][m] += wv[r] * xv;
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        if (has_row[r]) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (EXACT || m < M) {
                    const float sum = warp_reduce_sum(acc[r][m]);
                    if (lane == 0) Y[static_cast<size_t>(m) * N + (row0 + r)] = sum;
                }
            }
        }
    }
}

// Fast 128-bit uint4 BF16 M=1 GEMV (4 rows/warp -> saturates GDDR6 bandwidth on 55 MiB PLE proj!)
__global__ void kernel_gemv_bf16_m1(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= N) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool has1 = (row0 + 1 < N);
    const bool has2 = (row0 + 2 < N);
    const bool has3 = (row0 + 3 < N);

    const __nv_bfloat16* rp0 = W + static_cast<size_t>(row0) * K;
    const __nv_bfloat16* rp1 = has1 ? (rp0 + K) : rp0;
    const __nv_bfloat16* rp2 = has2 ? (rp0 + static_cast<size_t>(2) * K) : rp0;
    const __nv_bfloat16* rp3 = has3 ? (rp0 + static_cast<size_t>(3) * K) : rp0;

    const int K8 = K >> 3;
    for (int i = lane; i < K8; i += 32) {
        const float4 xa = __ldg(reinterpret_cast<const float4*>(X) + 2 * i);
        const float4 xb = __ldg(reinterpret_cast<const float4*>(X) + 2 * i + 1);

        auto dot_row = [&](const __nv_bfloat16* rp, float& acc) {
            const uint4 wp = __ldg(reinterpret_cast<const uint4*>(rp) + i);
            __nv_bfloat162 b0, b1, b2, b3;
            memcpy(&b0, &wp.x, 4); memcpy(&b1, &wp.y, 4);
            memcpy(&b2, &wp.z, 4); memcpy(&b3, &wp.w, 4);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            acc += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w +
                   f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
        };
        dot_row(rp0, acc0);
        if (has1) dot_row(rp1, acc1);
        if (has2) dot_row(rp2, acc2);
        if (has3) dot_row(rp3, acc3);
    }

    for (int k = (K8 << 3) + lane; k < K; k += 32) {
        const float xv = __ldg(X + k);
        acc0 += __bfloat162float(__ldg(rp0 + k)) * xv;
        if (has1) acc1 += __bfloat162float(__ldg(rp1 + k)) * xv;
        if (has2) acc2 += __bfloat162float(__ldg(rp2 + k)) * xv;
        if (has3) acc3 += __bfloat162float(__ldg(rp3 + k)) * xv;
    }

    acc0 = warp_reduce_sum(acc0); if (lane == 0) Y[row0] = acc0;
    if (has1) { acc1 = warp_reduce_sum(acc1); if (lane == 0) Y[row0 + 1] = acc1; }
    if (has2) { acc2 = warp_reduce_sum(acc2); if (lane == 0) Y[row0 + 2] = acc2; }
    if (has3) { acc3 = warp_reduce_sum(acc3); if (lane == 0) Y[row0 + 3] = acc3; }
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

    // Coalesced 128-bit uint4 BF16 weight load (8 BF16s loaded ONCE across all M tokens!)
    const int K8 = K >> 3;
    for (int i = lane; i < K8; i += 32) {
        const uint4 wp = __ldg(reinterpret_cast<const uint4*>(row_ptr) + i);
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &wp.x, 4); memcpy(&b1, &wp.y, 4);
        memcpy(&b2, &wp.z, 4); memcpy(&b3, &wp.w, 4);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);
                const float4 xa = __ldg(xm4 + 2 * i);
                const float4 xb = __ldg(xm4 + 2 * i + 1);
                acc[m] += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w +
                          f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
            }
        }
    }

    for (int k = (K8 << 3) + lane; k < K; k += 32) {
        const float w = __bfloat162float(__ldg(row_ptr + k));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] += w * __ldg(X + static_cast<size_t>(m) * K + k);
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

template <>
__device__ __forceinline__ __nv_bfloat16 cast_out<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename OutT>
__global__ void kernel_dequant_q4_k(
    const uint8_t* __restrict__ src,
    OutT* __restrict__ dst,
    int N, int K, float scale) {
    const int n_blocks = K >> 8;
    const int total_blocks = N * n_blocks;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_global = blockIdx.x * 4 + wid;
    if (blk_global >= total_blocks) return;

    const uint8_t* blk = src + static_cast<size_t>(blk_global) * 144;
    const float2 dd = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
    const float d    = dd.x * scale;
    const float dmin = dd.y * scale;
    const uint8_t* scales = blk + 4;

    const int g = lane >> 3;
    const int byte_in_g = (lane & 7) << 2;
    const int elem_lo = (g << 6) + byte_in_g;
    const int elem_hi = elem_lo + 32;

    uint8_t sc0, m0, sc1, m1;
    decode_q4k_scale_min_pair(scales, g, sc0, m0, sc1, m1);

    const float d1 = d * static_cast<float>(sc0);
    const float dm1 = dmin * static_cast<float>(m0);
    const float d2 = d * static_cast<float>(sc1);
    const float dm2 = dmin * static_cast<float>(m1);

    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);
    OutT* out = dst + static_cast<size_t>(blk_global) * 256;

    if constexpr (std::is_same_v<OutT, __half>) {
        // Coalesced 64-bit uint2 stores (4 halfs per store -> 2x fewer store instructions!)
        uint2* out4 = reinterpret_cast<uint2*>(out);
        __half2 h0 = __floats2half2_rn(
            d1 * static_cast<float>((q4 >>  0) & 0xFu) - dm1,
            d1 * static_cast<float>((q4 >>  8) & 0xFu) - dm1);
        __half2 h1 = __floats2half2_rn(
            d1 * static_cast<float>((q4 >> 16) & 0xFu) - dm1,
            d1 * static_cast<float>((q4 >> 24) & 0xFu) - dm1);
        uint2 p_lo;
        memcpy(&p_lo.x, &h0, 4); memcpy(&p_lo.y, &h1, 4);
        out4[elem_lo >> 2] = p_lo;

        __half2 h2 = __floats2half2_rn(
            d2 * static_cast<float>((q4 >>  4) & 0xFu) - dm2,
            d2 * static_cast<float>((q4 >> 12) & 0xFu) - dm2);
        __half2 h3 = __floats2half2_rn(
            d2 * static_cast<float>((q4 >> 20) & 0xFu) - dm2,
            d2 * static_cast<float>((q4 >> 28) & 0xFu) - dm2);
        uint2 p_hi;
        memcpy(&p_hi.x, &h2, 4); memcpy(&p_hi.y, &h3, 4);
        out4[elem_hi >> 2] = p_hi;
    } else {
        out[elem_lo + 0] = cast_out<OutT>(d1 * static_cast<float>((q4 >>  0) & 0xFu) - dm1);
        out[elem_lo + 1] = cast_out<OutT>(d1 * static_cast<float>((q4 >>  8) & 0xFu) - dm1);
        out[elem_lo + 2] = cast_out<OutT>(d1 * static_cast<float>((q4 >> 16) & 0xFu) - dm1);
        out[elem_lo + 3] = cast_out<OutT>(d1 * static_cast<float>((q4 >> 24) & 0xFu) - dm1);

        out[elem_hi + 0] = cast_out<OutT>(d2 * static_cast<float>((q4 >>  4) & 0xFu) - dm2);
        out[elem_hi + 1] = cast_out<OutT>(d2 * static_cast<float>((q4 >> 12) & 0xFu) - dm2);
        out[elem_hi + 2] = cast_out<OutT>(d2 * static_cast<float>((q4 >> 20) & 0xFu) - dm2);
        out[elem_hi + 3] = cast_out<OutT>(d2 * static_cast<float>((q4 >> 28) & 0xFu) - dm2);
    }
}

template <typename OutT>
__global__ void kernel_dequant_q6_k(
    const uint8_t* __restrict__ src,
    OutT* __restrict__ dst,
    int N, int K, float scale) {
    const int n_blocks = K >> 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_global = blockIdx.x * 4 + wid;
    if (blk_global >= N * n_blocks) return;

    const int is = lane >> 4;
    const uint8_t* blk = src + static_cast<size_t>(blk_global) * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float    d  = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208))) * scale;
    OutT* out = dst + static_cast<size_t>(blk_global) * 256;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql_h = ql + h * 64;
        const uint8_t* qh_h = qh + h * 32;
        const int8_t*  sc_h = sc + h * 8;
        const uint8_t ql0 = __ldg(ql_h + lane);
        const uint8_t ql1 = __ldg(ql_h + lane + 32);
        const uint8_t qhv = __ldg(qh_h + lane);

        const int q1 = static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;

        const int base = h * 128 + lane;
        out[base +  0] = cast_out<OutT>(d * static_cast<float>(__ldg(sc_h + is + 0)) * static_cast<float>(q1));
        out[base + 32] = cast_out<OutT>(d * static_cast<float>(__ldg(sc_h + is + 2)) * static_cast<float>(q2));
        out[base + 64] = cast_out<OutT>(d * static_cast<float>(__ldg(sc_h + is + 4)) * static_cast<float>(q3));
        out[base + 96] = cast_out<OutT>(d * static_cast<float>(__ldg(sc_h + is + 6)) * static_cast<float>(q4));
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

__global__ void kernel_vec_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 pack;
        memcpy(&pack.x, &b0, 4);
        memcpy(&pack.y, &b1, 4);
        reinterpret_cast<uint2*>(dst)[i4] = pack;
    } else if (i4 == n4) {
        for (int64_t k = n4 << 2; k < n; ++k) dst[k] = __float2bfloat16(src[k]);
    }
}

// Vectorized 4-element-per-thread F32 <-> F16 casts & F16 GeGLU
__global__ void kernel_vec_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    const int64_t n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 pack;
        memcpy(&pack.x, &h0, 4);
        memcpy(&pack.y, &h1, 4);
        reinterpret_cast<uint2*>(dst)[i4] = pack;
    } else if (i4 == n4) {
        for (int64_t k = n4 << 2; k < n; ++k) dst[k] = __float2half(src[k]);
    }
}

__global__ void kernel_vec_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    const int64_t n4 = n >> 2;
    if (i4 < n4) {
        const uint2 pack = __ldg(reinterpret_cast<const uint2*>(src) + i4);
        __half2 h0, h1;
        memcpy(&h0, &pack.x, 4);
        memcpy(&h1, &pack.y, 4);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        reinterpret_cast<float4*>(dst)[i4] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (i4 == n4) {
        for (int64_t k = n4 << 2; k < n; ++k) dst[k] = __half2float(src[k]);
    }
}

__global__ void kernel_vec_bf16_to_f16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n8 = n >> 3;
    if (i8 < n8) {
        const uint4 bp = __ldg(reinterpret_cast<const uint4*>(src) + i8);
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &bp.x, 4); memcpy(&b1, &bp.y, 4);
        memcpy(&b2, &bp.z, 4); memcpy(&b3, &bp.w, 4);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        __half2 h0 = __floats2half2_rn(f0.x, f0.y);
        __half2 h1 = __floats2half2_rn(f1.x, f1.y);
        __half2 h2 = __floats2half2_rn(f2.x, f2.y);
        __half2 h3 = __floats2half2_rn(f3.x, f3.y);
        uint4 hp;
        memcpy(&hp.x, &h0, 4); memcpy(&hp.y, &h1, 4);
        memcpy(&hp.z, &h2, 4); memcpy(&hp.w, &h3, 4);
        reinterpret_cast<uint4*>(dst)[i8] = hp;
    } else if (i8 == n8) {
        for (int64_t k = n8 << 3; k < n; ++k) dst[k] = __float2half(__bfloat162float(src[k]));
    }
}

__global__ void kernel_geglu_f16(const __half* __restrict__ gate, const __half* __restrict__ up,
                                 __half* __restrict__ out, int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n2 = n >> 1;
    if (i2 < n2) {
        const float2 g = __half22float2(__ldg(reinterpret_cast<const __half2*>(gate) + i2));
        const float2 u = __half22float2(__ldg(reinterpret_cast<const __half2*>(up) + i2));
        reinterpret_cast<__half2*>(out)[i2] = __floats2half2_rn(
            gelu_tanh_inline(g.x) * u.x,
            gelu_tanh_inline(g.y) * u.y);
    }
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

    if (is_ggml_iq_or_ext_quant(dtype)) {
        if constexpr (std::is_same_v<OutT, float>) {
            dequantize_ggml_iq_to_f32_gpu(src, dtype, dst, N, K, stream);
            if (scale != 1.0f) {
                kernel_cast_linear<float, float><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                    dst, dst, nelem, scale);
            }
            return;
        } else if constexpr (std::is_same_v<OutT, __half>) {
            dequantize_ggml_iq_to_f16_gpu(src, dtype, dst, N, K, stream);
            if (scale != 1.0f) {
                kernel_cast_linear<__half, __half><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                    dst, dst, nelem, scale);
            }
            return;
        }
    }

    switch (dtype) {
        case DType::Q4_K: {
            const int total_blocks = N * (K / 256);
            kernel_dequant_q4_k<OutT><<<(total_blocks + 3) / 4, 128, 0, stream>>>(
                static_cast<const uint8_t*>(src), dst, N, K, scale);
            break;
        }
        case DType::Q6_K: {
            const int total_blocks = N * (K / 256);
            kernel_dequant_q6_k<OutT><<<(total_blocks + 3) / 4, 128, 0, stream>>>(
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
            if constexpr (std::is_same_v<OutT, __half>) {
                if (scale == 1.0f && (nelem & 7) == 0) {
                    const int64_t n8 = nelem >> 3;
                    kernel_vec_bf16_to_f16<<<static_cast<int>((n8 + 255) / 256), 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(src), dst, nelem);
                    break;
                }
            }
            kernel_cast_linear<__nv_bfloat16, OutT><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src), dst, nelem, scale);
            break;
        case DType::F16:
            if constexpr (std::is_same_v<OutT, float>) {
                if (scale == 1.0f && (nelem & 3) == 0) {
                    const int64_t n4 = nelem >> 2;
                    kernel_vec_f16_to_f32<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
                        static_cast<const __half*>(src), dst, nelem);
                    break;
                }
            }
            kernel_cast_linear<__half, OutT><<<static_cast<int>((nelem + 255) / 256), 256, 0, stream>>>(
                static_cast<const __half*>(src), dst, nelem, scale);
            break;
        case DType::F32:
            if constexpr (std::is_same_v<OutT, __half>) {
                if (scale == 1.0f && (nelem & 3) == 0) {
                    const int64_t n4 = nelem >> 2;
                    kernel_vec_f32_to_f16<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
                        static_cast<const float*>(src), dst, nelem);
                    break;
                }
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                if (scale == 1.0f && (nelem & 3) == 0) {
                    const int64_t n4 = nelem >> 2;
                    kernel_vec_f32_to_bf16<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
                        static_cast<const float*>(src), dst, nelem);
                    break;
                }
            }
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
    decode_q4k_scale_min_pair(scales, g, sc0, m0, sc1, m1);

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
    if ((K & 3) == 0) {
        const int K4 = K >> 2;
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        if constexpr (std::is_same_v<InT, float>) {
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
            for (int i = threadIdx.x; i < K4; i += blockDim.x) {
                const float4 v = __ldg(src4 + i);
                dst4[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            }
            return;
        } else if constexpr (std::is_same_v<InT, __half>) {
            const uint2* __restrict__ src4 = reinterpret_cast<const uint2*>(src);
            for (int i = threadIdx.x; i < K4; i += blockDim.x) {
                const uint2 p = __ldg(src4 + i);
                __half2 h0, h1; memcpy(&h0, &p.x, 4); memcpy(&h1, &p.y, 4);
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                dst4[i] = make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
            }
            return;
        } else if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
            const uint2* __restrict__ src4 = reinterpret_cast<const uint2*>(src);
            for (int i = threadIdx.x; i < K4; i += blockDim.x) {
                const uint2 p = __ldg(src4 + i);
                __nv_bfloat162 b0, b1; memcpy(&b0, &p.x, 4); memcpy(&b1, &p.y, 4);
                const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                dst4[i] = make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
            }
            return;
        }
    }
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
        if (w_dtype == DType::BF16) {
            const int blocks = (N + 15) / 16; // 4 warps * 4 rows = 16 rows/block
            kernel_gemv_bf16_m1<<<blocks, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(W), X, Y, N, K);
            return;
        }
    }
    if (w_dtype == DType::BF16) {
        if constexpr (MAX_M == 4) {
            kernel_gemv_bf16_vec<4, 2, false><<<(N + 15) / 16, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(W), X, Y, M, N, K);
            return;
        }
        if constexpr (MAX_M == 5) {
            kernel_gemv_bf16_vec<5, 2, true><<<(N + 15) / 16, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(W), X, Y, 5, N, K);
            return;
        }
        if constexpr (MAX_M == 8) {
            if (M == 8) {
                kernel_gemv_bf16_vec<8, 2, true><<<(N + 15) / 16, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(W), X, Y, 8, N, K);
            } else {
                kernel_gemv_bf16_vec<8, 2, false><<<(N + 15) / 16, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(W), X, Y, M, N, K);
            }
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
    if (is_ggml_iq_or_ext_quant(dtype)) {
        dequantize_ggml_iq_to_f32_gpu(src, dtype, dst, N, K, stream);
        return;
    }
    launch_dequant<float>(src, dtype, dst, N, K, 1.0f, stream);
}

void dequantize_to_f16(const void* src, DType dtype, void* dst_f16, int N, int K, cudaStream_t stream) {
    if (is_ggml_iq_or_ext_quant(dtype)) {
        dequantize_ggml_iq_to_f16_gpu(src, dtype, dst_f16, N, K, stream);
        return;
    }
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

void quantize_f32_to_q8_1(const float* X, BlockQ8_1* out, int M, int K, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int total_blocks = M * (K >> 5);
    const int grid = (total_blocks + 7) / 8;
    kernel_quantize_q8_1<<<grid, 256, 0, stream>>>(X, out, total_blocks);
}

void rms_norm_to_q8_1(const float* x, const float* weight, float* out_f32, BlockQ8_1* out_q8,
                      int M, int K, float eps, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    kernel_rms_norm_to_q8_1<<<M, 256, 0, stream>>>(x, weight, out_f32, out_q8, M, K, eps);
}

void quantize_bf16_to_fp8_rowwise(const void* src_bf16, void* dst_fp8, float* dst_row_scales,
                                  int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    kernel_quantize_bf16_to_fp8_rowwise<<<blocks, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_fp8_e4m3*>(dst_fp8), dst_row_scales, N, K);
}

void matmul_fp8_rowwise_m1(const void* W_fp8, const float* W_row_scales,
                           const float* X, float* Y, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int blocks = (N + 7) / 8;
    kernel_gemv_fp8_rowwise_m1<<<blocks, 128, 0, stream>>>(
        static_cast<const __nv_fp8_e4m3*>(W_fp8), W_row_scales, X, Y, N, K);
}

void matmul_q8_1(const void* W, DType w_dtype, const BlockQ8_1* X_q8, float* Y,
                 int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        const int blocks = (N + 7) / 8;
        if (w_dtype == DType::Q4_K) {
            kernel_gemv_q4_k_dp4a_m1<<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, N, K);
            return;
        }
        if (w_dtype == DType::Q6_K) {
            kernel_gemv_q6_k_dp4a_m1<<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, N, K);
            return;
        }
    }
    const int blocks = (N + 3) / 4;
    if (w_dtype == DType::Q4_K) {
        if (M <= 4) {
            kernel_gemv_q4_k_dp4a_m<4><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, M, N, K);
        } else if (M == 5) {
            kernel_gemv_q4_k_dp4a_m<5, true><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, 5, N, K);
        } else {
            kernel_gemv_q4_k_dp4a_m<8><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, M, N, K);
        }
        return;
    }
    if (w_dtype == DType::Q6_K) {
        if (M <= 4) {
            kernel_gemv_q6_k_dp4a_m<4><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, M, N, K);
        } else if (M == 5) {
            kernel_gemv_q6_k_dp4a_m<5, true><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, 5, N, K);
        } else {
            kernel_gemv_q6_k_dp4a_m<8><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), X_q8, Y, M, N, K);
        }
        return;
    }
}

void matmul_gate_up_geglu_q4_k_q8_1(const void* W_gate, const void* W_up,
                                    const BlockQ8_1* X_q8, float* Y,
                                    int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    if (M == 1) {
        kernel_gate_up_geglu_q4_k_dp4a<1, true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
            X_q8, Y, 1, N, K);
    } else if (M <= 4) {
        kernel_gate_up_geglu_q4_k_dp4a<4><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
            X_q8, Y, M, N, K);
    } else if (M == 5) {
        kernel_gate_up_geglu_q4_k_dp4a<5, true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
            X_q8, Y, 5, N, K);
    } else {
        kernel_gate_up_geglu_q4_k_dp4a<8><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
            X_q8, Y, M, N, K);
    }
}

void cast_f32_to_f16(const float* src, void* dst_f16, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    const int64_t n4 = (n + 3) >> 2;
    kernel_vec_f32_to_f16<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
        src, static_cast<__half*>(dst_f16), n);
}

void cast_f16_to_f32(const void* src_f16, float* dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    const int64_t n4 = (n + 3) >> 2;
    kernel_vec_f16_to_f32<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
        static_cast<const __half*>(src_f16), dst, n);
}

void geglu_f16(const void* gate_f16, const void* up_f16, void* out_f16, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    const int64_t n2 = n >> 1;
    kernel_geglu_f16<<<static_cast<int>((n2 + 255) / 256), 256, 0, stream>>>(
        static_cast<const __half*>(gate_f16), static_cast<const __half*>(up_f16),
        static_cast<__half*>(out_f16), n);
}

void matmul_f16_prefill(const void* W,
                        DType w_dtype,
                        const void* X_f16,
                        void* Y_out,
                        bool y_is_f16,
                        int M,
                        int N,
                        int K,
                        const MatmulWorkspace& ws,
                        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int max_n_chunk = std::max(1, static_cast<int>(ws.f16_weight_scratch_bytes / (static_cast<size_t>(K) * 2)));
    const size_t row_bytes_w = tensor_nbytes(w_dtype, static_cast<uint64_t>(K));
    SONIC_CUBLAS_CHECK(cublasSetStream(ws.cublas, stream));

    const __half h_alpha = __float2half(1.0f);
    const __half h_beta  = __float2half(0.0f);

    for (int n0 = 0; n0 < N; n0 += max_n_chunk) {
        const int bn = std::min(max_n_chunk, N - n0);
        const void* w_src = static_cast<const uint8_t*>(W) + static_cast<size_t>(n0) * row_bytes_w;
        const void* w_mat = (w_dtype == DType::F16) ? w_src : ws.f16_weight_scratch;
        if (w_dtype != DType::F16) {
            launch_dequant<__half>(w_src, w_dtype, static_cast<__half*>(ws.f16_weight_scratch), bn, K, 1.0f, stream);
        }

        if (y_is_f16) {
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                bn, M, K,
                &h_alpha,
                w_mat, CUDA_R_16F, K,
                X_f16, CUDA_R_16F, K,
                &h_beta,
                static_cast<__half*>(Y_out) + n0, CUDA_R_16F, N,
                CUBLAS_COMPUTE_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else if (bn == N && ws.f16_output_scratch &&
                   ws.f16_output_scratch_bytes >= static_cast<size_t>(M) * N * sizeof(__half)) {
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                bn, M, K,
                &h_alpha,
                w_mat, CUDA_R_16F, K,
                X_f16, CUDA_R_16F, K,
                &h_beta,
                ws.f16_output_scratch, CUDA_R_16F, bn,
                CUBLAS_COMPUTE_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            cast_f16_to_f32(ws.f16_output_scratch, static_cast<float*>(Y_out),
                            static_cast<int64_t>(M) * N, stream);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                bn, M, K,
                &alpha,
                w_mat, CUDA_R_16F, K,
                X_f16, CUDA_R_16F, K,
                &beta,
                static_cast<float*>(Y_out) + n0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F_FAST_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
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

    // Extended GGML K-quant / IQ / Q2_0 / TQ types:
    // Use direct register-resident warp GEMV for M <= 8 (or when cuBLAS scratch is absent),
    // and fall through to tiled F16 dequant + cuBLAS Tensor Core GEMM for M > 8.
    if (is_ggml_iq_or_ext_quant(w_dtype)) {
        if (M <= 8 || !ws.cublas || !ws.f16_weight_scratch || !ws.f16_input_scratch) {
            matmul_ggml_iq_f32_gpu(W, w_dtype, X, Y, M, N, K, stream);
            return;
        }
    }

    // Fast path 0: sm_89 DP4A Q8_1 quantized GEMV / M=2..8 single-weight-read GEMM!
    if (M <= 8 && (w_dtype == DType::Q4_K || w_dtype == DType::Q6_K) &&
        (K % 256) == 0 && ws.q8_1_scratch != nullptr &&
        ws.q8_1_scratch_blocks >= static_cast<size_t>(M) * (K >> 5)) {
        quantize_f32_to_q8_1(X, ws.q8_1_scratch, M, K, stream);
        matmul_q8_1(W, w_dtype, ws.q8_1_scratch, Y, M, N, K, stream);
        return;
    }

    // Fast path 1: Warp-specialized vectorized GEMV for decode (M=1) and speculative verify (M=2..8)
    if (M == 1) {
        dispatch_gemv<1>(W, w_dtype, X, Y, 1, N, K, stream);
        return;
    }
    if (M <= 4) {
        dispatch_gemv<4>(W, w_dtype, X, Y, M, N, K, stream);
        return;
    }
    if (M == 5) {
        dispatch_gemv<5>(W, w_dtype, X, Y, 5, N, K, stream);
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

    // Fast path 2: Prefill GEMM via native BF16 or tiled F16 dequant + cuBLAS Tensor Core GEMM!
    const bool native_bf16 = (w_dtype == DType::BF16);
    const int max_m_chunk = std::max(1, static_cast<int>(ws.f16_input_scratch_bytes / (static_cast<size_t>(K) * 2)));
    const int max_n_chunk = native_bf16 ? N
                                        : std::max(1, static_cast<int>(ws.f16_weight_scratch_bytes / (static_cast<size_t>(K) * 2)));
    const size_t row_bytes_w = tensor_nbytes(w_dtype, static_cast<uint64_t>(K));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    SONIC_CUBLAS_CHECK(cublasSetStream(ws.cublas, stream));

    for (int m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int bm = std::min(max_m_chunk, M - m0);
        const float* x_chunk = X + static_cast<size_t>(m0) * K;
        cudaDataType_t x_cuda_dt = native_bf16 ? CUDA_R_16BF : CUDA_R_16F;
        if (native_bf16) {
            launch_dequant<__nv_bfloat16>(x_chunk, DType::F32, static_cast<__nv_bfloat16*>(ws.f16_input_scratch), bm, K, 1.0f, stream);
        } else {
            launch_dequant<__half>(x_chunk, DType::F32, static_cast<__half*>(ws.f16_input_scratch), bm, K, 1.0f, stream);
        }

        for (int n0 = 0; n0 < N; n0 += max_n_chunk) {
            const int bn = std::min(max_n_chunk, N - n0);
            const void* w_src = static_cast<const uint8_t*>(W) + static_cast<size_t>(n0) * row_bytes_w;

            const void* w_mat = ws.f16_weight_scratch;
            cudaDataType_t w_cuda_dt = native_bf16 ? CUDA_R_16BF : CUDA_R_16F;

            if (native_bf16 || w_dtype == DType::F16) {
                w_mat = w_src;
            } else {
                dequantize_to_f16(w_src, w_dtype, ws.f16_weight_scratch, bn, K, stream);
            }

            // Column-major: Y_col[bn x bm] = W_col[K x bn]^T @ X_col[K x bm]
            // On Ada sm_89, CUBLAS_COMPUTE_16F (FP16 accumulate) runs at 2x Tensor Core rate (~60 TFLOP/s)!
            const bool use_fp16_tc = (!native_bf16 && bm >= 32 && bn == N &&
                                      ws.f16_output_scratch != nullptr &&
                                      ws.f16_output_scratch_bytes >= static_cast<size_t>(bm) * N * sizeof(__half));
            if (use_fp16_tc) {
                const __half h_alpha = __float2half(1.0f);
                const __half h_beta  = __float2half(0.0f);
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    ws.cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    bn, bm, K,
                    &h_alpha,
                    w_mat, w_cuda_dt, K,
                    ws.f16_input_scratch, x_cuda_dt, K,
                    &h_beta,
                    ws.f16_output_scratch, CUDA_R_16F, bn,
                    CUBLAS_COMPUTE_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                launch_dequant<float>(ws.f16_output_scratch, DType::F16,
                                      Y + static_cast<size_t>(m0) * N + n0, bm, bn, 1.0f, stream);
            } else {
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    ws.cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    bn, bm, K,
                    &alpha,
                    w_mat, w_cuda_dt, K,
                    ws.f16_input_scratch, x_cuda_dt, K,
                    &beta,
                    Y + static_cast<size_t>(m0) * N + n0, CUDA_R_32F, N,
                    native_bf16 ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F_FAST_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }
}

} // namespace sonic::kernels
