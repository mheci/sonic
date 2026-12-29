#include "sonic/sonic_format.h"
#include "sonic/muse_kernels.h"
#include "sonic/cuda_utils.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace sonic::kernels {

namespace {

// ============================================================================
// Hand-Written Inline PTX sm_89 Helpers (Zero-Overhead Streaming & Bitplane Ops)
// ============================================================================

__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_nc_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_global_nc_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

// Inline PTX lop3.b32: out = (lo_shifted & 0x03030303u) | hi_masked
// Truth table: A=0xF0, B=0xCC, C=0xAA -> (A & C) | B = (0xF0 & 0xAA) | 0xCC = 0xEC
__device__ __forceinline__ uint32_t ptx_lop3_q3_merge(uint32_t lo_shifted, uint32_t hi_masked) {
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xEC;"
                 : "=r"(out)
                 : "r"(lo_shifted), "r"(hi_masked), "r"(0x03030303u));
    return out;
}

// Inline PTX lop3.b32: out = a & b (0xC0) or (a & 0x0F0F0F0Fu) for Q4 nibble unpack
__device__ __forceinline__ uint32_t ptx_lop3_and(uint32_t a, uint32_t mask) {
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, %2, 0xC0;"
                 : "=r"(out)
                 : "r"(a), "r"(mask));
    return out;
}

// Inline PTX dp4a.s32.s32: signed 4x8-bit dot product accumulate
__device__ __forceinline__ int ptx_dp4a_s32(uint32_t w_u8x4, int x_s8x4, int acc) {
    int out;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
                 : "=r"(out)
                 : "r"(w_u8x4), "r"(x_s8x4), "r"(acc));
    return out;
}

__device__ __forceinline__ float2 unpack_half2_u32(uint32_t raw) {
    __half2 h2;
    memcpy(&h2, &raw, sizeof(h2));
    return __half22float2(h2);
}

__device__ __forceinline__ float warp_sum_q3(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_q3(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32_q3(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gelu_tanh_q3(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ float silu_q3(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void atomic_max_abs_f32_q3(float* dst, float val) {
    val = fabsf(val);
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<unsigned int*>(dst), __float_as_uint(val));
    }
}

// Unpacks word k in [0..7] (4 weights, each in 0..7) from (lo0, lo1, hi_w) in 3 ops using inline PTX lop3.b32!
template <int K_WORD>
__device__ __forceinline__ uint32_t unpack_q3_word(uint32_t lo0, uint32_t lo1, uint32_t hi_w) {
    static_assert(K_WORD >= 0 && K_WORD < 8, "K_WORD must be in [0..7]");
    const uint32_t lo_src = (K_WORD < 4) ? lo0 : lo1;
    const uint32_t lo_s   = ((K_WORD & 3) == 0) ? lo_src : (lo_src >> ((K_WORD & 3) * 2));
    uint32_t hi_s;
    if constexpr (K_WORD == 0) {
        hi_s = hi_w << 2;
    } else if constexpr (K_WORD == 1) {
        hi_s = hi_w << 1;
    } else if constexpr (K_WORD == 2) {
        hi_s = hi_w;
    } else {
        hi_s = hi_w >> (K_WORD - 2);
    }
    const uint32_t hi_m = ptx_lop3_and(hi_s, 0x04040404u);
    return ptx_lop3_q3_merge(lo_s, hi_m);
}

// Dot product of 32 packed 3-bit weights (lo0, lo1, hi_w) with 32 int8 activations xw[0..7]
__device__ __forceinline__ int dot_q3_32_x_q8(uint32_t lo0, uint32_t lo1, uint32_t hi_w,
                                              const int* __restrict__ xw) {
    int dot = 0;
    dot = ptx_dp4a_s32(unpack_q3_word<0>(lo0, lo1, hi_w), xw[0], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<1>(lo0, lo1, hi_w), xw[1], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<2>(lo0, lo1, hi_w), xw[2], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<3>(lo0, lo1, hi_w), xw[3], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<4>(lo0, lo1, hi_w), xw[4], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<5>(lo0, lo1, hi_w), xw[5], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<6>(lo0, lo1, hi_w), xw[6], dot);
    dot = ptx_dp4a_s32(unpack_q3_word<7>(lo0, lo1, hi_w), xw[7], dot);
    return dot;
}

// ============================================================================
// 1. SONIC_Q3_G64 M=1 Ultra-Fast Smem-Cached Inline PTX GEMV
//    4 warps/CTA (4 rows/CTA), coalesced 512B/256B/128B warp loads, REG <= 48, STACK: 0!
// ============================================================================
template <bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_q3_g64_q8_1_m1(
    const uint4* __restrict__ W_lo2,
    const uint2* __restrict__ W_hi1,
    const uint32_t* __restrict__ W_sz,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);

    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        // Cooperative vectorized load of X_q8 into shared memory (10 x uint32_t per 40B block)
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += blockDim.x) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int n_grp = K >> 6;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    const uint4*    r_lo = W_lo2 + row_off;
    const uint2*    r_hi = W_hi1 + row_off;
    const uint32_t* r_sz = W_sz  + row_off;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
        const uint4    lo     = ld_global_nc_u4(r_lo + g);
        const uint2    hi     = ld_global_nc_u2(r_hi + g);
        const float2   sz     = unpack_half2_u32(ld_global_nc_u32(r_sz + g));
        const BlockQ8_1& bx0  = x_base[g * 2 + 0];
        const BlockQ8_1& bx1  = x_base[g * 2 + 1];

        const int dot0 = dot_q3_32_x_q8(lo.x, lo.y, hi.x, reinterpret_cast<const int*>(bx0.qs));
        const int dot1 = dot_q3_32_x_q8(lo.z, lo.w, hi.y, reinterpret_cast<const int*>(bx1.qs));

        const float prod = fmaf(bx0.d, __int2float_rn(dot0), bx1.d * __int2float_rn(dot1));
        const float xsum = bx0.s + bx1.s;
        acc = fmaf(sz.x, prod, fmaf(sz.y, xsum, acc));
    }

    acc = warp_sum_q3(acc);
    if (lane == 0) {
        Y[row] = acc;
    }
}

// ============================================================================
// 2. SONIC_Q3_G64 Multi-Token Small-M Batch Verify (M = 2..8 per chunk)
//    Reads W_q3 ONCE and unpacks each lop3 word ONCE across all M_TILE tokens!
// ============================================================================
template <int M_CAP>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_q3_g64_q8_1_small_m(
    const uint4* __restrict__ W_lo2,
    const uint2* __restrict__ W_hi1,
    const uint32_t* __restrict__ W_sz,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int n_q8  = K >> 5;
    const int n_grp = K >> 6;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    const uint4*    r_lo = W_lo2 + row_off;
    const uint2*    r_hi = W_hi1 + row_off;
    const uint32_t* r_sz = W_sz  + row_off;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint4  lo = ld_global_nc_u4(r_lo + g);
        const uint2  hi = ld_global_nc_u2(r_hi + g);
        const float2 sz = unpack_half2_u32(ld_global_nc_u32(r_sz + g));

        int dot[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) dot[m] = 0;

        // First half (weights 0..31): unpack each word once and dp4a across all M_cur tokens!
        auto accum_half0 = [&](int word_idx, uint32_t w) {
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < M_cur) {
                    const int* xw = reinterpret_cast<const int*>(X_q8[m * n_q8 + g * 2 + 0].qs);
                    dot[m] = ptx_dp4a_s32(w, __ldg(xw + word_idx), dot[m]);
                }
            }
        };
        accum_half0(0, unpack_q3_word<0>(lo.x, lo.y, hi.x));
        accum_half0(1, unpack_q3_word<1>(lo.x, lo.y, hi.x));
        accum_half0(2, unpack_q3_word<2>(lo.x, lo.y, hi.x));
        accum_half0(3, unpack_q3_word<3>(lo.x, lo.y, hi.x));
        accum_half0(4, unpack_q3_word<4>(lo.x, lo.y, hi.x));
        accum_half0(5, unpack_q3_word<5>(lo.x, lo.y, hi.x));
        accum_half0(6, unpack_q3_word<6>(lo.x, lo.y, hi.x));
        accum_half0(7, unpack_q3_word<7>(lo.x, lo.y, hi.x));

        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M_cur) {
                const BlockQ8_1& bx0 = X_q8[m * n_q8 + g * 2 + 0];
                acc[m] = fmaf(sz.x * __ldg(&bx0.d), __int2float_rn(dot[m]),
                              fmaf(sz.y, __ldg(&bx0.s), acc[m]));
                dot[m] = 0;
            }
        }

        // Second half (weights 32..63)
        auto accum_half1 = [&](int word_idx, uint32_t w) {
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < M_cur) {
                    const int* xw = reinterpret_cast<const int*>(X_q8[m * n_q8 + g * 2 + 1].qs);
                    dot[m] = ptx_dp4a_s32(w, __ldg(xw + word_idx), dot[m]);
                }
            }
        };
        accum_half1(0, unpack_q3_word<0>(lo.z, lo.w, hi.y));
        accum_half1(1, unpack_q3_word<1>(lo.z, lo.w, hi.y));
        accum_half1(2, unpack_q3_word<2>(lo.z, lo.w, hi.y));
        accum_half1(3, unpack_q3_word<3>(lo.z, lo.w, hi.y));
        accum_half1(4, unpack_q3_word<4>(lo.z, lo.w, hi.y));
        accum_half1(5, unpack_q3_word<5>(lo.z, lo.w, hi.y));
        accum_half1(6, unpack_q3_word<6>(lo.z, lo.w, hi.y));
        accum_half1(7, unpack_q3_word<7>(lo.z, lo.w, hi.y));

        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M_cur) {
                const BlockQ8_1& bx1 = X_q8[m * n_q8 + g * 2 + 1];
                acc[m] = fmaf(sz.x * __ldg(&bx1.d), __int2float_rn(dot[m]),
                              fmaf(sz.y, __ldg(&bx1.s), acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M_cur) {
            const float sum = warp_sum_q3(acc[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
            }
        }
    }
}

// ============================================================================
// 3. Fused FFN Gate + Up + GeGLU/SwiGLU -> Direct BlockQ8_1 (ZERO Global Intermediates!)
//    Each CTA computes 32 consecutive output rows (8 warps x 4 rows/warp), caches X_q8
//    in shared memory, computes Gate & Up in one shared pass, applies activation,
//    optionally writes Y_f32, and directly quantizes the 32 outputs into Y_q8[blockIdx.x]!
// ============================================================================
template <bool USE_SWIGLU, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_matmul_sonic_q3_g64_gate_up_act_m1(
    const uint4* __restrict__ G_lo2,
    const uint2* __restrict__ G_hi1,
    const uint32_t* __restrict__ G_sz,
    const uint4* __restrict__ U_lo2,
    const uint2* __restrict__ U_hi1,
    const uint32_t* __restrict__ U_sz,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int N,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ float s_act[32];

    const int n_q8  = K >> 5;
    const int n_grp = K >> 6;
    const int m     = blockIdx.y;

    const BlockQ8_1* x_tok = X_q8 + static_cast<size_t>(m) * static_cast<size_t>(n_q8);
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_tok);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += blockDim.x) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
        __syncthreads();
    }

    const BlockQ8_1* x_base = USE_SMEM ? s_x : x_tok;
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32;

    #pragma unroll
    for (int r_iter = 0; r_iter < 4; ++r_iter) {
        const int local_r = wid * 4 + r_iter;
        const int row     = row_base + local_r;
        if (row < N) {
            const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_grp);
            const uint4*    glo = G_lo2 + row_off;
            const uint2*    ghi = G_hi1 + row_off;
            const uint32_t* gsz = G_sz  + row_off;
            const uint4*    ulo = U_lo2 + row_off;
            const uint2*    uhi = U_hi1 + row_off;
            const uint32_t* usz = U_sz  + row_off;

            float acc_g = 0.0f;
            float acc_u = 0.0f;

            for (int g = lane; g < n_grp; g += 32) {
                const BlockQ8_1& bx0 = x_base[g * 2 + 0];
                const BlockQ8_1& bx1 = x_base[g * 2 + 1];
                const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
                const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
                const float xsum = bx0.s + bx1.s;

                const uint4  lg = ld_global_nc_u4(glo + g);
                const uint2  hg = ld_global_nc_u2(ghi + g);
                const float2 sg = unpack_half2_u32(ld_global_nc_u32(gsz + g));
                const int dg0 = dot_q3_32_x_q8(lg.x, lg.y, hg.x, xw0);
                const int dg1 = dot_q3_32_x_q8(lg.z, lg.w, hg.y, xw1);
                acc_g = fmaf(sg.x, fmaf(bx0.d, __int2float_rn(dg0), bx1.d * __int2float_rn(dg1)),
                             fmaf(sg.y, xsum, acc_g));

                const uint4  lu = ld_global_nc_u4(ulo + g);
                const uint2  hu = ld_global_nc_u2(uhi + g);
                const float2 su = unpack_half2_u32(ld_global_nc_u32(usz + g));
                const int du0 = dot_q3_32_x_q8(lu.x, lu.y, hu.x, xw0);
                const int du1 = dot_q3_32_x_q8(lu.z, lu.w, hu.y, xw1);
                acc_u = fmaf(su.x, fmaf(bx0.d, __int2float_rn(du0), bx1.d * __int2float_rn(du1)),
                             fmaf(su.y, xsum, acc_u));
            }

            acc_g = warp_sum_q3(acc_g);
            acc_u = warp_sum_q3(acc_u);
            if (lane == 0) {
                const float act = USE_SWIGLU ? (silu_q3(acc_g) * acc_u) : (gelu_tanh_q3(acc_g) * acc_u);
                s_act[local_r] = act;
                if (Y_f32) {
                    Y_f32[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] = act;
                }
            }
        } else if (lane == 0) {
            s_act[local_r] = 0.0f;
        }
    }

    if (Y_q8) {
        __syncthreads();
        if (wid == 0) {
            const float v = s_act[lane];
            const float amax = warp_max_q3(fabsf(v));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
            const int qsum = warp_sum_i32_q3(q);

            const int n_out_blocks = (N + 31) >> 5;
            BlockQ8_1& dst_b = Y_q8[static_cast<size_t>(m) * static_cast<size_t>(n_out_blocks) +
                                    static_cast<size_t>(blockIdx.x)];
            dst_b.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                dst_b.d = d;
                dst_b.s = d * static_cast<float>(qsum);
            }
        }
    }
}

// ============================================================================
// 4. Coalesced GPU Dequantization of SONIC_Q3_G64 -> F16 / F32 / Rowwise INT8
//    Used for Tensor Core Prefill (M >= 32), INT8 TC Prefill, and Unit Tests!
// ============================================================================
template <typename OutT>
__global__ void kernel_dequant_sonic_q3_g64(
    const uint4* __restrict__ W_lo2,
    const uint2* __restrict__ W_hi1,
    const uint32_t* __restrict__ W_sz,
    OutT* __restrict__ dst,
    int N,
    int K) {
    const int n_grp = K >> 6;
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(n_grp);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_groups) return;

    const uint4  lo = ld_global_nc_u4(W_lo2 + g_idx);
    const uint2  hi = ld_global_nc_u2(W_hi1 + g_idx);
    const float2 sz = unpack_half2_u32(ld_global_nc_u32(W_sz + g_idx));

    OutT* out = dst + g_idx * 64u;

    auto emit_word = [&](int word_idx, uint32_t w) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float q = static_cast<float>((w >> (b * 8)) & 0xFFu);
            const float v = fmaf(sz.x, q, sz.y);
            if constexpr (sizeof(OutT) == 2) {
                out[word_idx * 4 + b] = __float2half(v);
            } else {
                out[word_idx * 4 + b] = v;
            }
        }
    };

    emit_word(0,  unpack_q3_word<0>(lo.x, lo.y, hi.x));
    emit_word(1,  unpack_q3_word<1>(lo.x, lo.y, hi.x));
    emit_word(2,  unpack_q3_word<2>(lo.x, lo.y, hi.x));
    emit_word(3,  unpack_q3_word<3>(lo.x, lo.y, hi.x));
    emit_word(4,  unpack_q3_word<4>(lo.x, lo.y, hi.x));
    emit_word(5,  unpack_q3_word<5>(lo.x, lo.y, hi.x));
    emit_word(6,  unpack_q3_word<6>(lo.x, lo.y, hi.x));
    emit_word(7,  unpack_q3_word<7>(lo.x, lo.y, hi.x));
    emit_word(8,  unpack_q3_word<0>(lo.z, lo.w, hi.y));
    emit_word(9,  unpack_q3_word<1>(lo.z, lo.w, hi.y));
    emit_word(10, unpack_q3_word<2>(lo.z, lo.w, hi.y));
    emit_word(11, unpack_q3_word<3>(lo.z, lo.w, hi.y));
    emit_word(12, unpack_q3_word<4>(lo.z, lo.w, hi.y));
    emit_word(13, unpack_q3_word<5>(lo.z, lo.w, hi.y));
    emit_word(14, unpack_q3_word<6>(lo.z, lo.w, hi.y));
    emit_word(15, unpack_q3_word<7>(lo.z, lo.w, hi.y));
}

__global__ void kernel_dequant_sonic_q3_g64_to_int8_rowwise(
    const uint4* __restrict__ W_lo2,
    const uint2* __restrict__ W_hi1,
    const uint32_t* __restrict__ W_sz,
    int8_t* __restrict__ dst_i8,
    const float* __restrict__ d_row_scales,
    int N,
    int K) {
    const int n_grp = K >> 6;
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(n_grp);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_groups) return;

    const int row = static_cast<int>(g_idx / static_cast<size_t>(n_grp));
    const float row_sc = __ldg(d_row_scales + row);
    const float inv_sc = (row_sc > 1e-12f) ? (1.0f / row_sc) : 0.0f;

    const uint4  lo = ld_global_nc_u4(W_lo2 + g_idx);
    const uint2  hi = ld_global_nc_u2(W_hi1 + g_idx);
    const float2 sz = unpack_half2_u32(ld_global_nc_u32(W_sz + g_idx));

    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(dst_i8 + g_idx * 64u);

    auto emit_i8x4 = [&](int word_idx, uint32_t w) {
        uint32_t packed = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float q = static_cast<float>((w >> (b * 8)) & 0xFFu);
            const float v = fmaf(sz.x, q, sz.y) * inv_sc;
            const int qi = __float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f));
            packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8));
        }
        out_u32[word_idx] = packed;
    };

    emit_i8x4(0,  unpack_q3_word<0>(lo.x, lo.y, hi.x));
    emit_i8x4(1,  unpack_q3_word<1>(lo.x, lo.y, hi.x));
    emit_i8x4(2,  unpack_q3_word<2>(lo.x, lo.y, hi.x));
    emit_i8x4(3,  unpack_q3_word<3>(lo.x, lo.y, hi.x));
    emit_i8x4(4,  unpack_q3_word<4>(lo.x, lo.y, hi.x));
    emit_i8x4(5,  unpack_q3_word<5>(lo.x, lo.y, hi.x));
    emit_i8x4(6,  unpack_q3_word<6>(lo.x, lo.y, hi.x));
    emit_i8x4(7,  unpack_q3_word<7>(lo.x, lo.y, hi.x));
    emit_i8x4(8,  unpack_q3_word<0>(lo.z, lo.w, hi.y));
    emit_i8x4(9,  unpack_q3_word<1>(lo.z, lo.w, hi.y));
    emit_i8x4(10, unpack_q3_word<2>(lo.z, lo.w, hi.y));
    emit_i8x4(11, unpack_q3_word<3>(lo.z, lo.w, hi.y));
    emit_i8x4(12, unpack_q3_word<4>(lo.z, lo.w, hi.y));
    emit_i8x4(13, unpack_q3_word<5>(lo.z, lo.w, hi.y));
    emit_i8x4(14, unpack_q3_word<6>(lo.z, lo.w, hi.y));
    emit_i8x4(15, unpack_q3_word<7>(lo.z, lo.w, hi.y));
}

// ============================================================================
// 5. Compute Exact Per-Row INT8 Scales & Per-Tensor FP8 Scale from SONIC_Q3_G64
// ============================================================================
__global__ void kernel_compute_sonic_q3_g64_scales(
    const uint32_t* __restrict__ W_sz,
    float* __restrict__ dst_row_scales,
    float* __restrict__ dst_fp8_amax,
    int N,
    int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int n_grp = K >> 6;
    const uint32_t* r_sz = W_sz + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    float amax = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
        const float2 sz = unpack_half2_u32(ld_global_nc_u32(r_sz + g));
        // Extreme values of q*scale + zero for q in [0..7] occur at q=0 (zero) and q=7 (7*scale+zero)
        const float v0 = fabsf(sz.y);
        const float v7 = fabsf(fmaf(7.0f, sz.x, sz.y));
        amax = fmaxf(amax, fmaxf(v0, v7));
    }
    amax = warp_max_q3(amax);
    if (lane == 0) {
        if (dst_row_scales) {
            dst_row_scales[row] = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        }
        if (dst_fp8_amax) {
            atomic_max_abs_f32_q3(dst_fp8_amax, amax);
        }
    }
}

__global__ void kernel_finalize_fp8_scale_q3(float* d_scale) {
    const float amax = *d_scale;
    *d_scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
}

// ============================================================================
// 6. GPU MSE-Optimal Asymmetric 3-Bit Group-64 Quantizer & Bitplane Packer
//    1 warp per 64-element group (lane holds elements [lane] and [lane + 32])!
// ============================================================================
__global__ void kernel_quantize_f32_to_sonic_q3_g64(
    const float* __restrict__ src,
    uint4* __restrict__ dst_lo2,
    uint2* __restrict__ dst_hi1,
    uint32_t* __restrict__ dst_sz,
    int N,
    int K) {
    const int n_grp = K >> 6;
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(n_grp);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(threadIdx.x >> 5);
    if (g_idx >= total_groups) return;

    const int lane = threadIdx.x & 31;
    const float* g_src = src + g_idx * 64u;
    const float v0 = g_src[lane];
    const float v1 = g_src[lane + 32];

    float mn = fminf(v0, v1);
    float mx = fmaxf(v0, v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }

    float best_sc = 0.0f;
    float best_zr = __half2float(__float2half(mn));
    if (mx - mn > 1e-12f) {
        const float mid = 0.5f * (mn + mx);
        const float half_span = 0.5f * (mx - mn);
        constexpr float kShrink[5] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f};
        float best_mse = 1e30f;

        #pragma unroll
        for (int ci = 0; ci < 5; ++ci) {
            const float lo_c = mid - kShrink[ci] * half_span;
            const float hi_c = mid + kShrink[ci] * half_span;
            const float sc_h = __half2float(__float2half((hi_c - lo_c) * (1.0f / 7.0f)));
            const float zr_h = __half2float(__float2half(lo_c));
            const float inv_sc = (sc_h > 1e-12f) ? (1.0f / sc_h) : 0.0f;

            const int q0 = (inv_sc > 0.0f) ? min(7, max(0, __float2int_rn((v0 - zr_h) * inv_sc))) : 0;
            const int q1 = (inv_sc > 0.0f) ? min(7, max(0, __float2int_rn((v1 - zr_h) * inv_sc))) : 0;
            const float e0 = fmaf(sc_h, static_cast<float>(q0), zr_h) - v0;
            const float e1 = fmaf(sc_h, static_cast<float>(q1), zr_h) - v1;
            const float mse = warp_sum_q3(e0 * e0 + e1 * e1);
            if (mse < best_mse) {
                best_mse = mse;
                best_sc = sc_h;
                best_zr = zr_h;
            }
        }
    }

    const float inv_sc = (best_sc > 1e-12f) ? (1.0f / best_sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>((inv_sc > 0.0f)
        ? min(7, max(0, __float2int_rn((v0 - best_zr) * inv_sc))) : 0);
    const uint32_t q1 = static_cast<uint32_t>((inv_sc > 0.0f)
        ? min(7, max(0, __float2int_rn((v1 - best_zr) * inv_sc))) : 0);

    // Pack all 64 quantized values across the 32 lanes via shared memory (128 bytes/warp)
    __shared__ uint8_t s_q[4][64];
    const int wid = threadIdx.x >> 5;
    s_q[wid][lane]      = static_cast<uint8_t>(q0);
    s_q[wid][lane + 32] = static_cast<uint8_t>(q1);
    __syncwarp();

    if (lane == 0) {
        uint32_t lo_arr[4] = {0u, 0u, 0u, 0u};
        uint32_t hi_arr[2] = {0u, 0u};
        const uint8_t* qp = s_q[wid];
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const uint32_t lo_shift = static_cast<uint32_t>((w & 3) * 2);
            const uint32_t hi_shift = static_cast<uint32_t>(w & 7);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t qv = qp[w * 4 + b];
                lo_arr[w >> 2] |= ((qv & 3u) << (b * 8 + lo_shift));
                hi_arr[w >> 3] |= (((qv >> 2) & 1u) << (b * 8 + hi_shift));
            }
        }
        dst_lo2[g_idx] = make_uint4(lo_arr[0], lo_arr[1], lo_arr[2], lo_arr[3]);
        dst_hi1[g_idx] = make_uint2(hi_arr[0], hi_arr[1]);
        const __half2 sz_h2 = __floats2half2_rn(best_sc, best_zr);
        uint32_t sz_raw = 0;
        memcpy(&sz_raw, &sz_h2, sizeof(sz_raw));
        dst_sz[g_idx] = sz_raw;
    }
}

// ============================================================================
// 7. SONIC_Q4_G32 GPU Packer, Dequant, Embedding Row Gather, and Inline PTX GEMV
//    100% binary-compatible with kernels_repacked.cu Q4_G32!
// ============================================================================
__global__ void kernel_quantize_f32_to_sonic_q4_g32(
    const float* __restrict__ src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    int N,
    int K) {
    const int n_grp = K >> 5;
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(n_grp);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(threadIdx.x >> 5);
    if (g_idx >= total_groups) return;

    const int lane = threadIdx.x & 31;
    const float v = src[g_idx * 32u + static_cast<size_t>(lane)];
    const float amax = warp_max_q3(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (7.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? (__float2int_rn(fminf(fmaxf(v * inv_d, -7.0f), 7.0f)) + 8) : 8;
    const int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);

    if (lane < 16) {
        const uint8_t packed = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
        reinterpret_cast<uint8_t*>(dst_qs + g_idx)[lane] = packed;
    }
    if (lane == 0) {
        dst_scales[g_idx] = __float2half(d);
    }
}

__global__ void kernel_dequant_sonic_q4_g32_to_f16(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    __half* __restrict__ dst_f16,
    int N,
    int K) {
    const int n_grp = K >> 5;
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(n_grp);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_groups) return;

    const uint4 q = ld_global_nc_u4(W_qs + g_idx);
    const float d = __half2float(__ldg(W_scales + g_idx));
    __half* out = dst_f16 + g_idx * 32u;

    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_v = (w >> (b * 8)) & 0xFFu;
            const int q_lo = static_cast<int>(byte_v & 0x0Fu) - 8;
            const int q_hi = static_cast<int>(byte_v >> 4) - 8;
            out[wi * 4 + b]      = __float2half(d * static_cast<float>(q_lo));
            out[16 + wi * 4 + b] = __float2half(d * static_cast<float>(q_hi));
        }
    }
}

__global__ void kernel_get_rows_sonic_q4_g32(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const int32_t* __restrict__ d_ids,
    float* __restrict__ out,
    int n_rows,
    int N,
    int K,
    float scale) {
    const int row_out = blockIdx.x;
    if (row_out >= n_rows) return;

    const int tok_id = d_ids[row_out];
    const int n_grp = K >> 5;
    float* dst_row = out + static_cast<size_t>(row_out) * static_cast<size_t>(K);

    if (tok_id < 0 || tok_id >= N) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) dst_row[i] = 0.0f;
        return;
    }

    const size_t base_g = static_cast<size_t>(tok_id) * static_cast<size_t>(n_grp);
    for (int g = threadIdx.x; g < n_grp; g += blockDim.x) {
        const uint4 q = ld_global_nc_u4(W_qs + base_g + g);
        const float d = __half2float(__ldg(W_scales + base_g + g)) * scale;
        float* dst_g = dst_row + static_cast<size_t>(g) * 32u;
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w = words[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_v = (w >> (b * 8)) & 0xFFu;
                dst_g[wi * 4 + b]      = d * static_cast<float>(static_cast<int>(byte_v & 0x0Fu) - 8);
                dst_g[16 + wi * 4 + b] = d * static_cast<float>(static_cast<int>(byte_v >> 4) - 8);
            }
        }
    }
}

__device__ __forceinline__ float apply_softcap_q4(float sum, float softcap) {
    const float x = __fdiv_rn(sum, softcap);
    const float e = expf(-2.0f * fabsf(x));
    const float t = __fdiv_rn(1.0f - e, 1.0f + e);
    return copysignf(softcap * t, x);
}

template <bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_matmul_sonic_q4_g32_q8_1_m1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K,
    float softcap) {
    extern __shared__ uint8_t smem_q4_m1_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_q4_m1_raw);

    const int n_grp = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_grp * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;
    const uint4*  rqs = W_qs     + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    const __half* rsc = W_scales + static_cast<size_t>(row) * static_cast<size_t>(n_grp);

    float acc = 0.0f;
    for (int g = lane; g < n_grp; g += 32) {
        const uint4 q  = ld_global_nc_u4(rqs + g);
        const float wd = __half2float(__ldg(rsc + g));

        const uint32_t lo0 = ptx_lop3_and(q.x, 0x0F0F0F0Fu);
        const uint32_t lo1 = ptx_lop3_and(q.y, 0x0F0F0F0Fu);
        const uint32_t lo2 = ptx_lop3_and(q.z, 0x0F0F0F0Fu);
        const uint32_t lo3 = ptx_lop3_and(q.w, 0x0F0F0F0Fu);
        const uint32_t hi0 = ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu);
        const uint32_t hi1 = ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu);
        const uint32_t hi2 = ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu);
        const uint32_t hi3 = ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu);

        const BlockQ8_1& bx = x_base[g];
        float2 ds;
        uint2 x01, x23, x45, x67;
        if constexpr (USE_SMEM) {
            ds = *reinterpret_cast<const float2*>(&bx.d);
            const uint2* xq2 = reinterpret_cast<const uint2*>(bx.qs);
            x01 = xq2[0];
            x23 = xq2[1];
            x45 = xq2[2];
            x67 = xq2[3];
        } else {
            ds = __ldg(reinterpret_cast<const float2*>(&bx.d));
            const uint2* xq2 = reinterpret_cast<const uint2*>(bx.qs);
            x01 = __ldg(xq2 + 0);
            x23 = __ldg(xq2 + 1);
            x45 = __ldg(xq2 + 2);
            x67 = __ldg(xq2 + 3);
        }

        int dot = ptx_dp4a_s32(lo0, static_cast<int>(x01.x), 0);
        dot     = ptx_dp4a_s32(lo1, static_cast<int>(x01.y), dot);
        dot     = ptx_dp4a_s32(lo2, static_cast<int>(x23.x), dot);
        dot     = ptx_dp4a_s32(lo3, static_cast<int>(x23.y), dot);
        dot     = ptx_dp4a_s32(hi0, static_cast<int>(x45.x), dot);
        dot     = ptx_dp4a_s32(hi1, static_cast<int>(x45.y), dot);
        dot     = ptx_dp4a_s32(hi2, static_cast<int>(x67.x), dot);
        dot     = ptx_dp4a_s32(hi3, static_cast<int>(x67.y), dot);
        acc = fmaf(wd, fmaf(ds.x, __int2float_rn(dot), -8.0f * ds.y), acc);
    }

    acc = warp_sum_q3(acc);
    if (lane == 0) {
        if (softcap > 0.0f) acc = apply_softcap_q4(acc, softcap);
        Y[row] = acc;
    }
}

// ============================================================================
// sm_89 INT8 Tensor Core SONIC_Q4_G32 x BlockQ8_1 Fast Path (M = 2..16+)
// - Zero-bank-conflict SoA X_q8 staging (Q4XTileSoA)
// - Branchless signed nibble unpack (q_u4 - 8 -> int8x4 in 2 lop3 + 1 imad, zero s_xs!)
// - Zero-I2F IEEE-754 MMA accumulator bias (0x4B400000 = 12582912.0f)
// - Intra-CTA Split-K + Multi-Row Smem Reuse (zero cudaMemsetAsync, zero global atomicAdd!)
// ============================================================================
constexpr int   kQ4MmaI2fBiasInt = 0x4B400000;
constexpr float kQ4MmaI2fBiasF32 = 12582912.0f;

template <int BN_TILES>
struct alignas(16) Q4XTileSoA {
    uint32_t q_lo[8][BN_TILES][32]; // [ks][j][lane = g*4 + t]
    uint32_t q_hi[8][BN_TILES][32]; // [ks][j][lane = g*4 + t]
    float    d[8][BN_TILES * 8];    // [ks][tok], 32B-aligned per ks for float2 broadcast
};

// Unpack low nibbles (w & 0x0F0F0F0F) into signed int8x4 (q - 8 in [-8..+7]) with zero cross-byte borrow:
// For nibble n in [0..15]: ((~n & 8) * 31) + (n & 7) == (n < 8 ? 0xF8 + n : n - 8) == int8_t(n - 8).
__device__ __forceinline__ uint32_t unpack_q4_lo_s8x4(uint32_t w) {
    const uint32_t low3 = ptx_lop3_and(w, 0x07070707u);
    uint32_t nb3;
    asm volatile("lop3.b32 %0, %1, %2, %2, 0x0C;" : "=r"(nb3) : "r"(w), "r"(0x08080808u));
    return nb3 * 31u + low3;
}

__device__ __forceinline__ uint32_t unpack_q4_hi_s8x4(uint32_t w) {
    return unpack_q4_lo_s8x4(w >> 4);
}

// 4-lane butterfly transpose across t = lane & 3:
// Before: lane t holds uint4 G_t = {G_t.x, G_t.y, G_t.z, G_t.w}.
// After:  lane t holds u0 = G_0.comp[t], u1 = G_1.comp[t], u2 = G_2.comp[t], u3 = G_3.comp[t].
__device__ __forceinline__ void transpose_u4_quad_4x4(
    const uint4& q,
    int t,
    uint32_t& u0,
    uint32_t& u1,
    uint32_t& u2,
    uint32_t& u3) {
    const bool odd = (t & 1) != 0;
    const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? q.x : q.y, 1);
    const uint32_t m0 = odd ? p0  : q.x;
    const uint32_t m1 = odd ? q.y : p0;

    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? q.z : q.w, 1);
    const uint32_t m2 = odd ? p1  : q.z;
    const uint32_t m3 = odd ? q.w : p1;

    const bool hi2 = (t & 2) != 0;
    const uint32_t r0 = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? m0 : m2, 2);
    const uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, hi2 ? m1 : m3, 2);

    u0 = hi2 ? r0 : m0;
    u1 = hi2 ? r1 : m1;
    u2 = hi2 ? m2 : r0;
    u3 = hi2 ? m3 : r1;
}

template <int BN_TILES, int TEAM_THREADS>
__device__ __forceinline__ void load_q4_xtile_k256_team(
    const BlockQ8_1* __restrict__ X_q8,
    Q4XTileSoA<BN_TILES>& sx,
    int team_tid,
    int k_start_q8,
    int n_blks,
    int M_cur,
    int n_grp) {
    constexpr int M_PAD = BN_TILES * 8;
    constexpr int TOTAL = M_PAD * 8;
    #pragma unroll 1
    for (int b = team_tid; b < TOTAL; b += TEAM_THREADS) {
        const int tok = b >> 3;
        const int ks  = b & 7;
        const int j   = tok >> 3;
        const int g   = tok & 7;
        uint4* dst_lo = reinterpret_cast<uint4*>(&sx.q_lo[ks][j][g * 4]);
        uint4* dst_hi = reinterpret_cast<uint4*>(&sx.q_hi[ks][j][g * 4]);
        if (tok < M_cur && ks < n_blks) {
            const BlockQ8_1& src = X_q8[static_cast<size_t>(tok) * static_cast<size_t>(n_grp) +
                                        static_cast<size_t>(k_start_q8 + ks)];
            sx.d[ks][tok] = __ldg(&src.d);
            const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
            const uint2 a01 = __ldg(sq2 + 0);
            const uint2 a23 = __ldg(sq2 + 1);
            const uint2 a45 = __ldg(sq2 + 2);
            const uint2 a67 = __ldg(sq2 + 3);
            *dst_lo = make_uint4(a01.x, a01.y, a23.x, a23.y);
            *dst_hi = make_uint4(a45.x, a45.y, a67.x, a67.y);
        } else {
            sx.d[ks][tok] = 0.0f;
            *dst_lo = make_uint4(0u, 0u, 0u, 0u);
            *dst_hi = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int BN_TILES>
__device__ __forceinline__ void warp_mma_q4_step(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float sc_lo, float sc_hi,
    const Q4XTileSoA<BN_TILES>& sx,
    int ks, int lane, int t,
    float acc[BN_TILES][4]) {
    const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
    const int bias = kQ4MmaI2fBiasInt;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const uint32_t b0 = sx.q_lo[ks][j][lane];
        const uint32_t b1 = sx.q_hi[ks][j][lane];
        int c0, c1, c2, c3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(bias), "r"(bias), "r"(bias), "r"(bias));
        const float2 xd = xd2[j * 4 + t];
        acc[j][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(c0), kQ4MmaI2fBiasF32), acc[j][0]);
        acc[j][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(c1), kQ4MmaI2fBiasF32), acc[j][1]);
        acc[j][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(c2), kQ4MmaI2fBiasF32), acc[j][2]);
        acc[j][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(c3), kQ4MmaI2fBiasF32), acc[j][3]);
    }
}

template <int BN_TILES, int ROW_WARPS>
__device__ __forceinline__ void q4_tc_iter_r16(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    Q4XTileSoA<BN_TILES>& sx,
    int warp_row_base,
    int team_tid,
    int lane,
    int g,
    int t,
    int k_start_q8,
    int n_blks,
    int M_cur,
    int N,
    int n_grp,
    float acc[BN_TILES][4]) {
    load_q4_xtile_k256_team<BN_TILES, ROW_WARPS * 32>(
        X_q8, sx, team_tid, k_start_q8, n_blks, M_cur, n_grp);
    __syncthreads();

    const uint4 zero_q = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    const int r_lo = warp_row_base + g;
    const int r_hi = warp_row_base + 8 + g;
    const bool valid_rlo = (r_lo < N);
    const bool valid_rhi = (r_hi < N);
    const size_t base_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp);
    const size_t base_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp);

    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int ks_base = sub * 4;
        const int g_ld = k_start_q8 + ks_base + t;
        const bool vg  = (g_ld < n_grp);
        const uint4 q_lo  = (vg && valid_rlo) ? ld_global_nc_u4(W_qs + base_lo + g_ld) : zero_q;
        const uint4 q_hi  = (vg && valid_rhi) ? ld_global_nc_u4(W_qs + base_hi + g_ld) : zero_q;
        const float wd_lo = (vg && valid_rlo) ? __half2float(__ldg(W_scales + base_lo + g_ld)) : 0.0f;
        const float wd_hi = (vg && valid_rhi) ? __half2float(__ldg(W_scales + base_hi + g_ld)) : 0.0f;

        uint32_t u_lo0, u_lo1, u_lo2, u_lo3;
        uint32_t u_hi0, u_hi1, u_hi2, u_hi3;
        transpose_u4_quad_4x4(q_lo, t, u_lo0, u_lo1, u_lo2, u_lo3);
        transpose_u4_quad_4x4(q_hi, t, u_hi0, u_hi1, u_hi2, u_hi3);

        const int qb = g * 4;
        warp_mma_q4_step<BN_TILES>(
            unpack_q4_lo_s8x4(u_lo0), unpack_q4_lo_s8x4(u_hi0),
            unpack_q4_hi_s8x4(u_lo0), unpack_q4_hi_s8x4(u_hi0),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 0), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 0),
            sx, ks_base + 0, lane, t, acc);
        warp_mma_q4_step<BN_TILES>(
            unpack_q4_lo_s8x4(u_lo1), unpack_q4_lo_s8x4(u_hi1),
            unpack_q4_hi_s8x4(u_lo1), unpack_q4_hi_s8x4(u_hi1),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 1), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 1),
            sx, ks_base + 1, lane, t, acc);
        warp_mma_q4_step<BN_TILES>(
            unpack_q4_lo_s8x4(u_lo2), unpack_q4_lo_s8x4(u_hi2),
            unpack_q4_hi_s8x4(u_lo2), unpack_q4_hi_s8x4(u_hi2),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 2), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 2),
            sx, ks_base + 2, lane, t, acc);
        warp_mma_q4_step<BN_TILES>(
            unpack_q4_lo_s8x4(u_lo3), unpack_q4_lo_s8x4(u_hi3),
            unpack_q4_hi_s8x4(u_lo3), unpack_q4_hi_s8x4(u_hi3),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 3), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 3),
            sx, ks_base + 3, lane, t, acc);
    }

    __syncthreads();
}

// Multi-Row Smem-Reuse INT8 Tensor Core Kernel (N > 1024: ROW_WARPS = 2 or 4 sharing Q4XTileSoA 2x..4x)
template <int ROW_WARPS, int BN_TILES>
__global__ void __launch_bounds__(ROW_WARPS * 32)
kernel_matmul_sonic_q4_g32_q8_1_tc_multirow(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float softcap) {
    constexpr int CTA_THREADS = ROW_WARPS * 32;
    constexpr int CTA_ROWS    = ROW_WARPS * 16;
    constexpr int M_PAD       = BN_TILES * 8;

    union alignas(16) SharedStorage {
        Q4XTileSoA<BN_TILES> x_tile;
        float                out[M_PAD][CTA_ROWS + 1];
    };
    __shared__ SharedStorage smem;

    const int wid_n         = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int g             = lane >> 2;
    const int t             = lane & 3;
    const int cta_row_base  = static_cast<int>(blockIdx.x) * CTA_ROWS;
    const int warp_row_base = cta_row_base + wid_n * 16;
    const int n_grp         = K >> 5;
    const int n_sb          = (n_grp + 7) >> 3;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f;
        acc[j][1] = 0.0f;
        acc[j][2] = 0.0f;
        acc[j][3] = 0.0f;
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int k_start_q8 = sb * 8;
        const int rem_blks   = n_grp - k_start_q8;
        const int n_blks     = (rem_blks < 8) ? rem_blks : 8;
        q4_tc_iter_r16<BN_TILES, ROW_WARPS>(
            W_qs, W_scales, X_q8, smem.x_tile,
            warp_row_base, static_cast<int>(threadIdx.x), lane, g, t,
            k_start_q8, n_blks, M_cur, N, n_grp, acc);
    }

    const int lr0 = wid_n * 16 + g;
    const int lr1 = lr0 + 8;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        smem.out[tok0][lr0] = acc[j][0];
        smem.out[tok1][lr0] = acc[j][1];
        smem.out[tok0][lr1] = acc[j][2];
        smem.out[tok1][lr1] = acc[j][3];
    }

    __syncthreads();

    const int total_out = M_cur * CTA_ROWS;
    for (int idx = threadIdx.x; idx < total_out; idx += CTA_THREADS) {
        const int tok = idx / CTA_ROWS;
        const int lr  = idx & (CTA_ROWS - 1);
        const int row = cta_row_base + lr;
        if (row < N) {
            float sum = smem.out[tok][lr];
            if (softcap > 0.0f) {
                sum = apply_softcap_q4(sum, softcap);
            }
            Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
        }
    }
}

// ============================================================================
// Zero-Barrier Software-Pipelined Direct-L1/L2 INT8 Tensor Core Kernel (N <= 1024)
// - Zero shared memory & zero barriers in the entire K-loop (100% independent warps!)
// - Double-buffered global W_qs / W_scales DRAM prefetch overlapped with 4..8 MMAs
// - 4x-reduced bx.d scale load + L1/L2 coalesced __ldg B-fragment loads
// ============================================================================
template <int BN_TILES, int S_STEP>
__device__ __forceinline__ void warp_mma_q4_direct_step_fast(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float sc_lo, float sc_hi,
    const BlockQ8_1* __restrict__ X_q8,
    const float my_xd[BN_TILES],
    int g_k, int g, int t,
    int M_cur, int n_grp,
    float acc[BN_TILES][4]) {
    const int bias = kQ4MmaI2fBiasInt;
    const bool valid_gk = (g_k < n_grp);
    const int xd_lane0 = 8 * t + S_STEP;
    const int xd_lane1 = 8 * t + 4 + S_STEP;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok_b = j * 8 + g;
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        if (valid_gk && tok_b < M_cur) {
            const BlockQ8_1& bx = X_q8[static_cast<size_t>(tok_b) * static_cast<size_t>(n_grp) +
                                       static_cast<size_t>(g_k)];
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(bx.qs);
            b0 = __ldg(q32 + t);
            b1 = __ldg(q32 + 4 + t);
        }
        const float xd0 = __shfl_sync(0xFFFFFFFFu, my_xd[j], xd_lane0);
        const float xd1 = __shfl_sync(0xFFFFFFFFu, my_xd[j], xd_lane1);
        int c0, c1, c2, c3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(bias), "r"(bias), "r"(bias), "r"(bias));
        acc[j][0] = fmaf(sc_lo * xd0, __fsub_rn(__int_as_float(c0), kQ4MmaI2fBiasF32), acc[j][0]);
        acc[j][1] = fmaf(sc_lo * xd1, __fsub_rn(__int_as_float(c1), kQ4MmaI2fBiasF32), acc[j][1]);
        acc[j][2] = fmaf(sc_hi * xd0, __fsub_rn(__int_as_float(c2), kQ4MmaI2fBiasF32), acc[j][2]);
        acc[j][3] = fmaf(sc_hi * xd1, __fsub_rn(__int_as_float(c3), kQ4MmaI2fBiasF32), acc[j][3]);
    }
}

template <int K_WARPS, int BN_TILES>
__global__ void __launch_bounds__(K_WARPS * 32, (K_WARPS == 8) ? 4 : ((K_WARPS == 4) ? 6 : 8))
kernel_matmul_sonic_q4_g32_q8_1_tc_direct(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float softcap) {
    constexpr int CTA_THREADS = K_WARPS * 32;
    constexpr int CTA_ROWS    = 16;
    constexpr int M_PAD       = BN_TILES * 8;

    __shared__ float s_red[K_WARPS][M_PAD][CTA_ROWS + 1];

    const int wid_k        = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const int g            = lane >> 2;
    const int t            = lane & 3;
    const int cta_row_base = static_cast<int>(blockIdx.x) * CTA_ROWS;
    const int n_grp        = K >> 5;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f;
        acc[j][1] = 0.0f;
        acc[j][2] = 0.0f;
        acc[j][3] = 0.0f;
    }

    const uint4 zero_q = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    const int r_lo = cta_row_base + g;
    const int r_hi = cta_row_base + 8 + g;
    const bool valid_rlo = (r_lo < N);
    const bool valid_rhi = (r_hi < N);
    const size_t base_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp);
    const size_t base_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp);

    constexpr int STRIDE_G = K_WARPS * 4;
    int g_base = wid_k * 4;
    uint4 q_lo = zero_q, q_hi = zero_q;
    float wd_lo = 0.0f, wd_hi = 0.0f;
    if (g_base < n_grp) {
        const int g_ld = g_base + t;
        const bool vg = (g_ld < n_grp);
        q_lo  = (vg && valid_rlo) ? ld_global_nc_u4(W_qs + base_lo + g_ld) : zero_q;
        q_hi  = (vg && valid_rhi) ? ld_global_nc_u4(W_qs + base_hi + g_ld) : zero_q;
        wd_lo = (vg && valid_rlo) ? __half2float(__ldg(W_scales + base_lo + g_ld)) : 0.0f;
        wd_hi = (vg && valid_rhi) ? __half2float(__ldg(W_scales + base_hi + g_ld)) : 0.0f;
    }

    for (; g_base < n_grp; g_base += STRIDE_G) {
        const int next_base = g_base + STRIDE_G;
        uint4 nq_lo = zero_q, nq_hi = zero_q;
        float nwd_lo = 0.0f, nwd_hi = 0.0f;
        if (next_base < n_grp) {
            const int ng_ld = next_base + t;
            const bool nvg = (ng_ld < n_grp);
            nq_lo  = (nvg && valid_rlo) ? ld_global_nc_u4(W_qs + base_lo + ng_ld) : zero_q;
            nq_hi  = (nvg && valid_rhi) ? ld_global_nc_u4(W_qs + base_hi + ng_ld) : zero_q;
            nwd_lo = (nvg && valid_rlo) ? __half2float(__ldg(W_scales + base_lo + ng_ld)) : 0.0f;
            nwd_hi = (nvg && valid_rhi) ? __half2float(__ldg(W_scales + base_hi + ng_ld)) : 0.0f;
        }

        float my_xd[BN_TILES];
        const int gk_t = g_base + t;
        const bool v_gkt = (gk_t < n_grp);
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok_b = j * 8 + g;
            my_xd[j] = (v_gkt && tok_b < M_cur)
                ? __ldg(&X_q8[static_cast<size_t>(tok_b) * static_cast<size_t>(n_grp) +
                              static_cast<size_t>(gk_t)].d)
                : 0.0f;
        }

        uint32_t u_lo0, u_lo1, u_lo2, u_lo3;
        uint32_t u_hi0, u_hi1, u_hi2, u_hi3;
        transpose_u4_quad_4x4(q_lo, t, u_lo0, u_lo1, u_lo2, u_lo3);
        transpose_u4_quad_4x4(q_hi, t, u_hi0, u_hi1, u_hi2, u_hi3);

        const int qb = g * 4;
        warp_mma_q4_direct_step_fast<BN_TILES, 0>(
            unpack_q4_lo_s8x4(u_lo0), unpack_q4_lo_s8x4(u_hi0),
            unpack_q4_hi_s8x4(u_lo0), unpack_q4_hi_s8x4(u_hi0),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 0), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 0),
            X_q8, my_xd, g_base + 0, g, t, M_cur, n_grp, acc);
        warp_mma_q4_direct_step_fast<BN_TILES, 1>(
            unpack_q4_lo_s8x4(u_lo1), unpack_q4_lo_s8x4(u_hi1),
            unpack_q4_hi_s8x4(u_lo1), unpack_q4_hi_s8x4(u_hi1),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 1), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 1),
            X_q8, my_xd, g_base + 1, g, t, M_cur, n_grp, acc);
        warp_mma_q4_direct_step_fast<BN_TILES, 2>(
            unpack_q4_lo_s8x4(u_lo2), unpack_q4_lo_s8x4(u_hi2),
            unpack_q4_hi_s8x4(u_lo2), unpack_q4_hi_s8x4(u_hi2),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 2), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 2),
            X_q8, my_xd, g_base + 2, g, t, M_cur, n_grp, acc);
        warp_mma_q4_direct_step_fast<BN_TILES, 3>(
            unpack_q4_lo_s8x4(u_lo3), unpack_q4_lo_s8x4(u_hi3),
            unpack_q4_hi_s8x4(u_lo3), unpack_q4_hi_s8x4(u_hi3),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 3), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 3),
            X_q8, my_xd, g_base + 3, g, t, M_cur, n_grp, acc);

        q_lo  = nq_lo;
        q_hi  = nq_hi;
        wd_lo = nwd_lo;
        wd_hi = nwd_hi;
    }

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        s_red[wid_k][tok0][g]     = acc[j][0];
        s_red[wid_k][tok1][g]     = acc[j][1];
        s_red[wid_k][tok0][g + 8] = acc[j][2];
        s_red[wid_k][tok1][g + 8] = acc[j][3];
    }

    __syncthreads();

    const int total_out = M_cur * CTA_ROWS;
    for (int idx = threadIdx.x; idx < total_out; idx += CTA_THREADS) {
        const int tok = idx >> 4;
        const int lr  = idx & 15;
        const int row = cta_row_base + lr;
        if (row < N) {
            float sum = s_red[0][tok][lr];
            #pragma unroll
            for (int kw = 1; kw < K_WARPS; ++kw) {
                sum += s_red[kw][tok][lr];
            }
            if (softcap > 0.0f) {
                sum = apply_softcap_q4(sum, softcap);
            }
            Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
        }
    }
}

template <int BN_TILES>
void launch_matmul_sonic_q4_g32_tc_chunk(
    const uint4* W_qs,
    const __half* W_sc,
    const BlockQ8_1* X_q8,
    float* Y,
    int M_cur,
    int N,
    int K,
    float softcap,
    cudaStream_t stream) {
    const int n_grp = K >> 5;
    if (N <= 1024) {
        const int grid = (N + 15) / 16;
        if (n_grp >= 128 || (N <= 640 && n_grp >= 64)) {
            // [256 x 6656], [512 x 6656], [768 x 6656]: 8-way intra-CTA K-split (256 threads/CTA, zero atomics!)
            kernel_matmul_sonic_q4_g32_q8_1_tc_direct<8, BN_TILES><<<grid, 256, 0, stream>>>(
                W_qs, W_sc, X_q8, Y, M_cur, N, K, softcap);
        } else if (n_grp >= 32) {
            // [768 x 2048]: 48 CTAs (= exact 2 CTAs/SM) x 4-way intra-CTA K-split (192 pipelined warps!)
            kernel_matmul_sonic_q4_g32_q8_1_tc_direct<4, BN_TILES><<<grid, 128, 0, stream>>>(
                W_qs, W_sc, X_q8, Y, M_cur, N, K, softcap);
        } else if (n_grp >= 8) {
            kernel_matmul_sonic_q4_g32_q8_1_tc_direct<2, BN_TILES><<<grid, 64, 0, stream>>>(
                W_qs, W_sc, X_q8, Y, M_cur, N, K, softcap);
        } else {
            kernel_matmul_sonic_q4_g32_q8_1_tc_direct<1, BN_TILES><<<grid, 32, 0, stream>>>(
                W_qs, W_sc, X_q8, Y, M_cur, N, K, softcap);
        }
    } else if (N <= 3072) {
        // [2048 x 768]: 64 CTAs of 32 rows (2 row-warps sharing Q4XTileSoA 2x in smem!)
        const int grid = (N + 31) / 32;
        kernel_matmul_sonic_q4_g32_q8_1_tc_multirow<2, BN_TILES><<<grid, 64, 0, stream>>>(
            W_qs, W_sc, X_q8, Y, M_cur, N, K, softcap);
    } else {
        // [6656 x 768]: 104 CTAs of 64 rows (4 row-warps sharing Q4XTileSoA 4x in smem!)
        const int grid = (N + 63) / 64;
        kernel_matmul_sonic_q4_g32_q8_1_tc_multirow<4, BN_TILES><<<grid, 128, 0, stream>>>(
            W_qs, W_sc, X_q8, Y, M_cur, N, K, softcap);
    }
}

template <int M_CAP>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_q4_g32_q8_1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float softcap) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int n_grp = K >> 5;
    const uint4*  rqs = W_qs     + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    const __half* rsc = W_scales + static_cast<size_t>(row) * static_cast<size_t>(n_grp);

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int g = lane; g < n_grp; g += 32) {
        const uint4 q = ld_global_nc_u4(rqs + g);
        const float wd = __half2float(__ldg(rsc + g));

        const uint32_t lo0 = ptx_lop3_and(q.x, 0x0F0F0F0Fu);
        const uint32_t lo1 = ptx_lop3_and(q.y, 0x0F0F0F0Fu);
        const uint32_t lo2 = ptx_lop3_and(q.z, 0x0F0F0F0Fu);
        const uint32_t lo3 = ptx_lop3_and(q.w, 0x0F0F0F0Fu);
        const uint32_t hi0 = ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu);
        const uint32_t hi1 = ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu);
        const uint32_t hi2 = ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu);
        const uint32_t hi3 = ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M_cur) {
                const BlockQ8_1& bx = X_q8[static_cast<size_t>(m) * static_cast<size_t>(n_grp) + g];
                const int* xw = reinterpret_cast<const int*>(bx.qs);
                int dot = ptx_dp4a_s32(lo0, __ldg(xw + 0), 0);
                dot     = ptx_dp4a_s32(lo1, __ldg(xw + 1), dot);
                dot     = ptx_dp4a_s32(lo2, __ldg(xw + 2), dot);
                dot     = ptx_dp4a_s32(lo3, __ldg(xw + 3), dot);
                dot     = ptx_dp4a_s32(hi0, __ldg(xw + 4), dot);
                dot     = ptx_dp4a_s32(hi1, __ldg(xw + 5), dot);
                dot     = ptx_dp4a_s32(hi2, __ldg(xw + 6), dot);
                dot     = ptx_dp4a_s32(hi3, __ldg(xw + 7), dot);
                acc[m] = fmaf(wd, fmaf(__ldg(&bx.d), __int2float_rn(dot), -8.0f * __ldg(&bx.s)), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M_cur) {
            float sum = warp_sum_q3(acc[m]);
            if (lane == 0) {
                if (softcap > 0.0f) sum = apply_softcap_q4(sum, softcap);
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
            }
        }
    }
}

// ============================================================================
// Wave-7 Single-Launch Fused Dual-Matrix SONIC_Q4_G32 (e.g. attn_k + attn_v)
// - M = 1: Software-pipelined vectorized L1 DP4A (or smem-staged for 2*N >= 1536)
// - M = 2..3 (or K % 64 != 0): Software-pipelined vectorized DP4A (1 launch via grid.y)
// - M >= 4 (K % 64 == 0): sm_89 INT8 Tensor Core m16n8k32 (1 launch for M = 4..64+ via grid.y!)
// ============================================================================
template <bool USE_SMEM>
__global__ void __launch_bounds__(USE_SMEM ? 256 : 64)
kernel_matmul_sonic_q4_g32_dual_m1(
    const uint4* __restrict__ W_a_qs,
    const __half* __restrict__ W_a_sc,
    const uint4* __restrict__ W_b_qs,
    const __half* __restrict__ W_b_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int tiles_per_mat,
    int N,
    int K) {
    extern __shared__ uint8_t smem_q4_dual_m1_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_q4_dual_m1_raw);

    constexpr int CTA_WARPS   = USE_SMEM ? 8 : 2;
    constexpr int CTA_THREADS = CTA_WARPS * 32;
    const int n_grp = K >> 5;

    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_grp * 10;
        for (int i = threadIdx.x; i < total_u32; i += CTA_THREADS) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
        __syncthreads();
    }

    const int bidx     = static_cast<int>(blockIdx.x);
    const bool is_b    = (bidx >= tiles_per_mat);
    const int tile_idx = is_b ? (bidx - tiles_per_mat) : bidx;
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row      = tile_idx * CTA_WARPS + wid;
    if (row >= N) return;

    const uint4*  W_qs = is_b ? W_b_qs : W_a_qs;
    const __half* W_sc = is_b ? W_b_sc : W_a_sc;
    float*        Y    = is_b ? Y_b    : Y_a;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;
    const uint4*  rqs = W_qs + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    const __half* rsc = W_sc + static_cast<size_t>(row) * static_cast<size_t>(n_grp);

    float acc = 0.0f;
    int g = lane;
    if (g < n_grp) {
        uint4 q  = ld_global_nc_u4(rqs + g);
        float wd = __half2float(__ldg(rsc + g));
        for (; g < n_grp; g += 32) {
            const int ng = g + 32;
            uint4 nq = make_uint4(0u, 0u, 0u, 0u);
            float nwd = 0.0f;
            if (ng < n_grp) {
                nq  = ld_global_nc_u4(rqs + ng);
                nwd = __half2float(__ldg(rsc + ng));
            }

            const uint32_t lo0 = ptx_lop3_and(q.x, 0x0F0F0F0Fu);
            const uint32_t lo1 = ptx_lop3_and(q.y, 0x0F0F0F0Fu);
            const uint32_t lo2 = ptx_lop3_and(q.z, 0x0F0F0F0Fu);
            const uint32_t lo3 = ptx_lop3_and(q.w, 0x0F0F0F0Fu);
            const uint32_t hi0 = ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu);
            const uint32_t hi1 = ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu);
            const uint32_t hi2 = ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu);
            const uint32_t hi3 = ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu);

            const BlockQ8_1& bx = x_base[g];
            float2 ds;
            uint2 x01, x23, x45, x67;
            if constexpr (USE_SMEM) {
                ds = *reinterpret_cast<const float2*>(&bx.d);
                const uint2* xq2 = reinterpret_cast<const uint2*>(bx.qs);
                x01 = xq2[0];
                x23 = xq2[1];
                x45 = xq2[2];
                x67 = xq2[3];
            } else {
                ds = __ldg(reinterpret_cast<const float2*>(&bx.d));
                const uint2* xq2 = reinterpret_cast<const uint2*>(bx.qs);
                x01 = __ldg(xq2 + 0);
                x23 = __ldg(xq2 + 1);
                x45 = __ldg(xq2 + 2);
                x67 = __ldg(xq2 + 3);
            }

            int dot = ptx_dp4a_s32(lo0, static_cast<int>(x01.x), 0);
            dot     = ptx_dp4a_s32(lo1, static_cast<int>(x01.y), dot);
            dot     = ptx_dp4a_s32(lo2, static_cast<int>(x23.x), dot);
            dot     = ptx_dp4a_s32(lo3, static_cast<int>(x23.y), dot);
            dot     = ptx_dp4a_s32(hi0, static_cast<int>(x45.x), dot);
            dot     = ptx_dp4a_s32(hi1, static_cast<int>(x45.y), dot);
            dot     = ptx_dp4a_s32(hi2, static_cast<int>(x67.x), dot);
            dot     = ptx_dp4a_s32(hi3, static_cast<int>(x67.y), dot);
            acc = fmaf(wd, fmaf(ds.x, __int2float_rn(dot), -8.0f * ds.y), acc);

            q  = nq;
            wd = nwd;
        }
    }

    acc = warp_sum_q3(acc);
    if (lane == 0) {
        Y[row] = acc;
    }
}

template <int M_CAP>
__global__ void __launch_bounds__(128)
kernel_matmul_sonic_q4_g32_dual_dp4a(
    const uint4* __restrict__ W_a_qs,
    const __half* __restrict__ W_a_sc,
    const uint4* __restrict__ W_b_qs,
    const __half* __restrict__ W_b_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int tiles_per_mat,
    int M_total,
    int N,
    int K) {
    const int bidx     = static_cast<int>(blockIdx.x);
    const bool is_b    = (bidx >= tiles_per_mat);
    const int tile_idx = is_b ? (bidx - tiles_per_mat) : bidx;
    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row      = tile_idx * 4 + wid;
    if (row >= N) return;

    const int m_off = static_cast<int>(blockIdx.y) * M_CAP;
    const int rem_m = M_total - m_off;
    const int M_cur = (rem_m < M_CAP) ? rem_m : M_CAP;
    if (M_cur <= 0) return;

    const int n_grp = K >> 5;
    const uint4*  W_qs = is_b ? W_b_qs : W_a_qs;
    const __half* W_sc = is_b ? W_b_sc : W_a_sc;
    float*        Y    = (is_b ? Y_b : Y_a) + static_cast<size_t>(m_off) * static_cast<size_t>(N);
    const BlockQ8_1* X_tile = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_grp);

    const uint4*  rqs = W_qs + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    const __half* rsc = W_sc + static_cast<size_t>(row) * static_cast<size_t>(n_grp);

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    int g = lane;
    if (g < n_grp) {
        uint4 q  = ld_global_nc_u4(rqs + g);
        float wd = __half2float(__ldg(rsc + g));
        for (; g < n_grp; g += 32) {
            const int ng = g + 32;
            uint4 nq = make_uint4(0u, 0u, 0u, 0u);
            float nwd = 0.0f;
            if (ng < n_grp) {
                nq  = ld_global_nc_u4(rqs + ng);
                nwd = __half2float(__ldg(rsc + ng));
            }

            const uint32_t lo0 = ptx_lop3_and(q.x, 0x0F0F0F0Fu);
            const uint32_t lo1 = ptx_lop3_and(q.y, 0x0F0F0F0Fu);
            const uint32_t lo2 = ptx_lop3_and(q.z, 0x0F0F0F0Fu);
            const uint32_t lo3 = ptx_lop3_and(q.w, 0x0F0F0F0Fu);
            const uint32_t hi0 = ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu);
            const uint32_t hi1 = ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu);
            const uint32_t hi2 = ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu);
            const uint32_t hi3 = ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu);

            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < M_cur) {
                    const BlockQ8_1& bx = X_tile[static_cast<size_t>(m) * static_cast<size_t>(n_grp) + g];
                    const float2 ds = __ldg(reinterpret_cast<const float2*>(&bx.d));
                    const uint2* xq2 = reinterpret_cast<const uint2*>(bx.qs);
                    const uint2 x01 = __ldg(xq2 + 0);
                    const uint2 x23 = __ldg(xq2 + 1);
                    const uint2 x45 = __ldg(xq2 + 2);
                    const uint2 x67 = __ldg(xq2 + 3);
                    int dot = ptx_dp4a_s32(lo0, static_cast<int>(x01.x), 0);
                    dot     = ptx_dp4a_s32(lo1, static_cast<int>(x01.y), dot);
                    dot     = ptx_dp4a_s32(lo2, static_cast<int>(x23.x), dot);
                    dot     = ptx_dp4a_s32(lo3, static_cast<int>(x23.y), dot);
                    dot     = ptx_dp4a_s32(hi0, static_cast<int>(x45.x), dot);
                    dot     = ptx_dp4a_s32(hi1, static_cast<int>(x45.y), dot);
                    dot     = ptx_dp4a_s32(hi2, static_cast<int>(x67.x), dot);
                    dot     = ptx_dp4a_s32(hi3, static_cast<int>(x67.y), dot);
                    acc[m] = fmaf(wd, fmaf(ds.x, __int2float_rn(dot), -8.0f * ds.y), acc[m]);
                }
            }

            q  = nq;
            wd = nwd;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M_cur) {
            const float sum = warp_sum_q3(acc[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
            }
        }
    }
}

template <int K_WARPS, int BN_TILES>
struct alignas(16) Q4XTileKSwz {
    static constexpr int K_BLKS = K_WARPS * 4;
    uint2 q[K_BLKS][BN_TILES][32];     // XOR-swizzled [ks][j][lane ^ (ks & 31)]: 0 bank conflicts on STS.64 & LDS.64!
    float d[K_BLKS][BN_TILES * 8 + 2]; // 8B-aligned per ks for float2 broadcast LDS.64!
};

template <int K_WARPS, int BN_TILES>
__device__ __forceinline__ void warp_mma_q4_k_smem_step(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float sc_lo, float sc_hi,
    const Q4XTileKSwz<K_WARPS, BN_TILES>& sx,
    int ks, int lane, int t,
    float acc[BN_TILES][4]) {
    const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
    const int swz_lane = lane ^ (ks & 31);
    const int bias = kQ4MmaI2fBiasInt;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const uint2 bq = sx.q[ks][j][swz_lane];
        const float2 xd = xd2[j * 4 + t];
        int c0, c1, c2, c3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq.x), "r"(bq.y),
              "r"(bias), "r"(bias), "r"(bias), "r"(bias));
        acc[j][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(c0), kQ4MmaI2fBiasF32), acc[j][0]);
        acc[j][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(c1), kQ4MmaI2fBiasF32), acc[j][1]);
        acc[j][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(c2), kQ4MmaI2fBiasF32), acc[j][2]);
        acc[j][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(c3), kQ4MmaI2fBiasF32), acc[j][3]);
    }
}

template <int K_WARPS, int BN_TILES, bool EXACT_N16>
__global__ void __launch_bounds__(K_WARPS * 32, (BN_TILES >= 8) ? 1 : 2)
kernel_matmul_sonic_q4_g32_dual_tc_smem_k(
    const uint4* __restrict__ W_a_qs,
    const __half* __restrict__ W_a_sc,
    const uint4* __restrict__ W_b_qs,
    const __half* __restrict__ W_b_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int tiles_per_mat,
    int M_total,
    int N,
    int K) {
    constexpr int CTA_THREADS = K_WARPS * 32;
    constexpr int CTA_ROWS    = 16;
    constexpr int M_PAD       = BN_TILES * 8;
    constexpr int K_BLKS      = K_WARPS * 4;
    constexpr int KS_MASK     = K_BLKS - 1;
    constexpr int KS_SHIFT    = (K_BLKS == 32) ? 5 : 4;

    union alignas(16) SharedStorage {
        Q4XTileKSwz<K_WARPS, BN_TILES> sx;
        float                          red[K_WARPS][M_PAD][CTA_ROWS + 1];
    };
    __shared__ SharedStorage smem;

    const int m_off = static_cast<int>(blockIdx.y) * M_PAD;
    const int rem_m = M_total - m_off;
    const int M_cur = (rem_m < M_PAD) ? rem_m : M_PAD;
    if (M_cur <= 0) return;

    const int bidx         = static_cast<int>(blockIdx.x);
    const bool is_b        = (bidx >= tiles_per_mat);
    const int tile_idx     = is_b ? (bidx - tiles_per_mat) : bidx;
    const int cta_row_base = tile_idx * CTA_ROWS;
    const int n_grp        = K >> 5;

    const uint4*  W_qs     = is_b ? W_b_qs : W_a_qs;
    const __half* W_scales = is_b ? W_b_sc : W_a_sc;
    float*        Y        = (is_b ? Y_b : Y_a) + static_cast<size_t>(m_off) * static_cast<size_t>(N);
    const BlockQ8_1* X_tile = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_grp);

    const int tid   = static_cast<int>(threadIdx.x);
    const int wid_k = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f;
        acc[j][1] = 0.0f;
        acc[j][2] = 0.0f;
        acc[j][3] = 0.0f;
    }

    const uint4 zero_q = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    const int r_lo = cta_row_base + g;
    const int r_hi = cta_row_base + 8 + g;
    const bool valid_rlo = EXACT_N16 ? true : (r_lo < N);
    const bool valid_rhi = EXACT_N16 ? true : (r_hi < N);
    const size_t base_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp);
    const size_t base_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp);
    const int ks_base    = wid_k * 4;

    for (int cta_g0 = 0; cta_g0 < n_grp; cta_g0 += K_BLKS) {
        // 1. Issue cold GDDR6 weight loads FIRST so 350-cycle DRAM fetch overlaps with X_q8 smem staging!
        const int g_ld = cta_g0 + ks_base + t;
        const bool vg  = (g_ld < n_grp);
        const uint4 q_lo  = (vg && valid_rlo) ? ld_global_nc_u4(W_qs + base_lo + g_ld) : zero_q;
        const uint4 q_hi  = (vg && valid_rhi) ? ld_global_nc_u4(W_qs + base_hi + g_ld) : zero_q;
        const float wd_lo = (vg && valid_rlo) ? __half2float(__ldg(W_scales + base_lo + g_ld)) : 0.0f;
        const float wd_hi = (vg && valid_rhi) ? __half2float(__ldg(W_scales + base_hi + g_ld)) : 0.0f;

        // 2. Cooperatively stage K_BLKS groups x M_PAD tokens of X_q8 coalesced into XOR-swizzled smem!
        const int rem_g = n_grp - cta_g0;
        const int n_blks = (rem_g < K_BLKS) ? rem_g : K_BLKS;
        constexpr int TOTAL_X = M_PAD * K_BLKS;
        #pragma unroll 1
        for (int b = tid; b < TOTAL_X; b += CTA_THREADS) {
            const int tok = b >> KS_SHIFT;
            const int ks  = b & KS_MASK;
            const int j   = tok >> 3;
            const int g_x = (tok & 7) * 4;
            if (tok < M_cur && ks < n_blks) {
                const BlockQ8_1& src = X_tile[static_cast<size_t>(tok) * static_cast<size_t>(n_grp) +
                                              static_cast<size_t>(cta_g0 + ks)];
                smem.sx.d[ks][tok] = __ldg(&src.d);
                const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
                const uint2 a01 = __ldg(sq2 + 0);
                const uint2 a23 = __ldg(sq2 + 1);
                const uint2 a45 = __ldg(sq2 + 2);
                const uint2 a67 = __ldg(sq2 + 3);
                smem.sx.q[ks][j][(g_x + 0) ^ ks] = make_uint2(a01.x, a45.x);
                smem.sx.q[ks][j][(g_x + 1) ^ ks] = make_uint2(a01.y, a45.y);
                smem.sx.q[ks][j][(g_x + 2) ^ ks] = make_uint2(a23.x, a67.x);
                smem.sx.q[ks][j][(g_x + 3) ^ ks] = make_uint2(a23.y, a67.y);
            } else {
                smem.sx.d[ks][tok] = 0.0f;
                smem.sx.q[ks][j][(g_x + 0) ^ ks] = make_uint2(0u, 0u);
                smem.sx.q[ks][j][(g_x + 1) ^ ks] = make_uint2(0u, 0u);
                smem.sx.q[ks][j][(g_x + 2) ^ ks] = make_uint2(0u, 0u);
                smem.sx.q[ks][j][(g_x + 3) ^ ks] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 3. Weights arrive from DRAM -> transpose + 4x zero-bank-conflict LDS.64 INT8 Tensor Core MMAs!
        uint32_t u_lo0, u_lo1, u_lo2, u_lo3;
        uint32_t u_hi0, u_hi1, u_hi2, u_hi3;
        transpose_u4_quad_4x4(q_lo, t, u_lo0, u_lo1, u_lo2, u_lo3);
        transpose_u4_quad_4x4(q_hi, t, u_hi0, u_hi1, u_hi2, u_hi3);

        const int qb = g * 4;
        warp_mma_q4_k_smem_step<K_WARPS, BN_TILES>(
            unpack_q4_lo_s8x4(u_lo0), unpack_q4_lo_s8x4(u_hi0),
            unpack_q4_hi_s8x4(u_lo0), unpack_q4_hi_s8x4(u_hi0),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 0), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 0),
            smem.sx, ks_base + 0, lane, t, acc);
        warp_mma_q4_k_smem_step<K_WARPS, BN_TILES>(
            unpack_q4_lo_s8x4(u_lo1), unpack_q4_lo_s8x4(u_hi1),
            unpack_q4_hi_s8x4(u_lo1), unpack_q4_hi_s8x4(u_hi1),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 1), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 1),
            smem.sx, ks_base + 1, lane, t, acc);
        warp_mma_q4_k_smem_step<K_WARPS, BN_TILES>(
            unpack_q4_lo_s8x4(u_lo2), unpack_q4_lo_s8x4(u_hi2),
            unpack_q4_hi_s8x4(u_lo2), unpack_q4_hi_s8x4(u_hi2),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 2), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 2),
            smem.sx, ks_base + 2, lane, t, acc);
        warp_mma_q4_k_smem_step<K_WARPS, BN_TILES>(
            unpack_q4_lo_s8x4(u_lo3), unpack_q4_lo_s8x4(u_hi3),
            unpack_q4_hi_s8x4(u_lo3), unpack_q4_hi_s8x4(u_hi3),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 3), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 3),
            smem.sx, ks_base + 3, lane, t, acc);

        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        smem.red[wid_k][tok0][g]     = acc[j][0];
        smem.red[wid_k][tok1][g]     = acc[j][1];
        smem.red[wid_k][tok0][g + 8] = acc[j][2];
        smem.red[wid_k][tok1][g + 8] = acc[j][3];
    }

    __syncthreads();

    const int total_out = M_cur * CTA_ROWS;
    for (int idx = tid; idx < total_out; idx += CTA_THREADS) {
        const int tok = idx >> 4;
        const int lr  = idx & 15;
        const int row = cta_row_base + lr;
        if (EXACT_N16 || row < N) {
            float sum = smem.red[0][tok][lr];
            #pragma unroll
            for (int kw = 1; kw < K_WARPS; ++kw) {
                sum += smem.red[kw][tok][lr];
            }
            Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
        }
    }
}

template <int K_WARPS, int BN_TILES, bool EXACT_N16>
__global__ void __launch_bounds__(K_WARPS * 32, (K_WARPS == 8) ? 4 : ((K_WARPS == 4) ? 6 : 8))
kernel_matmul_sonic_q4_g32_dual_tc_direct(
    const uint4* __restrict__ W_a_qs,
    const __half* __restrict__ W_a_sc,
    const uint4* __restrict__ W_b_qs,
    const __half* __restrict__ W_b_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int tiles_per_mat,
    int M_total,
    int N,
    int K) {
    constexpr int CTA_THREADS = K_WARPS * 32;
    constexpr int CTA_ROWS    = 16;
    constexpr int M_PAD       = BN_TILES * 8;

    __shared__ float s_red[K_WARPS][M_PAD][CTA_ROWS + 1];

    const int m_off = static_cast<int>(blockIdx.y) * M_PAD;
    const int rem_m = M_total - m_off;
    const int M_cur = (rem_m < M_PAD) ? rem_m : M_PAD;
    if (M_cur <= 0) return;

    const int bidx         = static_cast<int>(blockIdx.x);
    const bool is_b        = (bidx >= tiles_per_mat);
    const int tile_idx     = is_b ? (bidx - tiles_per_mat) : bidx;
    const int cta_row_base = tile_idx * CTA_ROWS;
    const int n_grp        = K >> 5;

    const uint4*  W_qs     = is_b ? W_b_qs : W_a_qs;
    const __half* W_scales = is_b ? W_b_sc : W_a_sc;
    float*        Y        = (is_b ? Y_b : Y_a) + static_cast<size_t>(m_off) * static_cast<size_t>(N);
    const BlockQ8_1* X_tile = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_grp);

    const int wid_k = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f;
        acc[j][1] = 0.0f;
        acc[j][2] = 0.0f;
        acc[j][3] = 0.0f;
    }

    const uint4 zero_q = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    const int r_lo = cta_row_base + g;
    const int r_hi = cta_row_base + 8 + g;
    const bool valid_rlo = EXACT_N16 ? true : (r_lo < N);
    const bool valid_rhi = EXACT_N16 ? true : (r_hi < N);
    const size_t base_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp);
    const size_t base_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp);

    constexpr int STRIDE_G = K_WARPS * 4;
    int g_base = wid_k * 4;
    uint4 q_lo = zero_q, q_hi = zero_q;
    float wd_lo = 0.0f, wd_hi = 0.0f;
    if (g_base < n_grp) {
        const int g_ld = g_base + t;
        const bool vg = (g_ld < n_grp);
        q_lo  = (vg && valid_rlo) ? ld_global_nc_u4(W_qs + base_lo + g_ld) : zero_q;
        q_hi  = (vg && valid_rhi) ? ld_global_nc_u4(W_qs + base_hi + g_ld) : zero_q;
        wd_lo = (vg && valid_rlo) ? __half2float(__ldg(W_scales + base_lo + g_ld)) : 0.0f;
        wd_hi = (vg && valid_rhi) ? __half2float(__ldg(W_scales + base_hi + g_ld)) : 0.0f;
    }

    for (; g_base < n_grp; g_base += STRIDE_G) {
        const int next_base = g_base + STRIDE_G;
        uint4 nq_lo = zero_q, nq_hi = zero_q;
        float nwd_lo = 0.0f, nwd_hi = 0.0f;
        if (next_base < n_grp) {
            const int ng_ld = next_base + t;
            const bool nvg = (ng_ld < n_grp);
            nq_lo  = (nvg && valid_rlo) ? ld_global_nc_u4(W_qs + base_lo + ng_ld) : zero_q;
            nq_hi  = (nvg && valid_rhi) ? ld_global_nc_u4(W_qs + base_hi + ng_ld) : zero_q;
            nwd_lo = (nvg && valid_rlo) ? __half2float(__ldg(W_scales + base_lo + ng_ld)) : 0.0f;
            nwd_hi = (nvg && valid_rhi) ? __half2float(__ldg(W_scales + base_hi + ng_ld)) : 0.0f;
        }

        float my_xd[BN_TILES];
        const int gk_t = g_base + t;
        const bool v_gkt = (gk_t < n_grp);
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok_b = j * 8 + g;
            my_xd[j] = (v_gkt && tok_b < M_cur)
                ? __ldg(&X_tile[static_cast<size_t>(tok_b) * static_cast<size_t>(n_grp) +
                                static_cast<size_t>(gk_t)].d)
                : 0.0f;
        }

        uint32_t u_lo0, u_lo1, u_lo2, u_lo3;
        uint32_t u_hi0, u_hi1, u_hi2, u_hi3;
        transpose_u4_quad_4x4(q_lo, t, u_lo0, u_lo1, u_lo2, u_lo3);
        transpose_u4_quad_4x4(q_hi, t, u_hi0, u_hi1, u_hi2, u_hi3);

        const int qb = g * 4;
        warp_mma_q4_direct_step_fast<BN_TILES, 0>(
            unpack_q4_lo_s8x4(u_lo0), unpack_q4_lo_s8x4(u_hi0),
            unpack_q4_hi_s8x4(u_lo0), unpack_q4_hi_s8x4(u_hi0),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 0), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 0),
            X_tile, my_xd, g_base + 0, g, t, M_cur, n_grp, acc);
        warp_mma_q4_direct_step_fast<BN_TILES, 1>(
            unpack_q4_lo_s8x4(u_lo1), unpack_q4_lo_s8x4(u_hi1),
            unpack_q4_hi_s8x4(u_lo1), unpack_q4_hi_s8x4(u_hi1),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 1), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 1),
            X_tile, my_xd, g_base + 1, g, t, M_cur, n_grp, acc);
        warp_mma_q4_direct_step_fast<BN_TILES, 2>(
            unpack_q4_lo_s8x4(u_lo2), unpack_q4_lo_s8x4(u_hi2),
            unpack_q4_hi_s8x4(u_lo2), unpack_q4_hi_s8x4(u_hi2),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 2), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 2),
            X_tile, my_xd, g_base + 2, g, t, M_cur, n_grp, acc);
        warp_mma_q4_direct_step_fast<BN_TILES, 3>(
            unpack_q4_lo_s8x4(u_lo3), unpack_q4_lo_s8x4(u_hi3),
            unpack_q4_hi_s8x4(u_lo3), unpack_q4_hi_s8x4(u_hi3),
            __shfl_sync(0xFFFFFFFFu, wd_lo, qb + 3), __shfl_sync(0xFFFFFFFFu, wd_hi, qb + 3),
            X_tile, my_xd, g_base + 3, g, t, M_cur, n_grp, acc);

        q_lo  = nq_lo;
        q_hi  = nq_hi;
        wd_lo = nwd_lo;
        wd_hi = nwd_hi;
    }

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        s_red[wid_k][tok0][g]     = acc[j][0];
        s_red[wid_k][tok1][g]     = acc[j][1];
        s_red[wid_k][tok0][g + 8] = acc[j][2];
        s_red[wid_k][tok1][g + 8] = acc[j][3];
    }

    __syncthreads();

    const int total_out = M_cur * CTA_ROWS;
    for (int idx = threadIdx.x; idx < total_out; idx += CTA_THREADS) {
        const int tok = idx >> 4;
        const int lr  = idx & 15;
        const int row = cta_row_base + lr;
        if (EXACT_N16 || row < N) {
            float sum = s_red[0][tok][lr];
            #pragma unroll
            for (int kw = 1; kw < K_WARPS; ++kw) {
                sum += s_red[kw][tok][lr];
            }
            Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] = sum;
        }
    }
}

template <int ROW_WARPS, int BN_TILES>
__global__ void __launch_bounds__(ROW_WARPS * 32)
kernel_matmul_sonic_q4_g32_dual_tc_multirow(
    const uint4* __restrict__ W_a_qs,
    const __half* __restrict__ W_a_sc,
    const uint4* __restrict__ W_b_qs,
    const __half* __restrict__ W_b_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int tiles_per_mat,
    int M_total,
    int N,
    int K) {
    constexpr int CTA_THREADS = ROW_WARPS * 32;
    constexpr int CTA_ROWS    = ROW_WARPS * 16;
    constexpr int M_PAD       = BN_TILES * 8;

    union alignas(16) SharedStorage {
        Q4XTileSoA<BN_TILES> x_tile;
        float                out[M_PAD][CTA_ROWS + 1];
    };
    __shared__ SharedStorage smem;

    const int m_off = static_cast<int>(blockIdx.y) * M_PAD;
    const int rem_m = M_total - m_off;
    const int M_cur = (rem_m < M_PAD) ? rem_m : M_PAD;
    if (M_cur <= 0) return;

    const int bidx          = static_cast<int>(blockIdx.x);
    const bool is_b         = (bidx >= tiles_per_mat);
    const int tile_idx      = is_b ? (bidx - tiles_per_mat) : bidx;
    const int wid_n         = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int g             = lane >> 2;
    const int t             = lane & 3;
    const int cta_row_base  = tile_idx * CTA_ROWS;
    const int warp_row_base = cta_row_base + wid_n * 16;
    const int n_grp         = K >> 5;
    const int n_sb          = (n_grp + 7) >> 3;

    const uint4*  W_qs     = is_b ? W_b_qs : W_a_qs;
    const __half* W_scales = is_b ? W_b_sc : W_a_sc;
    float*        Y        = (is_b ? Y_b : Y_a) + static_cast<size_t>(m_off) * static_cast<size_t>(N);
    const BlockQ8_1* X_tile = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_grp);

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f;
        acc[j][1] = 0.0f;
        acc[j][2] = 0.0f;
        acc[j][3] = 0.0f;
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int k_start_q8 = sb * 8;
        const int rem_blks   = n_grp - k_start_q8;
        const int n_blks     = (rem_blks < 8) ? rem_blks : 8;
        q4_tc_iter_r16<BN_TILES, ROW_WARPS>(
            W_qs, W_scales, X_tile, smem.x_tile,
            warp_row_base, static_cast<int>(threadIdx.x), lane, g, t,
            k_start_q8, n_blks, M_cur, N, n_grp, acc);
    }

    const int lr0 = wid_n * 16 + g;
    const int lr1 = lr0 + 8;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        smem.out[tok0][lr0] = acc[j][0];
        smem.out[tok1][lr0] = acc[j][1];
        smem.out[tok0][lr1] = acc[j][2];
        smem.out[tok1][lr1] = acc[j][3];
    }

    __syncthreads();

    const int total_out = M_cur * CTA_ROWS;
    for (int idx = threadIdx.x; idx < total_out; idx += CTA_THREADS) {
        const int tok = idx / CTA_ROWS;
        const int lr  = idx & (CTA_ROWS - 1);
        const int row = cta_row_base + lr;
        if (row < N) {
            Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] = smem.out[tok][lr];
        }
    }
}

template <int BN_TILES, bool EXACT_N16>
void launch_matmul_sonic_q4_g32_dual_tc_direct_dispatched(
    const uint4* W_a_qs,
    const __half* W_a_sc,
    const uint4* W_b_qs,
    const __half* W_b_sc,
    const BlockQ8_1* X_q8,
    float* Y_a,
    float* Y_b,
    int M_total,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr int M_PAD = BN_TILES * 8;
    const int tiles_per_mat = (N + 15) >> 4;
    const int n_m_tiles     = (M_total + M_PAD - 1) / M_PAD;
    const dim3 grid(static_cast<unsigned int>(2 * tiles_per_mat), static_cast<unsigned int>(n_m_tiles));
    const int n_grp = K >> 5;

    if constexpr (BN_TILES >= 4) {
        kernel_matmul_sonic_q4_g32_dual_tc_smem_k<8, BN_TILES, EXACT_N16><<<grid, 256, 0, stream>>>(
            W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
    } else {
        if (n_grp >= 64) {
            kernel_matmul_sonic_q4_g32_dual_tc_direct<8, BN_TILES, EXACT_N16><<<grid, 256, 0, stream>>>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
        } else if (n_grp >= 32) {
            kernel_matmul_sonic_q4_g32_dual_tc_direct<4, BN_TILES, EXACT_N16><<<grid, 128, 0, stream>>>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
        } else if (n_grp >= 8) {
            kernel_matmul_sonic_q4_g32_dual_tc_direct<2, BN_TILES, EXACT_N16><<<grid, 64, 0, stream>>>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
        } else {
            kernel_matmul_sonic_q4_g32_dual_tc_direct<1, BN_TILES, EXACT_N16><<<grid, 32, 0, stream>>>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
        }
    }
}

template <int BN_TILES>
void launch_matmul_sonic_q4_g32_dual_tc(
    const uint4* W_a_qs,
    const __half* W_a_sc,
    const uint4* W_b_qs,
    const __half* W_b_sc,
    const BlockQ8_1* X_q8,
    float* Y_a,
    float* Y_b,
    int M_total,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 1024) {
        if ((N & 15) == 0) {
            launch_matmul_sonic_q4_g32_dual_tc_direct_dispatched<BN_TILES, true>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, M_total, N, K, stream);
        } else {
            launch_matmul_sonic_q4_g32_dual_tc_direct_dispatched<BN_TILES, false>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, M_total, N, K, stream);
        }
    } else if (N <= 2048) {
        constexpr int M_PAD = BN_TILES * 8;
        const int tiles_per_mat = (N + 31) >> 5;
        const int n_m_tiles     = (M_total + M_PAD - 1) / M_PAD;
        const dim3 grid(static_cast<unsigned int>(2 * tiles_per_mat), static_cast<unsigned int>(n_m_tiles));
        kernel_matmul_sonic_q4_g32_dual_tc_multirow<2, BN_TILES><<<grid, 64, 0, stream>>>(
            W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
    } else {
        constexpr int M_PAD = BN_TILES * 8;
        const int tiles_per_mat = (N + 63) >> 6;
        const int n_m_tiles     = (M_total + M_PAD - 1) / M_PAD;
        const dim3 grid(static_cast<unsigned int>(2 * tiles_per_mat), static_cast<unsigned int>(n_m_tiles));
        kernel_matmul_sonic_q4_g32_dual_tc_multirow<4, BN_TILES><<<grid, 128, 0, stream>>>(
            W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M_total, N, K);
    }
}

// ============================================================================
// CPU FP16 Conversion Helpers (IEEE-754 Exact, Zero External Dependencies)
// ============================================================================
uint16_t host_f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        return static_cast<uint16_t>(sign | ((mant + half_bit) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // Clamp to max finite FP16
    }
    const uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

} // namespace

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

void matmul_sonic_q3_g64_q8_1_m1(const void* W_q3,
                                 const BlockQ8_1* X_q8,
                                 float* Y,
                                 int M,
                                 int N,
                                 int K,
                                 cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;

    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* base = static_cast<const uint8_t*>(W_q3);
    const auto* W_lo2 = reinterpret_cast<const uint4*>(base);
    const auto* W_hi1 = reinterpret_cast<const uint2*>(base + off_hi1);
    const auto* W_sz  = reinterpret_cast<const uint32_t*>(base + off_sz);

    const int grid = (N + 3) / 4;
    if (M == 1) {
        const size_t smem_bytes = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        if (smem_bytes <= 44u * 1024u) {
            kernel_matmul_sonic_q3_g64_q8_1_m1<true><<<grid, 128, smem_bytes, stream>>>(
                W_lo2, W_hi1, W_sz, X_q8, Y, N, K);
        } else {
            kernel_matmul_sonic_q3_g64_q8_1_m1<false><<<grid, 128, 0, stream>>>(
                W_lo2, W_hi1, W_sz, X_q8, Y, N, K);
        }
        return;
    }

    const int n_q8 = K >> 5;
    int m_off = 0;
    while (m_off < M) {
        const int rem = M - m_off;
        const int chunk = std::min(rem, 8);
        const BlockQ8_1* x_chunk = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* y_chunk = Y + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        if (chunk <= 4) {
            kernel_matmul_sonic_q3_g64_q8_1_small_m<4><<<grid, 128, 0, stream>>>(
                W_lo2, W_hi1, W_sz, x_chunk, y_chunk, chunk, N, K);
        } else {
            kernel_matmul_sonic_q3_g64_q8_1_small_m<8><<<grid, 128, 0, stream>>>(
                W_lo2, W_hi1, W_sz, x_chunk, y_chunk, chunk, N, K);
        }
        m_off += chunk;
    }
}

void matmul_sonic_q3_g64_gate_up_geglu_m1(const void* W_gate_q3,
                                          const void* W_up_q3,
                                          const BlockQ8_1* X_q8,
                                          float* Y_f32,
                                          BlockQ8_1* Y_q8,
                                          int M,
                                          int N,
                                          int K,
                                          cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;

    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* gb = static_cast<const uint8_t*>(W_gate_q3);
    const auto* ub = static_cast<const uint8_t*>(W_up_q3);

    const dim3 grid((N + 31) / 32, M);
    const size_t smem_bytes = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    if (smem_bytes <= 44u * 1024u) {
        kernel_matmul_sonic_q3_g64_gate_up_act_m1<false, true><<<grid, 256, smem_bytes, stream>>>(
            reinterpret_cast<const uint4*>(gb),
            reinterpret_cast<const uint2*>(gb + off_hi1),
            reinterpret_cast<const uint32_t*>(gb + off_sz),
            reinterpret_cast<const uint4*>(ub),
            reinterpret_cast<const uint2*>(ub + off_hi1),
            reinterpret_cast<const uint32_t*>(ub + off_sz),
            X_q8, Y_f32, Y_q8, N, K);
    } else {
        kernel_matmul_sonic_q3_g64_gate_up_act_m1<false, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(gb),
            reinterpret_cast<const uint2*>(gb + off_hi1),
            reinterpret_cast<const uint32_t*>(gb + off_sz),
            reinterpret_cast<const uint4*>(ub),
            reinterpret_cast<const uint2*>(ub + off_hi1),
            reinterpret_cast<const uint32_t*>(ub + off_sz),
            X_q8, Y_f32, Y_q8, N, K);
    }
}

void matmul_sonic_q3_g64_gate_up_swiglu_m1(const void* W_gate_q3,
                                           const void* W_up_q3,
                                           const BlockQ8_1* X_q8,
                                           float* Y_f32,
                                           BlockQ8_1* Y_q8,
                                           int M,
                                           int N,
                                           int K,
                                           cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;

    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* gb = static_cast<const uint8_t*>(W_gate_q3);
    const auto* ub = static_cast<const uint8_t*>(W_up_q3);

    const dim3 grid((N + 31) / 32, M);
    const size_t smem_bytes = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    if (smem_bytes <= 44u * 1024u) {
        kernel_matmul_sonic_q3_g64_gate_up_act_m1<true, true><<<grid, 256, smem_bytes, stream>>>(
            reinterpret_cast<const uint4*>(gb),
            reinterpret_cast<const uint2*>(gb + off_hi1),
            reinterpret_cast<const uint32_t*>(gb + off_sz),
            reinterpret_cast<const uint4*>(ub),
            reinterpret_cast<const uint2*>(ub + off_hi1),
            reinterpret_cast<const uint32_t*>(ub + off_sz),
            X_q8, Y_f32, Y_q8, N, K);
    } else {
        kernel_matmul_sonic_q3_g64_gate_up_act_m1<true, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(gb),
            reinterpret_cast<const uint2*>(gb + off_hi1),
            reinterpret_cast<const uint32_t*>(gb + off_sz),
            reinterpret_cast<const uint4*>(ub),
            reinterpret_cast<const uint2*>(ub + off_hi1),
            reinterpret_cast<const uint32_t*>(ub + off_sz),
            X_q8, Y_f32, Y_q8, N, K);
    }
}

void dequant_sonic_q3_g64_to_f16(const void* W_q3,
                                 void* dst_f16,
                                 int N,
                                 int K,
                                 cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* base = static_cast<const uint8_t*>(W_q3);
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int blocks = static_cast<int>((total_groups + 255u) / 256u);
    kernel_dequant_sonic_q3_g64<__half><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const uint2*>(base + off_hi1),
        reinterpret_cast<const uint32_t*>(base + off_sz),
        static_cast<__half*>(dst_f16), N, K);
}

void dequant_sonic_q3_g64_to_f32(const void* W_q3,
                                 float* dst_f32,
                                 int N,
                                 int K,
                                 cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* base = static_cast<const uint8_t*>(W_q3);
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int blocks = static_cast<int>((total_groups + 255u) / 256u);
    kernel_dequant_sonic_q3_g64<float><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const uint2*>(base + off_hi1),
        reinterpret_cast<const uint32_t*>(base + off_sz),
        dst_f32, N, K);
}

void dequant_sonic_q3_g64_to_int8_rowwise(const void* W_q3,
                                          void* dst_i8,
                                          const float* d_row_scales,
                                          int N,
                                          int K,
                                          cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* base = static_cast<const uint8_t*>(W_q3);
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int blocks = static_cast<int>((total_groups + 255u) / 256u);
    kernel_dequant_sonic_q3_g64_to_int8_rowwise<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const uint2*>(base + off_hi1),
        reinterpret_cast<const uint32_t*>(base + off_sz),
        static_cast<int8_t*>(dst_i8), d_row_scales, N, K);
}

void compute_sonic_q3_g64_scales(const void* W_q3,
                                 float* dst_row_scales,
                                 float* dst_fp8_scale,
                                 int N,
                                 int K,
                                 cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* base = static_cast<const uint8_t*>(W_q3);
    if (dst_fp8_scale) {
        SONIC_CUDA_CHECK(cudaMemsetAsync(dst_fp8_scale, 0, sizeof(float), stream));
    }
    const int blocks = (N + 3) / 4;
    kernel_compute_sonic_q3_g64_scales<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(base + off_sz),
        dst_row_scales, dst_fp8_scale, N, K);
    if (dst_fp8_scale) {
        kernel_finalize_fp8_scale_q3<<<1, 1, 0, stream>>>(dst_fp8_scale);
    }
}

void quantize_f32_to_sonic_q3_g64(const float* src_f32,
                                  void* dst_q3,
                                  int N,
                                  int K,
                                  cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    auto* base = static_cast<uint8_t*>(dst_q3);
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int blocks = static_cast<int>((total_groups + 3u) / 4u);
    kernel_quantize_f32_to_sonic_q3_g64<<<blocks, 128, 0, stream>>>(
        src_f32,
        reinterpret_cast<uint4*>(base),
        reinterpret_cast<uint2*>(base + off_hi1),
        reinterpret_cast<uint32_t*>(base + off_sz),
        N, K);
}

void quantize_f32_to_sonic_q3_g64_cpu(const float* src_f32,
                                      void* dst_q3,
                                      int N,
                                      int K) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    auto* base = static_cast<uint8_t*>(dst_q3);
    std::memset(base, 0, total);

    auto* dst_lo2 = reinterpret_cast<uint32_t*>(base);
    auto* dst_hi1 = reinterpret_cast<uint32_t*>(base + off_hi1);
    auto* dst_sz  = reinterpret_cast<uint16_t*>(base + off_sz);

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    constexpr float kShrink[5] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f};

    for (size_t g = 0; g < total_groups; ++g) {
        const float* gp = src_f32 + g * 64u;
        float mn = gp[0], mx = gp[0];
        for (int i = 1; i < 64; ++i) {
            if (gp[i] < mn) mn = gp[i];
            if (gp[i] > mx) mx = gp[i];
        }

        uint16_t best_sc_h = 0;
        uint16_t best_zr_h = host_f32_to_f16(mn);
        float best_sc = 0.0f;
        float best_zr = host_f16_to_f32(best_zr_h);

        if (mx - mn > 1e-12f) {
            const float mid = 0.5f * (mn + mx);
            const float half_span = 0.5f * (mx - mn);
            float best_mse = 1e30f;
            for (int ci = 0; ci < 5; ++ci) {
                const float lo_c = mid - kShrink[ci] * half_span;
                const float hi_c = mid + kShrink[ci] * half_span;
                const uint16_t sc_u16 = host_f32_to_f16((hi_c - lo_c) / 7.0f);
                const uint16_t zr_u16 = host_f32_to_f16(lo_c);
                const float sc_f = host_f16_to_f32(sc_u16);
                const float zr_f = host_f16_to_f32(zr_u16);
                const float inv_sc = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

                float mse = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    const int q = (inv_sc > 0.0f)
                        ? std::min(7, std::max(0, static_cast<int>(std::lrintf((gp[i] - zr_f) * inv_sc))))
                        : 0;
                    const float err = (sc_f * static_cast<float>(q) + zr_f) - gp[i];
                    mse += err * err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_sc_h = sc_u16;
                    best_zr_h = zr_u16;
                    best_sc = sc_f;
                    best_zr = zr_f;
                }
            }
        }

        const float inv_sc = (best_sc > 1e-12f) ? (1.0f / best_sc) : 0.0f;
        uint32_t lo_arr[4] = {0u, 0u, 0u, 0u};
        uint32_t hi_arr[2] = {0u, 0u};
        for (int w = 0; w < 16; ++w) {
            const uint32_t lo_shift = static_cast<uint32_t>((w & 3) * 2);
            const uint32_t hi_shift = static_cast<uint32_t>(w & 7);
            for (int b = 0; b < 4; ++b) {
                const float v = gp[w * 4 + b];
                const uint32_t qv = static_cast<uint32_t>((inv_sc > 0.0f)
                    ? std::min(7, std::max(0, static_cast<int>(std::lrintf((v - best_zr) * inv_sc))))
                    : 0);
                lo_arr[w >> 2] |= ((qv & 3u) << (b * 8 + lo_shift));
                hi_arr[w >> 3] |= (((qv >> 2) & 1u) << (b * 8 + hi_shift));
            }
        }
        std::memcpy(dst_lo2 + g * 4u, lo_arr, 16);
        std::memcpy(dst_hi1 + g * 2u, hi_arr, 8);
        dst_sz[g * 2u + 0u] = best_sc_h;
        dst_sz[g * 2u + 1u] = best_zr_h;
    }
}

void dequant_sonic_q3_g64_to_f32_cpu(const void* src_q3,
                                     float* dst_f32,
                                     int N,
                                     int K) {
    if (N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    const auto* base = static_cast<const uint8_t*>(src_q3);
    const auto* src_lo2 = reinterpret_cast<const uint32_t*>(base);
    const auto* src_hi1 = reinterpret_cast<const uint32_t*>(base + off_hi1);
    const auto* src_sz  = reinterpret_cast<const uint16_t*>(base + off_sz);

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    for (size_t g = 0; g < total_groups; ++g) {
        const float sc = host_f16_to_f32(src_sz[g * 2u + 0u]);
        const float zr = host_f16_to_f32(src_sz[g * 2u + 1u]);
        float* out = dst_f32 + g * 64u;
        for (int w = 0; w < 16; ++w) {
            const uint32_t lo_w = src_lo2[g * 4u + static_cast<size_t>(w >> 2)];
            const uint32_t hi_w = src_hi1[g * 2u + static_cast<size_t>(w >> 3)];
            const uint32_t lo_shift = static_cast<uint32_t>((w & 3) * 2);
            const uint32_t hi_shift = static_cast<uint32_t>(w & 7);
            for (int b = 0; b < 4; ++b) {
                const uint32_t lo2 = (lo_w >> (b * 8 + lo_shift)) & 3u;
                const uint32_t hi1 = (hi_w >> (b * 8 + hi_shift)) & 1u;
                const uint32_t qv  = lo2 | (hi1 << 2);
                out[w * 4 + b] = sc * static_cast<float>(qv) + zr;
            }
        }
    }
}

void quantize_f32_to_sonic_q4_g32(const float* src_f32,
                                  void* dst_q4,
                                  int N,
                                  int K,
                                  cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    auto* base = static_cast<uint8_t*>(dst_q4);
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    const int blocks = static_cast<int>((total_groups + 3u) / 4u);
    kernel_quantize_f32_to_sonic_q4_g32<<<blocks, 128, 0, stream>>>(
        src_f32,
        reinterpret_cast<uint4*>(base),
        reinterpret_cast<__half*>(base + off_sc),
        N, K);
}

void quantize_f32_to_sonic_q4_g32_cpu(const float* src_f32,
                                      void* dst_q4,
                                      int N,
                                      int K) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    auto* base = static_cast<uint8_t*>(dst_q4);
    std::memset(base, 0, total);
    auto* dst_qs = base;
    auto* dst_sc = reinterpret_cast<uint16_t*>(base + off_sc);

    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    for (size_t g = 0; g < total_groups; ++g) {
        const float* gp = src_f32 + g * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(gp[i]);
            if (a > amax) amax = a;
        }
        const float d = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
        const float inv_d = (d > 0.0f) ? (7.0f / amax) : 0.0f;
        dst_sc[g] = host_f32_to_f16(d);
        uint8_t* qout = dst_qs + g * 16u;
        for (int i = 0; i < 16; ++i) {
            const int q_lo = (d > 0.0f)
                ? (static_cast<int>(std::lrintf(std::min(7.0f, std::max(-7.0f, gp[i] * inv_d)))) + 8)
                : 8;
            const int q_hi = (d > 0.0f)
                ? (static_cast<int>(std::lrintf(std::min(7.0f, std::max(-7.0f, gp[i + 16] * inv_d)))) + 8)
                : 8;
            qout[i] = static_cast<uint8_t>((q_lo & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
        }
    }
}

void dequant_sonic_q4_g32_to_f16(const void* W_q4,
                                 void* dst_f16,
                                 int N,
                                 int K,
                                 cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    const auto* base = static_cast<const uint8_t*>(W_q4);
    const size_t total_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    const int blocks = static_cast<int>((total_groups + 255u) / 256u);
    kernel_dequant_sonic_q4_g32_to_f16<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const __half*>(base + off_sc),
        static_cast<__half*>(dst_f16), N, K);
}

void get_rows_sonic_q4_g32(const void* W_q4,
                           const int32_t* d_ids,
                           float* out,
                           int n_rows,
                           int N,
                           int K,
                           float scale,
                           cudaStream_t stream) {
    if (n_rows <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    const auto* base = static_cast<const uint8_t*>(W_q4);
    const int threads = std::min(256, std::max(32, K >> 5));
    kernel_get_rows_sonic_q4_g32<<<n_rows, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const __half*>(base + off_sc),
        d_ids, out, n_rows, N, K, scale);
}

void matmul_sonic_q4_g32_q8_1(const void* W_q4,
                              const BlockQ8_1* X_q8,
                              float* Y,
                              int M,
                              int N,
                              int K,
                              float softcap,
                              cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    const auto* base = static_cast<const uint8_t*>(W_q4);
    const auto* W_qs = reinterpret_cast<const uint4*>(base);
    const auto* W_sc = reinterpret_cast<const __half*>(base + off_sc);

    const int n_grp = K >> 5;
    int m_off = 0;
    while (m_off < M) {
        const int rem = M - m_off;
        const int chunk = (rem == 1) ? 1 : std::min(rem, 16);
        const BlockQ8_1* x_chunk = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_grp);
        float* y_chunk = Y + static_cast<size_t>(m_off) * static_cast<size_t>(N);

        if (chunk == 1) {
            const size_t smem_bytes = static_cast<size_t>(n_grp) * sizeof(BlockQ8_1);
            if (N >= 1536 && smem_bytes <= 44u * 1024u) {
                const int grid_m1 = (N + 7) / 8;
                kernel_matmul_sonic_q4_g32_q8_1_m1<true><<<grid_m1, 256, smem_bytes, stream>>>(
                    W_qs, W_sc, x_chunk, y_chunk, N, K, softcap);
            } else {
                // For N < 1536, X_q8 (<= 16 KB) fits 100% in hardware L1 cache; zero-barrier vectorized __ldg avoids smem copy latency!
                const int grid_m1 = (N + 3) / 4;
                kernel_matmul_sonic_q4_g32_q8_1<1><<<grid_m1, 128, 0, stream>>>(
                    W_qs, W_sc, x_chunk, y_chunk, 1, N, K, softcap);
            }
        } else if ((K & 63) == 0) {
            if (chunk <= 8) {
                launch_matmul_sonic_q4_g32_tc_chunk<1>(
                    W_qs, W_sc, x_chunk, y_chunk, chunk, N, K, softcap, stream);
            } else {
                launch_matmul_sonic_q4_g32_tc_chunk<2>(
                    W_qs, W_sc, x_chunk, y_chunk, chunk, N, K, softcap, stream);
            }
        } else {
            const int grid = (N + 3) / 4;
            const int sub_chunk = std::min(chunk, 8);
            if (sub_chunk <= 4) {
                kernel_matmul_sonic_q4_g32_q8_1<4><<<grid, 128, 0, stream>>>(
                    W_qs, W_sc, x_chunk, y_chunk, sub_chunk, N, K, softcap);
            } else {
                kernel_matmul_sonic_q4_g32_q8_1<8><<<grid, 128, 0, stream>>>(
                    W_qs, W_sc, x_chunk, y_chunk, sub_chunk, N, K, softcap);
            }
            m_off += sub_chunk;
            continue;
        }
        m_off += chunk;
    }
}

void matmul_sonic_q4_g32_dual_q8_1(const void* W_a,
                                   const void* W_b,
                                   const BlockQ8_1* X_q8,
                                   float* Y_a,
                                   float* Y_b,
                                   int M,
                                   int N,
                                   int K,
                                   cudaStream_t stream) {
    if (!X_q8 || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    const bool has_a = (W_a != nullptr && Y_a != nullptr);
    const bool has_b = (W_b != nullptr && Y_b != nullptr);
    if (!has_a && !has_b) return;
    if (!has_b) {
        matmul_sonic_q4_g32_q8_1(W_a, X_q8, Y_a, M, N, K, 0.0f, stream);
        return;
    }
    if (!has_a) {
        matmul_sonic_q4_g32_q8_1(W_b, X_q8, Y_b, M, N, K, 0.0f, stream);
        return;
    }

    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    const auto* base_a = static_cast<const uint8_t*>(W_a);
    const auto* base_b = static_cast<const uint8_t*>(W_b);
    const auto* W_a_qs = reinterpret_cast<const uint4*>(base_a);
    const auto* W_a_sc = reinterpret_cast<const __half*>(base_a + off_sc);
    const auto* W_b_qs = reinterpret_cast<const uint4*>(base_b);
    const auto* W_b_sc = reinterpret_cast<const __half*>(base_b + off_sc);

    const int n_grp = K >> 5;

    // Single-launch DP4A fast path for M = 1..3 (and arbitrary-M fallback if K is an odd multiple of 32)
    if (M == 1) {
        const size_t smem_bytes = static_cast<size_t>(n_grp) * sizeof(BlockQ8_1);
        if (2 * N >= 1536 && smem_bytes <= 44u * 1024u) {
            const int tiles_per_mat = (N + 7) >> 3;
            kernel_matmul_sonic_q4_g32_dual_m1<true><<<2 * tiles_per_mat, 256, smem_bytes, stream>>>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, N, K);
        } else {
            const int tiles_per_mat = (N + 1) >> 1;
            kernel_matmul_sonic_q4_g32_dual_m1<false><<<2 * tiles_per_mat, 64, 0, stream>>>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, N, K);
        }
        return;
    }

    if (M <= 3) {
        const int tiles_per_mat = (N + 3) >> 2;
        kernel_matmul_sonic_q4_g32_dual_dp4a<3><<<2 * tiles_per_mat, 128, 0, stream>>>(
            W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M, N, K);
        return;
    }

    // Single-launch sm_89 INT8 Tensor Core fast path for M >= 4 (including M = 4, 8, 16, 32, 64 in 1 launch!)
    if ((K & 63) == 0) {
        if (M <= 8) {
            launch_matmul_sonic_q4_g32_dual_tc<1>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, M, N, K, stream);
        } else if (M <= 16) {
            launch_matmul_sonic_q4_g32_dual_tc<2>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, M, N, K, stream);
        } else {
            launch_matmul_sonic_q4_g32_dual_tc<4>(
                W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, M, N, K, stream);
        }
        return;
    }

    // Odd K (K % 32 == 0 && K % 64 != 0) single-launch DP4A fallback
    const int tiles_per_mat = (N + 3) >> 2;
    const int n_m_tiles     = (M + 7) >> 3;
    const dim3 grid(static_cast<unsigned int>(2 * tiles_per_mat), static_cast<unsigned int>(n_m_tiles));
    kernel_matmul_sonic_q4_g32_dual_dp4a<8><<<grid, 128, 0, stream>>>(
        W_a_qs, W_a_sc, W_b_qs, W_b_sc, X_q8, Y_a, Y_b, tiles_per_mat, M, N, K);
}

} // namespace sonic::kernels
