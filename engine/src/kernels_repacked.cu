#include "sonic/kernels.h"
#include "sonic/cuda_utils.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace sonic::kernels {

namespace {

// ============================================================================
// Single-Stream 64B-Aligned Contiguous Super-Tile Layouts (100% BIT-EXACT!)
// ============================================================================

// 16 rows x 256 cols Q4_K super-tile = 2,368 bytes (64-byte aligned, +2.8% over raw GGML Q4_K)
struct alignas(64) SuperTileQ4K {
    uint2    q4[8][32]; // 2,048 B: 8 sub-blocks x 32 lanes (exact mma.sync.m16n8k32 A-operand layout!)
    uint16_t sm[8][16]; //   256 B: 8 sub-blocks x 16 rows: (sc | (m << 8))
    __half2  dd[16];    //    64 B: 16 rows x (d, dmin)
};
static_assert(sizeof(SuperTileQ4K) == 2368, "SuperTileQ4K must be 2368 bytes");

// 16 rows x 256 cols Q6_K super-tile = 3,392 bytes (64-byte aligned, 100% BIT-EXACT scales, -5.4% smaller!)
struct alignas(64) SuperTileQ6K {
    uint2    ql[8][32];    // 2,048 B: low 4 bits in mma.sync.m16n8k16 A-operand layout
    uint32_t qh[8][32];    // 1,024 B: high 2 bits byte-interleaved for 3-op unpack
    int16_t  sc[8][16];    //   256 B: 8 sub32 x 16 rows: (uint8_t)sc_sub0 | ((uint8_t)sc_sub1 << 8)
    __half   d[16];        //    32 B: exact per-row super-block FP16 d
    uint8_t  pad[32];      //    32 B: 64-byte alignment
};
static_assert(sizeof(SuperTileQ6K) == 3392, "SuperTileQ6K must be 3392 bytes");

__device__ __forceinline__ void decode_q4k_sm_exact(const uint8_t* scales, int j,
                                                    uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m  = scales[j + 4] & 63u;
    } else {
        sc = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
        m  = (scales[j + 4] >> 4)    | ((scales[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ __half load_half_raw_unaligned(const uint8_t* p) {
    uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return h;
}

__device__ __forceinline__ float gelu_tanh_repacked(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ float warp_reduce_max_r(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_r(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32_r(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void unpack_sc_pair(int16_t packed, int& sc0, int& sc1) {
    const uint16_t u = static_cast<uint16_t>(packed);
    sc0 = static_cast<int>(static_cast<int8_t>(u & 0xFFu));
    sc1 = static_cast<int>(static_cast<int8_t>(u >> 8));
}

// PTX cp.async helpers for sm_89 shared-memory pipeline
__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

// IEEE-754 atomicMax for non-negative finite floats (monotone as uint32_t!)
__device__ __forceinline__ void atomic_max_abs_f32(float* dst, float val) {
    val = fabsf(val);
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<unsigned int*>(dst), __float_as_uint(val));
    }
}

__global__ void kernel_finalize_fp8_scale(float* d_scale) {
    const float amax = *d_scale;
    *d_scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
}

// ============================================================================
// Load-time Repack Kernels -> SuperTileQ4K / SuperTileQ6K
// ============================================================================
__global__ void kernel_repack_q4_k(
    const uint8_t* __restrict__ src,
    SuperTileQ4K* __restrict__ dst,
    int N, int K,
    float* __restrict__ d_amax_out) {
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int st_idx = blockIdx.x;
    if (st_idx >= n_tiles * n_super) return;

    const int nt = st_idx / n_super;
    const int sb = st_idx % n_super;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    const size_t row_bytes = static_cast<size_t>(n_super) * 144;

    SuperTileQ4K& tile = dst[st_idx];
    const uint8_t* blk_lo = src + static_cast<size_t>(nt * 16 + g)     * row_bytes + static_cast<size_t>(sb) * 144;
    const uint8_t* blk_hi = src + static_cast<size_t>(nt * 16 + g + 8) * row_bytes + static_cast<size_t>(sb) * 144;

    const float2 dd_lo = d_amax_out ? __half22float2(*reinterpret_cast<const __half2*>(blk_lo)) : make_float2(0.0f, 0.0f);
    const float2 dd_hi = d_amax_out ? __half22float2(*reinterpret_cast<const __half2*>(blk_hi)) : make_float2(0.0f, 0.0f);
    float local_amax = 0.0f;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int qs_group = s >> 1;
        const int is_hi_nib = s & 1;
        const uint8_t* qs_lo = blk_lo + 16 + qs_group * 32;
        const uint8_t* qs_hi = blk_hi + 16 + qs_group * 32;
        uint32_t px = 0, py = 0;
        uint8_t sc_lo_s = 0, m_lo_s = 0, sc_hi_s = 0, m_hi_s = 0;
        if (d_amax_out) {
            decode_q4k_sm_exact(blk_lo + 4, s, sc_lo_s, m_lo_s);
            decode_q4k_sm_exact(blk_hi + 4, s, sc_hi_s, m_hi_s);
        }
        const float d1_lo = dd_lo.x * sc_lo_s, dm_lo = dd_lo.y * m_lo_s;
        const float d1_hi = dd_hi.x * sc_hi_s, dm_hi = dd_hi.y * m_hi_s;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t a0 = qs_lo[t * 4 + i], a1 = qs_lo[16 + t * 4 + i];
            const uint8_t b0 = qs_hi[t * 4 + i], b1 = qs_hi[16 + t * 4 + i];
            const uint32_t nl0 = is_hi_nib ? (a0 >> 4) : (a0 & 0x0Fu);
            const uint32_t nh0 = is_hi_nib ? (a1 >> 4) : (a1 & 0x0Fu);
            const uint32_t nl1 = is_hi_nib ? (b0 >> 4) : (b0 & 0x0Fu);
            const uint32_t nh1 = is_hi_nib ? (b1 >> 4) : (b1 & 0x0Fu);
            px |= ((nl0 | (nh0 << 4)) << (i * 8));
            py |= ((nl1 | (nh1 << 4)) << (i * 8));
            if (d_amax_out) {
                local_amax = fmaxf(local_amax, fabsf(d1_lo * nl0 - dm_lo));
                local_amax = fmaxf(local_amax, fabsf(d1_lo * nh0 - dm_lo));
                local_amax = fmaxf(local_amax, fabsf(d1_hi * nl1 - dm_hi));
                local_amax = fmaxf(local_amax, fabsf(d1_hi * nh1 - dm_hi));
            }
        }
        tile.q4[s][lane] = make_uint2(px, py);

        if (lane < 16) {
            const uint8_t* blk = src + static_cast<size_t>(nt * 16 + lane) * row_bytes + static_cast<size_t>(sb) * 144;
            uint8_t sc, m;
            decode_q4k_sm_exact(blk + 4, s, sc, m);
            tile.sm[s][lane] = static_cast<uint16_t>(sc) | (static_cast<uint16_t>(m) << 8);
            if (s == 0) {
                tile.dd[lane] = *reinterpret_cast<const __half2*>(blk);
            }
        }
    }
    if (d_amax_out) {
        const float wm = warp_reduce_max_r(local_amax);
        if (lane == 0) atomic_max_abs_f32(d_amax_out, wm);
    }
}

__device__ __forceinline__ uint8_t extract_q6k_u6(const uint8_t* blk, int k_in_256) {
    const int half_idx = k_in_256 >> 7;
    const int rem      = k_in_256 & 127;
    const int q_quad   = rem >> 5;
    const int l        = rem & 31;
    const uint8_t* ql_h = blk + half_idx * 64;
    const uint8_t* qh_h = blk + 128 + half_idx * 32;
    const uint8_t ql_b  = ql_h[(q_quad & 1) * 32 + l];
    const uint8_t qh_b  = qh_h[l];
    const uint8_t low4  = (q_quad >= 2) ? (ql_b >> 4) : (ql_b & 0x0Fu);
    const uint8_t hi2   = (qh_b >> (q_quad * 2)) & 0x03u;
    return static_cast<uint8_t>(low4 | (hi2 << 4));
}

__global__ void kernel_repack_q6_k(
    const uint8_t* __restrict__ src,
    SuperTileQ6K* __restrict__ dst,
    int N, int K,
    float* __restrict__ d_amax_out) {
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int st_idx = blockIdx.x;
    if (st_idx >= n_tiles * n_super) return;

    const int nt = st_idx / n_super;
    const int sb = st_idx % n_super;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    const size_t row_bytes = static_cast<size_t>(n_super) * 210;
    const int offs[4] = {t * 2, t * 2 + 1, t * 2 + 8, t * 2 + 9};

    SuperTileQ6K& tile = dst[st_idx];
    const uint8_t* blk_lo = src + static_cast<size_t>(nt * 16 + g)     * row_bytes + static_cast<size_t>(sb) * 210;
    const uint8_t* blk_hi = src + static_cast<size_t>(nt * 16 + g + 8) * row_bytes + static_cast<size_t>(sb) * 210;

    const float d_lo = d_amax_out ? __half2float(load_half_raw_unaligned(blk_lo + 208)) : 0.0f;
    const float d_hi = d_amax_out ? __half2float(load_half_raw_unaligned(blk_hi + 208)) : 0.0f;
    float local_amax = 0.0f;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int k_base = s << 5;
        uint32_t ql_x = 0, ql_y = 0, qh_w = 0;
        const float s_lo0 = d_amax_out ? (d_lo * static_cast<float>(static_cast<int8_t>(blk_lo[192 + s * 2]))) : 0.0f;
        const float s_lo1 = d_amax_out ? (d_lo * static_cast<float>(static_cast<int8_t>(blk_lo[192 + s * 2 + 1]))) : 0.0f;
        const float s_hi0 = d_amax_out ? (d_hi * static_cast<float>(static_cast<int8_t>(blk_hi[192 + s * 2]))) : 0.0f;
        const float s_hi1 = d_amax_out ? (d_hi * static_cast<float>(static_cast<int8_t>(blk_hi[192 + s * 2 + 1]))) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t u_r0_s0 = extract_q6k_u6(blk_lo, k_base + offs[i]);
            const uint8_t u_r0_s1 = extract_q6k_u6(blk_lo, k_base + 16 + offs[i]);
            const uint8_t u_r1_s0 = extract_q6k_u6(blk_hi, k_base + offs[i]);
            const uint8_t u_r1_s1 = extract_q6k_u6(blk_hi, k_base + 16 + offs[i]);

            ql_x |= (static_cast<uint32_t>((u_r0_s0 & 0x0Fu) | ((u_r0_s1 & 0x0Fu) << 4)) << (i * 8));
            ql_y |= (static_cast<uint32_t>((u_r1_s0 & 0x0Fu) | ((u_r1_s1 & 0x0Fu) << 4)) << (i * 8));

            const uint32_t hb = ((u_r0_s0 >> 4) & 3u)
                              | (((u_r0_s1 >> 4) & 3u) << 2)
                              | (((u_r1_s0 >> 4) & 3u) << 4)
                              | (((u_r1_s1 >> 4) & 3u) << 6);
            qh_w |= (hb << (i * 8));

            if (d_amax_out) {
                local_amax = fmaxf(local_amax, fabsf(s_lo0 * (static_cast<int>(u_r0_s0) - 32)));
                local_amax = fmaxf(local_amax, fabsf(s_lo1 * (static_cast<int>(u_r0_s1) - 32)));
                local_amax = fmaxf(local_amax, fabsf(s_hi0 * (static_cast<int>(u_r1_s0) - 32)));
                local_amax = fmaxf(local_amax, fabsf(s_hi1 * (static_cast<int>(u_r1_s1) - 32)));
            }
        }
        tile.ql[s][lane] = make_uint2(ql_x, ql_y);
        tile.qh[s][lane] = qh_w;

        if (lane < 16) {
            const uint8_t* blk = src + static_cast<size_t>(nt * 16 + lane) * row_bytes + static_cast<size_t>(sb) * 210;
            const uint8_t sc0 = blk[192 + s * 2];
            const uint8_t sc1 = blk[192 + s * 2 + 1];
            tile.sc[s][lane] = static_cast<int16_t>(static_cast<uint16_t>(sc0) | (static_cast<uint16_t>(sc1) << 8));
            if (s == 0) {
                tile.d[lane] = load_half_raw_unaligned(blk + 208);
            }
        }
    }
    if (d_amax_out) {
        const float wm = warp_reduce_max_r(local_amax);
        if (lane == 0) atomic_max_abs_f32(d_amax_out, wm);
    }
}

__global__ void kernel_get_rows_repacked_q6_k(
    const SuperTileQ6K* __restrict__ tiles,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int n_rows, int K, float scale) {
    const int row_out = blockIdx.x;
    const int sb = blockIdx.y;
    const int n_super = K >> 8;
    if (row_out >= n_rows || sb >= n_super) return;

    const int32_t tok = ids[row_out];
    const int nt = tok >> 4;
    const int r_in_tile = tok & 15;
    const int g = r_in_tile & 7;
    const bool is_hi_row = (r_in_tile >= 8);

    const int s = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int lane = (g << 2) | t;

    const SuperTileQ6K& tile = tiles[static_cast<size_t>(nt) * n_super + sb];
    const uint2 ql = __ldg(&tile.ql[s][lane]);
    const uint32_t qh = __ldg(&tile.qh[s][lane]);
    const float d = __half2float(__ldg(&tile.d[r_in_tile])) * scale;
    int sc0, sc1;
    unpack_sc_pair(__ldg(&tile.sc[s][r_in_tile]), sc0, sc1);
    const float s0 = d * static_cast<float>(sc0);
    const float s1 = d * static_cast<float>(sc1);

    uint32_t a_sub0, a_sub1;
    if (!is_hi_row) {
        a_sub0 = (ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
        a_sub1 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
    } else {
        a_sub0 = (ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u);
        a_sub1 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
    }

    float* dst = out + static_cast<size_t>(row_out) * K + (sb << 8) + (s << 5);
    const int offs[4] = {t * 2, t * 2 + 1, t * 2 + 8, t * 2 + 9};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q0 = static_cast<int>((a_sub0 >> (i * 8)) & 0xFFu) - 32;
        const int q1 = static_cast<int>((a_sub1 >> (i * 8)) & 0xFFu) - 32;
        dst[offs[i]]      = s0 * static_cast<float>(q0);
        dst[16 + offs[i]] = s1 * static_cast<float>(q1);
    }
}

// ============================================================================
// BlockQ8_K Activation Quantization
// ============================================================================
__global__ void kernel_quantize_f32_to_q8_k(
    const float* __restrict__ X,
    BlockQ8_K* __restrict__ out,
    int total_super_blocks) {
    const int sb = blockIdx.x;
    if (sb >= total_super_blocks) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float v = __ldg(X + static_cast<size_t>(sb) * 256 + tid);
    float wm = warp_reduce_max_r(fabsf(v));
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float amax = s_max[0];
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
    const int bsum = warp_reduce_sum_i32_r(q);

    BlockQ8_K& dst = out[sb];
    dst.qs[tid] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst.bsums[wid] = static_cast<int16_t>(bsum);
        if (wid == 0) dst.d = d;
    }
}

__global__ void kernel_quantize_f16_to_q8_k(
    const __half* __restrict__ X,
    BlockQ8_K* __restrict__ out,
    int total_super_blocks) {
    const int sb = blockIdx.x;
    if (sb >= total_super_blocks) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float v = __half2float(__ldg(X + static_cast<size_t>(sb) * 256 + tid));
    float wm = warp_reduce_max_r(fabsf(v));
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float amax = s_max[0];
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
    const int bsum = warp_reduce_sum_i32_r(q);

    BlockQ8_K& dst = out[sb];
    dst.qs[tid] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst.bsums[wid] = static_cast<int16_t>(bsum);
        if (wid == 0) dst.d = d;
    }
}

__global__ void kernel_rms_norm_to_q8_k(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    BlockQ8_K* __restrict__ out,
    int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const float* xr = x + static_cast<size_t>(row) * K;
    const int n_super = K >> 8;
    BlockQ8_K* qrow = out + static_cast<size_t>(row) * n_super;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float ss = 0.0f;
    const int K4 = K >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = tid; i < K4; i += 256) {
        const float4 v = __ldg(xr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum_r(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = warp_reduce_sum_r(t);
        if (lane == 0) smem[0] = rsqrtf(t / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int sb = 0; sb < n_super; ++sb) {
        const int idx = (sb << 8) + tid;
        const float val = __ldg(xr + idx) * inv_rms * (weight ? __ldg(weight + idx) : 1.0f);
        float wm = warp_reduce_max_r(fabsf(val));
        if (lane == 0) smem[wid] = wm;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) smem[0] = m;
        }
        __syncthreads();
        const float amax = smem[0];
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const int bsum = warp_reduce_sum_i32_r(q);

        BlockQ8_K& dst = qrow[sb];
        dst.qs[tid] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst.bsums[wid] = static_cast<int16_t>(bsum);
            if (wid == 0) dst.d = d;
        }
    }
}

// ============================================================================
// Wave-Saturating Split-K RepackedQ4K M=1 GEMV (1 block = 16 rows, 4 warps split K!)
// 4x more threadblocks across all 24 SMs -> eliminates ALL wave quantization!
// ============================================================================
__global__ void kernel_gemv_repacked_q4_k_m1_splitk(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int nt = blockIdx.x; // 1 block = 16 output rows!
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int wid = threadIdx.x >> 5;  // 0..3 (splits K super-blocks!)
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        float sub_lo = 0.0f, sub_hi = 0.0f;
        float min_lo = 0.0f, min_hi = 0.0f;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);

            const BlockQ8_1& bx = X[(sb << 3) + s];
            const int x_lo = __ldg(reinterpret_cast<const int*>(bx.qs) + t);
            const int x_hi = __ldg(reinterpret_cast<const int*>(bx.qs) + 4 + t);
            const float xd = __ldg(&bx.d);

            const int dot_lo = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));

            sub_lo = fmaf(xd, __int2float_rn(static_cast<int>(sm_lo & 0xFFu) * dot_lo), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(static_cast<int>(sm_hi & 0xFFu) * dot_hi), sub_hi);
            if (t == 0) {
                const float xs = __ldg(&bx.s);
                min_lo = fmaf(static_cast<float>(sm_lo >> 8), xs, min_lo);
                min_hi = fmaf(static_cast<float>(sm_hi >> 8), xs, min_hi);
            }
        }
        acc_lo = fmaf(dd_lo.x, sub_lo, fmaf(-dd_lo.y, min_lo, acc_lo));
        acc_hi = fmaf(dd_hi.x, sub_hi, fmaf(-dd_hi.y, min_hi, acc_hi));
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    __shared__ float s_red[4][16];
    if (t == 0) {
        s_red[wid][g]     = acc_lo;
        s_red[wid][g + 8] = acc_hi;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        Y[nt * 16 + r] = s_red[0][r] + s_red[1][r] + s_red[2][r] + s_red[3][r];
    }
}

// Fast small-K (n_super < 4, e.g. ple_proj K=256) 4-tiles/block kernel
__global__ void kernel_gemv_repacked_q4_k_m1_smallk(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x * 4 + wid;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const BlockQ8_1& bx = X[(sb << 3) + s];
            const int x_lo = __ldg(reinterpret_cast<const int*>(bx.qs) + t);
            const int x_hi = __ldg(reinterpret_cast<const int*>(bx.qs) + 4 + t);
            const float xd = __ldg(&bx.d);
            const int dot_lo = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            sub_lo = fmaf(xd, __int2float_rn(static_cast<int>(sm_lo & 0xFFu) * dot_lo), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(static_cast<int>(sm_hi & 0xFFu) * dot_hi), sub_hi);
            if (t == 0) {
                const float xs = __ldg(&bx.s);
                min_lo = fmaf(static_cast<float>(sm_lo >> 8), xs, min_lo);
                min_hi = fmaf(static_cast<float>(sm_hi >> 8), xs, min_hi);
            }
        }
        acc_lo = fmaf(dd_lo.x, sub_lo, fmaf(-dd_lo.y, min_lo, acc_lo));
        acc_hi = fmaf(dd_hi.x, sub_hi, fmaf(-dd_hi.y, min_hi, acc_hi));
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
    if (t == 0) {
        Y[nt * 16 + g]     = acc_lo;
        Y[nt * 16 + g + 8] = acc_hi;
    }
}

// ============================================================================
// Wave-Saturating RepackedQ4K Fused Gate+Up+GeGLU -> Direct BlockQ8_1 (M=1)!
// 1 block = 32 rows (2 tiles) with 4 warps (128 threads), contiguous stride-1 K stream:
//   Warp 0 = Gate tile0, Warp 1 = Up tile0, Warp 2 = Gate tile1, Warp 3 = Up tile1
// 320 blocks on 24 SMs (13.3 blocks/SM), max occupancy, direct Q8_1 output!
// ============================================================================
__global__ void kernel_repacked_q4_k_gate_up_geglu_m1_splitk(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int N, int K) {
    const int blk32 = blockIdx.x; // 0 .. N/32 - 1 (320 blocks for N=10240!)
    const int wid = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const int sub_tile = wid >> 1; // 0 or 1 (which 16-row half)
    const int is_up    = wid & 1;  // 0 = Gate, 1 = Up
    const int nt       = blk32 * 2 + sub_tile;
    const int n_tiles  = N >> 4;
    if (nt >= n_tiles) return;

    const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const BlockQ8_1& bx = X[(sb << 3) + s];
            const int x_lo = __ldg(reinterpret_cast<const int*>(bx.qs) + t);
            const int x_hi = __ldg(reinterpret_cast<const int*>(bx.qs) + 4 + t);
            const float xd = __ldg(&bx.d);

            const int dot_lo = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));

            sub_lo = fmaf(xd, __int2float_rn(static_cast<int>(sm_lo & 0xFFu) * dot_lo), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(static_cast<int>(sm_hi & 0xFFu) * dot_hi), sub_hi);
            if (t == 0) {
                const float xs = __ldg(&bx.s);
                min_lo = fmaf(static_cast<float>(sm_lo >> 8), xs, min_lo);
                min_hi = fmaf(static_cast<float>(sm_hi >> 8), xs, min_hi);
            }
        }
        acc_lo = fmaf(dd_lo.x, sub_lo, fmaf(-dd_lo.y, min_lo, acc_lo));
        acc_hi = fmaf(dd_hi.x, sub_hi, fmaf(-dd_hi.y, min_hi, acc_hi));
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    // s_part[is_up][32] -> 256 bytes smem!
    __shared__ float s_part[2][32];
    if (t == 0) {
        s_part[is_up][sub_tile * 16 + g]     = acc_lo;
        s_part[is_up][sub_tile * 16 + g + 8] = acc_hi;
    }
    __syncthreads();

    // Warp 0 evaluates GeGLU for all 32 rows and directly emits BlockQ8_1!
    if (wid == 0) {
        const float vg = s_part[0][lane];
        const float vu = s_part[1][lane];
        const float val = gelu_tanh_repacked(vg) * vu;
        if (Y_f32) Y_f32[blk32 * 32 + lane] = val;
        if (Y_q8) {
            const float amax = warp_reduce_max_r(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_reduce_sum_i32_r(q);
            BlockQ8_1& dst = Y_q8[blk32];
            dst.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                dst.d = d;
                dst.s = d * static_cast<float>(sumi);
            }
        }
    }
}

// ============================================================================
// Wave-Saturating Split-K RepackedQ4K Small-M INT8 TC GEMM (M = 2..16!)
// 1 block = 1 tile (16 rows), 4 warps split K -> 4x more blocks across all 24 SMs!
// ============================================================================
template <int BN_TILES>
__global__ void kernel_gemm_repacked_q4_k_tc_small_m_splitk(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;

    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = (sb << 3) + s;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;

            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu);
            const float m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu);
            const float m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0 = 0, b1 = 0;
                if (tok_b < M) {
                    const BlockQ8_1& bx = X[static_cast<size_t>(tok_b) * k_sub + ks];
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + t);
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + t);
                }

                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));

                const int tok0 = j * 8 + t * 2;
                const int tok1 = tok0 + 1;
                const float xd0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].d) : 0.0f;
                const float xs0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].s) : 0.0f;
                const float xd1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].d) : 0.0f;
                const float xs1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].s) : 0.0f;

                acc[j][0] = fmaf(d1_lo * xd0, __int2float_rn(c0), fmaf(-m1_lo, xs0, acc[j][0]));
                acc[j][1] = fmaf(d1_lo * xd1, __int2float_rn(c1), fmaf(-m1_lo, xs1, acc[j][1]));
                acc[j][2] = fmaf(d1_hi * xd0, __int2float_rn(c2), fmaf(-m1_hi, xs0, acc[j][2]));
                acc[j][3] = fmaf(d1_hi * xd1, __int2float_rn(c3), fmaf(-m1_hi, xs1, acc[j][3]));
            }
        }
    }

    // Reduce 4 split-K warps in shared memory: [4 warps][BN_TILES * 8 tokens][16 rows]
    __shared__ float s_red[4][BN_TILES * 8][16];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int t0 = j * 8 + t * 2;
        s_red[wid][t0][g]         = acc[j][0];
        s_red[wid][t0 + 1][g]     = acc[j][1];
        s_red[wid][t0][g + 8]     = acc[j][2];
        s_red[wid][t0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();

    // 128 threads cooperatively reduce and write all M * 16 outputs!
    const int total_out = M * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        const int tok = idx >> 4;
        const int r   = idx & 15;
        Y[static_cast<size_t>(tok) * N + nt * 16 + r] =
            s_red[0][tok][r] + s_red[1][tok][r] + s_red[2][tok][r] + s_red[3][tok][r];
    }
}

// Fast small-K (n_super < 4) 4-tiles/block small-M TC kernel
template <int BN_TILES>
__global__ void kernel_gemm_repacked_q4_k_tc_small_m_smallk(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x * 4 + wid;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;
    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = (sb << 3) + s;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]), sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu), m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu), m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0 = 0, b1 = 0;
                if (tok_b < M) {
                    const BlockQ8_1& bx = X[static_cast<size_t>(tok_b) * k_sub + ks];
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + t);
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + t);
                }
                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
                const float xd0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].d) : 0.0f;
                const float xs0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].s) : 0.0f;
                const float xd1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].d) : 0.0f;
                const float xs1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].s) : 0.0f;
                acc[j][0] = fmaf(d1_lo * xd0, __int2float_rn(c0), fmaf(-m1_lo, xs0, acc[j][0]));
                acc[j][1] = fmaf(d1_lo * xd1, __int2float_rn(c1), fmaf(-m1_lo, xs1, acc[j][1]));
                acc[j][2] = fmaf(d1_hi * xd0, __int2float_rn(c2), fmaf(-m1_hi, xs0, acc[j][2]));
                acc[j][3] = fmaf(d1_hi * xd1, __int2float_rn(c3), fmaf(-m1_hi, xs1, acc[j][3]));
            }
        }
    }
    const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
        if (tok0 < M) { Y[static_cast<size_t>(tok0) * N + row_lo] = acc[j][0]; Y[static_cast<size_t>(tok0) * N + row_hi] = acc[j][2]; }
        if (tok1 < M) { Y[static_cast<size_t>(tok1) * N + row_lo] = acc[j][1]; Y[static_cast<size_t>(tok1) * N + row_hi] = acc[j][3]; }
    }
}

// Wave-Saturating Split-K Fused Gate+Up+GeGLU Small-M TC (1 block = 16 rows, 2 warps Gate + 2 warps Up!)
template <int BN_TILES, bool Y_IS_F16 = false>
__global__ void kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int wid = threadIdx.x >> 5; // 0,1 = Gate (split K/2), 2,3 = Up (split K/2)!
    const int lane = threadIdx.x & 31;
    const int is_up = wid >> 1;
    const int k_part = wid & 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;

    const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;
    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = k_part; sb < n_super; sb += 2) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = (sb << 3) + s;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]), sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu), m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu), m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0 = 0, b1 = 0;
                if (tok_b < M) {
                    const BlockQ8_1& bx = X[static_cast<size_t>(tok_b) * k_sub + ks];
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + t);
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + t);
                }
                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
                const float xd0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].d) : 0.0f;
                const float xs0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].s) : 0.0f;
                const float xd1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].d) : 0.0f;
                const float xs1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].s) : 0.0f;
                acc[j][0] = fmaf(d1_lo * xd0, __int2float_rn(c0), fmaf(-m1_lo, xs0, acc[j][0]));
                acc[j][1] = fmaf(d1_lo * xd1, __int2float_rn(c1), fmaf(-m1_lo, xs1, acc[j][1]));
                acc[j][2] = fmaf(d1_hi * xd0, __int2float_rn(c2), fmaf(-m1_hi, xs0, acc[j][2]));
                acc[j][3] = fmaf(d1_hi * xd1, __int2float_rn(c3), fmaf(-m1_hi, xs1, acc[j][3]));
            }
        }
    }

    __shared__ float s_part[2][2][BN_TILES * 8][16];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int t0 = j * 8 + t * 2;
        s_part[is_up][k_part][t0][g]         = acc[j][0];
        s_part[is_up][k_part][t0 + 1][g]     = acc[j][1];
        s_part[is_up][k_part][t0][g + 8]     = acc[j][2];
        s_part[is_up][k_part][t0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();

    const int total_out = M * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        const int tok = idx >> 4;
        const int r   = idx & 15;
        const float vg = s_part[0][0][tok][r] + s_part[0][1][tok][r];
        const float vu = s_part[1][0][tok][r] + s_part[1][1][tok][r];
        const float v  = gelu_tanh_repacked(vg) * vu;
        if constexpr (Y_IS_F16) {
            static_cast<__half*>(Y_out)[static_cast<size_t>(tok) * N + nt * 16 + r] = __float2half(v);
        } else {
            static_cast<float*>(Y_out)[static_cast<size_t>(tok) * N + nt * 16 + r] = v;
        }
    }
}

// ============================================================================
// Fused M=2..32 Gate+Up+GeGLU -> Direct BlockQ8_1 (Eliminates F32 round-trip + quantize launch!)
// 1 block = 32 output rows (4 warps: Gate/Up x tile0/tile1, stride-1 K stream!)
// ============================================================================
template <int BN_TILES>
__global__ void kernel_repacked_q4_k_gate_up_geglu_to_q8_1_tc_small_m(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    BlockQ8_1* __restrict__ Y_q8,
    int M, int N, int K) {
    const int blk32 = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sub_tile = wid >> 1; // 0 or 1
    const int is_up    = wid & 1;  // 0 = Gate, 1 = Up
    const int nt = blk32 * 2 + sub_tile;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int n_super = K >> 8;
    const int k_sub = K >> 5;
    const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = (sb << 3) + s;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]), sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu), m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu), m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0 = 0, b1 = 0;
                if (tok_b < M) {
                    const BlockQ8_1& bx = X[static_cast<size_t>(tok_b) * k_sub + ks];
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + t);
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + t);
                }
                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
                const float xd0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].d) : 0.0f;
                const float xs0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].s) : 0.0f;
                const float xd1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].d) : 0.0f;
                const float xs1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].s) : 0.0f;
                acc[j][0] = fmaf(d1_lo * xd0, __int2float_rn(c0), fmaf(-m1_lo, xs0, acc[j][0]));
                acc[j][1] = fmaf(d1_lo * xd1, __int2float_rn(c1), fmaf(-m1_lo, xs1, acc[j][1]));
                acc[j][2] = fmaf(d1_hi * xd0, __int2float_rn(c2), fmaf(-m1_hi, xs0, acc[j][2]));
                acc[j][3] = fmaf(d1_hi * xd1, __int2float_rn(c3), fmaf(-m1_hi, xs1, acc[j][3]));
            }
        }
    }

    __shared__ float s_val[2][BN_TILES * 8][32];
    const int r_off = sub_tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int t0 = j * 8 + t * 2;
        s_val[is_up][t0][r_off + g]         = acc[j][0];
        s_val[is_up][t0 + 1][r_off + g]     = acc[j][1];
        s_val[is_up][t0][r_off + g + 8]     = acc[j][2];
        s_val[is_up][t0 + 1][r_off + g + 8] = acc[j][3];
    }
    __syncthreads();

    const int n_grp = N >> 5;
    for (int tok = wid; tok < M; tok += 4) {
        const float vg = s_val[0][tok][lane];
        const float vu = s_val[1][tok][lane];
        const float val = gelu_tanh_repacked(vg) * vu;
        const float amax = warp_reduce_max_r(fabsf(val));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_reduce_sum_i32_r(q);
        BlockQ8_1& dst = Y_q8[static_cast<size_t>(tok) * n_grp + blk32];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst.d = d;
            dst.s = d * static_cast<float>(sumi);
        }
    }
}

// ============================================================================
// Single-Launch Fused Q+K(+V) Small-M TC Kernel (M = 2..32)!
// Eliminates tiny N=512 K/V wave tails + cuts 72 launches -> 24 launches!
// ============================================================================
template <int BN_TILES>
__global__ void kernel_gemm_repacked_q4_k_qkv_tc_small_m(
    const SuperTileQ4K* __restrict__ wq, int nt_q, float* __restrict__ yq,
    const SuperTileQ4K* __restrict__ wk, int nt_k, float* __restrict__ yk,
    const SuperTileQ4K* __restrict__ wv, int nt_v, float* __restrict__ yv,
    const BlockQ8_1* __restrict__ X,
    int M, int K) {
    const int b = blockIdx.x;
    const SuperTileQ4K* tiles = nullptr;
    float* Y = nullptr;
    int nt = 0;
    int N = 0;
    if (b < nt_q) {
        tiles = wq; Y = yq; nt = b; N = nt_q << 4;
    } else if (b < nt_q + nt_k) {
        tiles = wk; Y = yk; nt = b - nt_q; N = nt_k << 4;
    } else {
        tiles = wv; Y = yv; nt = b - nt_q - nt_k; N = nt_v << 4;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;
    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = (sb << 3) + s;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]), sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu), m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu), m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0 = 0, b1 = 0;
                if (tok_b < M) {
                    const BlockQ8_1& bx = X[static_cast<size_t>(tok_b) * k_sub + ks];
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + t);
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + t);
                }
                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
                const float xd0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].d) : 0.0f;
                const float xs0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].s) : 0.0f;
                const float xd1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].d) : 0.0f;
                const float xs1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].s) : 0.0f;
                acc[j][0] = fmaf(d1_lo * xd0, __int2float_rn(c0), fmaf(-m1_lo, xs0, acc[j][0]));
                acc[j][1] = fmaf(d1_lo * xd1, __int2float_rn(c1), fmaf(-m1_lo, xs1, acc[j][1]));
                acc[j][2] = fmaf(d1_hi * xd0, __int2float_rn(c2), fmaf(-m1_hi, xs0, acc[j][2]));
                acc[j][3] = fmaf(d1_hi * xd1, __int2float_rn(c3), fmaf(-m1_hi, xs1, acc[j][3]));
            }
        }
    }

    __shared__ float s_red[4][BN_TILES * 8][16];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int t0 = j * 8 + t * 2;
        s_red[wid][t0][g]         = acc[j][0];
        s_red[wid][t0 + 1][g]     = acc[j][1];
        s_red[wid][t0][g + 8]     = acc[j][2];
        s_red[wid][t0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();

    const int total_out = M * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        const int tok = idx >> 4;
        const int r   = idx & 15;
        Y[static_cast<size_t>(tok) * N + nt * 16 + r] =
            s_red[0][tok][r] + s_red[1][tok][r] + s_red[2][tok][r] + s_red[3][tok][r];
    }
}

// ============================================================================
// Fused 4-in-1 PLE Block Small-M TC Kernel (M = 2..32):
// ple_inp_gate(Q4_K) + gelu_tanh + mul(ple_il) -> direct BlockQ8_1 OR direct F16!
// Grid = (N/32, ceil(M/8)), 4 warps (2-way split-K x 2 tiles of 16 rows) -> 16..32 blocks!
// ============================================================================
template <bool OUT_F16>
__global__ void kernel_ple_gate_gelu_mul_small_m(
    const SuperTileQ4K* __restrict__ w_tiles,
    const BlockQ8_1* __restrict__ X,
    const float* __restrict__ ple_il,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    const int blk32 = blockIdx.x;
    const int tok_base = blockIdx.y * 8;
    if (tok_base >= M) return;
    const int local_m = (M - tok_base < 8) ? (M - tok_base) : 8;

    const int wid = threadIdx.x >> 5; // 0,1 = tile0 (split K/2), 2,3 = tile1 (split K/2)
    const int lane = threadIdx.x & 31;
    const int sub_tile = wid >> 1;
    const int k_part = wid & 1;
    const int nt = blk32 * 2 + sub_tile;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;
    const SuperTileQ4K* tp = w_tiles + static_cast<size_t>(nt) * n_super;

    float a0_acc = 0.0f, a1_acc = 0.0f, a2_acc = 0.0f, a3_acc = 0.0f;

    for (int sb = k_part; sb < n_super; sb += 2) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = (sb << 3) + s;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]), sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu), m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu), m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            const int tok_b = tok_base + g;
            uint32_t b0 = 0, b1 = 0;
            if (tok_b < M) {
                const BlockQ8_1& bx = X[static_cast<size_t>(tok_b) * k_sub + ks];
                b0 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + t);
                b1 = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + 4 + t);
            }
            int c0, c1, c2, c3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "r"(0), "r"(0), "r"(0), "r"(0));
            const int tok0 = tok_base + t * 2, tok1 = tok0 + 1;
            const float xd0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].d) : 0.0f;
            const float xs0 = (tok0 < M) ? __ldg(&X[static_cast<size_t>(tok0) * k_sub + ks].s) : 0.0f;
            const float xd1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].d) : 0.0f;
            const float xs1 = (tok1 < M) ? __ldg(&X[static_cast<size_t>(tok1) * k_sub + ks].s) : 0.0f;
            a0_acc = fmaf(d1_lo * xd0, __int2float_rn(c0), fmaf(-m1_lo, xs0, a0_acc));
            a1_acc = fmaf(d1_lo * xd1, __int2float_rn(c1), fmaf(-m1_lo, xs1, a1_acc));
            a2_acc = fmaf(d1_hi * xd0, __int2float_rn(c2), fmaf(-m1_hi, xs0, a2_acc));
            a3_acc = fmaf(d1_hi * xd1, __int2float_rn(c3), fmaf(-m1_hi, xs1, a3_acc));
        }
    }

    __shared__ float s_part[2][8][32];
    const int r_off = sub_tile * 16;
    const int lt0 = t * 2;
    s_part[k_part][lt0][r_off + g]         = a0_acc;
    s_part[k_part][lt0 + 1][r_off + g]     = a1_acc;
    s_part[k_part][lt0][r_off + g + 8]     = a2_acc;
    s_part[k_part][lt0 + 1][r_off + g + 8] = a3_acc;
    __syncthreads();

    const int row = blk32 * 32 + lane;
    const int n_grp = N >> 5;
    for (int lt = wid; lt < local_m; lt += 4) {
        const int tok = tok_base + lt;
        const float vg = s_part[0][lt][lane] + s_part[1][lt][lane];
        const float val = gelu_tanh_repacked(vg) * __ldg(ple_il + static_cast<size_t>(tok) * N + row);
        if constexpr (OUT_F16) {
            static_cast<__half*>(Y_out)[static_cast<size_t>(tok) * N + row] = __float2half(val);
        } else {
            const float amax = warp_reduce_max_r(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_reduce_sum_i32_r(q);
            BlockQ8_1& dst = static_cast<BlockQ8_1*>(Y_out)[static_cast<size_t>(tok) * n_grp + blk32];
            dst.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                dst.d = d;
                dst.s = d * static_cast<float>(sumi);
            }
        }
    }
}

__global__ void kernel_cast_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void kernel_cast_bf16_to_f16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

// ============================================================================
// High-Occupancy cp.async RepackedQ4K x BlockQ8_K INT8 TC Prefill GEMM!
// Stages X in 16 KB shared memory via 16B cp.async (zero bank conflicts, high occupancy)
// while streaming SuperTileQ4K through L1/L2 cache with zero shared-memory race!
// ============================================================================
template <bool Y_IS_F16>
__global__ void kernel_gemm_repacked_q4_k_q8k_prefill(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_K* __restrict__ X,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    constexpr int BM_TILES = 8; // 128 output rows
    constexpr int BN = 64;      // 64 tokens

    const int tile_m0 = blockIdx.x * BM_TILES;
    const int tok_b0  = blockIdx.y * BN;
    const int n_tiles = N >> 4;
    if (tile_m0 >= n_tiles || tok_b0 >= M) return;

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 1;    // 0..3
    const int wn   = wid & 1;     // 0..1
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_super = K >> 8;

    // 18 KB shared memory -> allows 4+ blocks/SM on sm_89!
    __shared__ uint32_t s_xlo[8][BN][4];
    __shared__ uint32_t s_xhi[8][BN][4];
    __shared__ int16_t  s_xbsum[8][BN];
    __shared__ float    s_xd[BN];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }
    }

    const int nt_base = tile_m0 + wm * 2;
    const int tok_w0 = wn * 32;

    for (int sb = 0; sb < n_super; ++sb) {
        // Cooperative cp.async 16B load of all 64 tokens x 256 int8 values (2 passes of 256 threads)
        {
            const int tok_l = tid >> 2;   // 0..63
            const int sub2  = tid & 3;    // 0..3 -> sub-blocks 2*sub2 and 2*sub2+1
            const int tok_g = tok_b0 + tok_l;
            if (tok_g < M) {
                const BlockQ8_K& bx = X[static_cast<size_t>(tok_g) * n_super + sb];
                const int s0 = sub2 * 2;
                const uint8_t* xp0 = reinterpret_cast<const uint8_t*>(bx.qs) + s0 * 32;
                cp_async_ca_16(&s_xlo[s0][tok_l][0], xp0);
                cp_async_ca_16(&s_xhi[s0][tok_l][0], xp0 + 16);
                cp_async_ca_16(&s_xlo[s0 + 1][tok_l][0], xp0 + 32);
                cp_async_ca_16(&s_xhi[s0 + 1][tok_l][0], xp0 + 48);
                s_xbsum[s0][tok_l]     = __ldg(&bx.bsums[s0]);
                s_xbsum[s0 + 1][tok_l] = __ldg(&bx.bsums[s0 + 1]);
                if (sub2 == 0) s_xd[tok_l] = __ldg(&bx.d);
            } else {
                const int s0 = sub2 * 2;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    s_xlo[s0][tok_l][u] = 0; s_xhi[s0][tok_l][u] = 0;
                    s_xlo[s0 + 1][tok_l][u] = 0; s_xhi[s0 + 1][tok_l][u] = 0;
                }
                s_xbsum[s0][tok_l] = 0;
                s_xbsum[s0 + 1][tok_l] = 0;
                if (sub2 == 0) s_xd[tok_l] = 0.0f;
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        int isum[2][4][4];
        int m_lo_sb[2][8], m_hi_sb[2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                isum[mi][ni][0] = 0; isum[mi][ni][1] = 0;
                isum[mi][ni][2] = 0; isum[mi][ni][3] = 0;
            }
        }

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int tb = tok_w0 + ni * 8 + g;
                b0[ni] = s_xlo[s][tb][t];
                b1[ni] = s_xhi[s][tb][t];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int nt = nt_base + mi;
                if (nt >= n_tiles) continue;
                const SuperTileQ4K& tile = tiles[static_cast<size_t>(nt) * n_super + sb];
                const uint2 q = __ldg(&tile.q4[s][lane]);
                const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
                const uint16_t sml = __ldg(&tile.sm[s][g]);
                const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
                const int sc_lo = static_cast<int>(sml & 0xFFu);
                const int sc_hi = static_cast<int>(smh & 0xFFu);
                m_lo_sb[mi][s] = static_cast<int>(sml >> 8);
                m_hi_sb[mi][s] = static_cast<int>(smh >> 8);

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0[ni]), "r"(b1[ni]),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    isum[mi][ni][0] += sc_lo * c0;
                    isum[mi][ni][1] += sc_lo * c1;
                    isum[mi][ni][2] += sc_hi * c2;
                    isum[mi][ni][3] += sc_hi * c3;
                }
            }
        }

        // Epilogue for this K=256 super-block (m_lo_sb & m_hi_sb already in registers!)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int tb0 = tok_w0 + ni * 8 + t * 2;
            const int tb1 = tb0 + 1;
            int bs0[8], bs1[8];
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                bs0[s] = static_cast<int>(s_xbsum[s][tb0]);
                bs1[s] = static_cast<int>(s_xbsum[s][tb1]);
            }
            const float dx0 = s_xd[tb0];
            const float dx1 = s_xd[tb1];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int nt = nt_base + mi;
                if (nt >= n_tiles) continue;
                const SuperTileQ4K& tile = tiles[static_cast<size_t>(nt) * n_super + sb];
                const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
                const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
                int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    m0 += m_lo_sb[mi][s] * bs0[s];
                    m1 += m_lo_sb[mi][s] * bs1[s];
                    m2 += m_hi_sb[mi][s] * bs0[s];
                    m3 += m_hi_sb[mi][s] * bs1[s];
                }
                acc[mi][ni][0] = fmaf(dx0, fmaf(dd_lo.x, __int2float_rn(isum[mi][ni][0]), -dd_lo.y * __int2float_rn(m0)), acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(dx1, fmaf(dd_lo.x, __int2float_rn(isum[mi][ni][1]), -dd_lo.y * __int2float_rn(m1)), acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(dx0, fmaf(dd_hi.x, __int2float_rn(isum[mi][ni][2]), -dd_hi.y * __int2float_rn(m2)), acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(dx1, fmaf(dd_hi.x, __int2float_rn(isum[mi][ni][3]), -dd_hi.y * __int2float_rn(m3)), acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int nt = nt_base + mi;
        if (nt >= n_tiles) continue;
        const int row_lo = nt * 16 + g;
        const int row_hi = row_lo + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int tok0 = tok_b0 + tok_w0 + ni * 8 + t * 2;
            const int tok1 = tok0 + 1;
            if constexpr (Y_IS_F16) {
                __half* Yh = static_cast<__half*>(Y_out);
                if (tok0 < M) {
                    Yh[static_cast<size_t>(tok0) * N + row_lo] = __float2half(acc[mi][ni][0]);
                    Yh[static_cast<size_t>(tok0) * N + row_hi] = __float2half(acc[mi][ni][2]);
                }
                if (tok1 < M) {
                    Yh[static_cast<size_t>(tok1) * N + row_lo] = __float2half(acc[mi][ni][1]);
                    Yh[static_cast<size_t>(tok1) * N + row_hi] = __float2half(acc[mi][ni][3]);
                }
            } else {
                float* Yf = static_cast<float*>(Y_out);
                if (tok0 < M) {
                    Yf[static_cast<size_t>(tok0) * N + row_lo] = acc[mi][ni][0];
                    Yf[static_cast<size_t>(tok0) * N + row_hi] = acc[mi][ni][2];
                }
                if (tok1 < M) {
                    Yf[static_cast<size_t>(tok1) * N + row_lo] = acc[mi][ni][1];
                    Yf[static_cast<size_t>(tok1) * N + row_hi] = acc[mi][ni][3];
                }
            }
        }
    }
}

// ============================================================================
// Single-Stream Exact-Scale RepackedQ6K Kernels (Split-K M=1 + Wide LM Head + Split-K M=2..16!)
// ============================================================================
__global__ void kernel_gemv_repacked_q6_k_m1_splitk(
    const SuperTileQ6K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K,
    float softcap) {
    const int nt = blockIdx.x; // 1 block = 16 rows, 4 warps split K!
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo = __half2float(__ldg(&tile.d[g]));
        const float d_hi = __half2float(__ldg(&tile.d[g + 8]));
        float sub_lo = 0.0f, sub_hi = 0.0f;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

            const BlockQ8_1& bx = X[(sb << 3) + s];
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
            const int x_sub0 = static_cast<int>(__ldg(x16 + t)) | (static_cast<int>(__ldg(x16 + 4 + t)) << 16);
            const int x_sub1 = static_cast<int>(__ldg(x16 + 8 + t)) | (static_cast<int>(__ldg(x16 + 12 + t)) << 16);
            const int xsum0 = __dp4a(0x01010101, x_sub0, 0);
            const int xsum1 = __dp4a(0x01010101, x_sub1, 0);
            const float xd = __ldg(&bx.d);

            const int a0 = static_cast<int>((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
            const int a2 = static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
            const int a1 = static_cast<int>((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u));
            const int a3 = static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));

            const int dot_r0_s0 = __dp4a(a0, x_sub0, 0) - 32 * xsum0;
            const int dot_r0_s1 = __dp4a(a2, x_sub1, 0) - 32 * xsum1;
            const int dot_r1_s0 = __dp4a(a1, x_sub0, 0) - 32 * xsum0;
            const int dot_r1_s1 = __dp4a(a3, x_sub1, 0) - 32 * xsum1;

            sub_lo = fmaf(xd, __int2float_rn(sc_lo0 * dot_r0_s0 + sc_lo1 * dot_r0_s1), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(sc_hi0 * dot_r1_s0 + sc_hi1 * dot_r1_s1), sub_hi);
        }
        acc_lo = fmaf(d_lo, sub_lo, acc_lo);
        acc_hi = fmaf(d_hi, sub_hi, acc_hi);
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    __shared__ float s_red[4][16];
    if (t == 0) {
        s_red[wid][g]     = acc_lo;
        s_red[wid][g + 8] = acc_hi;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        float v = s_red[0][r] + s_red[1][r] + s_red[2][r] + s_red[3][r];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        Y[nt * 16 + r] = v;
    }
}

// Wide N (e.g. 262k LM Head): 4 tiles/block (zero __syncthreads() overhead, 4,096 blocks!)
__global__ void kernel_gemv_repacked_q6_k_m1_wide(
    const SuperTileQ6K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K,
    float softcap) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x * 4 + wid;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo = __half2float(__ldg(&tile.d[g]));
        const float d_hi = __half2float(__ldg(&tile.d[g + 8]));
        float sub_lo = 0.0f, sub_hi = 0.0f;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

            const BlockQ8_1& bx = X[(sb << 3) + s];
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
            const int x_sub0 = static_cast<int>(__ldg(x16 + t)) | (static_cast<int>(__ldg(x16 + 4 + t)) << 16);
            const int x_sub1 = static_cast<int>(__ldg(x16 + 8 + t)) | (static_cast<int>(__ldg(x16 + 12 + t)) << 16);
            const int xsum0 = __dp4a(0x01010101, x_sub0, 0);
            const int xsum1 = __dp4a(0x01010101, x_sub1, 0);
            const float xd = __ldg(&bx.d);

            const int a0 = static_cast<int>((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
            const int a2 = static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
            const int a1 = static_cast<int>((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u));
            const int a3 = static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));

            const int dot_r0_s0 = __dp4a(a0, x_sub0, 0) - 32 * xsum0;
            const int dot_r0_s1 = __dp4a(a2, x_sub1, 0) - 32 * xsum1;
            const int dot_r1_s0 = __dp4a(a1, x_sub0, 0) - 32 * xsum0;
            const int dot_r1_s1 = __dp4a(a3, x_sub1, 0) - 32 * xsum1;

            sub_lo = fmaf(xd, __int2float_rn(sc_lo0 * dot_r0_s0 + sc_lo1 * dot_r0_s1), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(sc_hi0 * dot_r1_s0 + sc_hi1 * dot_r1_s1), sub_hi);
        }
        acc_lo = fmaf(d_lo, sub_lo, acc_lo);
        acc_hi = fmaf(d_hi, sub_hi, acc_hi);
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    if (t == 0) {
        if (softcap > 0.0f) {
            const float inv_c = 1.0f / softcap;
            acc_lo = softcap * tanhf(acc_lo * inv_c);
            acc_hi = softcap * tanhf(acc_hi * inv_c);
        }
        Y[nt * 16 + g]     = acc_lo;
        Y[nt * 16 + g + 8] = acc_hi;
    }
}

__device__ __forceinline__ void unpack_u6x4_to_half2_pair(uint32_t u6_packed, uint32_t& h01, uint32_t& h23) {
    const uint32_t bias = 0x64206420u;
    uint32_t raw01 = __byte_perm(u6_packed, 0x64006400u, 0x5150);
    uint32_t raw23 = __byte_perm(u6_packed, 0x64006400u, 0x5352);
    __half2 f01, f23, b;
    memcpy(&f01, &raw01, 4);
    memcpy(&f23, &raw23, 4);
    memcpy(&b, &bias, 4);
    f01 = __hsub2(f01, b);
    f23 = __hsub2(f23, b);
    memcpy(&h01, &f01, 4);
    memcpy(&h23, &f23, 4);
}

template <int BN_TILES, bool SPLIT_K>
__global__ void kernel_gemm_repacked_q6_k_tc_small_m(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K,
    float softcap) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = SPLIT_K ? blockIdx.x : (blockIdx.x * 4 + wid);
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    const int sb_start = SPLIT_K ? wid : 0;
    const int sb_step  = SPLIT_K ? 4   : 1;

    for (int sb = sb_start; sb < n_super; sb += sb_step) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo = __half2float(__ldg(&tile.d[g]));
        const float d_hi = __half2float(__ldg(&tile.d[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
            const float s_lo0 = d_lo * static_cast<float>(sc_lo0);
            const float s_lo1 = d_lo * static_cast<float>(sc_lo1);
            const float s_hi0 = d_hi * static_cast<float>(sc_hi0);
            const float s_hi1 = d_hi * static_cast<float>(sc_hi1);

            uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
            uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
            unpack_u6x4_to_half2_pair((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
            unpack_u6x4_to_half2_pair((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
            unpack_u6x4_to_half2_pair(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
            unpack_u6x4_to_half2_pair(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

            const int k_base = (sb << 8) + (s << 5);
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                if (tok_b < M) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                        X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                    b0_s0 = __ldg(xp + t);
                    b1_s0 = __ldg(xp + 4 + t);
                    b0_s1 = __ldg(xp + 8 + t);
                    b1_s1 = __ldg(xp + 12 + t);
                }

                float d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0),
                      "r"(b0_s0), "r"(b1_s0), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                acc[j][0] = fmaf(s_lo0, d0, acc[j][0]);
                acc[j][1] = fmaf(s_lo0, d1, acc[j][1]);
                acc[j][2] = fmaf(s_hi0, d2, acc[j][2]);
                acc[j][3] = fmaf(s_hi0, d3, acc[j][3]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1),
                      "r"(b0_s1), "r"(b1_s1), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                acc[j][0] = fmaf(s_lo1, d0, acc[j][0]);
                acc[j][1] = fmaf(s_lo1, d1, acc[j][1]);
                acc[j][2] = fmaf(s_hi1, d2, acc[j][2]);
                acc[j][3] = fmaf(s_hi1, d3, acc[j][3]);
            }
        }
    }

    const float inv_c = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if constexpr (SPLIT_K) {
        __shared__ float s_red[4][BN_TILES * 8][16];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int t0 = j * 8 + t * 2;
            s_red[wid][t0][g]         = acc[j][0];
            s_red[wid][t0 + 1][g]     = acc[j][1];
            s_red[wid][t0][g + 8]     = acc[j][2];
            s_red[wid][t0 + 1][g + 8] = acc[j][3];
        }
        __syncthreads();
        const int total_out = M * 16;
        for (int idx = threadIdx.x; idx < total_out; idx += 128) {
            const int tok = idx >> 4;
            const int r   = idx & 15;
            float v = s_red[0][tok][r] + s_red[1][tok][r] + s_red[2][tok][r] + s_red[3][tok][r];
            if (softcap > 0.0f) v = softcap * tanhf(v * inv_c);
            Y[static_cast<size_t>(tok) * N + nt * 16 + r] = v;
        }
    } else {
        const int row_lo = nt * 16 + g;
        const int row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
            if (tok0 < M) {
                float v0 = acc[j][0], v2 = acc[j][2];
                if (softcap > 0.0f) { v0 = softcap * tanhf(v0 * inv_c); v2 = softcap * tanhf(v2 * inv_c); }
                Y[static_cast<size_t>(tok0) * N + row_lo] = v0;
                Y[static_cast<size_t>(tok0) * N + row_hi] = v2;
            }
            if (tok1 < M) {
                float v1 = acc[j][1], v3 = acc[j][3];
                if (softcap > 0.0f) { v1 = softcap * tanhf(v1 * inv_c); v3 = softcap * tanhf(v3 * inv_c); }
                Y[static_cast<size_t>(tok1) * N + row_lo] = v1;
                Y[static_cast<size_t>(tok1) * N + row_hi] = v3;
            }
        }
    }
}

// ============================================================================
// Fused Zero-Logits-Write Greedy Argmax LM Head (M=1 & M=2..32, 100% Lossless!)
// Because softcap(x) = cap * tanh(x/cap) is strictly monotone increasing,
// argmax(softcap(x)) == argmax(x) identically! Skips 1-33.6 MB logits VRAM traffic!
// ============================================================================
__device__ __forceinline__ void argmax_update(float& bv, int32_t& bi, float v, int32_t idx) {
    if (v > bv || (v == bv && idx < bi)) {
        bv = v;
        bi = idx;
    }
}

__global__ void kernel_argmax_stage2_batch(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_ids,
    int n_blocks) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? block_vals[static_cast<size_t>(tok) * n_blocks + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? block_idxs[static_cast<size_t>(tok) * n_blocks + tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            argmax_update(sv[tid], si[tid], sv[tid + stride], si[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[tok] = si[0];
    }
}

// Persistent 240-block (10 blocks/SM on RTX 4060, 0 wave tail) M=1 RepackedQ6K Argmax LM Head!
// Keeps running best in shared memory so inner DP4A loop has ZERO extra live registers!
__global__ void kernel_gemv_repacked_q6_k_m1_argmax_stage1(
    const SuperTileQ6K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;

    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    if (lane == 0) {
        s_wv[wid] = -1e30f;
        s_wi[wid] = 0x7FFFFFFF;
    }

    for (int nt = blockIdx.x * 4 + wid; nt < n_tiles; nt += gridDim.x * 4) {
        const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
        float acc_lo = 0.0f, acc_hi = 0.0f;

        for (int sb = 0; sb < n_super; ++sb) {
            const SuperTileQ6K& tile = tp[sb];
            const float d_lo = __half2float(__ldg(&tile.d[g]));
            const float d_hi = __half2float(__ldg(&tile.d[g + 8]));
            float sub_lo = 0.0f, sub_hi = 0.0f;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 ql = __ldg(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                const BlockQ8_1& bx = X[(sb << 3) + s];
                const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
                const int x_sub0 = static_cast<int>(__ldg(x16 + t)) | (static_cast<int>(__ldg(x16 + 4 + t)) << 16);
                const int x_sub1 = static_cast<int>(__ldg(x16 + 8 + t)) | (static_cast<int>(__ldg(x16 + 12 + t)) << 16);
                const int xsum0 = __dp4a(0x01010101, x_sub0, 0);
                const int xsum1 = __dp4a(0x01010101, x_sub1, 0);
                const float xd = __ldg(&bx.d);

                const int a0 = static_cast<int>((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                const int a2 = static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
                const int a1 = static_cast<int>((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u));
                const int a3 = static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));

                const int dot_r0_s0 = __dp4a(a0, x_sub0, 0) - 32 * xsum0;
                const int dot_r0_s1 = __dp4a(a2, x_sub1, 0) - 32 * xsum1;
                const int dot_r1_s0 = __dp4a(a1, x_sub0, 0) - 32 * xsum0;
                const int dot_r1_s1 = __dp4a(a3, x_sub1, 0) - 32 * xsum1;

                sub_lo = fmaf(xd, __int2float_rn(sc_lo0 * dot_r0_s0 + sc_lo1 * dot_r0_s1), sub_lo);
                sub_hi = fmaf(xd, __int2float_rn(sc_hi0 * dot_r1_s0 + sc_hi1 * dot_r1_s1), sub_hi);
            }
            acc_lo = fmaf(d_lo, sub_lo, acc_lo);
            acc_hi = fmaf(d_hi, sub_hi, acc_hi);
        }

        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

        // Tile-local argmax across 16 rows in this warp, then merge into s_wv[wid]/s_wi[wid]
        float tv = acc_lo;
        int32_t ti = nt * 16 + g;
        argmax_update(tv, ti, acc_hi, nt * 16 + g + 8);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, off);
            argmax_update(tv, ti, ov, oi);
        }
        if (lane == 0) {
            argmax_update(s_wv[wid], s_wi[wid], tv, ti);
        }
    }

    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0];
        int32_t bi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            argmax_update(bv, bi, s_wv[w], s_wi[w]);
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

// Persistent 240-block M=1 Q4_G32 Argmax LM Head (Inline PTX ld.global.cs.v4.u32 + dp4a.s32.s32!)
__global__ void kernel_matmul_q4_g32_q8_1_m1_argmax_stage1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 5;

    __shared__ BlockQ8_1 s_x[128];
    const bool use_smem_x = (n_grp <= 128);
    if (use_smem_x) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_grp * static_cast<int>(sizeof(BlockQ8_1) / sizeof(uint32_t));
        for (int i = tid; i < n_u32; i += 128) dst_u32[i] = __ldg(src_u32 + i);
        __syncthreads();
    }
    const BlockQ8_1* X_ptr = use_smem_x ? s_x : X_q8;

    float best_v = -1e30f;
    int32_t best_i = 0x7FFFFFFF;

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const uint4* wq_row = W_qs + static_cast<size_t>(row) * n_grp;
        const __half* ws_row = W_scales + static_cast<size_t>(row) * n_grp;
        float acc = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(wq_row + g));
            const float wd = __half2float(__ldg(ws_row + g));
            const BlockQ8_1& bx = X_ptr[g];
            const int* xp = reinterpret_cast<const int*>(bx.qs);
            int dot = 0;
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.x & 0x0F0F0F0Fu)), "r"(xp[0]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.y & 0x0F0F0F0Fu)), "r"(xp[1]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.z & 0x0F0F0F0Fu)), "r"(xp[2]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.w & 0x0F0F0F0Fu)), "r"(xp[3]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu)), "r"(xp[4]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu)), "r"(xp[5]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu)), "r"(xp[6]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu)), "r"(xp[7]));
            acc = fmaf(wd, fmaf(bx.d, __int2float_rn(dot), -8.0f * bx.s), acc);
        }
        acc = warp_reduce_sum_r(acc);
        if (lane == 0) {
            argmax_update(best_v, best_i, acc, row);
        }
    }

    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    if (lane == 0) {
        s_wv[wid] = best_v;
        s_wi[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0];
        int32_t bi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) argmax_update(bv, bi, s_wv[w], s_wi[w]);
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

// Persistent 240-block M=2..32 RepackedQ6K FP16 TC Fused Zero-Logits-Write Argmax LM Head!
// Keeps running per-token argmax in shared memory (1 KB) so the inner MMA loop has ZERO extra live registers!
template <int BN_TILES>
__global__ void kernel_gemm_repacked_q6_k_tc_small_m_argmax_stage1(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int M, int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;

    __shared__ float s_v[4][BN_TILES * 8];
    __shared__ int32_t s_i[4][BN_TILES * 8];
    if (lane < BN_TILES * 8) {
        s_v[wid][lane] = -1e30f;
        s_i[wid][lane] = 0x7FFFFFFF;
    }

    for (int nt = blockIdx.x * 4 + wid; nt < n_tiles; nt += gridDim.x * 4) {
        const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
        float acc[BN_TILES][4];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
        }

        for (int sb = 0; sb < n_super; ++sb) {
            const SuperTileQ6K& tile = tp[sb];
            const float d_lo = __half2float(__ldg(&tile.d[g]));
            const float d_hi = __half2float(__ldg(&tile.d[g + 8]));

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 ql = __ldg(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
                const float s_lo0 = d_lo * static_cast<float>(sc_lo0);
                const float s_lo1 = d_lo * static_cast<float>(sc_lo1);
                const float s_hi0 = d_hi * static_cast<float>(sc_hi0);
                const float s_hi1 = d_hi * static_cast<float>(sc_hi1);

                uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
                uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
                unpack_u6x4_to_half2_pair((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
                unpack_u6x4_to_half2_pair((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
                unpack_u6x4_to_half2_pair(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
                unpack_u6x4_to_half2_pair(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

                const int k_base = (sb << 8) + (s << 5);
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    const int tok_b = j * 8 + g;
                    uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                    if (tok_b < M) {
                        const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                            X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                        b0_s0 = __ldg(xp + t);
                        b1_s0 = __ldg(xp + 4 + t);
                        b0_s1 = __ldg(xp + 8 + t);
                        b1_s1 = __ldg(xp + 12 + t);
                    }

                    float d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                        : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0),
                          "r"(b0_s0), "r"(b1_s0), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    acc[j][0] = fmaf(s_lo0, d0, acc[j][0]);
                    acc[j][1] = fmaf(s_lo0, d1, acc[j][1]);
                    acc[j][2] = fmaf(s_hi0, d2, acc[j][2]);
                    acc[j][3] = fmaf(s_hi0, d3, acc[j][3]);

                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                        : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1),
                          "r"(b0_s1), "r"(b1_s1), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    acc[j][0] = fmaf(s_lo1, d0, acc[j][0]);
                    acc[j][1] = fmaf(s_lo1, d1, acc[j][1]);
                    acc[j][2] = fmaf(s_hi1, d2, acc[j][2]);
                    acc[j][3] = fmaf(s_hi1, d3, acc[j][3]);
                }
            }
        }

        // Reduce this 16-row tile in-warp and merge directly into shared s_v/s_i!
        const int row_lo = nt * 16 + g;
        const int row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            float v0 = acc[j][0]; int32_t i0 = row_lo;
            argmax_update(v0, i0, acc[j][2], row_hi);
            float v1 = acc[j][1]; int32_t i1 = row_lo;
            argmax_update(v1, i1, acc[j][3], row_hi);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
                argmax_update(v0, i0, ov0, oi0);
                const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                argmax_update(v1, i1, ov1, oi1);
            }
            if (g == 0) {
                const int tok0 = j * 8 + t * 2;
                argmax_update(s_v[wid][tok0], s_i[wid][tok0], v0, i0);
                argmax_update(s_v[wid][tok0 + 1], s_i[wid][tok0 + 1], v1, i1);
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        float bv = s_v[0][tid];
        int32_t bi = s_i[0][tid];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            argmax_update(bv, bi, s_v[w][tid], s_i[w][tid]);
        }
        block_vals[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
        block_idxs[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bi;
    }
}

template <bool Y_IS_F16>
__global__ void kernel_gemm_repacked_q6_k_tc_prefill(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    constexpr int BM_TILES = 4;
    constexpr int BN = 64;

    const int tile_m0 = blockIdx.x * BM_TILES;
    const int tok_b0  = blockIdx.y * BN;
    const int n_tiles = N >> 4;
    if (tile_m0 >= n_tiles || tok_b0 >= M) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    __shared__ uint32_t s_xlo[4][BN][4];
    __shared__ uint32_t s_xhi[4][BN][4];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }
    }

    const int nt_base = tile_m0 + wm * 2;
    const int tok_w0 = wn * 32;

    for (int sb = 0; sb < n_super; ++sb) {
        for (int s0 = 0; s0 < 8; s0 += 2) {
            {
                const int s32 = threadIdx.x >> 6;
                const int tok_l = threadIdx.x & 63;
                const int tok_g = tok_b0 + tok_l;
                const int s16_0 = s32 * 2, s16_1 = s32 * 2 + 1;
                if (tok_g < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        X_f16 + static_cast<size_t>(tok_g) * K + (sb << 8) + ((s0 + s32) << 5));
                    const uint4 v0 = __ldg(xp + 0), v1 = __ldg(xp + 1);
                    const uint4 v2 = __ldg(xp + 2), v3 = __ldg(xp + 3);
                    s_xlo[s16_0][tok_l][0] = v0.x; s_xlo[s16_0][tok_l][1] = v0.y; s_xlo[s16_0][tok_l][2] = v0.z; s_xlo[s16_0][tok_l][3] = v0.w;
                    s_xhi[s16_0][tok_l][0] = v1.x; s_xhi[s16_0][tok_l][1] = v1.y; s_xhi[s16_0][tok_l][2] = v1.z; s_xhi[s16_0][tok_l][3] = v1.w;
                    s_xlo[s16_1][tok_l][0] = v2.x; s_xlo[s16_1][tok_l][1] = v2.y; s_xlo[s16_1][tok_l][2] = v2.z; s_xlo[s16_1][tok_l][3] = v2.w;
                    s_xhi[s16_1][tok_l][0] = v3.x; s_xhi[s16_1][tok_l][1] = v3.y; s_xhi[s16_1][tok_l][2] = v3.z; s_xhi[s16_1][tok_l][3] = v3.w;
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        s_xlo[s16_0][tok_l][u] = 0; s_xhi[s16_0][tok_l][u] = 0;
                        s_xlo[s16_1][tok_l][u] = 0; s_xhi[s16_1][tok_l][u] = 0;
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int s32 = 0; s32 < 2; ++s32) {
                const int s = s0 + s32;
                const int s16_0 = s32 * 2, s16_1 = s32 * 2 + 1;

                uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int tb = tok_w0 + ni * 8 + g;
                    b0_0[ni] = s_xlo[s16_0][tb][t]; b1_0[ni] = s_xhi[s16_0][tb][t];
                    b0_1[ni] = s_xlo[s16_1][tb][t]; b1_1[ni] = s_xhi[s16_1][tb][t];
                }

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int nt = nt_base + mi;
                    if (nt >= n_tiles) continue;
                    const SuperTileQ6K& tile = tiles[static_cast<size_t>(nt) * n_super + sb];
                    const float d_lo = __half2float(__ldg(&tile.d[g]));
                    const float d_hi = __half2float(__ldg(&tile.d[g + 8]));
                    const uint2 ql = __ldg(&tile.ql[s][lane]);
                    const uint32_t qh = __ldg(&tile.qh[s][lane]);
                    int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                    unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                    unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                    uint32_t a0, a1, a2, a3;
                    unpack_u6x4_to_half2_pair((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0, a2);
                    unpack_u6x4_to_half2_pair((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1, a3);
                    const float s_lo0 = d_lo * static_cast<float>(sc_lo0);
                    const float s_hi0 = d_hi * static_cast<float>(sc_hi0);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t d01, d23;
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                            : "=r"(d01), "=r"(d23)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                              "r"(b0_0[ni]), "r"(b1_0[ni]), "r"(0u), "r"(0u));
                        __half2 h01, h23;
                        memcpy(&h01, &d01, 4); memcpy(&h23, &d23, 4);
                        const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                        acc[mi][ni][0] = fmaf(s_lo0, f01.x, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(s_lo0, f01.y, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(s_hi0, f23.x, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(s_hi0, f23.y, acc[mi][ni][3]);
                    }

                    unpack_u6x4_to_half2_pair(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0, a2);
                    unpack_u6x4_to_half2_pair(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1, a3);
                    const float s_lo1 = d_lo * static_cast<float>(sc_lo1);
                    const float s_hi1 = d_hi * static_cast<float>(sc_hi1);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        uint32_t d01, d23;
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                            "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                            : "=r"(d01), "=r"(d23)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                              "r"(b0_1[ni]), "r"(b1_1[ni]), "r"(0u), "r"(0u));
                        __half2 h01, h23;
                        memcpy(&h01, &d01, 4); memcpy(&h23, &d23, 4);
                        const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
                        acc[mi][ni][0] = fmaf(s_lo1, f01.x, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(s_lo1, f01.y, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(s_hi1, f23.x, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(s_hi1, f23.y, acc[mi][ni][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int nt = nt_base + mi;
        if (nt >= n_tiles) continue;
        const int row_lo = nt * 16 + g;
        const int row_hi = row_lo + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int tok0 = tok_b0 + tok_w0 + ni * 8 + t * 2;
            const int tok1 = tok0 + 1;
            if constexpr (Y_IS_F16) {
                __half* Yh = static_cast<__half*>(Y_out);
                if (tok0 < M) {
                    Yh[static_cast<size_t>(tok0) * N + row_lo] = __float2half(acc[mi][ni][0]);
                    Yh[static_cast<size_t>(tok0) * N + row_hi] = __float2half(acc[mi][ni][2]);
                }
                if (tok1 < M) {
                    Yh[static_cast<size_t>(tok1) * N + row_lo] = __float2half(acc[mi][ni][1]);
                    Yh[static_cast<size_t>(tok1) * N + row_hi] = __float2half(acc[mi][ni][3]);
                }
            } else {
                float* Yf = static_cast<float*>(Y_out);
                if (tok0 < M) {
                    Yf[static_cast<size_t>(tok0) * N + row_lo] = acc[mi][ni][0];
                    Yf[static_cast<size_t>(tok0) * N + row_hi] = acc[mi][ni][2];
                }
                if (tok1 < M) {
                    Yf[static_cast<size_t>(tok1) * N + row_lo] = acc[mi][ni][1];
                    Yf[static_cast<size_t>(tok1) * N + row_hi] = acc[mi][ni][3];
                }
            }
        }
    }
}

__global__ void kernel_dequant_repacked_q6_k_to_f16(
    const SuperTileQ6K* __restrict__ tiles,
    __half* __restrict__ dst,
    int N, int K) {
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int st_idx = blockIdx.x;
    if (st_idx >= n_tiles * n_super) return;

    const int nt = st_idx / n_super;
    const int sb = st_idx % n_super;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_lo = nt * 16 + g;
    const int row_hi = row_lo + 8;

    const SuperTileQ6K& tile = tiles[st_idx];
    const float d_lo = __half2float(__ldg(&tile.d[g]));
    const float d_hi = __half2float(__ldg(&tile.d[g + 8]));

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 ql = __ldg(&tile.ql[s][lane]);
        const uint32_t qh = __ldg(&tile.qh[s][lane]);
        int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
        unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
        unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

        const int k_base = (sb << 8) + (s << 5);
        uint32_t u0 = (ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
        uint32_t u1 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
        uint32_t u2 = (ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u);
        uint32_t u3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);

        __half* out_lo = dst + static_cast<size_t>(row_lo) * K + k_base;
        __half* out_hi = dst + static_cast<size_t>(row_hi) * K + k_base;

        auto write_pair = [](__half* p, int t, uint32_t u, float sc) {
            __half2 h0 = __floats2half2_rn(sc * (static_cast<int>((u >> 0) & 0xFFu) - 32),
                                           sc * (static_cast<int>((u >> 8) & 0xFFu) - 32));
            __half2 h1 = __floats2half2_rn(sc * (static_cast<int>((u >> 16) & 0xFFu) - 32),
                                           sc * (static_cast<int>((u >> 24) & 0xFFu) - 32));
            reinterpret_cast<__half2*>(p)[t]     = h0;
            reinterpret_cast<__half2*>(p)[t + 4] = h1;
        };
        write_pair(out_lo,      t, u0, d_lo * static_cast<float>(sc_lo0));
        write_pair(out_lo + 16, t, u1, d_lo * static_cast<float>(sc_lo1));
        write_pair(out_hi,      t, u2, d_hi * static_cast<float>(sc_hi0));
        write_pair(out_hi + 16, t, u3, d_hi * static_cast<float>(sc_hi1));
    }
}

// ============================================================================
// Fast Repacked SuperTile -> FP8_E4M3 Dequant + Dynamic Tensor FP8 Quant + Auto-Tuned cublasLt FP8!
// ============================================================================
__global__ void kernel_dequant_repacked_q4_k_to_fp8(
    const SuperTileQ4K* __restrict__ tiles,
    __nv_fp8_e4m3* __restrict__ dst,
    const float* __restrict__ d_w_scale,
    int N, int K) {
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int st_idx = blockIdx.x * 4 + wid;
    if (st_idx >= n_tiles * n_super) return;

    const int nt = st_idx / n_super;
    const int sb = st_idx % n_super;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_lo = nt * 16 + g;
    const int row_hi = row_lo + 8;

    const float inv_s = d_w_scale ? (1.0f / __ldg(d_w_scale)) : 1.0f;
    const SuperTileQ4K& tile = tiles[st_idx];
    const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
    const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
    const float dlx = dd_lo.x * inv_s, dly = dd_lo.y * inv_s;
    const float dhx = dd_hi.x * inv_s, dhy = dd_hi.y * inv_s;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 q = __ldg(&tile.q4[s][lane]);
        const uint16_t sml = __ldg(&tile.sm[s][g]);
        const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
        const float d1l = dlx * (sml & 0xFFu), dml = dly * (sml >> 8);
        const float d1h = dhx * (smh & 0xFFu), dmh = dhy * (smh >> 8);

        const int k_base = (sb << 8) + (s << 5);
        __nv_fp8_e4m3* out_lo = dst + static_cast<size_t>(row_lo) * K + k_base;
        __nv_fp8_e4m3* out_hi = dst + static_cast<size_t>(row_hi) * K + k_base;

        __nv_fp8x4_e4m3 lo0(make_float4(
            d1l * ((q.x >>  0) & 0xFu) - dml, d1l * ((q.x >>  8) & 0xFu) - dml,
            d1l * ((q.x >> 16) & 0xFu) - dml, d1l * ((q.x >> 24) & 0xFu) - dml));
        __nv_fp8x4_e4m3 lo1(make_float4(
            d1l * ((q.x >>  4) & 0xFu) - dml, d1l * ((q.x >> 12) & 0xFu) - dml,
            d1l * ((q.x >> 20) & 0xFu) - dml, d1l * ((q.x >> 28) & 0xFu) - dml));
        __nv_fp8x4_e4m3 hi0(make_float4(
            d1h * ((q.y >>  0) & 0xFu) - dmh, d1h * ((q.y >>  8) & 0xFu) - dmh,
            d1h * ((q.y >> 16) & 0xFu) - dmh, d1h * ((q.y >> 24) & 0xFu) - dmh));
        __nv_fp8x4_e4m3 hi1(make_float4(
            d1h * ((q.y >>  4) & 0xFu) - dmh, d1h * ((q.y >> 12) & 0xFu) - dmh,
            d1h * ((q.y >> 20) & 0xFu) - dmh, d1h * ((q.y >> 28) & 0xFu) - dmh));

        reinterpret_cast<uint32_t*>(out_lo)[t]     = *reinterpret_cast<const uint32_t*>(&lo0);
        reinterpret_cast<uint32_t*>(out_lo + 16)[t]= *reinterpret_cast<const uint32_t*>(&lo1);
        reinterpret_cast<uint32_t*>(out_hi)[t]     = *reinterpret_cast<const uint32_t*>(&hi0);
        reinterpret_cast<uint32_t*>(out_hi + 16)[t]= *reinterpret_cast<const uint32_t*>(&hi1);
    }
}

__global__ void kernel_dequant_repacked_q6_k_to_fp8(
    const SuperTileQ6K* __restrict__ tiles,
    __nv_fp8_e4m3* __restrict__ dst,
    const float* __restrict__ d_w_scale,
    int N, int K) {
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int st_idx = blockIdx.x * 4 + wid;
    if (st_idx >= n_tiles * n_super) return;

    const int nt = st_idx / n_super;
    const int sb = st_idx % n_super;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_lo = nt * 16 + g;
    const int row_hi = row_lo + 8;

    const float inv_s = d_w_scale ? (1.0f / __ldg(d_w_scale)) : 1.0f;
    const SuperTileQ6K& tile = tiles[st_idx];
    const float d_lo = __half2float(__ldg(&tile.d[g])) * inv_s;
    const float d_hi = __half2float(__ldg(&tile.d[g + 8])) * inv_s;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 ql = __ldg(&tile.ql[s][lane]);
        const uint32_t qh = __ldg(&tile.qh[s][lane]);
        int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
        unpack_sc_pair(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
        unpack_sc_pair(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

        const int k_base = (sb << 8) + (s << 5);
        const uint32_t u0 = (ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
        const uint32_t u1 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
        const uint32_t u2 = (ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u);
        const uint32_t u3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);

        __nv_fp8_e4m3* out_lo = dst + static_cast<size_t>(row_lo) * K + k_base;
        __nv_fp8_e4m3* out_hi = dst + static_cast<size_t>(row_hi) * K + k_base;

        auto write_pair = [](__nv_fp8_e4m3* p, int t_idx, uint32_t u, float sc) {
            __nv_fp8x2_e4m3 p0(make_float2(sc * (static_cast<int>((u >>  0) & 0xFFu) - 32),
                                           sc * (static_cast<int>((u >>  8) & 0xFFu) - 32)));
            __nv_fp8x2_e4m3 p1(make_float2(sc * (static_cast<int>((u >> 16) & 0xFFu) - 32),
                                           sc * (static_cast<int>((u >> 24) & 0xFFu) - 32)));
            reinterpret_cast<uint16_t*>(p)[t_idx]     = *reinterpret_cast<const uint16_t*>(&p0);
            reinterpret_cast<uint16_t*>(p)[t_idx + 4] = *reinterpret_cast<const uint16_t*>(&p1);
        };
        write_pair(out_lo,      t, u0, d_lo * static_cast<float>(sc_lo0));
        write_pair(out_lo + 16, t, u1, d_lo * static_cast<float>(sc_lo1));
        write_pair(out_hi,      t, u2, d_hi * static_cast<float>(sc_hi0));
        write_pair(out_hi + 16, t, u3, d_hi * static_cast<float>(sc_hi1));
    }
}

__global__ void kernel_amax_f32(const float* __restrict__ x, float* __restrict__ d_amax, int64_t n) {
    float local_m = 0.0f;
    const int64_t n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = __ldg(x4 + i);
        local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    local_m = warp_reduce_max_r(local_m);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) atomic_max_abs_f32(d_amax, m);
    }
}

__global__ void kernel_f32_to_fp8_scaled(const float* __restrict__ x, __nv_fp8_e4m3* __restrict__ dst,
                                         const float* __restrict__ d_scale, int64_t n) {
    const float inv_s = 1.0f / __ldg(d_scale);
    const int64_t n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = __ldg(x4 + i);
        __nv_fp8x4_e4m3 p(make_float4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s));
        dst4[i] = *reinterpret_cast<const uint32_t*>(&p);
    }
}

__global__ void kernel_amax_f16(const __half* __restrict__ x, float* __restrict__ d_amax, int64_t n) {
    float local_m = 0.0f;
    const int64_t n4 = n >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint2 u = __ldg(x4 + i);
        __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    local_m = warp_reduce_max_r(local_m);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) atomic_max_abs_f32(d_amax, m);
    }
}

__global__ void kernel_f16_to_fp8_scaled(const __half* __restrict__ x, __nv_fp8_e4m3* __restrict__ dst,
                                         const float* __restrict__ d_scale, int64_t n) {
    const float inv_s = 1.0f / __ldg(d_scale);
    const int64_t n4 = n >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint2 u = __ldg(x4 + i);
        __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        __nv_fp8x4_e4m3 p(make_float4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s));
        dst4[i] = *reinterpret_cast<const uint32_t*>(&p);
    }
}

__global__ void kernel_amax_bf16(const __nv_bfloat16* __restrict__ x, float* __restrict__ d_amax, int64_t n) {
    float local_m = 0.0f;
    const int64_t n4 = n >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint2 u = __ldg(x4 + i);
        __nv_bfloat162 b0, b1; memcpy(&b0, &u.x, 4); memcpy(&b1, &u.y, 4);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
        local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    local_m = warp_reduce_max_r(local_m);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) atomic_max_abs_f32(d_amax, m);
    }
}

__global__ void kernel_bf16_to_fp8_scaled(const __nv_bfloat16* __restrict__ x, __nv_fp8_e4m3* __restrict__ dst,
                                          const float* __restrict__ d_scale, int64_t n) {
    const float inv_s = 1.0f / __ldg(d_scale);
    const int64_t n4 = n >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint2 u = __ldg(x4 + i);
        __nv_bfloat162 b0, b1; memcpy(&b0, &u.x, 4); memcpy(&b1, &u.y, 4);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
        __nv_fp8x4_e4m3 p(make_float4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s));
        dst4[i] = *reinterpret_cast<const uint32_t*>(&p);
    }
}

__global__ void kernel_rms_norm_to_f16_and_amax(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    __half* __restrict__ out_f16,
    float* __restrict__ d_amax,
    int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const float* xr = x + static_cast<size_t>(row) * K;
    __half* yr = out_f16 + static_cast<size_t>(row) * K;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int K4 = K >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    const float4* w4  = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    uint2* yr4 = reinterpret_cast<uint2*>(yr);

    float ss = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = __ldg(xr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_reduce_sum_r(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_reduce_sum_r(t);
        if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    float local_m = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = __ldg(xr4 + i);
        const float4 w = w4 ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float y0 = v.x * inv_rms * w.x;
        const float y1 = v.y * inv_rms * w.y;
        const float y2 = v.z * inv_rms * w.z;
        const float y3 = v.w * inv_rms * w.w;
        local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        __half2 h0 = __floats2half2_rn(y0, y1);
        __half2 h1 = __floats2half2_rn(y2, y3);
        uint2 pack; memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
        yr4[i] = pack;
    }
    local_m = warp_reduce_max_r(local_m);
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) atomic_max_abs_f32(d_amax, m);
    }
}

__global__ void kernel_dequant_q4_k_to_fp8(
    const uint8_t* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    int N, int K, float inv_scale) {
    const int n_blocks = K >> 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_global = blockIdx.x * 4 + wid;
    if (blk_global >= N * n_blocks) return;

    const uint8_t* blk = src + static_cast<size_t>(blk_global) * 144;
    const float2 dd = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
    const float d    = dd.x * inv_scale;
    const float dmin = dd.y * inv_scale;
    const int g = lane >> 3;
    const int byte_in_g = (lane & 7) << 2;
    const int elem_lo = (g << 6) + byte_in_g;
    const int elem_hi = elem_lo + 32;

    uint8_t sc0, m0, sc1, m1;
    decode_q4k_sm_exact(blk + 4, 2 * g, sc0, m0);
    decode_q4k_sm_exact(blk + 4, 2 * g + 1, sc1, m1);

    const float d1 = d * sc0, dm1 = dmin * m0;
    const float d2 = d * sc1, dm2 = dmin * m1;
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 16) + lane);

    __nv_fp8_e4m3* out = dst + static_cast<size_t>(blk_global) * 256;
    __nv_fp8x4_e4m3 p_lo(make_float4(
        d1 * ((q4 >>  0) & 0xFu) - dm1,
        d1 * ((q4 >>  8) & 0xFu) - dm1,
        d1 * ((q4 >> 16) & 0xFu) - dm1,
        d1 * ((q4 >> 24) & 0xFu) - dm1));
    __nv_fp8x4_e4m3 p_hi(make_float4(
        d2 * ((q4 >>  4) & 0xFu) - dm2,
        d2 * ((q4 >> 12) & 0xFu) - dm2,
        d2 * ((q4 >> 20) & 0xFu) - dm2,
        d2 * ((q4 >> 28) & 0xFu) - dm2));
    reinterpret_cast<uint32_t*>(out)[elem_lo >> 2] = *reinterpret_cast<const uint32_t*>(&p_lo);
    reinterpret_cast<uint32_t*>(out)[elem_hi >> 2] = *reinterpret_cast<const uint32_t*>(&p_hi);
}

inline bool sonic_profile_env_enabled() {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    const bool set = (_dupenv_s(&buf, &len, "SONIC_PROFILE") == 0 && buf != nullptr && buf[0] != '\0');
    if (buf) free(buf);
    return set;
#else
    const char* v = std::getenv("SONIC_PROFILE");
    return v != nullptr && v[0] != '\0';
#endif
}

// ============================================================================
// Fused Prefill FP8 Quantization Kernels (GeGLU->FP8, GELU*PLE->FP8)
// ============================================================================
__global__ void kernel_geglu_f16_inplace_and_amax(
    __half* __restrict__ gate,
    const __half* __restrict__ up,
    float* __restrict__ d_amax,
    int64_t n) {
    float local_m = 0.0f;
    const int64_t n4 = n >> 2;
    uint2* g4 = reinterpret_cast<uint2*>(gate);
    const uint2* u4 = reinterpret_cast<const uint2*>(up);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint2 gv = __ldg(g4 + i);
        const uint2 uv = __ldg(u4 + i);
        __half2 g0, g1, u0, u1;
        memcpy(&g0, &gv.x, 4); memcpy(&g1, &gv.y, 4);
        memcpy(&u0, &uv.x, 4); memcpy(&u1, &uv.y, 4);
        const float2 gf0 = __half22float2(g0), gf1 = __half22float2(g1);
        const float2 uf0 = __half22float2(u0), uf1 = __half22float2(u1);
        const float y0 = gelu_tanh_repacked(gf0.x) * uf0.x;
        const float y1 = gelu_tanh_repacked(gf0.y) * uf0.y;
        const float y2 = gelu_tanh_repacked(gf1.x) * uf1.x;
        const float y3 = gelu_tanh_repacked(gf1.y) * uf1.y;
        local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        __half2 o0 = __floats2half2_rn(y0, y1);
        __half2 o1 = __floats2half2_rn(y2, y3);
        uint2 out; memcpy(&out.x, &o0, 4); memcpy(&out.y, &o1, 4);
        g4[i] = out;
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    local_m = warp_reduce_max_r(local_m);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) atomic_max_abs_f32(d_amax, m);
    }
}

__global__ void kernel_gelu_mul_f32_inplace_and_amax(
    float* __restrict__ x,
    const float* __restrict__ mul_src,
    float* __restrict__ d_amax,
    int64_t n) {
    float local_m = 0.0f;
    const int64_t n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x);
    const float4* m4 = reinterpret_cast<const float4*>(mul_src);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 xv = __ldg(x4 + i);
        const float4 mv = __ldg(m4 + i);
        const float y0 = gelu_tanh_repacked(xv.x) * mv.x;
        const float y1 = gelu_tanh_repacked(xv.y) * mv.y;
        const float y2 = gelu_tanh_repacked(xv.z) * mv.z;
        const float y3 = gelu_tanh_repacked(xv.w) * mv.w;
        local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        x4[i] = make_float4(y0, y1, y2, y3);
    }
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    local_m = warp_reduce_max_r(local_m);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) atomic_max_abs_f32(d_amax, m);
    }
}

// ============================================================================
// Single-Launch Wave-Saturating M=1 Q+K(+V) GEMV (RepackedQ4K)
// Eliminates wave quantization on N=512 wk/wv and cuts 36 launches/token!
// ============================================================================
__global__ void kernel_gemv_repacked_q4_k_qkv_m1(
    const SuperTileQ4K* __restrict__ wq, int nt_q, float* __restrict__ yq,
    const SuperTileQ4K* __restrict__ wk, int nt_k, float* __restrict__ yk,
    const SuperTileQ4K* __restrict__ wv, int nt_v, float* __restrict__ yv,
    const BlockQ8_1* __restrict__ X,
    int K) {
    const int b = blockIdx.x;
    const SuperTileQ4K* tiles = nullptr;
    float* Y = nullptr;
    int nt = 0;
    if (b < nt_q) {
        tiles = wq; Y = yq; nt = b;
    } else if (b < nt_q + nt_k) {
        tiles = wk; Y = yk; nt = b - nt_q;
    } else if (b < nt_q + nt_k + nt_v) {
        tiles = wv; Y = yv; nt = b - nt_q - nt_k;
    } else {
        return;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);

            const BlockQ8_1& bx = X[(sb << 3) + s];
            const int x_lo = __ldg(reinterpret_cast<const int*>(bx.qs) + t);
            const int x_hi = __ldg(reinterpret_cast<const int*>(bx.qs) + 4 + t);
            const float xd = __ldg(&bx.d);

            const int dot_lo = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));

            sub_lo = fmaf(xd, __int2float_rn(static_cast<int>(sm_lo & 0xFFu) * dot_lo), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(static_cast<int>(sm_hi & 0xFFu) * dot_hi), sub_hi);
            if (t == 0) {
                const float xs = __ldg(&bx.s);
                min_lo = fmaf(static_cast<float>(sm_lo >> 8), xs, min_lo);
                min_hi = fmaf(static_cast<float>(sm_hi >> 8), xs, min_hi);
            }
        }
        acc_lo = fmaf(dd_lo.x, sub_lo, fmaf(-dd_lo.y, min_lo, acc_lo));
        acc_hi = fmaf(dd_hi.x, sub_hi, fmaf(-dd_hi.y, min_hi, acc_hi));
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    __shared__ float s_red[4][16];
    if (t == 0) {
        s_red[wid][g]     = acc_lo;
        s_red[wid][g + 8] = acc_hi;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        Y[nt * 16 + r] = s_red[0][r] + s_red[1][r] + s_red[2][r] + s_red[3][r];
    }
}

// ============================================================================
// Single-Launch Fused M=1 PLE: quantize_x -> ple_inp_gate + gelu_tanh + mul(ple_il) -> BlockQ8_1!
// Replaces 5 kernel launches per layer (210 -> 42 launches across 42 layers)!
// ============================================================================
__global__ void kernel_ple_gate_gelu_mul_to_q8_1_m1(
    const SuperTileQ4K* __restrict__ tiles,
    const float* __restrict__ x_f32,
    const float* __restrict__ ple_il,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K) {
    const int blk32 = blockIdx.x; // 0 .. N/32 - 1 (8 blocks for N=256)
    const int wid = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int n_q8 = K >> 5;           // 80 for K=2560
    const int n_super = K >> 8;        // 10 for K=2560

    // Step 1: Cooperatively quantize x_f32[0..K) into shared BlockQ8_1 (3.2 KB for K=2560!)
    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    for (int b = wid; b < n_q8; b += 8) {
        const float v = __ldg(x_f32 + (b << 5) + lane);
        const float amax = warp_reduce_max_r(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_reduce_sum_i32_r(q);
        s_x[b].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            s_x[b].d = d;
            s_x[b].s = d * static_cast<float>(sumi);
        }
    }
    __syncthreads();

    // Step 2: 8 warps compute 2 SuperTileQ4K tiles (32 rows) with 4-way Split-K!
    const int sub_tile = wid >> 2; // 0 or 1
    const int k_part   = wid & 3;  // 0..3
    const int nt = blk32 * 2 + sub_tile;
    const int g = lane >> 2;
    const int t = lane & 3;

    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = k_part; sb < n_super; sb += 4) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);

            const BlockQ8_1& bx = s_x[(sb << 3) + s];
            const int x_lo = reinterpret_cast<const int*>(bx.qs)[t];
            const int x_hi = reinterpret_cast<const int*>(bx.qs)[4 + t];
            const float xd = bx.d;

            const int dot_lo = __dp4a(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = __dp4a(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               __dp4a(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));

            sub_lo = fmaf(xd, __int2float_rn(static_cast<int>(sm_lo & 0xFFu) * dot_lo), sub_lo);
            sub_hi = fmaf(xd, __int2float_rn(static_cast<int>(sm_hi & 0xFFu) * dot_hi), sub_hi);
            if (t == 0) {
                min_lo = fmaf(static_cast<float>(sm_lo >> 8), bx.s, min_lo);
                min_hi = fmaf(static_cast<float>(sm_hi >> 8), bx.s, min_hi);
            }
        }
        acc_lo = fmaf(dd_lo.x, sub_lo, fmaf(-dd_lo.y, min_lo, acc_lo));
        acc_hi = fmaf(dd_hi.x, sub_hi, fmaf(-dd_hi.y, min_hi, acc_hi));
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    __shared__ float s_red[4][32];
    if (t == 0) {
        s_red[k_part][sub_tile * 16 + g]     = acc_lo;
        s_red[k_part][sub_tile * 16 + g + 8] = acc_hi;
    }
    __syncthreads();

    // Step 3: Warp 0 sums Split-K, evaluates gelu_tanh(v) * ple_il, and directly writes BlockQ8_1!
    if (wid == 0) {
        const float v = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        const float val = gelu_tanh_repacked(v) * __ldg(ple_il + blk32 * 32 + lane);
        const float amax = warp_reduce_max_r(fabsf(val));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_reduce_sum_i32_r(q);
        BlockQ8_1& dst = out_q8[blk32];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst.d = d;
            dst.s = d * static_cast<float>(sumi);
        }
    }
}

// ============================================================================
// Optional --lm-head-q4: Repacked Q6_K -> Group-32 INT4 (16B uint4 qs + 2B __half scale)
// 31.5% smaller than Q6_K (377.5 MB vs 550.5 MB) & 128-bit coalesced DP4A GEMV!
// ============================================================================
__global__ void kernel_quantize_repacked_q6_k_to_q4_g32(
    const SuperTileQ6K* __restrict__ tiles,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    int N, int K) {
    // 1 warp per (row, sb) -> processes 8 groups of 32 elements cleanly!
    const int row = blockIdx.x;
    const int sb  = blockIdx.y;
    const int n_super = K >> 8;
    if (row >= N || sb >= n_super) return;

    const int nt = row >> 4;
    const int r_in_tile = row & 15;
    const int g = r_in_tile & 7;
    const bool is_hi = (r_in_tile >= 8);

    const int lane = threadIdx.x; // 0..31 -> handles 1 element per group of 32
    const SuperTileQ6K& tile = tiles[static_cast<size_t>(nt) * n_super + sb];
    const float d_row = __half2float(__ldg(&tile.d[r_in_tile]));

    const int n_grp = K >> 5;
    uint4* row_qs = dst_qs + static_cast<size_t>(row) * n_grp + (sb << 3);
    __half* row_sc = dst_scales + static_cast<size_t>(row) * n_grp + (sb << 3);

    // Extract 256 elements into shared float[256] (1 KB) using exact Q6_K mapping
    __shared__ float s_w[256];
    {
        const int s = lane >> 2;
        const int t = lane & 3;
        const int src_lane = (g << 2) | t;
        const uint2 ql = __ldg(&tile.ql[s][src_lane]);
        const uint32_t qh = __ldg(&tile.qh[s][src_lane]);
        int sc0, sc1;
        unpack_sc_pair(__ldg(&tile.sc[s][r_in_tile]), sc0, sc1);
        const float s0 = d_row * static_cast<float>(sc0);
        const float s1 = d_row * static_cast<float>(sc1);
        uint32_t a0, a1;
        if (!is_hi) {
            a0 = (ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            a1 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
        } else {
            a0 = (ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u);
            a1 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
        }
        const int offs[4] = {t * 2, t * 2 + 1, t * 2 + 8, t * 2 + 9};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_w[(s << 5) + offs[i]]      = s0 * static_cast<float>(static_cast<int>((a0 >> (i * 8)) & 0xFFu) - 32);
            s_w[(s << 5) + 16 + offs[i]] = s1 * static_cast<float>(static_cast<int>((a1 >> (i * 8)) & 0xFFu) - 32);
        }
    }
    __syncwarp();

    // Quantize each group of 32 into symmetric unsigned-biased 4-bit [0..15] (q_signed = q_u4 - 8, range [-7..7]!)
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const float v = s_w[(s << 5) + lane];
        const float amax = warp_reduce_max_r(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (7.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? (__float2int_rn(fminf(fmaxf(v * inv_d, -7.0f), 7.0f)) + 8) : 8;
        // Pack 32 nibbles: low nibbles = [0..15], high nibbles = [16..31] matching BlockQ8_1!
        const int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
        if (lane < 16) {
            const uint8_t packed = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
            reinterpret_cast<uint8_t*>(row_qs + s)[lane] = packed;
        }
        if (lane == 0) {
            row_sc[s] = __float2half(d);
        }
    }
}

// Persistent Smem-cached Q4_G32 Logits GEMV (Inline PTX ld.global.cs.v4.u32 + dp4a.s32.s32!)
__global__ void kernel_matmul_q4_g32_q8_1_m1_softcap(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K, float softcap) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 5;

    __shared__ BlockQ8_1 s_x[128];
    const bool use_smem_x = (n_grp <= 128);
    if (use_smem_x) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_grp * static_cast<int>(sizeof(BlockQ8_1) / sizeof(uint32_t));
        for (int i = tid; i < n_u32; i += 128) dst_u32[i] = __ldg(src_u32 + i);
        __syncthreads();
    }
    const BlockQ8_1* X_ptr = use_smem_x ? s_x : X_q8;

    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const uint4* rqs = W_qs + static_cast<size_t>(row) * n_grp;
        const __half* rsc = W_scales + static_cast<size_t>(row) * n_grp;

        float acc = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(rqs + g));
            const float wd = __half2float(__ldg(rsc + g));
            const BlockQ8_1& bx = X_ptr[g];
            const int* xw = reinterpret_cast<const int*>(bx.qs);

            int dot = 0;
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.x & 0x0F0F0F0Fu)), "r"(xw[0]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.y & 0x0F0F0F0Fu)), "r"(xw[1]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.z & 0x0F0F0F0Fu)), "r"(xw[2]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.w & 0x0F0F0F0Fu)), "r"(xw[3]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu)), "r"(xw[4]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu)), "r"(xw[5]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu)), "r"(xw[6]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu)), "r"(xw[7]));

            acc = fmaf(wd, fmaf(bx.d, __int2float_rn(dot), -8.0f * bx.s), acc);
        }
        acc = warp_reduce_sum_r(acc);
        if (lane == 0) {
            if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);
            Y[row] = acc;
        }
    }
}

// ============================================================================
// Ultra-Fast L2-Pinned Assistant MTP Kernels (FP8 row-wise GEMV + Fused INT4 Top-2 LM Head!)
// ============================================================================
__device__ __forceinline__ float fp8x4_dot_f4(uint32_t packed_fp8, float4 x) {
    __nv_fp8x4_e4m3 w;
    memcpy(&w, &packed_fp8, 4);
    const float4 wf = static_cast<float4>(w);
    return wf.x * x.x + wf.y * x.y + wf.z * x.z + wf.w * x.w;
}

__global__ void kernel_matmul_fp8_rowwise_m1_anyk(
    const uint4* __restrict__ W_fp8, // [N, K/16]
    const float* __restrict__ W_scales,
    const float4* __restrict__ X,    // [K/4]
    float* __restrict__ Y,
    int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* rw = W_fp8 + static_cast<size_t>(row) * K16;
    float acc = 0.0f;
    for (int i = lane; i < K16; i += 32) {
        const uint4 w = __ldg(rw + i);
        const float4 x0 = __ldg(X + i * 4 + 0);
        const float4 x1 = __ldg(X + i * 4 + 1);
        const float4 x2 = __ldg(X + i * 4 + 2);
        const float4 x3 = __ldg(X + i * 4 + 3);
        acc += fp8x4_dot_f4(w.x, x0) + fp8x4_dot_f4(w.y, x1) +
               fp8x4_dot_f4(w.z, x2) + fp8x4_dot_f4(w.w, x3);
    }
    acc = warp_reduce_sum_r(acc);
    if (lane == 0) {
        Y[row] = acc * __ldg(W_scales + row);
    }
}

__global__ void kernel_matmul_fp8_rowwise_gate_up_geglu_m1(
    const uint4* __restrict__ Wg, const float* __restrict__ Sg,
    const uint4* __restrict__ Wu, const float* __restrict__ Su,
    const float4* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* rg = Wg + static_cast<size_t>(row) * K16;
    const uint4* ru = Wu + static_cast<size_t>(row) * K16;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = lane; i < K16; i += 32) {
        const float4 x0 = __ldg(X + i * 4 + 0);
        const float4 x1 = __ldg(X + i * 4 + 1);
        const float4 x2 = __ldg(X + i * 4 + 2);
        const float4 x3 = __ldg(X + i * 4 + 3);
        const uint4 wg = __ldg(rg + i);
        const uint4 wu = __ldg(ru + i);
        acc_g += fp8x4_dot_f4(wg.x, x0) + fp8x4_dot_f4(wg.y, x1) +
                 fp8x4_dot_f4(wg.z, x2) + fp8x4_dot_f4(wg.w, x3);
        acc_u += fp8x4_dot_f4(wu.x, x0) + fp8x4_dot_f4(wu.y, x1) +
                 fp8x4_dot_f4(wu.z, x2) + fp8x4_dot_f4(wu.w, x3);
    }
    acc_g = warp_reduce_sum_r(acc_g);
    acc_u = warp_reduce_sum_r(acc_u);
    if (lane == 0) {
        const float vg = acc_g * __ldg(Sg + row);
        const float vu = acc_u * __ldg(Su + row);
        Y[row] = gelu_tanh_repacked(vg) * vu;
    }
}

__global__ void kernel_quantize_bf16_to_q4_g32(
    const __nv_bfloat16* __restrict__ src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    int N, int K) {
    // 1 warp per group of 32 elements -> ultra-simple and fast!
    const int n_grp = K >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_global = blockIdx.x * 4 + wid;
    if (g_global >= N * n_grp) return;

    const float v = __bfloat162float(__ldg(src + static_cast<size_t>(g_global) * 32 + lane));
    const float amax = warp_reduce_max_r(fabsf(v));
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

struct Top2Pair {
    float v1;
    int32_t i1;
    float v2;
    int32_t i2;
};

__device__ __forceinline__ void top2_insert(Top2Pair& p, float v, int32_t idx) {
    if (v > p.v1) {
        p.v2 = p.v1; p.i2 = p.i1;
        p.v1 = v;    p.i1 = idx;
    } else if (v > p.v2) {
        p.v2 = v;    p.i2 = idx;
    }
}

__device__ __forceinline__ void top2_merge(Top2Pair& dst, const Top2Pair& src) {
    if (src.i1 >= 0) top2_insert(dst, src.v1, src.i1);
    if (src.i2 >= 0) top2_insert(dst, src.v2, src.i2);
}

// Fused Assistant LM Head (N=262144, K=256, Q4_G32) + Block Top-2 Reduction!
// Reads 37.7 MB Q4_G32 ONCE, writes ZERO logits (only 4 KB block top-2s) -> ~0.15 ms/step!
__global__ void kernel_matmul_q4_g32_lm_top2_stage1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X_f32,
    Top2Pair* __restrict__ block_out,
    int N, int K) {
    // Specialized fast path for K = 256 (8 groups of 32)!
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 5;

    // Cooperatively quantize X_f32[0..K) into shared BlockQ8_1 (320 B for K=256!)
    __shared__ BlockQ8_1 s_x[8];
    for (int g = wid; g < n_grp; g += 4) {
        const float v = __ldg(X_f32 + (g << 5) + lane);
        const float amax = warp_reduce_max_r(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_reduce_sum_i32_r(q);
        s_x[g].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            s_x[g].d = d;
            s_x[g].s = d * static_cast<float>(sumi);
        }
    }
    __syncthreads();

    // 4 threads per row -> 32 rows per block iteration!
    const int row_in_blk = tid >> 2; // 0..31
    const int t = tid & 3;           // 0..3 (each thread handles 2 groups: g = t, t + 4)

    // Preload s_x[t] and s_x[t + 4] into registers ONCE across all ~32 row-blocks!
    const int* x0 = reinterpret_cast<const int*>(s_x[t].qs);
    const int* x1 = reinterpret_cast<const int*>(s_x[t + 4].qs);
    const int xa0 = x0[0], xa1 = x0[1], xa2 = x0[2], xa3 = x0[3];
    const int xa4 = x0[4], xa5 = x0[5], xa6 = x0[6], xa7 = x0[7];
    const float da = s_x[t].d, sa = -8.0f * s_x[t].s;
    const int xb0 = x1[0], xb1 = x1[1], xb2 = x1[2], xb3 = x1[3];
    const int xb4 = x1[4], xb5 = x1[5], xb6 = x1[6], xb7 = x1[7];
    const float db = s_x[t + 4].d, sb = -8.0f * s_x[t + 4].s;

    Top2Pair best{-1e30f, -1, -1e30f, -1};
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
                top2_insert(best, v, row);
            }
        }
    }

    // Reduce 32 row-leader threads (t == 0) in shared memory -> 1 Top2Pair per block!
    __shared__ Top2Pair s_top[32];
    if (t == 0) {
        s_top[row_in_blk] = best;
    }
    __syncthreads();
    if (tid == 0) {
        Top2Pair out = s_top[0];
        #pragma unroll
        for (int i = 1; i < 32; ++i) {
            top2_merge(out, s_top[i]);
        }
        block_out[blockIdx.x] = out;
    }
}

__global__ void kernel_top2_stage2(
    const Top2Pair* __restrict__ in_pairs,
    int n_blocks,
    int32_t* __restrict__ d_top1_a,
    int32_t* __restrict__ d_top1_b,
    int32_t* __restrict__ d_top2_out,
    float* __restrict__ d_margin_out) {
    __shared__ Top2Pair s_p[256];
    const int tid = threadIdx.x;
    s_p[tid] = (tid < n_blocks) ? in_pairs[tid] : Top2Pair{-1e30f, -1, -1e30f, -1};
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            top2_merge(s_p[tid], s_p[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        const Top2Pair r = s_p[0];
        if (d_top1_a) *d_top1_a = r.i1;
        if (d_top1_b) *d_top1_b = r.i1;
        if (d_top2_out) *d_top2_out = (r.i2 >= 0) ? r.i2 : r.i1;
        if (d_margin_out) *d_margin_out = r.v1 - r.v2;
    }
}

// Fused Assistant FP8 LM Head (N=262144, K=256) + Block Top-2 Reduction (ZERO logits write, full FP8 precision!)
__global__ void kernel_matmul_fp8_lm_top2_stage1(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float* __restrict__ X_f32,
    Top2Pair* __restrict__ block_out,
    int N) {
    const int tid = threadIdx.x; // 0..127 (4 warps)
    __shared__ float4 s_x[64];   // 256 floats = 1 KB!
    if (tid < 64) {
        s_x[tid] = __ldg(reinterpret_cast<const float4*>(X_f32) + tid);
    }
    __syncthreads();

    // 8 threads per row (each thread processes 2 uint4 = 32 FP8 weights -> 16 rows/block iteration!)
    const int row_in_blk = tid >> 3; // 0..15
    const int t = tid & 7;           // 0..7 -> uint4 indices t and t+8
    const float4 xa0 = s_x[t * 4 + 0], xa1 = s_x[t * 4 + 1], xa2 = s_x[t * 4 + 2], xa3 = s_x[t * 4 + 3];
    const float4 xb0 = s_x[(t + 8) * 4 + 0], xb1 = s_x[(t + 8) * 4 + 1], xb2 = s_x[(t + 8) * 4 + 2], xb3 = s_x[(t + 8) * 4 + 3];

    Top2Pair best{-1e30f, -1, -1e30f, -1};
    const int n_row_blks = (N + 15) >> 4;
    for (int rb = blockIdx.x; rb < n_row_blks; rb += gridDim.x) {
        const int row = (rb << 4) + row_in_blk;
        if (row < N) {
            const uint4* wp = W_fp8 + static_cast<size_t>(row) * 16;
            const uint4 wa = __ldg(wp + t);
            const uint4 wb = __ldg(wp + t + 8);
            float v = fp8x4_dot_f4(wa.x, xa0) + fp8x4_dot_f4(wa.y, xa1) +
                      fp8x4_dot_f4(wa.z, xa2) + fp8x4_dot_f4(wa.w, xa3) +
                      fp8x4_dot_f4(wb.x, xb0) + fp8x4_dot_f4(wb.y, xb1) +
                      fp8x4_dot_f4(wb.z, xb2) + fp8x4_dot_f4(wb.w, xb3);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (t == 0) {
                top2_insert(best, v * __ldg(W_scales + row), row);
            }
        }
    }

    __shared__ Top2Pair s_top[16];
    if (t == 0) s_top[row_in_blk] = best;
    __syncthreads();
    if (tid == 0) {
        Top2Pair out = s_top[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) top2_merge(out, s_top[i]);
        block_out[blockIdx.x] = out;
    }
}

// Fused pre_proj: reads X0[K_half] and X1[K_half] directly (eliminates concat_last_dim launch & write!)
__global__ void kernel_matmul_fp8_rowwise_concat2_m1(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float4* __restrict__ X0,
    const float4* __restrict__ X1,
    float* __restrict__ Y,
    int N, int K_half) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int Kh16 = K_half >> 4;
    const int K16 = Kh16 << 1;
    const uint4* wrow = W_fp8 + static_cast<size_t>(row) * K16;
    float acc = 0.0f;
    for (int i = lane; i < K16; i += 32) {
        const uint4 w = __ldg(wrow + i);
        const float4* xp = (i < Kh16) ? (X0 + i * 4) : (X1 + (i - Kh16) * 4);
        acc += fp8x4_dot_f4(w.x, __ldg(xp + 0)) + fp8x4_dot_f4(w.y, __ldg(xp + 1)) +
               fp8x4_dot_f4(w.z, __ldg(xp + 2)) + fp8x4_dot_f4(w.w, __ldg(xp + 3));
    }
    acc = warp_reduce_sum_r(acc);
    if (lane == 0) Y[row] = acc * __ldg(W_scales + row);
}

// Fused RMSNorm(K=256) + FP8 GEMV (16 threads/row -> 8 rows/block, 2x warp utilization + 0 rms_norm launches!)
__global__ void kernel_matmul_fp8_rowwise_rmsnorm256_m1(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int N) {
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Cooperatively load & RMSNorm X[256] into 1 KB shared memory!
    __shared__ float s_x[256];
    __shared__ float s_ss[4];
    const float v0 = __ldg(X + tid);
    const float v1 = __ldg(X + tid + 128);
    float ss = warp_reduce_sum_r(v0 * v0 + v1 * v1);
    if (lane == 0) s_ss[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
    s_x[tid]       = v0 * inv_rms * __ldg(norm_w + tid);
    s_x[tid + 128] = v1 * inv_rms * __ldg(norm_w + tid + 128);
    __syncthreads();

    // 16 threads per row (K16 = 16 -> 1 uint4 load per thread, 8 rows per block!)
    const int row_in_blk = tid >> 4; // 0..7
    const int t = tid & 15;          // 0..15
    const int row = blockIdx.x * 8 + row_in_blk;
    if (row >= N) return;

    const uint4 w = __ldg(W_fp8 + static_cast<size_t>(row) * 16 + t);
    const float4* sx4 = reinterpret_cast<const float4*>(s_x) + t * 4;
    float acc = fp8x4_dot_f4(w.x, sx4[0]) + fp8x4_dot_f4(w.y, sx4[1]) +
                fp8x4_dot_f4(w.z, sx4[2]) + fp8x4_dot_f4(w.w, sx4[3]);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (t == 0) Y[row] = acc * __ldg(W_scales + row);
}

// Fused RMSNorm(K=256) + FP8 Gate+Up+GeGLU (16 threads/row -> 8 rows/block, 2x warp utilization!)
__global__ void kernel_matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_m1(
    const uint4* __restrict__ Wg, const float* __restrict__ Sg,
    const uint4* __restrict__ Wu, const float* __restrict__ Su,
    const float* __restrict__ X,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y,
    int N) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_x[256];
    __shared__ float s_ss[4];
    const float v0 = __ldg(X + tid);
    const float v1 = __ldg(X + tid + 128);
    float ss = warp_reduce_sum_r(v0 * v0 + v1 * v1);
    if (lane == 0) s_ss[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3]) * (1.0f / 256.0f) + eps);
    s_x[tid]       = v0 * inv_rms * __ldg(norm_w + tid);
    s_x[tid + 128] = v1 * inv_rms * __ldg(norm_w + tid + 128);
    __syncthreads();

    const int row_in_blk = tid >> 4;
    const int t = tid & 15;
    const int row = blockIdx.x * 8 + row_in_blk;
    if (row >= N) return;

    const uint4 wg = __ldg(Wg + static_cast<size_t>(row) * 16 + t);
    const uint4 wu = __ldg(Wu + static_cast<size_t>(row) * 16 + t);
    const float4* sx4 = reinterpret_cast<const float4*>(s_x) + t * 4;
    const float4 x0 = sx4[0], x1 = sx4[1], x2 = sx4[2], x3 = sx4[3];
    float acc_g = fp8x4_dot_f4(wg.x, x0) + fp8x4_dot_f4(wg.y, x1) +
                  fp8x4_dot_f4(wg.z, x2) + fp8x4_dot_f4(wg.w, x3);
    float acc_u = fp8x4_dot_f4(wu.x, x0) + fp8x4_dot_f4(wu.y, x1) +
                  fp8x4_dot_f4(wu.z, x2) + fp8x4_dot_f4(wu.w, x3);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, off);
    }
    if (t == 0) {
        const float vg = acc_g * __ldg(Sg + row);
        const float vu = acc_u * __ldg(Su + row);
        Y[row] = gelu_tanh_repacked(vg) * vu;
    }
}

// ============================================================================
// Batched B-Wide (B <= 8) L2-Pinned Assistant Branch Expansion Kernels!
// Reads 10.9 MiB FP8 layers + 37.7 MiB Q4_G32 LM Head ONCE across all B sibling branches!
// ============================================================================
template <int B_MAX>
__global__ void kernel_matmul_fp8_rowwise_batched_anyk(
    const uint4* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float4* __restrict__ X,
    float* __restrict__ Y,
    int B, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int K16 = K >> 4;
    const int K4 = K >> 2;
    const uint4* wrow = W_fp8 + static_cast<size_t>(row) * K16;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    for (int i = lane; i < K16; i += 32) {
        const uint4 w = __ldg(wrow + i);
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float4* xb = X + static_cast<size_t>(b) * K4 + i * 4;
                acc[b] += fp8x4_dot_f4(w.x, __ldg(xb + 0)) + fp8x4_dot_f4(w.y, __ldg(xb + 1)) +
                          fp8x4_dot_f4(w.z, __ldg(xb + 2)) + fp8x4_dot_f4(w.w, __ldg(xb + 3));
            }
        }
    }
    const float sc = __ldg(W_scales + row);
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float v = warp_reduce_sum_r(acc[b]);
            if (lane == 0) Y[static_cast<size_t>(b) * N + row] = v * sc;
        }
    }
}

template <int B_MAX>
__global__ void kernel_matmul_fp8_rowwise_gate_up_geglu_batched(
    const uint4* __restrict__ Wg, const float* __restrict__ Sg,
    const uint4* __restrict__ Wu, const float* __restrict__ Su,
    const float4* __restrict__ X,
    float* __restrict__ Y,
    int B, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int K16 = K >> 4;
    const int K4 = K >> 2;
    const uint4* rg = Wg + static_cast<size_t>(row) * K16;
    const uint4* ru = Wu + static_cast<size_t>(row) * K16;
    float acc_g[B_MAX], acc_u[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

    for (int i = lane; i < K16; i += 32) {
        const uint4 wg = __ldg(rg + i);
        const uint4 wu = __ldg(ru + i);
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float4* xb = X + static_cast<size_t>(b) * K4 + i * 4;
                const float4 x0 = __ldg(xb + 0), x1 = __ldg(xb + 1), x2 = __ldg(xb + 2), x3 = __ldg(xb + 3);
                acc_g[b] += fp8x4_dot_f4(wg.x, x0) + fp8x4_dot_f4(wg.y, x1) +
                            fp8x4_dot_f4(wg.z, x2) + fp8x4_dot_f4(wg.w, x3);
                acc_u[b] += fp8x4_dot_f4(wu.x, x0) + fp8x4_dot_f4(wu.y, x1) +
                            fp8x4_dot_f4(wu.z, x2) + fp8x4_dot_f4(wu.w, x3);
            }
        }
    }
    const float sg = __ldg(Sg + row);
    const float su = __ldg(Su + row);
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            const float vg = warp_reduce_sum_r(acc_g[b]) * sg;
            const float vu = warp_reduce_sum_r(acc_u[b]) * su;
            if (lane == 0) Y[static_cast<size_t>(b) * N + row] = gelu_tanh_repacked(vg) * vu;
        }
    }
}

// Batched B-wide Q4_G32 Assistant LM Head (N=262144, K=256) + Fused Top-1 Argmax!
// Reads 37.7 MB Q4_G32 ONCE across all B branches -> ~0.16 ms for B=4 branches!
template <int B_MAX>
__global__ void kernel_matmul_q4_g32_lm_top1_batched_stage1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const float* __restrict__ X_f32,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int B, int N) {
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Quantize all B rows of X_f32[B, 256] into shared BlockQ8_1 (B=4 -> 1,280 B!)
    __shared__ BlockQ8_1 s_x[B_MAX][8];
    for (int bg = wid; bg < B * 8; bg += 4) {
        const int b = bg >> 3;
        const int g = bg & 7;
        const float v = __ldg(X_f32 + static_cast<size_t>(b) * 256 + (g << 5) + lane);
        const float amax = warp_reduce_max_r(fabsf(v));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_reduce_sum_i32_r(q);
        s_x[b][g].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            s_x[b][g].d = d;
            s_x[b][g].s = d * static_cast<float>(sumi);
        }
    }
    __syncthreads();

    const int row_in_blk = tid >> 2; // 0..31
    const int t = tid & 3;           // 0..3 (groups t and t+4)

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

            const int qa0 = static_cast<int>(qa.x & 0x0F0F0F0Fu);
            const int qa1 = static_cast<int>(qa.y & 0x0F0F0F0Fu);
            const int qa2 = static_cast<int>(qa.z & 0x0F0F0F0Fu);
            const int qa3 = static_cast<int>(qa.w & 0x0F0F0F0Fu);
            const int qa4 = static_cast<int>((qa.x >> 4) & 0x0F0F0F0Fu);
            const int qa5 = static_cast<int>((qa.y >> 4) & 0x0F0F0F0Fu);
            const int qa6 = static_cast<int>((qa.z >> 4) & 0x0F0F0F0Fu);
            const int qa7 = static_cast<int>((qa.w >> 4) & 0x0F0F0F0Fu);

            const int qb0 = static_cast<int>(qb.x & 0x0F0F0F0Fu);
            const int qb1 = static_cast<int>(qb.y & 0x0F0F0F0Fu);
            const int qb2 = static_cast<int>(qb.z & 0x0F0F0F0Fu);
            const int qb3 = static_cast<int>(qb.w & 0x0F0F0F0Fu);
            const int qb4 = static_cast<int>((qb.x >> 4) & 0x0F0F0F0Fu);
            const int qb5 = static_cast<int>((qb.y >> 4) & 0x0F0F0F0Fu);
            const int qb6 = static_cast<int>((qb.z >> 4) & 0x0F0F0F0Fu);
            const int qb7 = static_cast<int>((qb.w >> 4) & 0x0F0F0F0Fu);

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    const int* x0 = reinterpret_cast<const int*>(s_x[b][t].qs);
                    const int* x1 = reinterpret_cast<const int*>(s_x[b][t + 4].qs);
                    int dota = __dp4a(qa0, x0[0], 0);
                    dota     = __dp4a(qa1, x0[1], dota);
                    dota     = __dp4a(qa2, x0[2], dota);
                    dota     = __dp4a(qa3, x0[3], dota);
                    dota     = __dp4a(qa4, x0[4], dota);
                    dota     = __dp4a(qa5, x0[5], dota);
                    dota     = __dp4a(qa6, x0[6], dota);
                    dota     = __dp4a(qa7, x0[7], dota);

                    int dotb = __dp4a(qb0, x1[0], 0);
                    dotb     = __dp4a(qb1, x1[1], dotb);
                    dotb     = __dp4a(qb2, x1[2], dotb);
                    dotb     = __dp4a(qb3, x1[3], dotb);
                    dotb     = __dp4a(qb4, x1[4], dotb);
                    dotb     = __dp4a(qb5, x1[5], dotb);
                    dotb     = __dp4a(qb6, x1[6], dotb);
                    dotb     = __dp4a(qb7, x1[7], dotb);

                    float v = fmaf(wda, fmaf(s_x[b][t].d, __int2float_rn(dota), -8.0f * s_x[b][t].s),
                                   wdb * fmaf(s_x[b][t + 4].d, __int2float_rn(dotb), -8.0f * s_x[b][t + 4].s));
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (t == 0) argmax_update(bv[b], bi[b], v, row);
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
            argmax_update(best_v, best_i, s_bv[tid][i], s_bi[tid][i]);
        }
        block_vals[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_v;
        block_idxs[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best_i;
    }
}

__global__ void kernel_argmax_stage2_batch_dual(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_a,
    int32_t* __restrict__ out_b,
    int n_blocks) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? block_vals[static_cast<size_t>(tok) * n_blocks + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? block_idxs[static_cast<size_t>(tok) * n_blocks + tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            argmax_update(sv[tid], si[tid], sv[tid + stride], si[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (out_a) out_a[tok] = si[0];
        if (out_b) out_b[tok] = si[0];
    }
}

// Cached auto-tuned cublasLt FP8 plan (zero per-call descriptor/heuristic overhead!)
struct CachedFp8Plan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool out_is_f16_tmp = false;
    bool valid = false;
};

} // namespace

// ============================================================================
// Public Host Wrappers
// ============================================================================

size_t repacked_q4_k_bytes(int N, int K) {
    return static_cast<size_t>(N >> 4) * (K >> 8) * sizeof(SuperTileQ4K);
}

size_t repacked_q6_k_bytes(int N, int K) {
    return static_cast<size_t>(N >> 4) * (K >> 8) * sizeof(SuperTileQ6K);
}

void repack_q4_k(const void* src_q4k, void* dst_repacked, int N, int K, cudaStream_t stream,
                 float* d_fp8_scale_out) {
    if (N <= 0 || K <= 0) return;
    if (d_fp8_scale_out) {
        cudaMemsetAsync(d_fp8_scale_out, 0, sizeof(float), stream);
    }
    const int total_st = (N >> 4) * (K >> 8);
    kernel_repack_q4_k<<<total_st, 32, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<SuperTileQ4K*>(dst_repacked), N, K, d_fp8_scale_out);
    if (d_fp8_scale_out) {
        kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_fp8_scale_out);
    }
}

void repack_q6_k(const void* src_q6k, void* dst_repacked, int N, int K, cudaStream_t stream,
                 float* d_fp8_scale_out) {
    if (N <= 0 || K <= 0) return;
    if (d_fp8_scale_out) {
        cudaMemsetAsync(d_fp8_scale_out, 0, sizeof(float), stream);
    }
    const int total_st = (N >> 4) * (K >> 8);
    kernel_repack_q6_k<<<total_st, 32, 0, stream>>>(
        static_cast<const uint8_t*>(src_q6k), static_cast<SuperTileQ6K*>(dst_repacked), N, K, d_fp8_scale_out);
    if (d_fp8_scale_out) {
        kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_fp8_scale_out);
    }
}

void get_rows_repacked_q6_k(const void* repacked_table, const int32_t* d_ids, float* out,
                            int n_rows, int N, int K, float scale, cudaStream_t stream) {
    if (n_rows <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(K >> 8));
    kernel_get_rows_repacked_q6_k<<<grid, 32, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(repacked_table), d_ids, out, n_rows, K, scale);
}

void dequant_repacked_q6_k_to_f16(const void* W_repacked, void* dst_f16, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q6_k_to_f16<<<total_st, 32, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked), static_cast<__half*>(dst_f16), N, K);
}

void quantize_f32_to_q8_k(const float* X, BlockQ8_K* out, int M, int K, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    kernel_quantize_f32_to_q8_k<<<M * (K >> 8), 256, 0, stream>>>(X, out, M * (K >> 8));
}

void quantize_f16_to_q8_k(const void* X_f16, BlockQ8_K* out, int M, int K, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    kernel_quantize_f16_to_q8_k<<<M * (K >> 8), 256, 0, stream>>>(
        static_cast<const __half*>(X_f16), out, M * (K >> 8));
}

void rms_norm_to_q8_k(const float* x, const float* weight, BlockQ8_K* out_q8k,
                      int M, int K, float eps, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    kernel_rms_norm_to_q8_k<<<M, 256, 0, stream>>>(x, weight, out_q8k, M, K, eps);
}

void matmul_repacked_q4_k_q8_1(const void* W_repacked,
                               const BlockQ8_1* X_q8,
                               void* Y_out,
                               bool y_is_f16,
                               int M, int N, int K,
                               cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* tiles = static_cast<const SuperTileQ4K*>(W_repacked);
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;

    if (M == 1 && !y_is_f16) {
        if (n_super >= 4) {
            kernel_gemv_repacked_q4_k_m1_splitk<<<n_tiles, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), N, K);
        } else {
            kernel_gemv_repacked_q4_k_m1_smallk<<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), N, K);
        }
        return;
    }
    if (M <= 8 && !y_is_f16) {
        if (n_super >= 4) {
            kernel_gemm_repacked_q4_k_tc_small_m_splitk<1><<<n_tiles, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        } else {
            kernel_gemm_repacked_q4_k_tc_small_m_smallk<1><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        }
        return;
    }
    if (M <= 16 && !y_is_f16) {
        if (n_super >= 4) {
            kernel_gemm_repacked_q4_k_tc_small_m_splitk<2><<<n_tiles, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        } else {
            kernel_gemm_repacked_q4_k_tc_small_m_smallk<2><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        }
        return;
    }
    if (M <= 24 && !y_is_f16) {
        if (n_super >= 4) {
            kernel_gemm_repacked_q4_k_tc_small_m_splitk<3><<<n_tiles, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        } else {
            kernel_gemm_repacked_q4_k_tc_small_m_smallk<3><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        }
        return;
    }
    if (M <= 32 && !y_is_f16) {
        if (n_super >= 4) {
            kernel_gemm_repacked_q4_k_tc_small_m_splitk<4><<<n_tiles, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        } else {
            kernel_gemm_repacked_q4_k_tc_small_m_smallk<4><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, X_q8, static_cast<float*>(Y_out), M, N, K);
        }
        return;
    }
    const int k_sub = K >> 5;
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int bm = std::min(32, M - m0);
        kernel_gemm_repacked_q4_k_tc_small_m_splitk<4><<<n_tiles, 128, 0, stream>>>(
            tiles, X_q8 + static_cast<size_t>(m0) * k_sub,
            static_cast<float*>(Y_out) + static_cast<size_t>(m0) * N, bm, N, K);
    }
}

void matmul_repacked_q4_k_q8_k(const void* W_repacked,
                               const BlockQ8_K* X_q8k,
                               void* Y_out,
                               bool y_is_f16,
                               int M, int N, int K,
                               cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* tiles = static_cast<const SuperTileQ4K*>(W_repacked);
    const int n_tiles = N >> 4;
    dim3 grid(static_cast<unsigned>((n_tiles + 7) / 8), static_cast<unsigned>((M + 63) / 64));
    if (y_is_f16) {
        kernel_gemm_repacked_q4_k_q8k_prefill<true><<<grid, 256, 0, stream>>>(
            tiles, X_q8k, Y_out, M, N, K);
    } else {
        kernel_gemm_repacked_q4_k_q8k_prefill<false><<<grid, 256, 0, stream>>>(
            tiles, X_q8k, Y_out, M, N, K);
    }
}

void matmul_repacked_q4_k_gate_up_geglu_q8_1(const void* W_gate_repacked,
                                             const void* W_up_repacked,
                                             const BlockQ8_1* X_q8,
                                             float* Y_f32,
                                             BlockQ8_1* Y_q8,
                                             int M, int N, int K,
                                             cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* gt = static_cast<const SuperTileQ4K*>(W_gate_repacked);
    const auto* ut = static_cast<const SuperTileQ4K*>(W_up_repacked);

    if (M == 1) {
        const int blocks = N >> 5; // 1 block = 32 rows (4 warps, contiguous stride-1 K stream!)
        kernel_repacked_q4_k_gate_up_geglu_m1_splitk<<<blocks, 128, 0, stream>>>(
            gt, ut, X_q8, Y_f32, Y_q8, N, K);
        return;
    }
    const int n_tiles = N >> 4;
    if (M <= 8) {
        kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<1><<<n_tiles, 128, 0, stream>>>(
            gt, ut, X_q8, Y_f32, M, N, K);
    } else if (M <= 16) {
        kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<2><<<n_tiles, 128, 0, stream>>>(
            gt, ut, X_q8, Y_f32, M, N, K);
    } else if (M <= 24) {
        kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<3><<<n_tiles, 128, 0, stream>>>(
            gt, ut, X_q8, Y_f32, M, N, K);
    } else {
        kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<4><<<n_tiles, 128, 0, stream>>>(
            gt, ut, X_q8, Y_f32, M, N, K);
    }
    if (Y_q8) {
        quantize_f32_to_q8_1(Y_f32, Y_q8, M, N, stream);
    }
}

void matmul_repacked_q6_k_q8_1_m1_argmax(const void* W_repacked,
                                         const BlockQ8_1* X_q8,
                                         int32_t* d_out_id,
                                         void* d_scratch,
                                         int N, int K,
                                         cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    constexpr int NBLK = 240; // Exact 10 blocks/SM on RTX 4060 (24 SMs) -> 0 wave tail!
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK);
    kernel_gemv_repacked_q6_k_m1_argmax_stage1<<<NBLK, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked), X_q8, b_vals, b_idxs, N, K);
    kernel_argmax_stage2_batch<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_out_id, NBLK);
}

void matmul_q4_g32_q8_1_m1_argmax(const void* W_qs,
                                  const void* W_scales_f16,
                                  const BlockQ8_1* X_q8,
                                  int32_t* d_out_id,
                                  void* d_scratch,
                                  int N, int K,
                                  cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    constexpr int NBLK = 240;
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK);
    kernel_matmul_q4_g32_q8_1_m1_argmax_stage1<<<NBLK, 128, 0, stream>>>(
        static_cast<const uint4*>(W_qs), static_cast<const __half*>(W_scales_f16),
        X_q8, b_vals, b_idxs, N, K);
    kernel_argmax_stage2_batch<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_out_id, NBLK);
}

void matmul_repacked_q6_k_f16_argmax(const void* W_repacked,
                                     const void* X_f16,
                                     int32_t* d_out_ids,
                                     void* d_scratch,
                                     int M, int N, int K,
                                     cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 32) return;
    constexpr int NBLK = 240;
    const auto* tiles = static_cast<const SuperTileQ6K*>(W_repacked);
    const auto* xf16 = static_cast<const __half*>(X_f16);
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + static_cast<size_t>(M) * NBLK);
    if (M <= 8) {
        kernel_gemm_repacked_q6_k_tc_small_m_argmax_stage1<1><<<NBLK, 128, 0, stream>>>(
            tiles, xf16, b_vals, b_idxs, M, N, K);
    } else if (M <= 16) {
        kernel_gemm_repacked_q6_k_tc_small_m_argmax_stage1<2><<<NBLK, 128, 0, stream>>>(
            tiles, xf16, b_vals, b_idxs, M, N, K);
    } else {
        // BN_TILES=4 (power-of-2 stride 32) is 0.64 ms faster than BN_TILES=3 even for M=24!
        kernel_gemm_repacked_q6_k_tc_small_m_argmax_stage1<4><<<NBLK, 128, 0, stream>>>(
            tiles, xf16, b_vals, b_idxs, M, N, K);
    }
    kernel_argmax_stage2_batch<<<M, 256, 0, stream>>>(b_vals, b_idxs, d_out_ids, NBLK);
}

void matmul_repacked_q6_k_q8_1_m1(const void* W_repacked,
                                  const BlockQ8_1* X_q8,
                                  float* Y,
                                  int N, int K,
                                  float softcap,
                                  cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const auto* tiles = static_cast<const SuperTileQ6K*>(W_repacked);
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    if (N <= 16384 && n_super >= 4) {
        kernel_gemv_repacked_q6_k_m1_splitk<<<n_tiles, 128, 0, stream>>>(
            tiles, X_q8, Y, N, K, softcap);
    } else {
        kernel_gemv_repacked_q6_k_m1_wide<<<(n_tiles + 3) / 4, 128, 0, stream>>>(
            tiles, X_q8, Y, N, K, softcap);
    }
}

void matmul_repacked_q6_k_f16(const void* W_repacked,
                              const void* X_f16,
                              void* Y_out,
                              bool y_is_f16,
                              int M, int N, int K,
                              float softcap,
                              cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* tiles = static_cast<const SuperTileQ6K*>(W_repacked);
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const bool use_splitk = (N <= 16384 && n_super >= 4);

    if (M <= 8 && !y_is_f16) {
        if (use_splitk) {
            kernel_gemm_repacked_q6_k_tc_small_m<1, true><<<n_tiles, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        } else {
            kernel_gemm_repacked_q6_k_tc_small_m<1, false><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        }
        return;
    }
    if (M <= 16 && !y_is_f16) {
        if (use_splitk) {
            kernel_gemm_repacked_q6_k_tc_small_m<2, true><<<n_tiles, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        } else {
            kernel_gemm_repacked_q6_k_tc_small_m<2, false><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        }
        return;
    }
    if (M <= 24 && !y_is_f16) {
        if (use_splitk) {
            kernel_gemm_repacked_q6_k_tc_small_m<3, true><<<n_tiles, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        } else {
            kernel_gemm_repacked_q6_k_tc_small_m<3, false><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        }
        return;
    }
    if (M <= 32 && !y_is_f16) {
        if (use_splitk) {
            kernel_gemm_repacked_q6_k_tc_small_m<4, true><<<n_tiles, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        } else {
            kernel_gemm_repacked_q6_k_tc_small_m<4, false><<<(n_tiles + 3) / 4, 128, 0, stream>>>(
                tiles, static_cast<const __half*>(X_f16), static_cast<float*>(Y_out), M, N, K, softcap);
        }
        return;
    }

    dim3 grid(static_cast<unsigned>((n_tiles + 3) / 4), static_cast<unsigned>((M + 63) / 64));
    if (y_is_f16) {
        kernel_gemm_repacked_q6_k_tc_prefill<true><<<grid, 128, 0, stream>>>(
            tiles, static_cast<const __half*>(X_f16), Y_out, M, N, K);
    } else {
        kernel_gemm_repacked_q6_k_tc_prefill<false><<<grid, 128, 0, stream>>>(
            tiles, static_cast<const __half*>(X_f16), Y_out, M, N, K);
    }
}

void dequant_repacked_q4_k_to_fp8(const void* W_repacked, void* dst_fp8, const float* d_w_scale,
                                  int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q4_k_to_fp8<<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ4K*>(W_repacked), static_cast<__nv_fp8_e4m3*>(dst_fp8), d_w_scale, N, K);
}

void dequant_repacked_q6_k_to_fp8(const void* W_repacked, void* dst_fp8, const float* d_w_scale,
                                  int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q6_k_to_fp8<<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked), static_cast<__nv_fp8_e4m3*>(dst_fp8), d_w_scale, N, K);
}

void quantize_bf16_to_fp8_tensor(const void* src_bf16, void* dst_fp8, float* d_scale_out,
                                 int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    cudaMemsetAsync(d_scale_out, 0, sizeof(float), stream);
    const int blocks = static_cast<int>(std::min<int64_t>(256, ((n >> 2) + 255) / 256));
    kernel_amax_bf16<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), d_scale_out, n);
    kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_scale_out);
    kernel_bf16_to_fp8_scaled<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_fp8_e4m3*>(dst_fp8), d_scale_out, n);
}

void quantize_f32_to_fp8_tensor(const float* src_f32, void* dst_fp8, float* d_scale_out,
                                int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    cudaMemsetAsync(d_scale_out, 0, sizeof(float), stream);
    const int blocks = static_cast<int>(std::min<int64_t>(256, ((n >> 2) + 255) / 256));
    kernel_amax_f32<<<std::max(1, blocks), 256, 0, stream>>>(src_f32, d_scale_out, n);
    kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_scale_out);
    kernel_f32_to_fp8_scaled<<<std::max(1, blocks), 256, 0, stream>>>(
        src_f32, static_cast<__nv_fp8_e4m3*>(dst_fp8), d_scale_out, n);
}

void quantize_f16_to_fp8_tensor(const void* src_f16, void* dst_fp8, float* d_scale_out,
                                int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    cudaMemsetAsync(d_scale_out, 0, sizeof(float), stream);
    const int blocks = static_cast<int>(std::min<int64_t>(256, ((n >> 2) + 255) / 256));
    kernel_amax_f16<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<const __half*>(src_f16), d_scale_out, n);
    kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_scale_out);
    kernel_f16_to_fp8_scaled<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<const __half*>(src_f16), static_cast<__nv_fp8_e4m3*>(dst_fp8), d_scale_out, n);
}

void rms_norm_to_fp8_tensor(const float* x, const float* weight, void* dst_fp8,
                            float* d_scale_out, void* f16_tmp,
                            int M, int K, float eps, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    cudaMemsetAsync(d_scale_out, 0, sizeof(float), stream);
    kernel_rms_norm_to_f16_and_amax<<<M, 256, 0, stream>>>(
        x, weight, static_cast<__half*>(f16_tmp), d_scale_out, M, K, eps);
    kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_scale_out);
    const int64_t n = static_cast<int64_t>(M) * K;
    const int blocks = static_cast<int>(std::min<int64_t>(256, ((n >> 2) + 255) / 256));
    kernel_f16_to_fp8_scaled<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<const __half*>(f16_tmp), static_cast<__nv_fp8_e4m3*>(dst_fp8), d_scale_out, n);
}

void matmul_fp8_cublaslt(const void* W_fp8, const float* d_w_scale,
                         const void* X_fp8, const float* d_x_scale,
                         void* Y_out, bool y_is_f16,
                         int M, int N, int K,
                         void* workspace, size_t ws_bytes,
                         cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    static cublasLtHandle_t lt_handle = nullptr;
    if (!lt_handle) cublasLtCreate(&lt_handle);

    static std::unordered_map<uint64_t, CachedFp8Plan> cache;
    const bool scaled = (d_w_scale != nullptr || d_x_scale != nullptr);
    const uint64_t key = (static_cast<uint64_t>(M) << 42) ^ (static_cast<uint64_t>(N) << 22) ^
                         (static_cast<uint64_t>(K) << 2) ^ (y_is_f16 ? 2ULL : 0ULL) ^ (scaled ? 1ULL : 0ULL);
    auto& plan = cache[key];
    // Reserve up to 4 MiB for cublasLt workspace and keep any remainder for race-free F16->F32 temp if needed
    const size_t lt_ws_bytes = std::min<size_t>(ws_bytes, 4ULL * 1024 * 1024);
    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        int8_t fast_accum = 1;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
        if (d_w_scale) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
        }
        if (d_x_scale) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale, sizeof(d_x_scale));
        }

        cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M, K);

        const cudaDataType_t want_c = y_is_f16 ? CUDA_R_16F : CUDA_R_32F;
        cublasLtMatrixLayoutCreate(&plan.c_desc, want_c, N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));

        cublasLtMatmulHeuristicResult_t heurs[8]{};
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                       plan.c_desc, plan.c_desc, pref, 8, heurs, &returned);

        if (returned == 0 && !y_is_f16) {
            cublasLtMatrixLayoutDestroy(plan.c_desc);
            cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16F, N, M, N);
            plan.out_is_f16_tmp = true;
            cublasLtMatmulAlgoGetHeuristic(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                           plan.c_desc, plan.c_desc, pref, 8, heurs, &returned);
        }
        cublasLtMatmulPreferenceDestroy(pref);

        if (returned > 0) {
            plan.algo = heurs[0].algo;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (returned > 1 && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                const float alpha = 1.0f, beta = 0.0f;
                void* tune_y = plan.out_is_f16_tmp
                                   ? (static_cast<uint8_t*>(workspace) + lt_ws_bytes)
                                   : Y_out;
                const bool can_tune = !plan.out_is_f16_tmp ||
                                      (ws_bytes >= lt_ws_bytes + static_cast<size_t>(M) * N * sizeof(__half));
                if (can_tune) {
                    float best_ms = 1e30f;
                    int best_idx = 0;
                    const int n_try = std::min(returned, 3);
                    cudaEvent_t ev0, ev1;
                    cudaEventCreate(&ev0);
                    cudaEventCreate(&ev1);
                    for (int h = 0; h < n_try; ++h) {
                        if (heurs[h].workspaceSize > lt_ws_bytes) continue;
                        cublasStatus_t st = cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                                                           W_fp8, plan.a_desc, X_fp8, plan.b_desc,
                                                           &beta, tune_y, plan.c_desc, tune_y, plan.c_desc,
                                                           &heurs[h].algo, workspace, lt_ws_bytes, stream);
                        if (st != CUBLAS_STATUS_SUCCESS) continue;
                        cudaEventRecord(ev0, stream);
                        for (int it = 0; it < 2; ++it) {
                            cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                                           W_fp8, plan.a_desc, X_fp8, plan.b_desc,
                                           &beta, tune_y, plan.c_desc, tune_y, plan.c_desc,
                                           &heurs[h].algo, workspace, lt_ws_bytes, stream);
                        }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < best_ms) {
                            best_ms = ms;
                            best_idx = h;
                        }
                    }
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                    plan.algo = heurs[best_idx].algo;
                }
            }
            plan.valid = true;
            if (sonic_profile_env_enabled()) {
                std::printf("[FP8-PLAN] M=%d N=%d K=%d f16=%d out_tmp=%d returned=%d\n",
                            M, N, K, y_is_f16 ? 1 : 0, plan.out_is_f16_tmp ? 1 : 0, returned);
            }
        }
    }
    if (plan.valid) {
        if (d_w_scale) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
        }
        if (d_x_scale) {
            cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale, sizeof(d_x_scale));
        }
        const float alpha = 1.0f, beta = 0.0f;
        if (plan.out_is_f16_tmp) {
            __half* y_tmp = reinterpret_cast<__half*>(static_cast<uint8_t*>(workspace) + lt_ws_bytes);
            cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                           W_fp8, plan.a_desc, X_fp8, plan.b_desc,
                           &beta, y_tmp, plan.c_desc, y_tmp, plan.c_desc,
                           &plan.algo, workspace, lt_ws_bytes, stream);
            cast_f16_to_f32(y_tmp, static_cast<float*>(Y_out), static_cast<int64_t>(M) * N, stream);
        } else {
            cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                           W_fp8, plan.a_desc, X_fp8, plan.b_desc,
                           &beta, Y_out, plan.c_desc, Y_out, plan.c_desc,
                           &plan.algo, workspace, lt_ws_bytes, stream);
        }
    }
}

void geglu_f16_to_fp8_tensor(void* gate_f16, const void* up_f16, void* dst_fp8,
                             float* d_scale_out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    cudaMemsetAsync(d_scale_out, 0, sizeof(float), stream);
    const int blocks = static_cast<int>(std::min<int64_t>(256, ((n >> 2) + 255) / 256));
    kernel_geglu_f16_inplace_and_amax<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<__half*>(gate_f16), static_cast<const __half*>(up_f16), d_scale_out, n);
    kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_scale_out);
    kernel_f16_to_fp8_scaled<<<std::max(1, blocks), 256, 0, stream>>>(
        static_cast<const __half*>(gate_f16), static_cast<__nv_fp8_e4m3*>(dst_fp8), d_scale_out, n);
}

void gelu_mul_f32_to_fp8_tensor(float* x_inout, const float* mul_src, void* dst_fp8,
                                float* d_scale_out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    cudaMemsetAsync(d_scale_out, 0, sizeof(float), stream);
    const int blocks = static_cast<int>(std::min<int64_t>(256, ((n >> 2) + 255) / 256));
    kernel_gelu_mul_f32_inplace_and_amax<<<std::max(1, blocks), 256, 0, stream>>>(
        x_inout, mul_src, d_scale_out, n);
    kernel_finalize_fp8_scale<<<1, 1, 0, stream>>>(d_scale_out);
    kernel_f32_to_fp8_scaled<<<std::max(1, blocks), 256, 0, stream>>>(
        x_inout, static_cast<__nv_fp8_e4m3*>(dst_fp8), d_scale_out, n);
}

void matmul_repacked_q4_k_qkv_tc_small_m(const void* Wq_repacked, int Nq, float* Yq,
                                         const void* Wk_repacked, int Nk, float* Yk,
                                         const void* Wv_repacked, int Nv, float* Yv,
                                         const BlockQ8_1* X_q8, int M, int K, cudaStream_t stream) {
    const int nt_q = Nq >> 4;
    const int nt_k = Nk >> 4;
    const int nt_v = (Wv_repacked && Nv > 0) ? (Nv >> 4) : 0;
    const int total = nt_q + nt_k + nt_v;
    if (total <= 0 || M <= 0 || K <= 0 || M > 32) return;
    const auto* wq = static_cast<const SuperTileQ4K*>(Wq_repacked);
    const auto* wk = static_cast<const SuperTileQ4K*>(Wk_repacked);
    const auto* wv = static_cast<const SuperTileQ4K*>(Wv_repacked);
    if (M <= 8) {
        kernel_gemm_repacked_q4_k_qkv_tc_small_m<1><<<total, 128, 0, stream>>>(
            wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    } else if (M <= 16) {
        kernel_gemm_repacked_q4_k_qkv_tc_small_m<2><<<total, 128, 0, stream>>>(
            wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    } else if (M <= 24) {
        kernel_gemm_repacked_q4_k_qkv_tc_small_m<3><<<total, 128, 0, stream>>>(
            wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    } else {
        kernel_gemm_repacked_q4_k_qkv_tc_small_m<4><<<total, 128, 0, stream>>>(
            wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    }
}

void matmul_repacked_q4_k_gate_up_geglu_direct_small_m(const void* W_gate_repacked,
                                                       const void* W_up_repacked,
                                                       const BlockQ8_1* X_q8,
                                                       void* Y_f16_out,
                                                       BlockQ8_1* Y_q8_out,
                                                       int M, int N, int K,
                                                       cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 32) return;
    const auto* gt = static_cast<const SuperTileQ4K*>(W_gate_repacked);
    const auto* ut = static_cast<const SuperTileQ4K*>(W_up_repacked);
    if (Y_q8_out) {
        const int blocks = N >> 5;
        if (M <= 8) {
            kernel_repacked_q4_k_gate_up_geglu_to_q8_1_tc_small_m<1><<<blocks, 128, 0, stream>>>(
                gt, ut, X_q8, Y_q8_out, M, N, K);
        } else if (M <= 16) {
            kernel_repacked_q4_k_gate_up_geglu_to_q8_1_tc_small_m<2><<<blocks, 128, 0, stream>>>(
                gt, ut, X_q8, Y_q8_out, M, N, K);
        } else if (M <= 24) {
            kernel_repacked_q4_k_gate_up_geglu_to_q8_1_tc_small_m<3><<<blocks, 128, 0, stream>>>(
                gt, ut, X_q8, Y_q8_out, M, N, K);
        } else {
            kernel_repacked_q4_k_gate_up_geglu_to_q8_1_tc_small_m<4><<<blocks, 128, 0, stream>>>(
                gt, ut, X_q8, Y_q8_out, M, N, K);
        }
        return;
    }
    if (Y_f16_out) {
        const int n_tiles = N >> 4;
        if (M <= 8) {
            kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<1, true><<<n_tiles, 128, 0, stream>>>(
                gt, ut, X_q8, Y_f16_out, M, N, K);
        } else if (M <= 16) {
            kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<2, true><<<n_tiles, 128, 0, stream>>>(
                gt, ut, X_q8, Y_f16_out, M, N, K);
        } else if (M <= 24) {
            kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<3, true><<<n_tiles, 128, 0, stream>>>(
                gt, ut, X_q8, Y_f16_out, M, N, K);
        } else {
            kernel_repacked_q4_k_gate_up_geglu_tc_small_m_splitk<4, true><<<n_tiles, 128, 0, stream>>>(
                gt, ut, X_q8, Y_f16_out, M, N, K);
        }
    }
}

void ple_gate_gelu_mul_small_m(const void* W_ple_gate_repacked,
                               const BlockQ8_1* X_q8,
                               const float* ple_il,
                               void* Y_f16_out,
                               BlockQ8_1* Y_q8_out,
                               int M, int N, int K,
                               cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 32) return;
    dim3 grid(static_cast<unsigned>(N >> 5), static_cast<unsigned>((M + 7) >> 3));
    const auto* wt = static_cast<const SuperTileQ4K*>(W_ple_gate_repacked);
    if (Y_q8_out) {
        kernel_ple_gate_gelu_mul_small_m<false><<<grid, 128, 0, stream>>>(
            wt, X_q8, ple_il, Y_q8_out, M, N, K);
    } else if (Y_f16_out) {
        kernel_ple_gate_gelu_mul_small_m<true><<<grid, 128, 0, stream>>>(
            wt, X_q8, ple_il, Y_f16_out, M, N, K);
    }
}

void matmul_bf16_tc(cublasHandle_t cublas,
                    const void* W_bf16,
                    const float* X_f32,
                    void* x_bf16_scratch,
                    float* Y_f32,
                    int M, int N, int K,
                    cudaStream_t stream) {
    if (!cublas || M <= 0 || N <= 0 || K <= 0) return;
    const int64_t n_x = static_cast<int64_t>(M) * K;
    kernel_cast_f32_to_bf16<<<static_cast<int>((n_x + 255) / 256), 256, 0, stream>>>(
        X_f32, static_cast<__nv_bfloat16*>(x_bf16_scratch), n_x);
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &alpha,
                 W_bf16, CUDA_R_16BF, K,
                 x_bf16_scratch, CUDA_R_16BF, K,
                 &beta, Y_f32, CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void cast_bf16_to_f16(const void* src_bf16, void* dst_f16, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    kernel_cast_bf16_to_f16<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__half*>(dst_f16), n);
}

void matmul_f16_tc_f32out(cublasHandle_t cublas,
                          const void* W_f16,
                          const float* X_f32,
                          void* x_f16_scratch,
                          float* Y_f32,
                          int M, int N, int K,
                          cudaStream_t stream) {
    if (!cublas || M <= 0 || N <= 0 || K <= 0) return;
    cast_f32_to_f16(X_f32, x_f16_scratch, static_cast<int64_t>(M) * K, stream);
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &alpha,
                 W_f16, CUDA_R_16F, K,
                 x_f16_scratch, CUDA_R_16F, K,
                 &beta, Y_f32, CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void matmul_repacked_q4_k_qkv_m1(const void* Wq_repacked, int Nq, float* Yq,
                                 const void* Wk_repacked, int Nk, float* Yk,
                                 const void* Wv_repacked, int Nv, float* Yv,
                                 const BlockQ8_1* X_q8, int K, cudaStream_t stream) {
    const int nt_q = Nq >> 4;
    const int nt_k = Nk >> 4;
    const int nt_v = (Wv_repacked && Nv > 0) ? (Nv >> 4) : 0;
    const int total = nt_q + nt_k + nt_v;
    if (total <= 0 || K <= 0) return;
    kernel_gemv_repacked_q4_k_qkv_m1<<<total, 128, 0, stream>>>(
        static_cast<const SuperTileQ4K*>(Wq_repacked), nt_q, Yq,
        static_cast<const SuperTileQ4K*>(Wk_repacked), nt_k, Yk,
        static_cast<const SuperTileQ4K*>(Wv_repacked), nt_v, Yv,
        X_q8, K);
}

void ple_gate_gelu_mul_to_q8_1_m1(const void* W_ple_gate_repacked,
                                  const float* x_f32,
                                  const float* ple_il,
                                  BlockQ8_1* out_q8,
                                  int N, int K,
                                  cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int blocks = N >> 5;
    const size_t smem = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    kernel_ple_gate_gelu_mul_to_q8_1_m1<<<blocks, 256, smem, stream>>>(
        static_cast<const SuperTileQ4K*>(W_ple_gate_repacked), x_f32, ple_il, out_q8, N, K);
}

void quantize_repacked_q6_k_to_q4_g32(const void* W_repacked, void* dst_qs, void* dst_scales_f16,
                                      int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(K >> 8));
    kernel_quantize_repacked_q6_k_to_q4_g32<<<grid, 32, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked),
        static_cast<uint4*>(dst_qs), static_cast<__half*>(dst_scales_f16), N, K);
}

void matmul_q4_g32_q8_1_m1_softcap(const void* W_qs, const void* W_scales_f16,
                                   const BlockQ8_1* X_q8, float* Y,
                                   int N, int K, float softcap, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int blocks = std::min(240, (N + 3) / 4);
    kernel_matmul_q4_g32_q8_1_m1_softcap<<<blocks, 128, 0, stream>>>(
        static_cast<const uint4*>(W_qs), static_cast<const __half*>(W_scales_f16),
        X_q8, Y, N, K, softcap);
}

void matmul_fp8_rowwise_m1_anyk(const void* W_fp8, const float* W_scales,
                                const float* X, float* Y,
                                int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    kernel_matmul_fp8_rowwise_m1_anyk<<<(N + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint4*>(W_fp8), W_scales,
        reinterpret_cast<const float4*>(X), Y, N, K);
}

void matmul_fp8_rowwise_concat2_m1(const void* W_fp8, const float* W_scales,
                                   const float* X0, const float* X1, float* Y,
                                   int N, int K_half, cudaStream_t stream) {
    if (N <= 0 || K_half <= 0) return;
    kernel_matmul_fp8_rowwise_concat2_m1<<<(N + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint4*>(W_fp8), W_scales,
        reinterpret_cast<const float4*>(X0), reinterpret_cast<const float4*>(X1),
        Y, N, K_half);
}

void matmul_fp8_rowwise_rmsnorm256_m1(const void* W_fp8, const float* W_scales,
                                      const float* X, const float* norm_w, float eps,
                                      float* Y, int N, cudaStream_t stream) {
    if (N <= 0) return;
    kernel_matmul_fp8_rowwise_rmsnorm256_m1<<<(N + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint4*>(W_fp8), W_scales, X, norm_w, eps, Y, N);
}

void matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_m1(const void* W_gate_fp8, const float* S_gate,
                                                    const void* W_up_fp8, const float* S_up,
                                                    const float* X, const float* norm_w, float eps,
                                                    float* Y, int N, cudaStream_t stream) {
    if (N <= 0) return;
    kernel_matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_m1<<<(N + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint4*>(W_gate_fp8), S_gate,
        static_cast<const uint4*>(W_up_fp8), S_up,
        X, norm_w, eps, Y, N);
}

void matmul_fp8_rowwise_gate_up_geglu_m1(const void* W_gate_fp8, const float* S_gate,
                                         const void* W_up_fp8, const float* S_up,
                                         const float* X, float* Y,
                                         int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    kernel_matmul_fp8_rowwise_gate_up_geglu_m1<<<(N + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint4*>(W_gate_fp8), S_gate,
        static_cast<const uint4*>(W_up_fp8), S_up,
        reinterpret_cast<const float4*>(X), Y, N, K);
}

void quantize_bf16_to_q4_g32(const void* src_bf16, void* dst_qs, void* dst_scales_f16,
                             int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_g = N * (K >> 5);
    kernel_quantize_bf16_to_q4_g32<<<(total_g + 3) / 4, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<uint4*>(dst_qs), static_cast<__half*>(dst_scales_f16), N, K);
}

void matmul_q4_g32_lm_top2_m1(const void* W_qs, const void* W_scales_f16,
                              const float* X_f32, int N, int K,
                              void* d_scratch,
                              int32_t* d_top1_a, int32_t* d_top1_b,
                              int32_t* d_top2_out, float* d_margin_out,
                              cudaStream_t stream) {
    if (N <= 0 || K != 256) return;
    constexpr int NBLK = 256;
    auto* block_out = static_cast<Top2Pair*>(d_scratch);
    kernel_matmul_q4_g32_lm_top2_stage1<<<NBLK, 128, 0, stream>>>(
        static_cast<const uint4*>(W_qs), static_cast<const __half*>(W_scales_f16),
        X_f32, block_out, N, K);
    kernel_top2_stage2<<<1, 256, 0, stream>>>(
        block_out, NBLK, d_top1_a, d_top1_b, d_top2_out, d_margin_out);
}

void matmul_fp8_lm_top2_m1(const void* W_fp8, const float* W_scales,
                           const float* X_f32, int N, int K,
                           void* d_scratch,
                           int32_t* d_top1_a, int32_t* d_top1_b,
                           int32_t* d_top2_out, float* d_margin_out,
                           cudaStream_t stream) {
    if (N <= 0 || K != 256) return;
    constexpr int NBLK = 256;
    auto* block_out = static_cast<Top2Pair*>(d_scratch);
    kernel_matmul_fp8_lm_top2_stage1<<<NBLK, 128, 0, stream>>>(
        static_cast<const uint4*>(W_fp8), W_scales, X_f32, block_out, N);
    kernel_top2_stage2<<<1, 256, 0, stream>>>(
        block_out, NBLK, d_top1_a, d_top1_b, d_top2_out, d_margin_out);
}

void matmul_fp8_rowwise_batched_anyk(const void* W_fp8, const float* W_scales,
                                     const float* X, float* Y,
                                     int B, int N, int K, cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0 || B > 8) return;
    if (B <= 4) {
        kernel_matmul_fp8_rowwise_batched_anyk<4><<<(N + 3) / 4, 128, 0, stream>>>(
            static_cast<const uint4*>(W_fp8), W_scales,
            reinterpret_cast<const float4*>(X), Y, B, N, K);
    } else {
        kernel_matmul_fp8_rowwise_batched_anyk<8><<<(N + 3) / 4, 128, 0, stream>>>(
            static_cast<const uint4*>(W_fp8), W_scales,
            reinterpret_cast<const float4*>(X), Y, B, N, K);
    }
}

void matmul_fp8_rowwise_gate_up_geglu_batched(const void* W_gate_fp8, const float* S_gate,
                                              const void* W_up_fp8, const float* S_up,
                                              const float* X, float* Y,
                                              int B, int N, int K, cudaStream_t stream) {
    if (B <= 0 || N <= 0 || K <= 0 || B > 8) return;
    if (B <= 4) {
        kernel_matmul_fp8_rowwise_gate_up_geglu_batched<4><<<(N + 3) / 4, 128, 0, stream>>>(
            static_cast<const uint4*>(W_gate_fp8), S_gate,
            static_cast<const uint4*>(W_up_fp8), S_up,
            reinterpret_cast<const float4*>(X), Y, B, N, K);
    } else {
        kernel_matmul_fp8_rowwise_gate_up_geglu_batched<8><<<(N + 3) / 4, 128, 0, stream>>>(
            static_cast<const uint4*>(W_gate_fp8), S_gate,
            static_cast<const uint4*>(W_up_fp8), S_up,
            reinterpret_cast<const float4*>(X), Y, B, N, K);
    }
}

void matmul_q4_g32_lm_top1_batched(const void* W_qs, const void* W_scales_f16,
                                   const float* X_f32, int B, int N, int K,
                                   void* d_scratch,
                                   int32_t* d_out_a, int32_t* d_out_b,
                                   cudaStream_t stream) {
    if (B <= 0 || B > 8 || N <= 0 || K != 256) return;
    constexpr int NBLK = 240;
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + static_cast<size_t>(B) * NBLK);
    if (B <= 4) {
        kernel_matmul_q4_g32_lm_top1_batched_stage1<4><<<NBLK, 128, 0, stream>>>(
            static_cast<const uint4*>(W_qs), static_cast<const __half*>(W_scales_f16),
            X_f32, b_vals, b_idxs, B, N);
    } else {
        kernel_matmul_q4_g32_lm_top1_batched_stage1<8><<<NBLK, 128, 0, stream>>>(
            static_cast<const uint4*>(W_qs), static_cast<const __half*>(W_scales_f16),
            X_f32, b_vals, b_idxs, B, N);
    }
    kernel_argmax_stage2_batch_dual<<<B, 256, 0, stream>>>(b_vals, b_idxs, d_out_a, d_out_b, NBLK);
}

void dequant_q4_k_to_fp8_per_tensor(const void* src_q4k, void* dst_fp8, float* /*d_scale*/,
                                    int N, int K, cudaStream_t stream) {
    const int total_blocks = N * (K >> 8);
    kernel_dequant_q4_k_to_fp8<<<(total_blocks + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<__nv_fp8_e4m3*>(dst_fp8), N, K, 1.0f);
}

void matmul_fp8_cublaslt_bench(const void* W_fp8, const void* X_fp8, void* Y_f16,
                               int M, int N, int K, void* workspace, size_t ws_bytes, cudaStream_t stream) {
    matmul_fp8_cublaslt(W_fp8, nullptr, X_fp8, nullptr, Y_f16, true, M, N, K, workspace, ws_bytes, stream);
}

namespace {

__global__ void kernel_build_q4_g32_hot_rows(
    const uint4* __restrict__ full_qs,
    const __half* __restrict__ full_scales,
    const int32_t* __restrict__ d_hot_ids,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    int n_hot, int n_grp) {
    const int row = blockIdx.x;
    if (row >= n_hot) return;
    const int32_t src_row = d_hot_ids[row];
    const size_t src_off = static_cast<size_t>(src_row) * n_grp;
    const size_t dst_off = static_cast<size_t>(row) * n_grp;
    for (int g = threadIdx.x; g < n_grp; g += blockDim.x) {
        dst_qs[dst_off + g] = full_qs[src_off + g];
        dst_scales[dst_off + g] = full_scales[src_off + g];
    }
}

__global__ void kernel_q4_g32_hot_m1_top2_stage1(
    const uint4* __restrict__ hot_qs,
    const __half* __restrict__ hot_scales,
    const int32_t* __restrict__ d_hot_ids,
    const BlockQ8_1* __restrict__ X_q8,
    Top2Pair* __restrict__ block_out,
    int n_hot, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 5;

    __shared__ BlockQ8_1 s_x[128];
    const bool use_smem_x = (n_grp <= 128);
    if (use_smem_x) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_grp * static_cast<int>(sizeof(BlockQ8_1) / sizeof(uint32_t));
        for (int i = tid; i < n_u32; i += 128) dst_u32[i] = __ldg(src_u32 + i);
        __syncthreads();
    }
    const BlockQ8_1* X_ptr = use_smem_x ? s_x : X_q8;

    Top2Pair best{-1e30f, -1, -1e30f, -1};
    for (int row = blockIdx.x * 4 + wid; row < n_hot; row += gridDim.x * 4) {
        const uint4* rqs = hot_qs + static_cast<size_t>(row) * n_grp;
        const __half* rsc = hot_scales + static_cast<size_t>(row) * n_grp;

        float acc = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(rqs + g));
            const float wd = __half2float(__ldg(rsc + g));
            const BlockQ8_1& bx = X_ptr[g];
            const int* xw = reinterpret_cast<const int*>(bx.qs);

            int dot = 0;
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.x & 0x0F0F0F0Fu)), "r"(xw[0]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.y & 0x0F0F0F0Fu)), "r"(xw[1]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.z & 0x0F0F0F0Fu)), "r"(xw[2]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.w & 0x0F0F0F0Fu)), "r"(xw[3]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu)), "r"(xw[4]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu)), "r"(xw[5]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu)), "r"(xw[6]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu)), "r"(xw[7]));
            acc = fmaf(wd, fmaf(bx.d, __int2float_rn(dot), -8.0f * bx.s), acc);
        }
        acc = warp_reduce_sum_r(acc);
        if (lane == 0) {
            top2_insert(best, acc, __ldg(d_hot_ids + row));
        }
    }

    __shared__ Top2Pair s_wp[4];
    if (lane == 0) s_wp[wid] = best;
    __syncthreads();
    if (tid == 0) {
        Top2Pair out = s_wp[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) top2_merge(out, s_wp[w]);
        block_out[blockIdx.x] = out;
    }
}

__global__ void kernel_q4_g32_hot_m1_top2_stage2(
    const Top2Pair* __restrict__ in_pairs,
    int n_blocks,
    float margin_thresh,
    int32_t* __restrict__ d_out_id,
    uint32_t* __restrict__ d_need_fallback) {
    const int tid = threadIdx.x;
    __shared__ Top2Pair s_p[256];
    s_p[tid] = (tid < n_blocks) ? in_pairs[tid] : Top2Pair{-1e30f, -1, -1e30f, -1};
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) top2_merge(s_p[tid], s_p[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        *d_out_id = s_p[0].i1;
        const float margin = s_p[0].v1 - s_p[0].v2;
        *d_need_fallback = (margin < margin_thresh || s_p[0].i1 < 0) ? 1u : 0u;
    }
}

__global__ void kernel_q4_g32_cold_m1_argmax_stage1_cond(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scales,
    const BlockQ8_1* __restrict__ X_q8,
    const uint32_t* __restrict__ d_need_fallback,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int N, int K) {
    if (__ldg(d_need_fallback) == 0u) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = K >> 5;

    __shared__ BlockQ8_1 s_x[128];
    const bool use_smem_x = (n_grp <= 128);
    if (use_smem_x) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_grp * static_cast<int>(sizeof(BlockQ8_1) / sizeof(uint32_t));
        for (int i = tid; i < n_u32; i += 128) dst_u32[i] = __ldg(src_u32 + i);
        __syncthreads();
    }
    const BlockQ8_1* X_ptr = use_smem_x ? s_x : X_q8;

    float bv = -1e30f;
    int32_t bi = 0x7FFFFFFF;
    for (int row = blockIdx.x * 4 + wid; row < N; row += gridDim.x * 4) {
        const uint4* rqs = W_qs + static_cast<size_t>(row) * n_grp;
        const __half* rsc = W_scales + static_cast<size_t>(row) * n_grp;

        float acc = 0.0f;
        for (int g = lane; g < n_grp; g += 32) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(rqs + g));
            const float wd = __half2float(__ldg(rsc + g));
            const BlockQ8_1& bx = X_ptr[g];
            const int* xw = reinterpret_cast<const int*>(bx.qs);

            int dot = 0;
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.x & 0x0F0F0F0Fu)), "r"(xw[0]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.y & 0x0F0F0F0Fu)), "r"(xw[1]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.z & 0x0F0F0F0Fu)), "r"(xw[2]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>(q.w & 0x0F0F0F0Fu)), "r"(xw[3]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu)), "r"(xw[4]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu)), "r"(xw[5]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.z >> 4) & 0x0F0F0F0Fu)), "r"(xw[6]));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(dot) : "r"(static_cast<int>((q.w >> 4) & 0x0F0F0F0Fu)), "r"(xw[7]));
            acc = fmaf(wd, fmaf(bx.d, __int2float_rn(dot), -8.0f * bx.s), acc);
        }
        acc = warp_reduce_sum_r(acc);
        if (lane == 0 && (acc > bv || (acc == bv && row < bi))) {
            bv = acc;
            bi = row;
        }
    }

    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_wv[0];
        int32_t fi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
        }
        block_vals[blockIdx.x] = fv;
        block_idxs[blockIdx.x] = fi;
    }
}

__global__ void kernel_q4_g32_cold_argmax_stage2_cond(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    const uint32_t* __restrict__ d_need_fallback,
    int32_t* __restrict__ out_id,
    int n_blocks) {
    if (__ldg(d_need_fallback) == 0u) return;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? block_vals[tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? block_idxs[tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = si[0];
}

} // namespace

void build_q4_g32_hot_rows(const void* full_qs,
                           const void* full_scales_f16,
                           const int32_t* d_hot_ids,
                           void* dst_hot_qs,
                           void* dst_hot_scales_f16,
                           int n_hot, int K,
                           cudaStream_t stream) {
    if (n_hot <= 0 || K <= 0 || (K & 31) != 0) return;
    kernel_build_q4_g32_hot_rows<<<n_hot, 128, 0, stream>>>(
        static_cast<const uint4*>(full_qs), static_cast<const __half*>(full_scales_f16),
        d_hot_ids, static_cast<uint4*>(dst_hot_qs), static_cast<__half*>(dst_hot_scales_f16),
        n_hot, K >> 5);
}

void matmul_q4_g32_q8_1_m1_hot_adaptive_argmax(const void* hot_qs,
                                               const void* hot_scales_f16,
                                               const int32_t* d_hot_ids,
                                               int n_hot,
                                               const void* full_qs,
                                               const void* full_scales_f16,
                                               int N_full,
                                               const BlockQ8_1* X_q8,
                                               int32_t* d_out_id,
                                               void* d_scratch,
                                               float margin_thresh,
                                               int K,
                                               cudaStream_t stream) {
    if (n_hot <= 0 || N_full <= 0 || K <= 0) return;
    constexpr int NBLK_HOT = 96;
    constexpr int NBLK_FULL = 240;
    auto* base = static_cast<uint8_t*>(d_scratch);
    auto* hot_pairs = reinterpret_cast<Top2Pair*>(base);
    auto* d_need_fb = reinterpret_cast<uint32_t*>(base + 2048);
    auto* b_vals = reinterpret_cast<float*>(base + 4096);
    auto* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK_FULL);

    kernel_q4_g32_hot_m1_top2_stage1<<<NBLK_HOT, 128, 0, stream>>>(
        static_cast<const uint4*>(hot_qs), static_cast<const __half*>(hot_scales_f16),
        d_hot_ids, X_q8, hot_pairs, n_hot, K);
    kernel_q4_g32_hot_m1_top2_stage2<<<1, 256, 0, stream>>>(
        hot_pairs, NBLK_HOT, margin_thresh, d_out_id, d_need_fb);
    kernel_q4_g32_cold_m1_argmax_stage1_cond<<<NBLK_FULL, 128, 0, stream>>>(
        static_cast<const uint4*>(full_qs), static_cast<const __half*>(full_scales_f16),
        X_q8, d_need_fb, b_vals, b_idxs, N_full, K);
    kernel_q4_g32_cold_argmax_stage2_cond<<<1, 256, 0, stream>>>(
        b_vals, b_idxs, d_need_fb, d_out_id, NBLK_FULL);
}

} // namespace sonic::kernels
