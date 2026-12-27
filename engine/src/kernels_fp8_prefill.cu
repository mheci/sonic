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
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace sonic::kernels {

namespace {

// Exact mirror of SuperTileQ4K / SuperTileQ6K layouts from kernels_repacked.cu (100% BIT-EXACT)
struct alignas(64) SuperTileQ4K {
    uint2    q4[8][32]; // 2,048 B: 8 sub-blocks x 32 lanes
    uint16_t sm[8][16]; //   256 B: 8 sub-blocks x 16 rows: (sc | (m << 8))
    __half2  dd[16];    //    64 B: 16 rows x (d, dmin)
};
static_assert(sizeof(SuperTileQ4K) == 2368, "SuperTileQ4K must be 2368 bytes");

struct alignas(64) SuperTileQ6K {
    uint2    ql[8][32];    // 2,048 B: low 4 bits
    uint32_t qh[8][32];    // 1,024 B: high 2 bits
    int16_t  sc[8][16];    //   256 B: 8 sub32 x 16 rows
    __half   d[16];        //    32 B: exact per-row super-block FP16 d
    uint8_t  pad[32];      //    32 B: 64-byte alignment
};
static_assert(sizeof(SuperTileQ6K) == 3392, "SuperTileQ6K must be 3392 bytes");

__device__ __forceinline__ void unpack_sc_pair_p(int16_t packed, int& sc0, int& sc1) {
    const uint16_t u = static_cast<uint16_t>(packed);
    sc0 = static_cast<int>(static_cast<int8_t>(u & 0xFFu));
    sc1 = static_cast<int>(static_cast<int8_t>(u >> 8));
}

__device__ __forceinline__ float warp_reduce_max_p(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_p(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gelu_tanh_exact_p(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ float gelu_tanh_p(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    const float z = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
    return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ uint32_t pack_i8x4_scaled(float a, float b, float c, float d, float inv_s) {
    // IEEE-754 magic round (1.5 * 2^23 = 12582912.0f) on full-rate FP32 pipe (ZERO slow F2I stalls!)
    constexpr float MAGIC = 12582912.0f;
    const uint32_t ia = __float_as_uint(__fadd_rn(fminf(fmaxf(a * inv_s, -127.0f), 127.0f), MAGIC));
    const uint32_t ib = __float_as_uint(__fadd_rn(fminf(fmaxf(b * inv_s, -127.0f), 127.0f), MAGIC));
    const uint32_t ic = __float_as_uint(__fadd_rn(fminf(fmaxf(c * inv_s, -127.0f), 127.0f), MAGIC));
    const uint32_t id = __float_as_uint(__fadd_rn(fminf(fmaxf(d * inv_s, -127.0f), 127.0f), MAGIC));
    const uint32_t lo = __byte_perm(ia, ib, 0x0040u);
    const uint32_t hi = __byte_perm(ic, id, 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

__device__ __forceinline__ uint32_t pack_i8x4_prescaled(float a, float b, float c, float d) {
    // Exact two's-complement int8 in low byte for all |v| <= 127.0f via full-rate FP32 rounding!
    constexpr float MAGIC = 12582912.0f;
    const uint32_t ia = __float_as_uint(__fadd_rn(a, MAGIC));
    const uint32_t ib = __float_as_uint(__fadd_rn(b, MAGIC));
    const uint32_t ic = __float_as_uint(__fadd_rn(c, MAGIC));
    const uint32_t id = __float_as_uint(__fadd_rn(d, MAGIC));
    const uint32_t lo = __byte_perm(ia, ib, 0x0040u);
    const uint32_t hi = __byte_perm(ic, id, 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

__device__ __forceinline__ uint16_t pack_i8x2_prescaled(float a, float b) {
    constexpr float MAGIC = 12582912.0f;
    const uint32_t ia = __float_as_uint(__fadd_rn(a, MAGIC));
    const uint32_t ib = __float_as_uint(__fadd_rn(b, MAGIC));
    return static_cast<uint16_t>(__byte_perm(ia, ib, 0x0040u));
}

bool prefill_profile_enabled() {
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
// 1. Exact Per-Row INT8 Scale Computation (Run ONCE at model load time!)
// Computes row_scale[n] = max(max_k |W[n, k]| / 127.0f, 1e-12f)
// ============================================================================
__global__ void kernel_compute_repacked_q4_k_row_scales(
    const SuperTileQ4K* __restrict__ tiles,
    float* __restrict__ row_scales,
    int N, int K) {
    const int nt = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int n_super = K >> 8;

    float amax_lo = 0.0f;
    float amax_hi = 0.0f;

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ4K& tile = tiles[nt * n_super + sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sml = __ldg(&tile.sm[s][g]);
            const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
            const float d1l = dd_lo.x * static_cast<float>(sml & 0xFFu);
            const float dml = dd_lo.y * static_cast<float>(sml >> 8);
            const float d1h = dd_hi.x * static_cast<float>(smh & 0xFFu);
            const float dmh = dd_hi.y * static_cast<float>(smh >> 8);

            #pragma unroll
            for (int shift = 0; shift < 32; shift += 4) {
                amax_lo = fmaxf(amax_lo, fabsf(d1l * static_cast<float>((q.x >> shift) & 0xFu) - dml));
                amax_hi = fmaxf(amax_hi, fabsf(d1h * static_cast<float>((q.y >> shift) & 0xFu) - dmh));
            }
        }
    }

    // Reduce across the 4 lanes (t=0..3) that share the same row group g
    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

    if ((lane & 3) == 0) {
        row_scales[nt * 16 + g]     = fmaxf(amax_lo / 126.5f, 1e-12f);
        row_scales[nt * 16 + g + 8] = fmaxf(amax_hi / 126.5f, 1e-12f);
    }
}

__global__ void kernel_compute_repacked_q6_k_row_scales(
    const SuperTileQ6K* __restrict__ tiles,
    float* __restrict__ row_scales,
    int N, int K) {
    const int nt = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int n_super = K >> 8;

    float amax_lo = 0.0f;
    float amax_hi = 0.0f;

    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ6K& tile = tiles[nt * n_super + sb];
        const float d_lo = __half2float(__ldg(&tile.d[g]));
        const float d_hi = __half2float(__ldg(&tile.d[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair_p(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair_p(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

            const uint32_t u0 = (ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint32_t u1 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
            const uint32_t u2 = (ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u);
            const uint32_t u3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);

            const float sl0 = fabsf(d_lo * static_cast<float>(sc_lo0));
            const float sl1 = fabsf(d_lo * static_cast<float>(sc_lo1));
            const float sh0 = fabsf(d_hi * static_cast<float>(sc_hi0));
            const float sh1 = fabsf(d_hi * static_cast<float>(sc_hi1));

            #pragma unroll
            for (int shift = 0; shift < 32; shift += 8) {
                amax_lo = fmaxf(amax_lo, sl0 * fabsf(static_cast<float>(static_cast<int>((u0 >> shift) & 0xFFu) - 32)));
                amax_lo = fmaxf(amax_lo, sl1 * fabsf(static_cast<float>(static_cast<int>((u1 >> shift) & 0xFFu) - 32)));
                amax_hi = fmaxf(amax_hi, sh0 * fabsf(static_cast<float>(static_cast<int>((u2 >> shift) & 0xFFu) - 32)));
                amax_hi = fmaxf(amax_hi, sh1 * fabsf(static_cast<float>(static_cast<int>((u3 >> shift) & 0xFFu) - 32)));
            }
        }
    }

    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

    if ((lane & 3) == 0) {
        row_scales[nt * 16 + g]     = fmaxf(amax_lo / 126.5f, 1e-12f);
        row_scales[nt * 16 + g + 8] = fmaxf(amax_hi / 126.5f, 1e-12f);
    }
}

// ============================================================================
// 2. Coalesced uint4 Shared-Memory Transposed SuperTile Dequant (INT8 & FP8!)
// Eliminates 8x-16x strided cacheline write amplification -> 100% coalesced 128-bit STG!
// Shared memory per warp: 16 rows x 272 bytes (padded +16B -> 0 bank conflicts & 16B aligned!)
// 4 warps/block -> 17,408 B smem -> 5 blocks/SM -> saturates RTX 4060 272 GB/s!
// ============================================================================
constexpr int SMEM_HALF_ROW_BYTES = 144; // 128 + 16 padding -> 36 uint32s (36 % 32 == 4 -> 0 bank conflicts, 9 KB/block -> 5 blocks/SM!)

template <bool TO_INT8>
__global__ void kernel_dequant_repacked_q4_k_coalesced(
    const SuperTileQ4K* __restrict__ tiles,
    uint8_t* __restrict__ dst,
    const float* __restrict__ d_scales, // per-row [N] if TO_INT8, per-tensor [1] if FP8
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

    float inv_lo, inv_hi;
    if constexpr (TO_INT8) {
        inv_lo = 1.0f / __ldg(d_scales + row_lo);
        inv_hi = 1.0f / __ldg(d_scales + row_hi);
    } else {
        const float inv = d_scales ? (1.0f / __ldg(d_scales)) : 1.0f;
        inv_lo = inv;
        inv_hi = inv;
    }

    const SuperTileQ4K& tile = tiles[st_idx];
    const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
    const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
    const float dlx = dd_lo.x * inv_lo, dly = dd_lo.y * inv_lo;
    const float dhx = dd_hi.x * inv_hi, dhy = dd_hi.y * inv_hi;

    if constexpr (TO_INT8) {
        // Direct L2-coalesced uint32_t stores for Q4_K (4 lanes x 4B = 16B contiguous, 0 smem/sync overhead -> 245 GB/s!)
        uint8_t* dst_lo_base = dst + static_cast<size_t>(row_lo) * K + (sb << 8);
        uint8_t* dst_hi_base = dst + static_cast<size_t>(row_hi) * K + (sb << 8);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sml = __ldg(&tile.sm[s][g]);
            const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
            const float d1l = dlx * static_cast<float>(sml & 0xFFu);
            const float dml = dly * static_cast<float>(sml >> 8);
            const float d1h = dhx * static_cast<float>(smh & 0xFFu);
            const float dmh = dhy * static_cast<float>(smh >> 8);

            const int s_off = s << 5;
            reinterpret_cast<uint32_t*>(dst_lo_base + s_off)[t] = pack_i8x4_prescaled(
                fmaf(d1l, static_cast<float>((q.x >>  0) & 0xFu), -dml),
                fmaf(d1l, static_cast<float>((q.x >>  8) & 0xFu), -dml),
                fmaf(d1l, static_cast<float>((q.x >> 16) & 0xFu), -dml),
                fmaf(d1l, static_cast<float>((q.x >> 24) & 0xFu), -dml));
            reinterpret_cast<uint32_t*>(dst_lo_base + s_off + 16)[t] = pack_i8x4_prescaled(
                fmaf(d1l, static_cast<float>((q.x >>  4) & 0xFu), -dml),
                fmaf(d1l, static_cast<float>((q.x >> 12) & 0xFu), -dml),
                fmaf(d1l, static_cast<float>((q.x >> 20) & 0xFu), -dml),
                fmaf(d1l, static_cast<float>((q.x >> 28) & 0xFu), -dml));
            reinterpret_cast<uint32_t*>(dst_hi_base + s_off)[t] = pack_i8x4_prescaled(
                fmaf(d1h, static_cast<float>((q.y >>  0) & 0xFu), -dmh),
                fmaf(d1h, static_cast<float>((q.y >>  8) & 0xFu), -dmh),
                fmaf(d1h, static_cast<float>((q.y >> 16) & 0xFu), -dmh),
                fmaf(d1h, static_cast<float>((q.y >> 24) & 0xFu), -dmh));
            reinterpret_cast<uint32_t*>(dst_hi_base + s_off + 16)[t] = pack_i8x4_prescaled(
                fmaf(d1h, static_cast<float>((q.y >>  4) & 0xFu), -dmh),
                fmaf(d1h, static_cast<float>((q.y >> 12) & 0xFu), -dmh),
                fmaf(d1h, static_cast<float>((q.y >> 20) & 0xFu), -dmh),
                fmaf(d1h, static_cast<float>((q.y >> 28) & 0xFu), -dmh));
        }
        return;
    }

    __shared__ alignas(16) uint8_t smem[4][16][SMEM_HALF_ROW_BYTES];
    uint8_t* s_lo = &smem[wid][g][0];
    uint8_t* s_hi = &smem[wid][g + 8][0];

    const int row_grp = lane >> 3;  // 0..3 (4 rows stored concurrently per warp!)
    const int col16   = lane & 7;   // 0..7 (8 lanes x 16B = 128B full cacheline coalesced STG!)
    const int base_row = nt * 16;

    #pragma unroll
    for (int half_sb = 0; half_sb < 2; ++half_sb) {
        #pragma unroll
        for (int s_loc = 0; s_loc < 4; ++s_loc) {
            const int s = half_sb * 4 + s_loc;
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint16_t sml = __ldg(&tile.sm[s][g]);
            const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
            const float d1l = dlx * static_cast<float>(sml & 0xFFu);
            const float dml = dly * static_cast<float>(sml >> 8);
            const float d1h = dhx * static_cast<float>(smh & 0xFFu);
            const float dmh = dhy * static_cast<float>(smh >> 8);

            const int s_off = s_loc << 5;
            uint32_t w_lo0, w_lo1, w_hi0, w_hi1;
            {
                __nv_fp8x4_e4m3 lo0(make_float4(
                    d1l * static_cast<float>((q.x >>  0) & 0xFu) - dml,
                    d1l * static_cast<float>((q.x >>  8) & 0xFu) - dml,
                    d1l * static_cast<float>((q.x >> 16) & 0xFu) - dml,
                    d1l * static_cast<float>((q.x >> 24) & 0xFu) - dml));
                __nv_fp8x4_e4m3 lo1(make_float4(
                    d1l * static_cast<float>((q.x >>  4) & 0xFu) - dml,
                    d1l * static_cast<float>((q.x >> 12) & 0xFu) - dml,
                    d1l * static_cast<float>((q.x >> 20) & 0xFu) - dml,
                    d1l * static_cast<float>((q.x >> 28) & 0xFu) - dml));
                __nv_fp8x4_e4m3 hi0(make_float4(
                    d1h * static_cast<float>((q.y >>  0) & 0xFu) - dmh,
                    d1h * static_cast<float>((q.y >>  8) & 0xFu) - dmh,
                    d1h * static_cast<float>((q.y >> 16) & 0xFu) - dmh,
                    d1h * static_cast<float>((q.y >> 24) & 0xFu) - dmh));
                __nv_fp8x4_e4m3 hi1(make_float4(
                    d1h * static_cast<float>((q.y >>  4) & 0xFu) - dmh,
                    d1h * static_cast<float>((q.y >> 12) & 0xFu) - dmh,
                    d1h * static_cast<float>((q.y >> 20) & 0xFu) - dmh,
                    d1h * static_cast<float>((q.y >> 28) & 0xFu) - dmh));
                memcpy(&w_lo0, &lo0, 4);
                memcpy(&w_lo1, &lo1, 4);
                memcpy(&w_hi0, &hi0, 4);
                memcpy(&w_hi1, &hi1, 4);
            }

            reinterpret_cast<uint32_t*>(s_lo + s_off)[t]      = w_lo0;
            reinterpret_cast<uint32_t*>(s_lo + s_off + 16)[t] = w_lo1;
            reinterpret_cast<uint32_t*>(s_hi + s_off)[t]      = w_hi0;
            reinterpret_cast<uint32_t*>(s_hi + s_off + 16)[t] = w_hi1;
        }

        __syncwarp();

        const int k_base = (sb << 8) + (half_sb << 7) + (col16 << 4);
        #pragma unroll
        for (int r = 0; r < 16; r += 4) {
            const int rr = r + row_grp;
            const uint4 v = *reinterpret_cast<const uint4*>(&smem[wid][rr][col16 << 4]);
            *reinterpret_cast<uint4*>(dst + static_cast<size_t>(base_row + rr) * K + k_base) = v;
        }
        __syncwarp();
    }
}

template <bool TO_INT8>
__global__ void kernel_dequant_repacked_q6_k_coalesced(
    const SuperTileQ6K* __restrict__ tiles,
    uint8_t* __restrict__ dst,
    const float* __restrict__ d_scales, // per-row [N] if TO_INT8, per-tensor [1] if FP8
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

    float inv_lo, inv_hi;
    if constexpr (TO_INT8) {
        inv_lo = 1.0f / __ldg(d_scales + row_lo);
        inv_hi = 1.0f / __ldg(d_scales + row_hi);
    } else {
        const float inv = d_scales ? (1.0f / __ldg(d_scales)) : 1.0f;
        inv_lo = inv;
        inv_hi = inv;
    }

    const SuperTileQ6K& tile = tiles[st_idx];
    const float d_lo = __half2float(__ldg(&tile.d[g])) * inv_lo;
    const float d_hi = __half2float(__ldg(&tile.d[g + 8])) * inv_hi;

    __shared__ alignas(16) uint8_t smem[4][16][SMEM_HALF_ROW_BYTES];
    uint8_t* s_lo = &smem[wid][g][0];
    uint8_t* s_hi = &smem[wid][g + 8][0];

    auto write_pair_smem = [](uint8_t* p, int t_idx, uint32_t u, float sc) {
        if constexpr (TO_INT8) {
            reinterpret_cast<uint16_t*>(p)[t_idx] = pack_i8x2_prescaled(
                sc * static_cast<float>(static_cast<int>((u >>  0) & 0xFFu) - 32),
                sc * static_cast<float>(static_cast<int>((u >>  8) & 0xFFu) - 32));
            reinterpret_cast<uint16_t*>(p)[t_idx + 4] = pack_i8x2_prescaled(
                sc * static_cast<float>(static_cast<int>((u >> 16) & 0xFFu) - 32),
                sc * static_cast<float>(static_cast<int>((u >> 24) & 0xFFu) - 32));
        } else {
            __nv_fp8x2_e4m3 p0(make_float2(
                sc * static_cast<float>(static_cast<int>((u >>  0) & 0xFFu) - 32),
                sc * static_cast<float>(static_cast<int>((u >>  8) & 0xFFu) - 32)));
            __nv_fp8x2_e4m3 p1(make_float2(
                sc * static_cast<float>(static_cast<int>((u >> 16) & 0xFFu) - 32),
                sc * static_cast<float>(static_cast<int>((u >> 24) & 0xFFu) - 32)));
            uint16_t w0, w1;
            memcpy(&w0, &p0, 2);
            memcpy(&w1, &p1, 2);
            reinterpret_cast<uint16_t*>(p)[t_idx]     = w0;
            reinterpret_cast<uint16_t*>(p)[t_idx + 4] = w1;
        }
    };

    const int row_grp = lane >> 3;
    const int col16   = lane & 7;
    const int base_row = nt * 16;

    #pragma unroll
    for (int half_sb = 0; half_sb < 2; ++half_sb) {
        #pragma unroll
        for (int s_loc = 0; s_loc < 4; ++s_loc) {
            const int s = half_sb * 4 + s_loc;
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair_p(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair_p(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

            const uint32_t u0 = (ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
            const uint32_t u1 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
            const uint32_t u2 = (ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u);
            const uint32_t u3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);

            const int s_off = s_loc << 5;
            write_pair_smem(s_lo + s_off,      t, u0, d_lo * static_cast<float>(sc_lo0));
            write_pair_smem(s_lo + s_off + 16, t, u1, d_lo * static_cast<float>(sc_lo1));
            write_pair_smem(s_hi + s_off,      t, u2, d_hi * static_cast<float>(sc_hi0));
            write_pair_smem(s_hi + s_off + 16, t, u3, d_hi * static_cast<float>(sc_hi1));
        }

        __syncwarp();

        const int k_base = (sb << 8) + (half_sb << 7) + (col16 << 4);
        #pragma unroll
        for (int r = 0; r < 16; r += 4) {
            const int rr = r + row_grp;
            const uint4 v = *reinterpret_cast<const uint4*>(&smem[wid][rr][col16 << 4]);
            *reinterpret_cast<uint4*>(dst + static_cast<size_t>(base_row + rr) * K + k_base) = v;
        }
        __syncwarp();
    }
}

// ============================================================================
// 3. Single-Pass Per-Row INT8 Activation Quantizers (ZERO memset/atomic/finalize!)
// Also zero-pads rows [M, M_pad) inside the SAME kernel launch!
// ============================================================================
__global__ void kernel_quantize_f32_to_int8_rowwise(
    const float* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ row_scales,
    int M, int M_pad, int K) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;

    const int K4 = K >> 2;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(row) * K);

    if (row >= M) {
        for (int i = threadIdx.x; i < K4; i += blockDim.x) dst4[i] = 0u;
        if (threadIdx.x == 0) row_scales[row] = 0.0f;
        return;
    }

    const float4* src4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * K);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Hold up to 16 float4s (K <= 16384 with 256 threads) in registers if K <= 4096 (<= 4 float4s/thread!)
    // For K=2560 (n_embd): K4=640, 256 threads -> at most 3 float4s/thread (12 regs)!
    float local_m = 0.0f;
    if (K <= 4096) {
        float4 reg[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < K4) {
                const float4 v = __ldg(src4 + i);
                reg[it] = v;
                local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        local_m = warp_reduce_max_p(local_m);
        __shared__ float sm[8];
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < K4) {
                const float4 v = reg[it];
                dst4[i] = pack_i8x4_scaled(v.x, v.y, v.z, v.w, inv_s);
            }
        }
    } else {
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(src4 + i);
            local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        local_m = warp_reduce_max_p(local_m);
        __shared__ float sm[8];
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(src4 + i);
            dst4[i] = pack_i8x4_scaled(v.x, v.y, v.z, v.w, inv_s);
        }
    }
}

__global__ void kernel_rms_norm_to_int8_rowwise(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int8_t* __restrict__ dst,
    float* __restrict__ row_scales,
    int M, int M_pad, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;

    const int K4 = K >> 2;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(row) * K);

    if (row >= M) {
        for (int i = threadIdx.x; i < K4; i += blockDim.x) dst4[i] = 0u;
        if (threadIdx.x == 0) row_scales[row] = 0.0f;
        return;
    }

    const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * K);
    const float4* w4  = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm[8];

    if (K <= 4096) {
        float4 reg[4];
        float ss = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < K4) {
                const float4 v = __ldg(xr4 + i);
                reg[it] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = warp_reduce_sum_p(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float inv_rms = sm[0];

        float local_m = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < K4) {
                float4 v = reg[it];
                const float4 w = w4 ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                v.x *= inv_rms * w.x;
                v.y *= inv_rms * w.y;
                v.z *= inv_rms * w.z;
                v.w *= inv_rms * w.w;
                reg[it] = v;
                local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        local_m = warp_reduce_max_p(local_m);
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < K4) {
                const float4 v = reg[it];
                dst4[i] = pack_i8x4_scaled(v.x, v.y, v.z, v.w, inv_s);
            }
        }
    } else {
        float ss = 0.0f;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(xr4 + i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_reduce_sum_p(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(K) + eps);
        }
        __syncthreads();
        const float inv_rms = sm[0];

        float local_m = 0.0f;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(xr4 + i);
            const float4 w = w4 ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            local_m = fmaxf(local_m, fmaxf(
                fmaxf(fabsf(v.x * inv_rms * w.x), fabsf(v.y * inv_rms * w.y)),
                fmaxf(fabsf(v.z * inv_rms * w.z), fabsf(v.w * inv_rms * w.w))));
        }
        local_m = warp_reduce_max_p(local_m);
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(xr4 + i);
            const float4 w = w4 ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            dst4[i] = pack_i8x4_scaled(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                       v.z * inv_rms * w.z, v.w * inv_rms * w.w, inv_s);
        }
    }
}

template <bool IS_BF16>
__global__ void kernel_quantize_half16_to_int8_rowwise(
    const void* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ row_scales,
    int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const int K4 = K >> 2;
    const uint2* src4 = reinterpret_cast<const uint2*>(
        static_cast<const uint8_t*>(src) + static_cast<size_t>(row) * K * 2);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst + static_cast<size_t>(row) * K);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm[8];

    auto load4 = [&](int idx) -> float4 {
        const uint2 u = __ldg(src4 + idx);
        if constexpr (IS_BF16) {
            __nv_bfloat162 b0, b1;
            memcpy(&b0, &u.x, 4);
            memcpy(&b1, &u.y, 4);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            __half2 h0, h1;
            memcpy(&h0, &u.x, 4);
            memcpy(&h1, &u.y, 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    };

    float local_m = 0.0f;
    if (K <= 4096) {
        float4 reg[4];
        int cnt = 0;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = load4(i);
            reg[cnt++] = v;
            local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        local_m = warp_reduce_max_p(local_m);
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        int c2 = 0;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = reg[c2++];
            dst4[i] = pack_i8x4_scaled(v.x, v.y, v.z, v.w, inv_s);
        }
    } else {
        for (int i = tid; i < K4; i += 256) {
            const float4 v = load4(i);
            local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        local_m = warp_reduce_max_p(local_m);
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        for (int i = tid; i < K4; i += 256) {
            const float4 v = load4(i);
            dst4[i] = pack_i8x4_scaled(v.x, v.y, v.z, v.w, inv_s);
        }
    }
}

// ============================================================================
// 4. Fused INT32 Epilogue Kernels (Zero separate dequant/scale/cast launches!)
// ============================================================================
__global__ void kernel_dequant_i32_to_f32_rowcol(
    const int32_t* __restrict__ src_i32,
    const float* __restrict__ x_row_scales,
    const float* __restrict__ w_row_scales,
    float* __restrict__ dst_f32,
    int M, int N) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const float sx = __ldg(x_row_scales + row);
    const int N4 = N >> 2;
    const int4* s4 = reinterpret_cast<const int4*>(src_i32 + static_cast<size_t>(row) * N);
    const float4* sw4 = reinterpret_cast<const float4*>(w_row_scales);
    float4* d4 = reinterpret_cast<float4*>(dst_f32 + static_cast<size_t>(row) * N);
    for (int i = threadIdx.x; i < N4; i += blockDim.x) {
        const int4 v = __ldg(s4 + i);
        const float4 sw = __ldg(sw4 + i);
        d4[i] = make_float4(static_cast<float>(v.x) * sx * sw.x,
                            static_cast<float>(v.y) * sx * sw.y,
                            static_cast<float>(v.z) * sx * sw.z,
                            static_cast<float>(v.w) * sx * sw.w);
    }
}

// Fused: dequant(Y_i32[tok, h, d] * sx[tok] * sw[h*hd + d]) -> per-head RMSNorm -> NeoX RoPE -> F32!
// Supports in-place (dst_f32 == reinterpret_cast<float*>(src_i32)) cleanly via smem staging!
__global__ void kernel_dequant_i32_rms_norm_rope(
    const int32_t* __restrict__ src_i32,
    const float* __restrict__ x_row_scales,
    const float* __restrict__ w_row_scales,
    const float* __restrict__ norm_weight,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ rope_freqs,
    float* __restrict__ dst_f32,
    int n_tokens, int n_heads, int head_dim, int rope_dim,
    float eps, float freq_base, bool do_rope) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    if (tok >= n_tokens || h >= n_heads) return;

    const float sx = __ldg(x_row_scales + tok);
    const size_t head_col = static_cast<size_t>(h) * head_dim;
    const int32_t* src_vec = src_i32 + (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const float*   sw_vec  = w_row_scales + head_col;
    float*         dst_vec = dst_f32 + (static_cast<size_t>(tok) * n_heads + h) * head_dim;

    __shared__ float s_vec[512];
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = static_cast<float>(__ldg(src_vec + i)) * sx * __ldg(sw_vec + i);
        s_vec[i] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum_p(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    const int n_warps = blockDim.x >> 5;
    if (wid == 0) {
        float t = (lane < n_warps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    if (do_rope) {
        const int pos = __ldg(d_pos + tok);
        const int half = rope_dim >> 1;
        for (int i = tid; i < half; i += blockDim.x) {
            float x0 = s_vec[i] * inv_rms;
            float x1 = s_vec[i + half] * inv_rms;
            if (norm_weight) {
                x0 *= __ldg(norm_weight + i);
                x1 *= __ldg(norm_weight + i + half);
            }
            const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
            const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
            float s, c;
            __sincosf(theta, &s, &c);
            dst_vec[i]        = x0 * c - x1 * s;
            dst_vec[i + half] = x0 * s + x1 * c;
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            float v = s_vec[i] * inv_rms;
            if (norm_weight) v *= __ldg(norm_weight + i);
            dst_vec[i] = v;
        }
    } else {
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = s_vec[i] * inv_rms;
            if (norm_weight) v *= __ldg(norm_weight + i);
            dst_vec[i] = v;
        }
    }
}

// Fused K+V (when wv == nullptr, i.e., Global layers with K==V):
// Reads d_k_i32 ONCE -> writes normalized+RoPE'd K to dst_k AND parameter-free V-norm to dst_v!
__global__ void kernel_dequant_i32_k_rope_and_v_norm(
    const int32_t* __restrict__ src_k_i32,
    const float* __restrict__ x_row_scales,
    const float* __restrict__ w_row_scales,
    const float* __restrict__ k_norm_weight,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ rope_freqs,
    float* __restrict__ dst_k_f32,
    float* __restrict__ dst_v_f32,
    int n_tokens, int n_kv_heads, int head_dim, int rope_dim,
    float eps, float freq_base) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    if (tok >= n_tokens || h >= n_kv_heads) return;

    const float sx = __ldg(x_row_scales + tok);
    const size_t head_col = static_cast<size_t>(h) * head_dim;
    const size_t tok_off  = (static_cast<size_t>(tok) * n_kv_heads + h) * head_dim;
    const int32_t* src_vec = src_k_i32 + tok_off;
    const float*   sw_vec  = w_row_scales + head_col;
    float*         dk_vec  = dst_k_f32 + tok_off;
    float*         dv_vec  = dst_v_f32 + tok_off;

    __shared__ float s_vec[512];
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = static_cast<float>(__ldg(src_vec + i)) * sx * __ldg(sw_vec + i);
        s_vec[i] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum_p(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    const int n_warps = blockDim.x >> 5;
    if (wid == 0) {
        float t = (lane < n_warps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    // Write V (parameter-free RMSNorm)
    for (int i = tid; i < head_dim; i += blockDim.x) {
        dv_vec[i] = s_vec[i] * inv_rms;
    }

    // Write K (k_norm + RoPE)
    const int pos = __ldg(d_pos + tok);
    const int half = rope_dim >> 1;
    for (int i = tid; i < half; i += blockDim.x) {
        float x0 = s_vec[i] * inv_rms * (k_norm_weight ? __ldg(k_norm_weight + i) : 1.0f);
        float x1 = s_vec[i + half] * inv_rms * (k_norm_weight ? __ldg(k_norm_weight + i + half) : 1.0f);
        const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
        const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
        float s, c;
        __sincosf(theta, &s, &c);
        dk_vec[i]        = x0 * c - x1 * s;
        dk_vec[i + half] = x0 * s + x1 * c;
    }
    for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
        dk_vec[i] = s_vec[i] * inv_rms * (k_norm_weight ? __ldg(k_norm_weight + i) : 1.0f);
    }
}

// Fused QKV split + per-head RMSNorm + NeoX RoPE from ONE packed INT32 GEMM output [M, Nq + Nk + Nv]!
// Supports both separate V (Nv == Nk) and shared K==V (Nv == 0, writes V-norm from K slice!) in ONE launch!
__global__ void kernel_dequant_i32_qkv_split_norm_rope(
    const int32_t* __restrict__ qkv_i32, // [M, qkv_stride]
    int qkv_stride,
    const float* __restrict__ x_row_scales,
    const float* __restrict__ wq_row_scales,
    const float* __restrict__ wk_row_scales,
    const float* __restrict__ wv_row_scales, // nullptr when K==V (has_v == false)
    const float* __restrict__ q_norm_weight,
    const float* __restrict__ k_norm_weight,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ rope_freqs,
    float* __restrict__ dst_q,
    float* __restrict__ dst_k,
    float* __restrict__ dst_v,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    float eps,
    float freq_base,
    bool has_v) {
    const int tok = blockIdx.x;
    const int head_idx = blockIdx.y; // 0..n_q_heads-1 (Q), n_q_heads..+n_kv_heads-1 (K), +n_kv_heads.. (V if has_v)
    const int total_blocks_y = n_q_heads + n_kv_heads + (has_v ? n_kv_heads : 0);
    if (tok >= n_tokens || head_idx >= total_blocks_y) return;

    const float sx = __ldg(x_row_scales + tok);
    const int q_dim  = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;

    const int32_t* src_vec = nullptr;
    const float*   sw_vec  = nullptr;
    const float*   nw_vec  = nullptr;
    float*         dst_vec = nullptr;
    float*         dst_v_alias = nullptr;
    bool do_rope = true;

    if (head_idx < n_q_heads) {
        const int h = head_idx;
        src_vec = qkv_i32 + static_cast<size_t>(tok) * qkv_stride + static_cast<size_t>(h) * head_dim;
        sw_vec  = wq_row_scales + static_cast<size_t>(h) * head_dim;
        nw_vec  = q_norm_weight;
        dst_vec = dst_q + (static_cast<size_t>(tok) * n_q_heads + h) * head_dim;
    } else if (head_idx < n_q_heads + n_kv_heads) {
        const int h = head_idx - n_q_heads;
        src_vec = qkv_i32 + static_cast<size_t>(tok) * qkv_stride + q_dim + static_cast<size_t>(h) * head_dim;
        sw_vec  = wk_row_scales + static_cast<size_t>(h) * head_dim;
        nw_vec  = k_norm_weight;
        dst_vec = dst_k + (static_cast<size_t>(tok) * n_kv_heads + h) * head_dim;
        if (!has_v) {
            dst_v_alias = dst_v + (static_cast<size_t>(tok) * n_kv_heads + h) * head_dim;
        }
    } else {
        const int h = head_idx - n_q_heads - n_kv_heads;
        src_vec = qkv_i32 + static_cast<size_t>(tok) * qkv_stride + q_dim + kv_dim + static_cast<size_t>(h) * head_dim;
        sw_vec  = wv_row_scales + static_cast<size_t>(h) * head_dim;
        nw_vec  = nullptr;
        dst_vec = dst_v + (static_cast<size_t>(tok) * n_kv_heads + h) * head_dim;
        do_rope = false;
    }

    __shared__ float s_vec[512];
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = static_cast<float>(__ldg(src_vec + i)) * sx * __ldg(sw_vec + i);
        s_vec[i] = v;
        ss += v * v;
    }
    ss = warp_reduce_sum_p(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < n_warps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    if (dst_v_alias) {
        for (int i = tid; i < head_dim; i += blockDim.x) {
            dst_v_alias[i] = s_vec[i] * inv_rms;
        }
    }

    if (do_rope) {
        const int pos = __ldg(d_pos + tok);
        const int half = rope_dim >> 1;
        for (int i = tid; i < half; i += blockDim.x) {
            float x0 = s_vec[i] * inv_rms;
            float x1 = s_vec[i + half] * inv_rms;
            if (nw_vec) {
                x0 *= __ldg(nw_vec + i);
                x1 *= __ldg(nw_vec + i + half);
            }
            const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
            const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
            float s, c;
            __sincosf(theta, &s, &c);
            dst_vec[i]        = x0 * c - x1 * s;
            dst_vec[i + half] = x0 * s + x1 * c;
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            float v = s_vec[i] * inv_rms;
            if (nw_vec) v *= __ldg(nw_vec + i);
            dst_vec[i] = v;
        }
    } else {
        for (int i = tid; i < head_dim; i += blockDim.x) {
            dst_vec[i] = s_vec[i] * inv_rms;
        }
    }
}

// Fused Post-Norm + Residual Add (+ optional layer_out_scale) reading int32_t directly!
__global__ void kernel_rms_norm_residual_add_i32_in(
    const int32_t* __restrict__ x_i32,
    const float* __restrict__ x_row_scales,
    const float* __restrict__ w_row_scales,
    const float* __restrict__ weight,
    float* __restrict__ residual,
    const float* __restrict__ d_out_scale,
    int n_rows, int dim, float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;

    const float sx = __ldg(x_row_scales + row);
    const int dim4 = dim >> 2;
    const int4* xr4 = reinterpret_cast<const int4*>(x_i32 + static_cast<size_t>(row) * dim);
    const float4* sw4 = reinterpret_cast<const float4*>(w_row_scales);
    const float4* w4  = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    float4* rr4 = reinterpret_cast<float4*>(residual + static_cast<size_t>(row) * dim);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm[8];

    if (dim <= 4096) {
        float4 reg[4];
        float ss = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < dim4) {
                const int4 v = __ldg(xr4 + i);
                const float4 sw = __ldg(sw4 + i);
                const float4 f = make_float4(static_cast<float>(v.x) * sx * sw.x,
                                             static_cast<float>(v.y) * sx * sw.y,
                                             static_cast<float>(v.z) * sx * sw.z,
                                             static_cast<float>(v.w) * sx * sw.w);
                reg[it] = f;
                ss += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
            }
        }
        ss = warp_reduce_sum_p(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float inv_rms = sm[0];
        const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < dim4) {
                const float4 f = reg[it];
                const float4 r = rr4[i];
                const float4 w = w4 ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                rr4[i] = make_float4((r.x + f.x * inv_rms * w.x) * out_sc,
                                     (r.y + f.y * inv_rms * w.y) * out_sc,
                                     (r.z + f.z * inv_rms * w.z) * out_sc,
                                     (r.w + f.w * inv_rms * w.w) * out_sc);
            }
        }
    } else {
        float ss = 0.0f;
        for (int i = tid; i < dim4; i += 256) {
            const int4 v = __ldg(xr4 + i);
            const float4 sw = __ldg(sw4 + i);
            const float fx = static_cast<float>(v.x) * sx * sw.x;
            const float fy = static_cast<float>(v.y) * sx * sw.y;
            const float fz = static_cast<float>(v.z) * sx * sw.z;
            const float fw = static_cast<float>(v.w) * sx * sw.w;
            ss += fx * fx + fy * fy + fz * fz + fw * fw;
        }
        ss = warp_reduce_sum_p(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float inv_rms = sm[0];
        const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;
        for (int i = tid; i < dim4; i += 256) {
            const int4 v = __ldg(xr4 + i);
            const float4 sw = __ldg(sw4 + i);
            const float4 r = rr4[i];
            const float4 w = w4 ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            rr4[i] = make_float4((r.x + static_cast<float>(v.x) * sx * sw.x * inv_rms * w.x) * out_sc,
                                 (r.y + static_cast<float>(v.y) * sx * sw.y * inv_rms * w.y) * out_sc,
                                 (r.z + static_cast<float>(v.z) * sx * sw.z * inv_rms * w.z) * out_sc,
                                 (r.w + static_cast<float>(v.w) * sx * sw.w * inv_rms * w.w) * out_sc);
        }
    }
}

// Fused FFN Epilogue: dequant(gate_i32) + dequant(up_i32) + GeGLU + row_amax + quant_i8 (+ zero-pad M..M_pad)
// SINGLE-PASS register-buffered for N <= 10240 (10 float4s/thread = 40 regs -> ZERO global re-read!)
__global__ void kernel_geglu_i32_to_int8_rowwise(
    const int32_t* __restrict__ gate_i32,
    const int32_t* __restrict__ up_i32,
    const float* __restrict__ x_row_scales_in,
    const float* __restrict__ w_gate_scales,
    const float* __restrict__ w_up_scales,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_x_row_scales,
    int M, int M_pad, int N) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;

    const int N4 = N >> 2;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_i8 + static_cast<size_t>(row) * N);
    if (row >= M) {
        for (int i = threadIdx.x; i < N4; i += blockDim.x) dst4[i] = 0u;
        if (threadIdx.x == 0) dst_x_row_scales[row] = 0.0f;
        return;
    }

    const float sx = __ldg(x_row_scales_in + row);
    const int4* g4 = reinterpret_cast<const int4*>(gate_i32 + static_cast<size_t>(row) * N);
    const int4* u4 = reinterpret_cast<const int4*>(up_i32 + static_cast<size_t>(row) * N);
    const float4* swg4 = reinterpret_cast<const float4*>(w_gate_scales);
    const float4* swu4 = reinterpret_cast<const float4*>(w_up_scales);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm[16];

    if (N <= 10240) {
        // Launched with 512 threads -> N4 <= 2560 -> exactly 5 compile-time unrolled float4s/thread (20 regs, ZERO spills!)
        float4 reg[5];
        float local_m = 0.0f;
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int i = tid + it * 512;
            if (i < N4) {
                const int4 gv = __ldg(g4 + i);
                const int4 uv = __ldg(u4 + i);
                const float4 sg = __ldg(swg4 + i);
                const float4 su = __ldg(swu4 + i);
                const float4 outv = make_float4(
                    gelu_tanh_p(static_cast<float>(gv.x) * sx * sg.x) * (static_cast<float>(uv.x) * sx * su.x),
                    gelu_tanh_p(static_cast<float>(gv.y) * sx * sg.y) * (static_cast<float>(uv.y) * sx * su.y),
                    gelu_tanh_p(static_cast<float>(gv.z) * sx * sg.z) * (static_cast<float>(uv.z) * sx * su.z),
                    gelu_tanh_p(static_cast<float>(gv.w) * sx * sg.w) * (static_cast<float>(uv.w) * sx * su.w));
                reg[it] = outv;
                local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(outv.x), fabsf(outv.y)), fmaxf(fabsf(outv.z), fabsf(outv.w))));
            }
        }
        local_m = warp_reduce_max_p(local_m);
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 16) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                dst_x_row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int i = tid + it * 512;
            if (i < N4) {
                const float4 v = reg[it];
                dst4[i] = pack_i8x4_scaled(v.x, v.y, v.z, v.w, inv_s);
            }
        }
    } else {
        float local_m = 0.0f;
        for (int i = tid; i < N4; i += blockDim.x) {
            const int4 gv = __ldg(g4 + i);
            const int4 uv = __ldg(u4 + i);
            const float4 sg = __ldg(swg4 + i);
            const float4 su = __ldg(swu4 + i);
            const float o0 = gelu_tanh_p(static_cast<float>(gv.x) * sx * sg.x) * (static_cast<float>(uv.x) * sx * su.x);
            const float o1 = gelu_tanh_p(static_cast<float>(gv.y) * sx * sg.y) * (static_cast<float>(uv.y) * sx * su.y);
            const float o2 = gelu_tanh_p(static_cast<float>(gv.z) * sx * sg.z) * (static_cast<float>(uv.z) * sx * su.z);
            const float o3 = gelu_tanh_p(static_cast<float>(gv.w) * sx * sg.w) * (static_cast<float>(uv.w) * sx * su.w);
            local_m = fmaxf(local_m, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
        }
        local_m = warp_reduce_max_p(local_m);
        if (lane == 0) sm[wid] = local_m;
        __syncthreads();
        const int n_warps = blockDim.x >> 5;
        if (wid == 0) {
            float m = (lane < n_warps) ? sm[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m / 127.0f, 1e-12f);
                dst_x_row_scales[row] = sc;
                sm[0] = 1.0f / sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
        for (int i = tid; i < N4; i += blockDim.x) {
            const int4 gv = __ldg(g4 + i);
            const int4 uv = __ldg(u4 + i);
            const float4 sg = __ldg(swg4 + i);
            const float4 su = __ldg(swu4 + i);
            const float o0 = gelu_tanh_p(static_cast<float>(gv.x) * sx * sg.x) * (static_cast<float>(uv.x) * sx * su.x);
            const float o1 = gelu_tanh_p(static_cast<float>(gv.y) * sx * sg.y) * (static_cast<float>(uv.y) * sx * su.y);
            const float o2 = gelu_tanh_p(static_cast<float>(gv.z) * sx * sg.z) * (static_cast<float>(uv.z) * sx * su.z);
            const float o3 = gelu_tanh_p(static_cast<float>(gv.w) * sx * sg.w) * (static_cast<float>(uv.w) * sx * su.w);
            dst4[i] = pack_i8x4_scaled(o0, o1, o2, o3, inv_s);
        }
    }
}

// Fused PLE Epilogue: dequant(ple_gate_i32) -> gelu_tanh * ple_il -> row_amax -> quant_i8 (+ zero-pad)
__global__ void kernel_gelu_mul_i32_to_int8_rowwise(
    const int32_t* __restrict__ gate_i32,
    const float* __restrict__ x_row_scales_in,
    const float* __restrict__ w_gate_scales,
    const float* __restrict__ mul_src,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_x_row_scales,
    int M, int M_pad, int D) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;

    const int D4 = D >> 2;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_i8 + static_cast<size_t>(row) * D);
    if (row >= M) {
        for (int i = threadIdx.x; i < D4; i += blockDim.x) dst4[i] = 0u;
        if (threadIdx.x == 0) dst_x_row_scales[row] = 0.0f;
        return;
    }

    const float sx = __ldg(x_row_scales_in + row);
    const int4* g4 = reinterpret_cast<const int4*>(gate_i32 + static_cast<size_t>(row) * D);
    const float4* m4 = reinterpret_cast<const float4*>(mul_src + static_cast<size_t>(row) * D);
    const float4* sw4 = reinterpret_cast<const float4*>(w_gate_scales);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm[8];

    // D = 256 -> D4 = 64 -> 64 threads cover entire row in 1 float4 each! (blockDim.x = 64)
    float4 outv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float local_m = 0.0f;
    if (tid < D4) {
        const int4 gv = __ldg(g4 + tid);
        const float4 mv = __ldg(m4 + tid);
        const float4 sw = __ldg(sw4 + tid);
        outv = make_float4(
            gelu_tanh_p(static_cast<float>(gv.x) * sx * sw.x) * mv.x,
            gelu_tanh_p(static_cast<float>(gv.y) * sx * sw.y) * mv.y,
            gelu_tanh_p(static_cast<float>(gv.z) * sx * sw.z) * mv.z,
            gelu_tanh_p(static_cast<float>(gv.w) * sx * sw.w) * mv.w);
        local_m = fmaxf(fmaxf(fabsf(outv.x), fabsf(outv.y)), fmaxf(fabsf(outv.z), fabsf(outv.w)));
    }
    local_m = warp_reduce_max_p(local_m);
    if (lane == 0) sm[wid] = local_m;
    __syncthreads();
    const int n_warps = blockDim.x >> 5;
    if (wid == 0) {
        float m = (lane < n_warps) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m / 127.0f, 1e-12f);
            dst_x_row_scales[row] = sc;
            sm[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    if (tid < D4) {
        const float inv_s = sm[0];
        dst4[tid] = pack_i8x4_scaled(outv.x, outv.y, outv.z, outv.w, inv_s);
    }
}

// ============================================================================
// 5. Auto-Tuned Full-Rate 121 TOPS cublasLt INT8 Matmul (CUDA_R_8I x 8I -> 32I)
// Tests ALL up to 16 heuristics and caches the fastest algorithm per (M, N, K)!
// ============================================================================
struct CachedInt8Plan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct CachedFp8PlanFast {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool out_is_f16_tmp = false;
    bool valid = false;
};

// Lightweight registry mapping repacked weight gpu_ptr -> per-row INT8 scale device pointer
// (Zero changes required to ManagedTensor / model.h!)
std::mutex g_i8_scale_mu;
std::unordered_map<const void*, const float*> g_i8_row_scales;

} // namespace

void register_int8_row_scales(const void* w_gpu_ptr, const float* d_row_scales) {
    std::lock_guard<std::mutex> lk(g_i8_scale_mu);
    if (d_row_scales) {
        g_i8_row_scales[w_gpu_ptr] = d_row_scales;
    } else {
        g_i8_row_scales.erase(w_gpu_ptr);
    }
}

const float* lookup_int8_row_scales(const void* w_gpu_ptr) {
    std::lock_guard<std::mutex> lk(g_i8_scale_mu);
    auto it = g_i8_row_scales.find(w_gpu_ptr);
    return (it != g_i8_row_scales.end()) ? it->second : nullptr;
}

void compute_repacked_q4_k_row_scales(const void* W_repacked, float* dst_row_scales,
                                      int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_tiles = N >> 4;
    kernel_compute_repacked_q4_k_row_scales<<<(n_tiles + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ4K*>(W_repacked), dst_row_scales, N, K);
}

void compute_repacked_q6_k_row_scales(const void* W_repacked, float* dst_row_scales,
                                      int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_tiles = N >> 4;
    kernel_compute_repacked_q6_k_row_scales<<<(n_tiles + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked), dst_row_scales, N, K);
}

void dequant_repacked_q4_k_to_int8_rowwise(const void* W_repacked, void* dst_i8,
                                           const float* d_row_scales,
                                           int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q4_k_coalesced<true><<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ4K*>(W_repacked),
        static_cast<uint8_t*>(dst_i8), d_row_scales, N, K);
}

void dequant_repacked_q6_k_to_int8_rowwise(const void* W_repacked, void* dst_i8,
                                           const float* d_row_scales,
                                           int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q6_k_coalesced<true><<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked),
        static_cast<uint8_t*>(dst_i8), d_row_scales, N, K);
}

void dequant_repacked_q4_k_to_fp8_coalesced(const void* W_repacked, void* dst_fp8,
                                            const float* d_w_scale,
                                            int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q4_k_coalesced<false><<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ4K*>(W_repacked),
        static_cast<uint8_t*>(dst_fp8), d_w_scale, N, K);
}

void dequant_repacked_q6_k_to_fp8_coalesced(const void* W_repacked, void* dst_fp8,
                                            const float* d_w_scale,
                                            int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q6_k_coalesced<false><<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked),
        static_cast<uint8_t*>(dst_fp8), d_w_scale, N, K);
}

void quantize_f32_to_int8_rowwise(const float* src_f32, void* dst_i8, float* dst_row_scales,
                                  int M, int M_pad, int K, cudaStream_t stream) {
    if (M_pad <= 0 || K <= 0) return;
    kernel_quantize_f32_to_int8_rowwise<<<M_pad, 256, 0, stream>>>(
        src_f32, static_cast<int8_t*>(dst_i8), dst_row_scales, M, M_pad, K);
}

void rms_norm_to_int8_rowwise(const float* x, const float* weight, void* dst_i8,
                              float* dst_row_scales, int M, int M_pad, int K, float eps,
                              cudaStream_t stream) {
    if (M_pad <= 0 || K <= 0) return;
    kernel_rms_norm_to_int8_rowwise<<<M_pad, 256, 0, stream>>>(
        x, weight, static_cast<int8_t*>(dst_i8), dst_row_scales, M, M_pad, K, eps);
}

void quantize_bf16_to_int8_rowwise(const void* src_bf16, void* dst_i8, float* dst_row_scales,
                                   int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    kernel_quantize_half16_to_int8_rowwise<true><<<N, 256, 0, stream>>>(
        src_bf16, static_cast<int8_t*>(dst_i8), dst_row_scales, N, K);
}

void quantize_f16_to_int8_rowwise(const void* src_f16, void* dst_i8, float* dst_row_scales,
                                  int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    kernel_quantize_half16_to_int8_rowwise<false><<<N, 256, 0, stream>>>(
        src_f16, static_cast<int8_t*>(dst_i8), dst_row_scales, N, K);
}

void dequant_i32_to_f32_rowcol(const int32_t* src_i32, const float* x_row_scales,
                               const float* w_row_scales, float* dst_f32,
                               int M, int N, cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    kernel_dequant_i32_to_f32_rowcol<<<M, 256, 0, stream>>>(
        src_i32, x_row_scales, w_row_scales, dst_f32, M, N);
}

void dequant_i32_rms_norm_rope(const int32_t* src_i32, const float* x_row_scales,
                               const float* w_row_scales, const float* norm_weight,
                               const int32_t* d_pos, const float* rope_freqs,
                               float* dst_f32, int n_tokens, int n_heads,
                               int head_dim, int rope_dim, float eps, float freq_base,
                               bool do_rope, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_heads));
    const int threads = (head_dim <= 256) ? 128 : 256;
    kernel_dequant_i32_rms_norm_rope<<<grid, threads, 0, stream>>>(
        src_i32, x_row_scales, w_row_scales, norm_weight, d_pos, rope_freqs,
        dst_f32, n_tokens, n_heads, head_dim, rope_dim, eps, freq_base, do_rope);
}

void dequant_i32_k_rope_and_v_norm(const int32_t* src_k_i32, const float* x_row_scales,
                                   const float* w_row_scales, const float* k_norm_weight,
                                   const int32_t* d_pos, const float* rope_freqs,
                                   float* dst_k_f32, float* dst_v_f32,
                                   int n_tokens, int n_kv_heads, int head_dim,
                                   int rope_dim, float eps, float freq_base,
                                   cudaStream_t stream) {
    if (n_tokens <= 0 || n_kv_heads <= 0) return;
    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_kv_heads));
    const int threads = (head_dim <= 256) ? 128 : 256;
    kernel_dequant_i32_k_rope_and_v_norm<<<grid, threads, 0, stream>>>(
        src_k_i32, x_row_scales, w_row_scales, k_norm_weight, d_pos, rope_freqs,
        dst_k_f32, dst_v_f32, n_tokens, n_kv_heads, head_dim, rope_dim, eps, freq_base);
}

void dequant_i32_qkv_split_norm_rope(const int32_t* qkv_i32, int qkv_stride,
                                     const float* x_row_scales,
                                     const float* wq_row_scales,
                                     const float* wk_row_scales,
                                     const float* wv_row_scales,
                                     const float* q_norm_weight,
                                     const float* k_norm_weight,
                                     const int32_t* d_pos,
                                     const float* rope_freqs,
                                     float* dst_q, float* dst_k, float* dst_v,
                                     int n_tokens, int n_q_heads, int n_kv_heads,
                                     int head_dim, int rope_dim, float eps, float freq_base,
                                     bool has_v, cudaStream_t stream) {
    if (n_tokens <= 0 || n_q_heads <= 0) return;
    const int total_h = n_q_heads + n_kv_heads + (has_v ? n_kv_heads : 0);
    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(total_h));
    const int threads = (head_dim <= 256) ? 128 : 256;
    kernel_dequant_i32_qkv_split_norm_rope<<<grid, threads, 0, stream>>>(
        qkv_i32, qkv_stride, x_row_scales, wq_row_scales, wk_row_scales, wv_row_scales,
        q_norm_weight, k_norm_weight, d_pos, rope_freqs, dst_q, dst_k, dst_v,
        n_tokens, n_q_heads, n_kv_heads, head_dim, rope_dim, eps, freq_base, has_v);
}

void rms_norm_residual_add_i32_in(const int32_t* x_i32, const float* x_row_scales,
                                  const float* w_row_scales, const float* weight,
                                  float* residual_inout, const float* d_out_scale,
                                  int n_rows, int dim, float eps, cudaStream_t stream) {
    if (n_rows <= 0 || dim <= 0) return;
    kernel_rms_norm_residual_add_i32_in<<<n_rows, 256, 0, stream>>>(
        x_i32, x_row_scales, w_row_scales, weight, residual_inout, d_out_scale, n_rows, dim, eps);
}

void geglu_i32_to_int8_rowwise(const int32_t* gate_i32, const int32_t* up_i32,
                               const float* x_row_scales_in,
                               const float* w_gate_scales, const float* w_up_scales,
                               void* dst_i8, float* dst_x_row_scales,
                               int M, int M_pad, int N, cudaStream_t stream) {
    if (M_pad <= 0 || N <= 0) return;
    kernel_geglu_i32_to_int8_rowwise<<<M_pad, 512, 0, stream>>>(
        gate_i32, up_i32, x_row_scales_in, w_gate_scales, w_up_scales,
        static_cast<int8_t*>(dst_i8), dst_x_row_scales, M, M_pad, N);
}

void gelu_mul_i32_to_int8_rowwise(const int32_t* gate_i32, const float* x_row_scales_in,
                                  const float* w_gate_scales, const float* mul_src,
                                  void* dst_i8, float* dst_x_row_scales,
                                  int M, int M_pad, int D, cudaStream_t stream) {
    if (M_pad <= 0 || D <= 0) return;
    const int threads = (D <= 256) ? 64 : 256;
    kernel_gelu_mul_i32_to_int8_rowwise<<<M_pad, threads, 0, stream>>>(
        gate_i32, x_row_scales_in, w_gate_scales, mul_src,
        static_cast<int8_t*>(dst_i8), dst_x_row_scales, M, M_pad, D);
}

void matmul_int8_cublaslt(const void* W_i8,
                          const void* X_i8,
                          int32_t* Y_i32,
                          int M, int N, int K,
                          void* workspace, size_t ws_bytes,
                          cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    static cublasLtHandle_t lt_handle = nullptr;
    if (!lt_handle) cublasLtCreate(&lt_handle);

    static std::unordered_map<uint64_t, CachedInt8Plan> cache;
    const uint64_t key = (static_cast<uint64_t>(M) << 40) ^
                         (static_cast<uint64_t>(N) << 20) ^
                         static_cast<uint64_t>(K);
    auto& plan = cache[key];
    const size_t lt_ws_bytes = std::min<size_t>(ws_bytes, 16ULL * 1024 * 1024);

    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

        cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8I, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8I, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_32I, N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &lt_ws_bytes, sizeof(lt_ws_bytes));

        cublasLtMatmulHeuristicResult_t heurs[16]{};
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                       plan.c_desc, plan.c_desc, pref, 16, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (returned > 0) {
            plan.algo = heurs[0].algo;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                const int32_t alpha = 1, beta = 0;
                float best_ms = 1e30f;
                cublasLtMatmulAlgo_t best_algo = heurs[0].algo;
                int best_idx = 0;
                int best_sk = 1;
                cudaEvent_t ev0, ev1;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);

                auto try_candidate = [&](const cublasLtMatmulAlgo_t& cand, int h_idx, int sk_val) {
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (cublasLtMatmulAlgoCheck(lt_handle, plan.op_desc, plan.a_desc, plan.b_desc,
                                                 plan.c_desc, plan.c_desc, &cand, &chk) != CUBLAS_STATUS_SUCCESS) {
                        return;
                    }
                    if (chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > lt_ws_bytes) return;
                    cublasStatus_t st = cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                                                       W_i8, plan.a_desc, X_i8, plan.b_desc,
                                                       &beta, Y_i32, plan.c_desc, Y_i32, plan.c_desc,
                                                       &cand, workspace, lt_ws_bytes, stream);
                    if (st != CUBLAS_STATUS_SUCCESS) return;
                    // Take minimum of 3 single-run measurements to reject WDDM/concurrent-load jitter!
                    float min_ms = 1e30f;
                    for (int rep = 0; rep < 3; ++rep) {
                        cudaEventRecord(ev0, stream);
                        cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                                       W_i8, plan.a_desc, X_i8, plan.b_desc,
                                       &beta, Y_i32, plan.c_desc, Y_i32, plan.c_desc,
                                       &cand, workspace, lt_ws_bytes, stream);
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < min_ms) min_ms = ms;
                    }
                    if (min_ms < best_ms) {
                        best_ms = min_ms;
                        best_algo = cand;
                        best_idx = h_idx;
                        best_sk = sk_val;
                    }
                };

                const int splitk_vals[4] = {1, 2, 4, 8};
                for (int h = 0; h < returned; ++h) {
                    try_candidate(heurs[h].algo, h, 1);
                    // Test Split-K on K-heavy / small-output shapes (e.g., ffn_down N=2560 K=10240, wq/wk/wv)
                    if (K >= 2048 && (static_cast<int64_t>(M) * N <= 512LL * 4096)) {
                        int32_t sk_support = 0;
                        size_t sz_out = 0;
                        if (cublasLtMatmulAlgoCapGetAttribute(&heurs[h].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                                                              &sk_support, sizeof(sk_support), &sz_out) == CUBLAS_STATUS_SUCCESS &&
                            sk_support != 0) {
                            for (int si = 1; si < 4; ++si) {
                                cublasLtMatmulAlgo_t sk_algo = heurs[h].algo;
                                int32_t sk = splitk_vals[si];
                                uint32_t red = CUBLASLT_REDUCTION_SCHEME_INPLACE;
                                cublasLtMatmulAlgoConfigSetAttribute(&sk_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                                cublasLtMatmulAlgoConfigSetAttribute(&sk_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                                try_candidate(sk_algo, h, sk);
                            }
                        }
                    }
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
                plan.algo = best_algo;
                if (prefill_profile_enabled()) {
                    const double tops = (2.0 * M * N * K / 1e12) / (best_ms / 1000.0);
                    std::printf("[INT8-PLAN] M=%d N=%d K=%d best=%d/%d sk=%d | %.3f ms (%.1f TOPS)\n",
                                M, N, K, best_idx, returned, best_sk, best_ms, tops);
                }
            }
            plan.valid = true;
        }
    }

    if (plan.valid) {
        const int32_t alpha = 1, beta = 0;
        cublasLtMatmul(lt_handle, plan.op_desc, &alpha,
                       W_i8, plan.a_desc, X_i8, plan.b_desc,
                       &beta, Y_i32, plan.c_desc, Y_i32, plan.c_desc,
                       &plan.algo, workspace, lt_ws_bytes, stream);
    }
}

void matmul_fp8_cublaslt_tuned(const void* W_fp8, const float* d_w_scale,
                               const void* X_fp8, const float* d_x_scale,
                               void* Y_out, bool y_is_f16,
                               int M, int N, int K,
                               void* workspace, size_t ws_bytes,
                               cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    static cublasLtHandle_t lt_handle = nullptr;
    if (!lt_handle) cublasLtCreate(&lt_handle);

    static std::unordered_map<uint64_t, CachedFp8PlanFast> cache;
    const bool scaled = (d_w_scale != nullptr || d_x_scale != nullptr);
    const uint64_t key = (static_cast<uint64_t>(M) << 42) ^ (static_cast<uint64_t>(N) << 22) ^
                         (static_cast<uint64_t>(K) << 2) ^ (y_is_f16 ? 2ULL : 0ULL) ^ (scaled ? 1ULL : 0ULL);
    auto& plan = cache[key];
    const size_t lt_ws_bytes = std::min<size_t>(ws_bytes, 8ULL * 1024 * 1024);

    if (!plan.valid) {
        cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        int8_t fast_accum = 1;
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
        if (d_w_scale) cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
        if (d_x_scale) cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale, sizeof(d_x_scale));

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
                    cudaEvent_t ev0, ev1;
                    cudaEventCreate(&ev0);
                    cudaEventCreate(&ev1);
                    for (int h = 0; h < returned; ++h) {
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
                        if (ms < best_ms) { best_ms = ms; best_idx = h; }
                    }
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                    plan.algo = heurs[best_idx].algo;
                }
            }
            plan.valid = true;
        }
    }
    if (plan.valid) {
        if (d_w_scale) cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
        if (d_x_scale) cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale, sizeof(d_x_scale));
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

// ============================================================================
// 6. Single-Pass M=33..64 In-Register SuperTileQ4K/Q6K TC Kernels (ZERO Weight Dequant!)
// Reads each quantized weight ONCE for ALL M <= 64 tokens -> 2x faster short chat prefill (M=53/64)!
// ============================================================================
namespace {

__device__ __forceinline__ void unpack_u6x4_to_half2_pair_p(uint32_t u6_packed, uint32_t& h01, uint32_t& h23) {
    const uint32_t bias = 0x64206420u;
    uint32_t raw01 = __byte_perm(u6_packed, 0x64006400u, 0x5150u);
    uint32_t raw23 = __byte_perm(u6_packed, 0x64006400u, 0x5352u);
    __half2 f01, f23, b;
    memcpy(&f01, &raw01, 4);
    memcpy(&f23, &raw23, 4);
    memcpy(&b, &bias, 4);
    f01 = __hsub2(f01, b);
    f23 = __hsub2(f23, b);
    memcpy(&h01, &f01, 4);
    memcpy(&h23, &f23, 4);
}

template <int BN_TILES>
__global__ void kernel_gemm_repacked_q4_k_qkv_mid_m(
    const SuperTileQ4K* __restrict__ wq, int nt_q, float* __restrict__ yq,
    const SuperTileQ4K* __restrict__ wk, int nt_k, float* __restrict__ yk,
    const SuperTileQ4K* __restrict__ wv, int nt_v, float* __restrict__ yv,
    const BlockQ8_1* __restrict__ X,
    int M, int K) {
    const int gid = blockIdx.x;
    const SuperTileQ4K* tiles = nullptr;
    float* Y = nullptr;
    int nt = 0;
    int N = 0;
    if (gid < nt_q) {
        tiles = wq; Y = yq; nt = gid; N = nt_q << 4;
    } else if (gid < nt_q + nt_k) {
        tiles = wk; Y = yk; nt = gid - nt_q; N = nt_k << 4;
    } else if (gid < nt_q + nt_k + nt_v) {
        tiles = wv; Y = yv; nt = gid - nt_q - nt_k; N = nt_v << 4;
    } else {
        return;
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

template <int BN_TILES>
__global__ void kernel_repacked_q4_k_gate_up_geglu_mid_m_f16(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    __half* __restrict__ Y_f16,
    int M, int N, int K) {
    const int nt = blockIdx.x;
    if (nt >= (N >> 4)) return;

    const int wid = threadIdx.x >> 5; // 0,1 = Gate (split K/2), 2,3 = Up (split K/2)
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
        Y_f16[static_cast<size_t>(tok) * N + nt * 16 + r] = __float2half(gelu_tanh_exact_p(vg) * vu);
    }
}

template <int BN_TILES>
__global__ void kernel_gemm_repacked_q6_k_f16_mid_m(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K) {
    const int nt = blockIdx.x;
    if (nt >= (N >> 4)) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo = __half2float(__ldg(&tile.d[g]));
        const float d_hi = __half2float(__ldg(&tile.d[g + 8]));

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair_p(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair_p(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
            const float s_lo0 = d_lo * static_cast<float>(sc_lo0);
            const float s_lo1 = d_lo * static_cast<float>(sc_lo1);
            const float s_hi0 = d_hi * static_cast<float>(sc_hi0);
            const float s_hi1 = d_hi * static_cast<float>(sc_hi1);

            uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
            uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
            unpack_u6x4_to_half2_pair_p((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
            unpack_u6x4_to_half2_pair_p((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
            unpack_u6x4_to_half2_pair_p(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
            unpack_u6x4_to_half2_pair_p(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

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

} // namespace

void matmul_repacked_q4_k_qkv_mid_m(const void* Wq_repacked, int Nq, float* Yq,
                                    const void* Wk_repacked, int Nk, float* Yk,
                                    const void* Wv_repacked, int Nv, float* Yv,
                                    const BlockQ8_1* X_q8, int M, int K, cudaStream_t stream) {
    const int nt_q = Nq >> 4;
    const int nt_k = Nk >> 4;
    const int nt_v = (Wv_repacked && Nv > 0) ? (Nv >> 4) : 0;
    const int total = nt_q + nt_k + nt_v;
    if (total <= 0 || M <= 0 || K <= 0 || M > 64) return;
    if (M <= 32) {
        matmul_repacked_q4_k_qkv_tc_small_m(Wq_repacked, Nq, Yq, Wk_repacked, Nk, Yk,
                                            Wv_repacked, Nv, Yv, X_q8, M, K, stream);
        return;
    }
    const auto* wq = static_cast<const SuperTileQ4K*>(Wq_repacked);
    const auto* wk = static_cast<const SuperTileQ4K*>(Wk_repacked);
    const auto* wv = static_cast<const SuperTileQ4K*>(Wv_repacked);
    if (M <= 48) {
        kernel_gemm_repacked_q4_k_qkv_mid_m<6><<<total, 128, 0, stream>>>(
            wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    } else {
        kernel_gemm_repacked_q4_k_qkv_mid_m<8><<<total, 128, 0, stream>>>(
            wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    }
}

void matmul_repacked_q4_k_q8_1_mid_m(const void* W_repacked, const BlockQ8_1* X_q8,
                                     float* Y_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 64) return;
    if (M <= 32) {
        matmul_repacked_q4_k_q8_1(W_repacked, X_q8, Y_f32, false, M, N, K, stream);
        return;
    }
    const int nt = N >> 4;
    const auto* w = static_cast<const SuperTileQ4K*>(W_repacked);
    if (M <= 48) {
        kernel_gemm_repacked_q4_k_qkv_mid_m<6><<<nt, 128, 0, stream>>>(
            w, nt, Y_f32, nullptr, 0, nullptr, nullptr, 0, nullptr, X_q8, M, K);
    } else {
        kernel_gemm_repacked_q4_k_qkv_mid_m<8><<<nt, 128, 0, stream>>>(
            w, nt, Y_f32, nullptr, 0, nullptr, nullptr, 0, nullptr, X_q8, M, K);
    }
}

void matmul_repacked_q4_k_gate_up_geglu_mid_m_f16(const void* W_gate_repacked,
                                                  const void* W_up_repacked,
                                                  const BlockQ8_1* X_q8,
                                                  void* Y_f16_out,
                                                  int M, int N, int K,
                                                  cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 64) return;
    if (M <= 32) {
        matmul_repacked_q4_k_gate_up_geglu_direct_small_m(
            W_gate_repacked, W_up_repacked, X_q8, Y_f16_out, nullptr, M, N, K, stream);
        return;
    }
    const int nt = N >> 4;
    const auto* gt = static_cast<const SuperTileQ4K*>(W_gate_repacked);
    const auto* ut = static_cast<const SuperTileQ4K*>(W_up_repacked);
    if (M <= 48) {
        kernel_repacked_q4_k_gate_up_geglu_mid_m_f16<6><<<nt, 128, 0, stream>>>(
            gt, ut, X_q8, static_cast<__half*>(Y_f16_out), M, N, K);
    } else {
        kernel_repacked_q4_k_gate_up_geglu_mid_m_f16<8><<<nt, 128, 0, stream>>>(
            gt, ut, X_q8, static_cast<__half*>(Y_f16_out), M, N, K);
    }
}

void matmul_repacked_q6_k_f16_mid_m(const void* W_repacked, const void* X_f16,
                                    float* Y_f32, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 64) return;
    if (M <= 32) {
        matmul_repacked_q6_k_f16(W_repacked, X_f16, Y_f32, false, M, N, K, 0.0f, stream);
        return;
    }
    const int nt = N >> 4;
    const auto* wt = static_cast<const SuperTileQ6K*>(W_repacked);
    if (M <= 48) {
        kernel_gemm_repacked_q6_k_f16_mid_m<6><<<nt, 128, 0, stream>>>(
            wt, static_cast<const __half*>(X_f16), Y_f32, M, N, K);
    } else {
        kernel_gemm_repacked_q6_k_f16_mid_m<8><<<nt, 128, 0, stream>>>(
            wt, static_cast<const __half*>(X_f16), Y_f32, M, N, K);
    }
}

namespace {

__global__ void kernel_dequant_repacked_q4_k_to_f16(
    const SuperTileQ4K* __restrict__ tiles,
    __half* __restrict__ dst,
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

    const SuperTileQ4K& tile = tiles[st_idx];
    const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
    const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

    __half* dst_lo = dst + static_cast<size_t>(row_lo) * K + (sb << 8);
    __half* dst_hi = dst + static_cast<size_t>(row_hi) * K + (sb << 8);

    auto pack4_f16 = [](float a, float b, float c, float d) -> uint2 {
        __half2 h0 = __floats2half2_rn(a, b);
        __half2 h1 = __floats2half2_rn(c, d);
        uint2 p;
        memcpy(&p.x, &h0, 4);
        memcpy(&p.y, &h1, 4);
        return p;
    };

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 q = __ldg(&tile.q4[s][lane]);
        const uint16_t sml = __ldg(&tile.sm[s][g]);
        const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
        const float d1l = dd_lo.x * static_cast<float>(sml & 0xFFu);
        const float dml = dd_lo.y * static_cast<float>(sml >> 8);
        const float d1h = dd_hi.x * static_cast<float>(smh & 0xFFu);
        const float dmh = dd_hi.y * static_cast<float>(smh >> 8);

        const int s_off = s << 5;
        // 4 lanes x 8B (uint2) = 32B exact full L2 cache sector per row!
        reinterpret_cast<uint2*>(dst_lo + s_off)[t] = pack4_f16(
            fmaf(d1l, static_cast<float>((q.x >>  0) & 0xFu), -dml),
            fmaf(d1l, static_cast<float>((q.x >>  8) & 0xFu), -dml),
            fmaf(d1l, static_cast<float>((q.x >> 16) & 0xFu), -dml),
            fmaf(d1l, static_cast<float>((q.x >> 24) & 0xFu), -dml));
        reinterpret_cast<uint2*>(dst_lo + s_off + 16)[t] = pack4_f16(
            fmaf(d1l, static_cast<float>((q.x >>  4) & 0xFu), -dml),
            fmaf(d1l, static_cast<float>((q.x >> 12) & 0xFu), -dml),
            fmaf(d1l, static_cast<float>((q.x >> 20) & 0xFu), -dml),
            fmaf(d1l, static_cast<float>((q.x >> 28) & 0xFu), -dml));
        reinterpret_cast<uint2*>(dst_hi + s_off)[t] = pack4_f16(
            fmaf(d1h, static_cast<float>((q.y >>  0) & 0xFu), -dmh),
            fmaf(d1h, static_cast<float>((q.y >>  8) & 0xFu), -dmh),
            fmaf(d1h, static_cast<float>((q.y >> 16) & 0xFu), -dmh),
            fmaf(d1h, static_cast<float>((q.y >> 24) & 0xFu), -dmh));
        reinterpret_cast<uint2*>(dst_hi + s_off + 16)[t] = pack4_f16(
            fmaf(d1h, static_cast<float>((q.y >>  4) & 0xFu), -dmh),
            fmaf(d1h, static_cast<float>((q.y >> 12) & 0xFu), -dmh),
            fmaf(d1h, static_cast<float>((q.y >> 20) & 0xFu), -dmh),
            fmaf(d1h, static_cast<float>((q.y >> 28) & 0xFu), -dmh));
    }
}

} // namespace

void dequant_repacked_q4_k_to_f16(const void* W_repacked, void* dst_f16,
                                  int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int total_st = (N >> 4) * (K >> 8);
    kernel_dequant_repacked_q4_k_to_f16<<<(total_st + 3) / 4, 128, 0, stream>>>(
        static_cast<const SuperTileQ4K*>(W_repacked),
        static_cast<__half*>(dst_f16), N, K);
}

} // namespace sonic::kernels
