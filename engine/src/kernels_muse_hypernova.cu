#include "sonic/muse_kernels.h"
#include "sonic/cuda_utils.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sonic::kernels {

namespace {

// ============================================================================
// Hand-Tuned sm_89 Inline-PTX Primitives & Shared Codebooks
// ============================================================================

// Lloyd-Max 4-level Gaussian codebook: 00 -> -10, 01 -> -3, 10 -> +3, 11 -> +10
// Packed little-endian bytes: [0xF6 (-10), 0xFD (-3), 0x03 (+3), 0x0A (+10)]
constexpr uint32_t kQ2LmLutU32   = 0x0A03FDF6u;
constexpr int8_t   kQ2LmLutHost[4] = {-10, -3, 3, 10};

// Ternary 2-bit tail codebook: 00 -> -1 (0xFF), 01 -> 0 (0x00), 10 -> +1 (0x01), 11 -> 0
constexpr uint32_t kTq1TailLutU32 = 0x000100FFu;

// Fixed-address static .bss workspaces for bit-exact deterministic Split-K & Rank-1 LoRA reductions
// (0 cudaMalloc, 0 WDDM fragmentation, 100% CUDA Graph capture & replay safe!)
constexpr size_t kDetSplitKCapFloats = 1179648u; // 4.50 MiB (covers M=8 sk=13, M=16 sk=11 @ N=6656, dual Q+Gate, IQ1_S/M, NM-down!)
constexpr int    kDetLoraMaxM        = 32;
constexpr int    kDetLoraMaxGrid     = 2048;     // supports N_ff <= 131,072
__device__ __align__(16) float g_det_splitk_buf[kDetSplitKCapFloats];
__device__ __align__(16) float g_det_lora_partial[static_cast<size_t>(kDetLoraMaxM) * static_cast<size_t>(kDetLoraMaxGrid)];

__global__ void __launch_bounds__(256) kernel_reduce_splitk_det_f32(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int split_k,
    size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    const size_t n4  = n_elems >> 2;
    if ((n_elems & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(partial) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        if (idx >= n4) return;
        const float4* p4 = reinterpret_cast<const float4*>(partial);
        float4 acc = p4[idx];
        for (int s = 1; s < split_k; ++s) {
            const float4 v = p4[static_cast<size_t>(s) * n4 + idx];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        reinterpret_cast<float4*>(out)[idx] = acc;
        return;
    }
    if (idx >= n_elems) return;
    float acc = partial[idx];
    for (int s = 1; s < split_k; ++s) {
        acc += partial[static_cast<size_t>(s) * n_elems + idx];
    }
    out[idx] = acc;
}

__global__ void __launch_bounds__(256) kernel_reduce_lora_scalar_det(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int n_blocks,
    int M) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) return;
    const float* row = partial + static_cast<size_t>(tok) * static_cast<size_t>(n_blocks);
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < n_blocks; i += 256) {
        acc += row[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        }
        if (lane == 0) out[tok] = t;
    }
}

__global__ void __launch_bounds__(256) kernel_muse_add_tok_lora_f32(
    const float* __restrict__ d_tmp,
    const float* __restrict__ d_b_T,
    float* __restrict__ d_hidden,
    int M,
    int n_embd,
    int rank) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (d >= n_embd || m >= M) return;
    const float* tr = d_tmp + static_cast<size_t>(m) * static_cast<size_t>(rank);
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf(__ldg(tr + r), __ldg(d_b_T + static_cast<size_t>(r) * static_cast<size_t>(n_embd) + d), acc);
    }
    d_hidden[static_cast<size_t>(m) * static_cast<size_t>(n_embd) + d] += acc;
}

float* det_lora_partial_ptr() {
    static float* cached = nullptr;
    if (!cached) {
        void* p = nullptr;
        SONIC_CUDA_CHECK(cudaGetSymbolAddress(&p, g_det_lora_partial));
        cached = static_cast<float*>(p);
    }
    return cached;
}

inline int clamp_det_splitk(int desired_sk, int max_k_slices, size_t elems_per_slice, size_t cap_floats) {
    if (desired_sk <= 1 || max_k_slices <= 1 || elems_per_slice == 0u) return 1;
    const size_t by_buf = cap_floats / elems_per_slice;
    const int sk = static_cast<int>(std::min<size_t>({
        static_cast<size_t>(desired_sk),
        static_cast<size_t>(max_k_slices),
        by_buf}));
    return (sk > 1) ? sk : 1;
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_cg_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];"
                 : "=h"(v)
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

__device__ __forceinline__ float ld_half_cs_f32(const __half* ptr) {
    const uint16_t raw = ld_global_cs_u16(reinterpret_cast<const uint16_t*>(ptr));
    __half h;
    memcpy(&h, &raw, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ float2 unpack_half2_raw(uint32_t raw) {
    __half2 h2;
    memcpy(&h2, &raw, sizeof(h2));
    return __half22float2(h2);
}

__device__ __forceinline__ uint32_t ptx_prmt_q2(uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, 0, %2;"
        : "=r"(out)
        : "r"(kQ2LmLutU32), "r"(sel));
    return out;
}

__device__ __forceinline__ uint32_t ptx_prmt_trit(uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, 0, %2;"
        : "=r"(out)
        : "r"(kTq1TailLutU32), "r"(sel));
    return out;
}

__device__ __forceinline__ uint32_t ptx_lop3_q3_merge(uint32_t lo_shifted, uint32_t hi_masked) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;"
        : "=r"(out)
        : "r"(lo_shifted), "r"(hi_masked), "r"(0x03030303u));
    return out;
}

__device__ __forceinline__ uint32_t ptx_lop3_and(uint32_t a, uint32_t mask) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %2, 0xC0;"
        : "=r"(out)
        : "r"(a), "r"(mask));
    return out;
}

// Carry-free zero-smem 4-bit sign nibble -> 4x {0x00, 0xFF} byte mask!
// Mathematically verified for all s4 in [0..15]: shifts (0, 7, 14, 21) never overlap.
__device__ __forceinline__ uint32_t vq8_sign_mask4(uint32_t s4) {
    return ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// 2-op carry-free bytewise sign negation for positive int8 magnitudes in [0..127]:
// Since each byte b in [0..127], (0x80 - b) in [1..128] never borrows across bytes,
// and (0x80 - b) ^ 0x80 == (-b) mod 256 for ALL b in [0..127] (including b == 0 -> 0).
// Truth table 0xCA: (A & B) | (~A & C), with A = xmask, B = neg_m, C = m.
__device__ __forceinline__ uint32_t ptx_vq8_apply_signs(uint32_t mag_u8x4, uint32_t xmask) {
    const uint32_t neg_m = (0x80808080u - mag_u8x4) ^ 0x80808080u;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;"
        : "=r"(out)
        : "r"(xmask), "r"(neg_m), "r"(mag_u8x4));
    return out;
}

__device__ __forceinline__ void st_global_cs_f32(float* ptr, float val) {
    asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(ptr), "f"(val));
}

__device__ __forceinline__ void st_global_cs_f4(float* ptr, float4 val) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
}

__device__ __forceinline__ float apply_logit_epilogue(float val, float inv_cap, float softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(val * inv_cap)) : (val * inv_cap);
}

__device__ __forceinline__ int ptx_dp4a_s32(uint32_t w_s8x4, int x_s8x4, int acc) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(out)
        : "r"(w_s8x4), "r"(x_s8x4), "r"(acc));
    return out;
}

__device__ __forceinline__ uint32_t unpack_q2_word_dyn(uint32_t raw, uint32_t lane_shift) {
    return ptx_prmt_q2((raw >> lane_shift) & 0x3333u);
}

// 16 Q2 weights in one uint32_t -> 4 dp4a.s32.s32 calls (0.81 ops/weight!)
__device__ __forceinline__ int dot_q2_u32_x4(uint32_t raw, const int* __restrict__ xw, int acc) {
    const uint32_t even = raw & 0x33333333u;
    const uint32_t odd  = (raw >> 2) & 0x33333333u;
    acc = ptx_dp4a_s32(ptx_prmt_q2(even),        xw[0], acc);
    acc = ptx_dp4a_s32(ptx_prmt_q2(odd),         xw[1], acc);
    acc = ptx_dp4a_s32(ptx_prmt_q2(even >> 16),  xw[2], acc);
    acc = ptx_dp4a_s32(ptx_prmt_q2(odd >> 16),   xw[3], acc);
    return acc;
}

// Cooperatively load 2 KB VQ8 codebook (cb_lo[256] | cb_hi[256]) into packed 64-bit uint2 s_cb[256]
// (single ld.shared.v2.u32 per 8 weights!)
__device__ __forceinline__ void load_vq8_codebook_u2_smem(const uint32_t* __restrict__ g_cb,
                                                          uint2* __restrict__ s_cb) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_cb[i] = make_uint2(ld_global_nc_u32(g_cb + i),
                             ld_global_nc_u32(g_cb + 256 + i));
    }
}

// 16 VQ8 weights (2 x uint16_t codes in one uint32_t) -> 2x LDS.64 + zero-smem sign mask + 4x DP4A!
__device__ __forceinline__ int dot_vq8_pair(
    uint32_t pair,
    const int* __restrict__ xw,
    int acc,
    const uint2* __restrict__ s_cb) {
    const uint32_t c0  = pair & 0xFFFFu;
    const uint2    cb0 = s_cb[c0 & 0xFFu];
    acc = ptx_dp4a_s32(ptx_vq8_apply_signs(cb0.x, vq8_sign_mask4((c0 >> 8) & 0xFu)), xw[0], acc);
    acc = ptx_dp4a_s32(ptx_vq8_apply_signs(cb0.y, vq8_sign_mask4(c0 >> 12)),         xw[1], acc);

    const uint32_t c1  = pair >> 16;
    const uint2    cb1 = s_cb[c1 & 0xFFu];
    acc = ptx_dp4a_s32(ptx_vq8_apply_signs(cb1.x, vq8_sign_mask4((c1 >> 8) & 0xFu)), xw[2], acc);
    acc = ptx_dp4a_s32(ptx_vq8_apply_signs(cb1.y, vq8_sign_mask4(c1 >> 12)),         xw[3], acc);
    return acc;
}

// Branchless zero-smem-sign-mask VQ8 MMA A-fragment unpack for lane t in [0..3]
// s_cb_u32 = reinterpret_cast<const uint32_t*>(s_cb) where s_cb is uint2[256].
// Uses shift+mask (fast 1-cycle SHF+LOP3 on sm_89; avoids bfe.u32 dynamic-pos PRMT+SGXT expansion!).
__device__ __forceinline__ uint32_t unpack_vq8_mma_frag(
    uint32_t pair,
    uint32_t pair_shift,
    uint32_t s4_shift,
    uint32_t cb_hi,
    const uint32_t* __restrict__ s_cb_u32) {
    const uint32_t idx   = (pair >> pair_shift) & 0xFFu;
    const uint32_t s4    = (pair >> s4_shift) & 0xFu;
    const uint32_t mag   = s_cb_u32[(idx << 1) | cb_hi];
    const uint32_t xmask = vq8_sign_mask4(s4);
    return ptx_vq8_apply_signs(mag, xmask);
}

// Bit-exact SONIC_Q3_G64 unpack matching kernels_sonic_q3.cu
template <int K_WORD>
__device__ __forceinline__ uint32_t unpack_q3_word_hn(uint32_t lo0, uint32_t lo1, uint32_t hi_w) {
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

// Branchless dynamic Q3_G64 MMA fragment unpack for lane t in [0..3] (lo-half = t, hi-half = 4+t)
__device__ __forceinline__ uint32_t unpack_q3_mma_lo(uint32_t lo0, uint32_t hi_w, int t) {
    const uint32_t lo_s = lo0 >> (static_cast<uint32_t>(t) * 2u);
    const uint32_t hi_s = ((hi_w & 0x0F0F0F0Fu) << 2) >> static_cast<uint32_t>(t);
    const uint32_t hi_m = ptx_lop3_and(hi_s, 0x04040404u);
    return ptx_lop3_q3_merge(lo_s, hi_m);
}

__device__ __forceinline__ uint32_t unpack_q3_mma_hi(uint32_t lo1, uint32_t hi_w, int t) {
    const uint32_t lo_s = lo1 >> (static_cast<uint32_t>(t) * 2u);
    const uint32_t hi_s = hi_w >> (2u + static_cast<uint32_t>(t));
    const uint32_t hi_m = ptx_lop3_and(hi_s, 0x04040404u);
    return ptx_lop3_q3_merge(lo_s, hi_m);
}

__device__ __forceinline__ int dot_q3_32_x_q8_hn(uint32_t lo0, uint32_t lo1, uint32_t hi_w,
                                                 const int* __restrict__ xw) {
    int dot = 0;
    dot = ptx_dp4a_s32(unpack_q3_word_hn<0>(lo0, lo1, hi_w), xw[0], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<1>(lo0, lo1, hi_w), xw[1], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<2>(lo0, lo1, hi_w), xw[2], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<3>(lo0, lo1, hi_w), xw[3], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<4>(lo0, lo1, hi_w), xw[4], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<5>(lo0, lo1, hi_w), xw[5], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<6>(lo0, lo1, hi_w), xw[6], dot);
    dot = ptx_dp4a_s32(unpack_q3_word_hn<7>(lo0, lo1, hi_w), xw[7], dot);
    return dot;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum16_f32(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// Orthogonal Walsh-Hadamard Transform WHT-64 (1/sqrt(64) = 0.125f, H * H^T = I)
// ============================================================================
__device__ __forceinline__ void warp_wht64(float& a, float& b, int lane) {
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const float pa = __shfl_xor_sync(0xFFFFFFFFu, a, s);
        const float pb = __shfl_xor_sync(0xFFFFFFFFu, b, s);
        const bool is_hi = (lane & s) != 0;
        a = is_hi ? (pa - a) : (a + pa);
        b = is_hi ? (pb - b) : (b + pb);
    }
    const float sum = (a + b) * 0.125f;
    const float dif = (a - b) * 0.125f;
    a = sum;
    b = dif;
}

__device__ __forceinline__ void warp_quant_to_q8_1(float v, BlockQ8_1& dst, int lane) {
    const float amax = warp_max_f32(fabsf(v));
    const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f)) : 0;
    const int qsum = warp_sum_i32(q);
    dst.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(qsum);
    }
}

// ============================================================================
// Shared-Memory 32-Bank Parallel LUT for SONIC_TQ1_256 (1,280 bytes total!)
// ============================================================================
__device__ __forceinline__ void init_tq1_smem_lut(uint32_t* s_lo4, uint8_t* s_t4) {
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        if (idx < 243) {
            int v = idx;
            int q0 = (v * 171) >> 9; const int t0 = (v - q0 * 3) - 1; v = q0;
            int q1 = (v * 171) >> 9; const int t1 = (v - q1 * 3) - 1; v = q1;
            int q2 = (v * 171) >> 9; const int t2 = (v - q2 * 3) - 1; v = q2;
            int q3 = (v * 171) >> 9; const int t3 = (v - q3 * 3) - 1; v = q3;
            const int t4 = v - 1;
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(t0)))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(t1))) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(t2))) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(t3))) << 24);
            s_lo4[idx] = packed;
            s_t4[idx]  = static_cast<uint8_t>(static_cast<int8_t>(t4));
        } else {
            s_lo4[idx] = 0u;
            s_t4[idx]  = 0u;
        }
    }
}

__device__ __forceinline__ uint32_t pack_t4_u32(uint32_t u, const uint8_t* __restrict__ s_t4) {
    return static_cast<uint32_t>(s_t4[u & 0xFFu]) |
           (static_cast<uint32_t>(s_t4[(u >> 8) & 0xFFu]) << 8) |
           (static_cast<uint32_t>(s_t4[(u >> 16) & 0xFFu]) << 16) |
           (static_cast<uint32_t>(s_t4[(u >> 24) & 0xFFu]) << 24);
}

__device__ __forceinline__ float dot_tq1_half128_x_q8(
    const uint2* __restrict__ qs5_h,
    uint32_t tail_h,
    float d_half,
    const BlockQ8_1* __restrict__ bx,
    const uint32_t* __restrict__ s_lo4,
    const uint8_t* __restrict__ s_t4) {
    const uint2 u0 = ld_global_cs_u2(qs5_h + 0);
    const uint2 u1 = ld_global_cs_u2(qs5_h + 1);
    const uint2 u2 = ld_global_cs_u2(qs5_h + 2);
    const uint32_t words[6] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y};

    const int* xw0 = reinterpret_cast<const int*>(bx[0].qs);
    const int* xw1 = reinterpret_cast<const int*>(bx[1].qs);
    const int* xw2 = reinterpret_cast<const int*>(bx[2].qs);
    const int* xw3 = reinterpret_cast<const int*>(bx[3].qs);

    int dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;

    auto proc_word = [&](uint32_t u, const int* xw_lo, int& d_lo, int xw3_val) {
        d_lo = ptx_dp4a_s32(s_lo4[u & 0xFFu],          xw_lo[0], d_lo);
        d_lo = ptx_dp4a_s32(s_lo4[(u >> 8) & 0xFFu],   xw_lo[1], d_lo);
        d_lo = ptx_dp4a_s32(s_lo4[(u >> 16) & 0xFFu],  xw_lo[2], d_lo);
        d_lo = ptx_dp4a_s32(s_lo4[(u >> 24) & 0xFFu],  xw_lo[3], d_lo);
        dot3 = ptx_dp4a_s32(pack_t4_u32(u, s_t4),      xw3_val,  dot3);
    };

    proc_word(words[0], xw0 + 0, dot0, xw3[0]);
    proc_word(words[1], xw0 + 4, dot0, xw3[1]);
    proc_word(words[2], xw1 + 0, dot1, xw3[2]);
    proc_word(words[3], xw1 + 4, dot1, xw3[3]);
    proc_word(words[4], xw2 + 0, dot2, xw3[4]);
    proc_word(words[5], xw2 + 4, dot2, xw3[5]);

    dot3 = ptx_dp4a_s32(ptx_prmt_trit(tail_h & 0x3333u),        xw3[6], dot3);
    dot3 = ptx_dp4a_s32(ptx_prmt_trit((tail_h >> 2) & 0x3333u), xw3[7], dot3);

    const float sum =
        fmaf(bx[0].d, __int2float_rn(dot0),
        fmaf(bx[1].d, __int2float_rn(dot1),
        fmaf(bx[2].d, __int2float_rn(dot2),
             bx[3].d * __int2float_rn(dot3))));
    return d_half * sum;
}

// ============================================================================
// CPU FP16 & WHT-64 Reference Helpers (100% Bit-Exact with GPU)
// ============================================================================
uint16_t host_f32_to_f16_hn(float f) {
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
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    const uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float host_f16_to_f32_hn(uint16_t h) {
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

inline void fwht64_block_cpu(float* p) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = p[i + j];
                const float v = p[i + j + len];
                p[i + j]       = u + v;
                p[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) {
        p[i] *= 0.125f;
    }
}

inline uint8_t q2_lm_assign_host(float v, float thresh) {
    if (v < -thresh) return 0u;
    if (v < 0.0f)    return 1u;
    if (v < thresh)  return 2u;
    return 3u;
}

__device__ __forceinline__ uint8_t q2_lm_assign_dev(float v, float thresh) {
    if (v < -thresh) return 0u;
    if (v < 0.0f)    return 1u;
    if (v < thresh)  return 2u;
    return 3u;
}

__device__ __forceinline__ float q2_lm_code_dev(uint8_t q) {
    if (q == 0u) return -10.0f;
    if (q == 1u) return -3.0f;
    if (q == 2u) return 3.0f;
    return 10.0f;
}

inline void pack_q2_64_cpu(const uint8_t q[64], uint32_t out_words[4]) {
    for (int word = 0; word < 4; ++word) {
        uint32_t packed = 0u;
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t base_shift = static_cast<uint32_t>(((sub >> 1) * 16) + ((sub & 1) * 2));
            for (int b = 0; b < 4; ++b) {
                const uint32_t qv = static_cast<uint32_t>(q[word * 16 + sub * 4 + b]) & 3u;
                packed |= (qv << (base_shift + static_cast<uint32_t>(b * 4)));
            }
        }
        out_words[word] = packed;
    }
}

inline void unpack_q2_64_cpu(const uint32_t words[4], float scale, float out[64]) {
    for (int word = 0; word < 4; ++word) {
        const uint32_t raw = words[word];
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t base_shift = static_cast<uint32_t>(((sub >> 1) * 16) + ((sub & 1) * 2));
            for (int b = 0; b < 4; ++b) {
                const uint32_t qv = (raw >> (base_shift + static_cast<uint32_t>(b * 4))) & 3u;
                out[word * 16 + sub * 4 + b] = static_cast<float>(kQ2LmLutHost[qv]) * scale;
            }
        }
    }
}

inline uint16_t fit_q2_lm_scale_cpu(const float* w, int G, uint8_t* out_q) {
    float sum_sq = 0.0f;
    for (int i = 0; i < G; ++i) sum_sq += w[i] * w[i];
    const float rms = std::sqrt(sum_sq / static_cast<float>(G));
    if (rms <= 1e-12f) {
        for (int i = 0; i < G; ++i) out_q[i] = 2u;
        return 0u;
    }
    float d = rms * (1.0f / 6.5f);
    for (int iter = 0; iter < 3; ++iter) {
        const float thresh = 6.5f * d;
        float num = 0.0f;
        float den = 0.0f;
        for (int i = 0; i < G; ++i) {
            const uint8_t q = q2_lm_assign_host(w[i], thresh);
            const float c = static_cast<float>(kQ2LmLutHost[q]);
            num += w[i] * c;
            den += c * c;
        }
        d = (den > 0.0f && num > 0.0f) ? (num / den) : 0.0f;
    }
    const uint16_t d_h = host_f32_to_f16_hn(d);
    const float d_f = host_f16_to_f32_hn(d_h);
    const float thresh = 6.5f * d_f;
    if (d_f <= 0.0f) {
        for (int i = 0; i < G; ++i) out_q[i] = 2u;
        return 0u;
    }
    for (int i = 0; i < G; ++i) {
        out_q[i] = q2_lm_assign_host(w[i], thresh);
    }
    return d_h;
}

inline uint16_t fit_tq1_128_cpu(const float w[128], uint8_t out_t[128]) {
    float sum_abs = 0.0f;
    for (int i = 0; i < 128; ++i) sum_abs += std::fabs(w[i]);
    const float mean_abs = sum_abs * (1.0f / 128.0f);
    if (mean_abs <= 1e-12f) {
        for (int i = 0; i < 128; ++i) out_t[i] = 1u;
        return 0u;
    }
    float thresh = 0.7f * mean_abs;
    float d = mean_abs;
    for (int iter = 0; iter < 3; ++iter) {
        float sum_wq = 0.0f;
        int cnt = 0;
        for (int i = 0; i < 128; ++i) {
            const float a = std::fabs(w[i]);
            if (a > thresh) {
                sum_wq += a;
                ++cnt;
            }
        }
        d = (cnt > 0) ? (sum_wq / static_cast<float>(cnt)) : mean_abs;
        thresh = 0.5f * d;
    }
    const uint16_t d_h = host_f32_to_f16_hn(d);
    const float d_f = host_f16_to_f32_hn(d_h);
    if (d_f <= 0.0f) {
        for (int i = 0; i < 128; ++i) out_t[i] = 1u;
        return 0u;
    }
    const float f_thresh = 0.5f * d_f;
    for (int i = 0; i < 128; ++i) {
        if (w[i] > f_thresh)       out_t[i] = 2u;
        else if (w[i] < -f_thresh) out_t[i] = 0u;
        else                       out_t[i] = 1u;
    }
    return d_h;
}

inline void zero_gpu_gap(uint8_t* base, size_t start_off, size_t end_off, cudaStream_t stream) {
    if (end_off > start_off) {
        SONIC_CUDA_CHECK(cudaMemsetAsync(base + start_off, 0, end_off - start_off, stream));
    }
}

// ============================================================================
// Shared Matrix Descriptors (Q2_LM64, Q2_LM128, TQ1_256, Q4_G32, Q3_G64, VQ8_256, VQ8_128)
// ============================================================================
enum class MuseFmt : int {
    Q2_LM64  = 0,
    Q2_LM128 = 1,
    TQ1_256  = 2,
    Q4_G32   = 3,
    Q3_G64   = 4,
    VQ8_256  = 5,
    VQ8_128  = 6,
};

struct MuseMatrixPtrs {
    const void* p0; // W_qs (Q2/Q4), W_qs5 (TQ1), W_lo2 (Q3), W_cb (VQ8)
    const void* p1; // W_sc (Q2/Q4), W_qtail (TQ1), W_hi1 (Q3), W_codes (VQ8)
    const void* p2; // nullptr (Q2/Q4), W_d01 (TQ1), W_sz (Q3), W_qsc (VQ8)
    const void* p3; // nullptr (non-VQ8), W_row_sc (VQ8)
};

inline MuseFmt to_muse_fmt(SonicWeightFormat fmt) {
    switch (fmt) {
        case SonicWeightFormat::SONIC_Q2_LM128:   return MuseFmt::Q2_LM128;
        case SonicWeightFormat::SONIC_TQ1_256:
        case SonicWeightFormat::SONIC_TQ1_256_NM: return MuseFmt::TQ1_256;
        case SonicWeightFormat::SONIC_Q4_G32:     return MuseFmt::Q4_G32;
        case SonicWeightFormat::SONIC_Q3_G64:     return MuseFmt::Q3_G64;
        case SonicWeightFormat::SONIC_VQ8_256:    return MuseFmt::VQ8_256;
        case SonicWeightFormat::SONIC_VQ8_128:    return MuseFmt::VQ8_128;
        case SonicWeightFormat::SONIC_Q2_LM64:
        case SonicWeightFormat::SONIC_Q2_LM64_NM:
        default:                                  return MuseFmt::Q2_LM64;
    }
}

inline MuseMatrixPtrs unpack_muse_ptrs(const void* W, MuseFmt fmt, int N, int K) {
    const auto* base = static_cast<const uint8_t*>(W);
    if (fmt == MuseFmt::Q2_LM64) {
        size_t off_sc = 0, total = 0;
        sonic_q2_lm64_layout(N, K, off_sc, total);
        return {base, base + off_sc, nullptr, nullptr};
    }
    if (fmt == MuseFmt::Q2_LM128) {
        size_t off_sc = 0, total = 0;
        sonic_q2_lm128_layout(N, K, off_sc, total);
        return {base, base + off_sc, nullptr, nullptr};
    }
    if (fmt == MuseFmt::TQ1_256) {
        size_t off_tail = 0, off_d = 0, total = 0;
        sonic_tq1_256_layout(N, K, off_tail, off_d, total);
        return {base, base + off_tail, base + off_d, nullptr};
    }
    if (fmt == MuseFmt::Q4_G32) {
        size_t off_sc = 0, total = 0;
        sonic_q4_g32_layout(N, K, off_sc, total);
        return {base, base + off_sc, nullptr, nullptr};
    }
    if (fmt == MuseFmt::Q3_G64) {
        size_t off_hi1 = 0, off_sz = 0, total = 0;
        sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
        return {base, base + off_hi1, base + off_sz, nullptr};
    }
    const int gs = (fmt == MuseFmt::VQ8_128) ? 128 : 256;
    size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, total = 0;
    sonic_vq8_layout(N, K, gs, off_codes, off_qsc, off_row_sc, total);
    return {base, base + off_codes, base + off_qsc, base + off_row_sc};
}

// ============================================================================
// 1. GPU WHT-64 In-Place Kernel
// ============================================================================
__global__ void __launch_bounds__(128) kernel_fwht64_inplace(
    float* __restrict__ data,
    int N,
    int K) {
    const int n_blk = K >> 6;
    const size_t total_blk = static_cast<size_t>(N) * static_cast<size_t>(n_blk);
    const size_t b_idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(threadIdx.x >> 5);
    if (b_idx >= total_blk) return;

    const int lane = threadIdx.x & 31;
    const size_t row = b_idx / static_cast<size_t>(n_blk);
    const size_t col = (b_idx % static_cast<size_t>(n_blk)) * 64u;
    float* p = data + row * static_cast<size_t>(K) + col;

    float a = p[lane];
    float b = p[lane + 32];
    warp_wht64(a, b, lane);
    p[lane]      = a;
    p[lane + 32] = b;
}

// ============================================================================
// 2. GPU Quantizers & Dequantizers for Q2_LM64, Q2_LM128, TQ1_256, and VQ8_256/128
// ============================================================================
template <bool APPLY_WHT64>
__global__ void __launch_bounds__(128) kernel_quantize_f32_to_sonic_q2_lm64(
    const float* __restrict__ src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_sc,
    int N,
    int K) {
    const int n_grp = K >> 6;
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(n_grp);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(wid);
    if (g_idx >= total_grp) return;

    const float* gp = src + g_idx * 64u;
    float a = __ldg(gp + lane);
    float b = __ldg(gp + lane + 32);
    if constexpr (APPLY_WHT64) {
        warp_wht64(a, b, lane);
    }

    const float sum_sq = warp_sum_f32(a * a + b * b);
    const float rms = sqrtf(sum_sq * (1.0f / 64.0f));

    __half d_h = __float2half(0.0f);
    uint8_t q0 = 2u;
    uint8_t q1 = 2u;
    if (rms > 1e-12f) {
        float d = rms * (1.0f / 6.5f);
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const float thresh = 6.5f * d;
            const float c0 = q2_lm_code_dev(q2_lm_assign_dev(a, thresh));
            const float c1 = q2_lm_code_dev(q2_lm_assign_dev(b, thresh));
            const float num = warp_sum_f32(a * c0 + b * c1);
            const float den = warp_sum_f32(c0 * c0 + c1 * c1);
            d = (den > 0.0f && num > 0.0f) ? (num / den) : 0.0f;
        }
        d_h = __float2half(d);
        const float d_f = __half2float(d_h);
        if (d_f > 0.0f) {
            const float thresh = 6.5f * d_f;
            q0 = q2_lm_assign_dev(a, thresh);
            q1 = q2_lm_assign_dev(b, thresh);
        } else {
            d_h = __float2half(0.0f);
        }
    }

    __shared__ uint8_t s_q[4][64];
    s_q[wid][lane]      = q0;
    s_q[wid][lane + 32] = q1;
    __syncwarp();

    uint32_t my_word = 0u;
    if (lane < 4) {
        const uint8_t* qp = s_q[wid] + lane * 16;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t base_shift = static_cast<uint32_t>(((sub >> 1) * 16) + ((sub & 1) * 2));
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t qv = static_cast<uint32_t>(qp[sub * 4 + bi]) & 3u;
                my_word |= (qv << (base_shift + static_cast<uint32_t>(bi * 4)));
            }
        }
    }
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, my_word, 0);
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, my_word, 1);
    const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, my_word, 2);
    const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, my_word, 3);
    if (lane == 0) {
        dst_qs[g_idx] = make_uint4(w0, w1, w2, w3);
        dst_sc[g_idx] = d_h;
    }
}

template <bool APPLY_WHT64>
__global__ void __launch_bounds__(128) kernel_quantize_f32_to_sonic_q2_lm128(
    const float* __restrict__ src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_sc,
    int N,
    int K) {
    const int n_grp128 = K >> 7;
    const size_t total_grp128 = static_cast<size_t>(N) * static_cast<size_t>(n_grp128);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(wid);
    if (g_idx >= total_grp128) return;

    const float* gp = src + g_idx * 128u;
    float a0 = __ldg(gp + lane);
    float b0 = __ldg(gp + lane + 32);
    float a1 = __ldg(gp + lane + 64);
    float b1 = __ldg(gp + lane + 96);
    if constexpr (APPLY_WHT64) {
        warp_wht64(a0, b0, lane);
        warp_wht64(a1, b1, lane);
    }

    const float sum_sq = warp_sum_f32(a0 * a0 + b0 * b0 + a1 * a1 + b1 * b1);
    const float rms = sqrtf(sum_sq * (1.0f / 128.0f));

    __half d_h = __float2half(0.0f);
    uint8_t q0 = 2u, q1 = 2u, q2 = 2u, q3 = 2u;
    if (rms > 1e-12f) {
        float d = rms * (1.0f / 6.5f);
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const float thresh = 6.5f * d;
            const float c0 = q2_lm_code_dev(q2_lm_assign_dev(a0, thresh));
            const float c1 = q2_lm_code_dev(q2_lm_assign_dev(b0, thresh));
            const float c2 = q2_lm_code_dev(q2_lm_assign_dev(a1, thresh));
            const float c3 = q2_lm_code_dev(q2_lm_assign_dev(b1, thresh));
            const float num = warp_sum_f32(a0 * c0 + b0 * c1 + a1 * c2 + b1 * c3);
            const float den = warp_sum_f32(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
            d = (den > 0.0f && num > 0.0f) ? (num / den) : 0.0f;
        }
        d_h = __float2half(d);
        const float d_f = __half2float(d_h);
        if (d_f > 0.0f) {
            const float thresh = 6.5f * d_f;
            q0 = q2_lm_assign_dev(a0, thresh);
            q1 = q2_lm_assign_dev(b0, thresh);
            q2 = q2_lm_assign_dev(a1, thresh);
            q3 = q2_lm_assign_dev(b1, thresh);
        } else {
            d_h = __float2half(0.0f);
        }
    }

    __shared__ uint8_t s_q[4][128];
    s_q[wid][lane]      = q0;
    s_q[wid][lane + 32] = q1;
    s_q[wid][lane + 64] = q2;
    s_q[wid][lane + 96] = q3;
    __syncwarp();

    uint32_t my_word = 0u;
    if (lane < 8) {
        const uint8_t* qp = s_q[wid] + lane * 16;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t base_shift = static_cast<uint32_t>(((sub >> 1) * 16) + ((sub & 1) * 2));
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t qv = static_cast<uint32_t>(qp[sub * 4 + bi]) & 3u;
                my_word |= (qv << (base_shift + static_cast<uint32_t>(bi * 4)));
            }
        }
    }
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, my_word, 0);
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, my_word, 1);
    const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, my_word, 2);
    const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, my_word, 3);
    const uint32_t w4 = __shfl_sync(0xFFFFFFFFu, my_word, 4);
    const uint32_t w5 = __shfl_sync(0xFFFFFFFFu, my_word, 5);
    const uint32_t w6 = __shfl_sync(0xFFFFFFFFu, my_word, 6);
    const uint32_t w7 = __shfl_sync(0xFFFFFFFFu, my_word, 7);
    if (lane == 0) {
        dst_qs[g_idx * 2u + 0u] = make_uint4(w0, w1, w2, w3);
        dst_qs[g_idx * 2u + 1u] = make_uint4(w4, w5, w6, w7);
        dst_sc[g_idx] = d_h;
    }
}

template <bool APPLY_WHT64>
__global__ void __launch_bounds__(128) kernel_quantize_f32_to_sonic_tq1_256(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_qs5,
    uint32_t* __restrict__ dst_qtail,
    uint32_t* __restrict__ dst_d01,
    int N,
    int K) {
    const int n_sb = K >> 8;
    const size_t total_sb = static_cast<size_t>(N) * static_cast<size_t>(n_sb);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(wid);
    if (sb_idx >= total_sb) return;

    __shared__ uint8_t s_t[4][128];
    __half d_half[2];
    uint32_t qtail_val = 0u;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float* gp = src + sb_idx * 256u + static_cast<size_t>(h) * 128u;
        float a0 = __ldg(gp + lane);
        float b0 = __ldg(gp + lane + 32);
        float a1 = __ldg(gp + lane + 64);
        float b1 = __ldg(gp + lane + 96);
        if constexpr (APPLY_WHT64) {
            warp_wht64(a0, b0, lane);
            warp_wht64(a1, b1, lane);
        }

        const float mean_abs = warp_sum_f32(fabsf(a0) + fabsf(b0) + fabsf(a1) + fabsf(b1)) * (1.0f / 128.0f);
        __half dh = __float2half(0.0f);
        uint8_t t0 = 1u, t1 = 1u, t2 = 1u, t3 = 1u;

        if (mean_abs > 1e-12f) {
            float thresh = 0.7f * mean_abs;
            float d = mean_abs;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                float sw = 0.0f;
                int cnt = 0;
                const float fa0 = fabsf(a0); if (fa0 > thresh) { sw += fa0; ++cnt; }
                const float fb0 = fabsf(b0); if (fb0 > thresh) { sw += fb0; ++cnt; }
                const float fa1 = fabsf(a1); if (fa1 > thresh) { sw += fa1; ++cnt; }
                const float fb1 = fabsf(b1); if (fb1 > thresh) { sw += fb1; ++cnt; }
                const float tot_sw  = warp_sum_f32(sw);
                const int   tot_cnt = warp_sum_i32(cnt);
                d = (tot_cnt > 0) ? (tot_sw / static_cast<float>(tot_cnt)) : mean_abs;
                thresh = 0.5f * d;
            }
            dh = __float2half(d);
            const float df = __half2float(dh);
            if (df > 0.0f) {
                const float ft = 0.5f * df;
                t0 = (a0 > ft) ? 2u : ((a0 < -ft) ? 0u : 1u);
                t1 = (b0 > ft) ? 2u : ((b0 < -ft) ? 0u : 1u);
                t2 = (a1 > ft) ? 2u : ((a1 < -ft) ? 0u : 1u);
                t3 = (b1 > ft) ? 2u : ((b1 < -ft) ? 0u : 1u);
            } else {
                dh = __float2half(0.0f);
            }
        }
        d_half[h] = dh;

        s_t[wid][lane]      = t0;
        s_t[wid][lane + 32] = t1;
        s_t[wid][lane + 64] = t2;
        s_t[wid][lane + 96] = t3;
        __syncwarp();

        if (lane < 24) {
            const uint8_t* tp = s_t[wid];
            const uint8_t packed = static_cast<uint8_t>(
                tp[lane * 4 + 0] +
                3u  * tp[lane * 4 + 1] +
                9u  * tp[lane * 4 + 2] +
                27u * tp[lane * 4 + 3] +
                81u * tp[96 + lane]);
            dst_qs5[sb_idx * 48u + static_cast<size_t>(h) * 24u + static_cast<size_t>(lane)] = packed;
        }
        if (lane == 0) {
            const uint8_t* tp = s_t[wid];
            uint32_t tail_h = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                tail_h |= (static_cast<uint32_t>(tp[120 + k]) << (k * 4 + 0));
                tail_h |= (static_cast<uint32_t>(tp[124 + k]) << (k * 4 + 2));
            }
            qtail_val |= (tail_h << (h * 16));
        }
        __syncwarp();
    }

    if (lane == 0) {
        dst_qtail[sb_idx] = qtail_val;
        const __half2 h2 = __halves2half2(d_half[0], d_half[1]);
        uint32_t raw = 0u;
        memcpy(&raw, &h2, sizeof(raw));
        dst_d01[sb_idx] = raw;
    }
}

template <bool IS_LM128>
__global__ void __launch_bounds__(256) kernel_dequant_sonic_q2_to_f16(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_sc,
    __half* __restrict__ dst_f16,
    int N,
    int K) {
    const int n_grp64 = K >> 6;
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(n_grp64);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_grp) return;

    const uint4 q = ld_global_cs_u4(W_qs + g_idx);
    const size_t sc_idx = IS_LM128 ? (g_idx >> 1) : g_idx;
    const float sc = ld_half_cs_f32(W_sc + sc_idx);
    __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + g_idx * 64u);

    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t raw = words[wi];
        const uint32_t even = raw & 0x33333333u;
        const uint32_t odd  = (raw >> 2) & 0x33333333u;
        const uint32_t dwords[4] = {
            ptx_prmt_q2(even),
            ptx_prmt_q2(odd),
            ptx_prmt_q2(even >> 16),
            ptx_prmt_q2(odd >> 16)
        };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t dw = dwords[s];
            const float v0 = static_cast<float>(static_cast<int8_t>(dw & 0xFFu)) * sc;
            const float v1 = static_cast<float>(static_cast<int8_t>((dw >> 8) & 0xFFu)) * sc;
            const float v2 = static_cast<float>(static_cast<int8_t>((dw >> 16) & 0xFFu)) * sc;
            const float v3 = static_cast<float>(static_cast<int8_t>((dw >> 24) & 0xFFu)) * sc;
            out2[wi * 8 + s * 2 + 0] = __floats2half2_rn(v0, v1);
            out2[wi * 8 + s * 2 + 1] = __floats2half2_rn(v2, v3);
        }
    }
}

__global__ void __launch_bounds__(256) kernel_dequant_sonic_tq1_256_to_f16(
    const uint8_t* __restrict__ W_qs5,
    const uint32_t* __restrict__ W_qtail,
    const uint32_t* __restrict__ W_d01,
    __half* __restrict__ dst_f16,
    int N,
    int K) {
    __shared__ uint32_t s_lo4[256];
    __shared__ uint8_t  s_t4[256];
    init_tq1_smem_lut(s_lo4, s_t4);
    __syncthreads();

    const int n_sb = K >> 8;
    const size_t total_half = static_cast<size_t>(N) * static_cast<size_t>(n_sb) * 2u;
    const size_t h_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h_idx >= total_half) return;

    const size_t sb_idx = h_idx >> 1;
    const int h = static_cast<int>(h_idx & 1u);
    const uint2* qs5_h = reinterpret_cast<const uint2*>(W_qs5 + sb_idx * 48u + static_cast<size_t>(h) * 24u);
    const uint32_t qt = ld_global_cs_u32(W_qtail + sb_idx);
    const uint32_t tail_h = h ? (qt >> 16) : (qt & 0xFFFFu);
    const float2 d01 = unpack_half2_raw(ld_global_cs_u32(W_d01 + sb_idx));
    const float sc = h ? d01.y : d01.x;

    __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + h_idx * 128u);
    const uint2 u0 = ld_global_cs_u2(qs5_h + 0);
    const uint2 u1 = ld_global_cs_u2(qs5_h + 1);
    const uint2 u2 = ld_global_cs_u2(qs5_h + 2);
    const uint32_t words[6] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y};

    auto emit4 = [&](int word_idx, uint32_t packed_s8x4) {
        const float v0 = static_cast<float>(static_cast<int8_t>(packed_s8x4 & 0xFFu)) * sc;
        const float v1 = static_cast<float>(static_cast<int8_t>((packed_s8x4 >> 8) & 0xFFu)) * sc;
        const float v2 = static_cast<float>(static_cast<int8_t>((packed_s8x4 >> 16) & 0xFFu)) * sc;
        const float v3 = static_cast<float>(static_cast<int8_t>((packed_s8x4 >> 24) & 0xFFu)) * sc;
        out2[word_idx * 2 + 0] = __floats2half2_rn(v0, v1);
        out2[word_idx * 2 + 1] = __floats2half2_rn(v2, v3);
    };

    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const uint32_t u = words[j];
        emit4(j * 4 + 0, s_lo4[u & 0xFFu]);
        emit4(j * 4 + 1, s_lo4[(u >> 8) & 0xFFu]);
        emit4(j * 4 + 2, s_lo4[(u >> 16) & 0xFFu]);
        emit4(j * 4 + 3, s_lo4[(u >> 24) & 0xFFu]);
        emit4(24 + j, pack_t4_u32(u, s_t4));
    }
    emit4(30, ptx_prmt_trit(tail_h & 0x3333u));
    emit4(31, ptx_prmt_trit((tail_h >> 2) & 0x3333u));
}

// ============================================================================
// 2b. SONIC_VQ8_256 / SONIC_VQ8_128 K-Means Trainer, GPU Slab Quantizer & F16 Dequant
// ============================================================================
template <bool APPLY_WHT64>
__global__ void __launch_bounds__(128) kernel_vq8_sample_vectors(
    const float* __restrict__ d_src,
    int n_sample_rows,
    int K,
    int group_size,
    int n_b64_samples,
    float* __restrict__ d_vecs) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s_idx = blockIdx.x * 4 + wid;
    if (s_idx >= n_b64_samples) return;

    const size_t total_b64 = static_cast<size_t>(n_sample_rows) * static_cast<size_t>(K >> 6);
    const size_t b64_id = (static_cast<size_t>(s_idx) * total_b64) / static_cast<size_t>(n_b64_samples);
    const size_t row    = b64_id / static_cast<size_t>(K >> 6);
    const size_t b_col  = b64_id % static_cast<size_t>(K >> 6);
    const size_t g_col  = (b_col * 64u) / static_cast<size_t>(group_size);
    const float* grp_p  = d_src + row * static_cast<size_t>(K) + g_col * static_cast<size_t>(group_size);

    // WHT-64 is orthogonal -> group RMS is invariant before/after rotation!
    float g_ss = 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        const float v = __ldg(grp_p + i);
        g_ss = fmaf(v, v, g_ss);
    }
    const float grp_rms = sqrtf(warp_sum_f32(g_ss) / static_cast<float>(group_size));
    const float inv_rms = (grp_rms > 1e-12f) ? (1.0f / grp_rms) : 0.0f;

    const float* bp = d_src + row * static_cast<size_t>(K) + b_col * 64u;
    float a = __ldg(bp + lane);
    float b = __ldg(bp + lane + 32);
    if constexpr (APPLY_WHT64) {
        warp_wht64(a, b, lane);
    }

    float* dst = d_vecs + static_cast<size_t>(s_idx) * 64u;
    dst[lane]      = fabsf(a) * inv_rms;
    dst[lane + 32] = fabsf(b) * inv_rms;
}

// Deterministic Farthest-Point K-Means++ Initialization (single 512-thread CTA, ~1.5 ms on 16K vecs!)
// Centroid 0 = sample vector closest to global mean; Centroids 1..255 = argmax_v min_{j<k} ||x_v - c_j||^2.
__global__ void __launch_bounds__(512) kernel_vq8_kmeanspp_init(
    const float* __restrict__ d_vecs,
    int n_vec,
    float* __restrict__ d_min_dist,
    float* __restrict__ d_cent) {
    __shared__ float   s_cur[8];
    __shared__ float   s_red_f[16];
    __shared__ int32_t s_red_i[16];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // Step 0a: Compute global mean of all sampled positive 8-vectors
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
    for (int v = tid; v < n_vec; v += 512) {
        const float4* vp4 = reinterpret_cast<const float4*>(d_vecs + static_cast<size_t>(v) * 8u);
        const float4 a = __ldg(vp4 + 0);
        const float4 b = __ldg(vp4 + 1);
        m0 += a.x; m1 += a.y; m2 += a.z; m3 += a.w;
        m4 += b.x; m5 += b.y; m6 += b.z; m7 += b.w;
    }
    const float inv_n = 1.0f / static_cast<float>(max(n_vec, 1));
    float mean_vals[8] = {m0, m1, m2, m3, m4, m5, m6, m7};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float wsum = warp_sum_f32(mean_vals[j]);
        if (lane == 0) s_red_f[wid] = wsum;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 16) ? s_red_f[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0) s_cur[j] = t * inv_n;
        }
        __syncthreads();
    }

    // Step 0b: Pick actual sample vector closest to global mean as centroid 0
    {
        float best_d = 1e30f;
        int   best_i = 0;
        const float c0 = s_cur[0], c1 = s_cur[1], c2 = s_cur[2], c3 = s_cur[3];
        const float c4 = s_cur[4], c5 = s_cur[5], c6 = s_cur[6], c7 = s_cur[7];
        for (int v = tid; v < n_vec; v += 512) {
            const float4* vp4 = reinterpret_cast<const float4*>(d_vecs + static_cast<size_t>(v) * 8u);
            const float4 a = __ldg(vp4 + 0);
            const float4 b = __ldg(vp4 + 1);
            const float d0 = a.x - c0, d1 = a.y - c1, d2 = a.z - c2, d3 = a.w - c3;
            const float d4 = b.x - c4, d5 = b.y - c5, d6 = b.z - c6, d7 = b.w - c7;
            const float dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
                               d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
            if (dist < best_d || (dist == best_d && v < best_i)) {
                best_d = dist;
                best_i = v;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float od = __shfl_xor_sync(0xFFFFFFFFu, best_d, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (od < best_d || (od == best_d && oi < best_i)) {
                best_d = od;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red_f[wid] = best_d;
            s_red_i[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bd = (lane < 16) ? s_red_f[lane] : 1e30f;
            int   bi = (lane < 16) ? s_red_i[lane] : 0;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float od = __shfl_xor_sync(0xFFFFFFFFu, bd, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (od < bd || (od == bd && oi < bi)) {
                    bd = od;
                    bi = oi;
                }
            }
            if (lane == 0) {
                const float* sp = d_vecs + static_cast<size_t>(bi) * 8u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = sp[j];
                    s_cur[j]  = val;
                    d_cent[j] = val;
                }
            }
        }
        __syncthreads();
    }

    // Steps k = 1..255: Farthest-point selection
    for (int k = 1; k < 256; ++k) {
        const float c0 = s_cur[0], c1 = s_cur[1], c2 = s_cur[2], c3 = s_cur[3];
        const float c4 = s_cur[4], c5 = s_cur[5], c6 = s_cur[6], c7 = s_cur[7];

        float far_d = -1.0f;
        int   far_i = k % n_vec;
        for (int v = tid; v < n_vec; v += 512) {
            const float4* vp4 = reinterpret_cast<const float4*>(d_vecs + static_cast<size_t>(v) * 8u);
            const float4 a = __ldg(vp4 + 0);
            const float4 b = __ldg(vp4 + 1);
            const float d0 = a.x - c0, d1 = a.y - c1, d2 = a.z - c2, d3 = a.w - c3;
            const float d4 = b.x - c4, d5 = b.y - c5, d6 = b.z - c6, d7 = b.w - c7;
            const float dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
                               d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
            const float md = (k == 1) ? dist : fminf(d_min_dist[v], dist);
            d_min_dist[v] = md;
            if (md > far_d || (md == far_d && v < far_i)) {
                far_d = md;
                far_i = v;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float od = __shfl_xor_sync(0xFFFFFFFFu, far_d, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, far_i, off);
            if (od > far_d || (od == far_d && oi < far_i)) {
                far_d = od;
                far_i = oi;
            }
        }
        if (lane == 0) {
            s_red_f[wid] = far_d;
            s_red_i[wid] = far_i;
        }
        __syncthreads();
        if (wid == 0) {
            float fd = (lane < 16) ? s_red_f[lane] : -1.0f;
            int   fi = (lane < 16) ? s_red_i[lane] : (k % n_vec);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float od = __shfl_xor_sync(0xFFFFFFFFu, fd, off);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
                if (od > fd || (od == fd && oi < fi)) {
                    fd = od;
                    fi = oi;
                }
            }
            if (lane == 0) {
                const int chosen = (fd > 0.0f) ? fi : (k % n_vec);
                const float* sp = d_vecs + static_cast<size_t>(chosen) * 8u;
                float* dp = d_cent + static_cast<size_t>(k) * 8u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = sp[j];
                    s_cur[j] = val;
                    dp[j]    = val;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) kernel_vq8_kmeans_assign_accum(
    const float* __restrict__ d_vecs,
    int n_vec,
    const float* __restrict__ d_cent,
    float* __restrict__ d_sum,
    int32_t* __restrict__ d_cnt,
    unsigned long long* __restrict__ d_max_err) {
    __shared__ float s_cent[256][8];
    __shared__ float s_half_n2[256];

    const int tid = threadIdx.x;
    {
        float n2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float c = __ldg(d_cent + tid * 8 + j);
            s_cent[tid][j] = c;
            n2 = fmaf(c, c, n2);
        }
        s_half_n2[tid] = 0.5f * n2;
    }
    __syncthreads();

    const int v_idx = blockIdx.x * 256 + tid;
    float err = -1.0f;
    if (v_idx < n_vec) {
        const float* vp = d_vecs + static_cast<size_t>(v_idx) * 8u;
        const float x0 = __ldg(vp + 0), x1 = __ldg(vp + 1), x2 = __ldg(vp + 2), x3 = __ldg(vp + 3);
        const float x4 = __ldg(vp + 4), x5 = __ldg(vp + 5), x6 = __ldg(vp + 6), x7 = __ldg(vp + 7);
        const float x_n2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                           x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;

        float best_score = -1e30f;
        int best_k = 0;
        for (int k = 0; k < 256; ++k) {
            const float* cp = s_cent[k];
            float dot = x0 * cp[0];
            dot = fmaf(x1, cp[1], dot);
            dot = fmaf(x2, cp[2], dot);
            dot = fmaf(x3, cp[3], dot);
            dot = fmaf(x4, cp[4], dot);
            dot = fmaf(x5, cp[5], dot);
            dot = fmaf(x6, cp[6], dot);
            dot = fmaf(x7, cp[7], dot);
            const float score = dot - s_half_n2[k];
            if (score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        err = fmaxf(0.0f, x_n2 - 2.0f * best_score);

        float* sp = d_sum + best_k * 8;
        atomicAdd(sp + 0, x0);
        atomicAdd(sp + 1, x1);
        atomicAdd(sp + 2, x2);
        atomicAdd(sp + 3, x3);
        atomicAdd(sp + 4, x4);
        atomicAdd(sp + 5, x5);
        atomicAdd(sp + 6, x6);
        atomicAdd(sp + 7, x7);
        atomicAdd(d_cnt + best_k, 1);
    }

    // Track highest-SSE sample deterministically per block for empty-cluster reseeding
    int err_i = (v_idx < n_vec) ? v_idx : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oe = __shfl_xor_sync(0xFFFFFFFFu, err, off);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, err_i, off);
        if (oe > err || (oe == err && oi < err_i)) {
            err = oe;
            err_i = oi;
        }
    }
    if ((tid & 31) == 0 && err >= 0.0f) {
        const unsigned long long key =
            (static_cast<unsigned long long>(__float_as_uint(err)) << 32) |
            static_cast<unsigned long long>(static_cast<uint32_t>(n_vec - 1 - err_i));
        atomicMax(d_max_err, key);
    }
}

__global__ void __launch_bounds__(256) kernel_vq8_kmeans_update(
    const float* __restrict__ d_sum,
    const int32_t* __restrict__ d_cnt,
    const float* __restrict__ d_vecs,
    int n_vec,
    int iter,
    const unsigned long long* __restrict__ d_max_err,
    float* __restrict__ d_cent) {
    const int k = threadIdx.x;
    if (k >= 256) return;
    const int cnt = d_cnt[k];
    float* dst = d_cent + k * 8;
    if (cnt > 0) {
        const float inv = 1.0f / static_cast<float>(cnt);
        const float* sp = d_sum + k * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = sp[j] * inv;
    } else {
        const unsigned long long key = *d_max_err;
        const int worst_idx = (key != 0ull)
            ? max(0, min(n_vec - 1, n_vec - 1 - static_cast<int>(key & 0xFFFFFFFFull)))
            : 0;
        const int reseed = (worst_idx + k * 131 + iter * 997) % n_vec;
        const float* vp = d_vecs + static_cast<size_t>(reseed) * 8u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = vp[j];
    }
}

__global__ void __launch_bounds__(256) kernel_vq8_pack_codebook(
    const float* __restrict__ d_cent,
    uint32_t* __restrict__ d_cb_lo,
    uint32_t* __restrict__ d_cb_hi) {
    const int k = threadIdx.x;
    const int wid = k >> 5;
    const int lane = k & 31;

    float c[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = fmaxf(0.0f, d_cent[k * 8 + j]);
        local_max = fmaxf(local_max, c[j]);
    }
    local_max = warp_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float max_cb = s_max[0];
    const float scale = (max_cb > 1e-12f) ? (127.0f / max_cb) : 0.0f;
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q_lo = static_cast<uint32_t>(min(127, max(0, __float2int_rn(c[j] * scale))));
        const uint32_t q_hi = static_cast<uint32_t>(min(127, max(0, __float2int_rn(c[j + 4] * scale))));
        lo |= (q_lo << (j * 8));
        hi |= (q_hi << (j * 8));
    }
    d_cb_lo[k] = lo;
    d_cb_hi[k] = hi;
}

// Fast DP4A-accelerated 256-centroid search helper (single uint2 LDS.64 per centroid!)
__device__ __forceinline__ int vq8_find_best_centroid_dp4a(
    uint32_t qx_lo,
    uint32_t qx_hi,
    float s_x,
    float d_scale,
    const uint2* __restrict__ s_cb,
    const float* __restrict__ s_cb_n2) {
    float best_score = -1e30f;
    int best_k = 0;
    #pragma unroll 4
    for (int k = 0; k < 256; ++k) {
        const uint2 cb = s_cb[k];
        int dot_i = ptx_dp4a_s32(qx_lo, static_cast<int>(cb.x), 0);
        dot_i     = ptx_dp4a_s32(qx_hi, static_cast<int>(cb.y), dot_i);
        const float score = fmaf(s_x, __int2float_rn(dot_i), -d_scale * s_cb_n2[k]);
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

__device__ __forceinline__ float vq8_dot_f32_cb(
    const float ax[8],
    uint2 cb) {
    float dot = ax[0] * static_cast<float>(cb.x & 0xFFu);
    dot = fmaf(ax[1], static_cast<float>((cb.x >> 8) & 0xFFu),  dot);
    dot = fmaf(ax[2], static_cast<float>((cb.x >> 16) & 0xFFu), dot);
    dot = fmaf(ax[3], static_cast<float>((cb.x >> 24) & 0xFFu), dot);
    dot = fmaf(ax[4], static_cast<float>(cb.y & 0xFFu),         dot);
    dot = fmaf(ax[5], static_cast<float>((cb.y >> 8) & 0xFFu),  dot);
    dot = fmaf(ax[6], static_cast<float>((cb.y >> 16) & 0xFFu), dot);
    dot = fmaf(ax[7], static_cast<float>((cb.y >> 24) & 0xFFu), dot);
    return dot;
}

template <int GROUP_SIZE, bool APPLY_WHT64>
__global__ void __launch_bounds__(256) kernel_quantize_f32_slab_to_sonic_vq8(
    const float* __restrict__ d_src_f32,
    const uint32_t* __restrict__ d_cb_lo,
    const uint32_t* __restrict__ d_cb_hi,
    uint16_t* __restrict__ d_dst_codes,
    uint8_t* __restrict__ d_dst_qsc,
    float* __restrict__ d_dst_row_sc,
    int rc,
    int K) {
    static_assert(GROUP_SIZE == 128 || GROUP_SIZE == 256, "GROUP_SIZE must be 128 or 256");

    __shared__ uint2 s_cb[256];
    __shared__ float s_cb_n2[256];     // 0.5f * ||c_k||^2
    __shared__ float s_d_grp[512];     // up to K/G <= 512
    __shared__ float s_tile[8][256];   // 8 warps x 256 floats for WHT-64 staging
    __shared__ float s_red[8];

    const int row = blockIdx.x;
    if (row >= rc) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // 1. Load packed uint2 codebook + precompute 0.5*||c_k||^2 + mean centroid RMS
    {
        const uint32_t lo = ld_global_nc_u32(d_cb_lo + tid);
        const uint32_t hi = ld_global_nc_u32(d_cb_hi + tid);
        s_cb[tid] = make_uint2(lo, hi);
        const int n2_i = ptx_dp4a_s32(lo, static_cast<int>(lo), ptx_dp4a_s32(hi, static_cast<int>(hi), 0));
        const float n2_f = __int2float_rn(n2_i);
        s_cb_n2[tid] = 0.5f * n2_f;
        const float w_n2 = warp_sum_f32(n2_f);
        if (lane == 0) s_red[wid] = w_n2;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            const float mean_c_rms = sqrtf(fmaxf(tot * (1.0f / (256.0f * 8.0f)), 1e-6f));
            s_red[0] = 1.0f / mean_c_rms;
        }
    }
    __syncthreads();
    const float inv_cb_rms = s_red[0];

    const float* src_row = d_src_f32 + static_cast<size_t>(row) * static_cast<size_t>(K);
    const int n_grp = K / GROUP_SIZE;
    const int n_sb256 = (K + 255) >> 8;

    auto load_chunk_256 = [&](int sb) {
        const int col_base = sb * 256;
        #pragma unroll
        for (int b64 = 0; b64 < 4; ++b64) {
            const int c0 = col_base + b64 * 64 + lane;
            const int c1 = c0 + 32;
            float a = (c0 < K) ? __ldg(src_row + c0) : 0.0f;
            float b = (c1 < K) ? __ldg(src_row + c1) : 0.0f;
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            s_tile[wid][b64 * 64 + lane]      = a;
            s_tile[wid][b64 * 64 + lane + 32] = b;
        }
        __syncwarp();
    };

    auto load_ax_and_qx = [&](float ax[8], uint32_t& signs_out, uint32_t& qx_lo, uint32_t& qx_hi, float& s_x) {
        const float* vp = s_tile[wid] + lane * 8;
        uint32_t signs = 0u;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = vp[j];
            if (v < 0.0f) signs |= (1u << j);
            ax[j] = fabsf(v);
            amax = fmaxf(amax, ax[j]);
        }
        signs_out = signs;
        s_x = amax * (1.0f / 127.0f);
        const float inv_sx = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        qx_lo = 0u;
        qx_hi = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q0 = static_cast<uint32_t>(min(127, max(0, __float2int_rn(ax[j] * inv_sx))));
            const uint32_t q1 = static_cast<uint32_t>(min(127, max(0, __float2int_rn(ax[j + 4] * inv_sx))));
            qx_lo |= (q0 << (j * 8));
            qx_hi |= (q1 << (j * 8));
        }
    };

    // Pass 1: Fit optimal continuous scale d_g for every group in this row (3-iter alternating refinement!)
    for (int sb = wid; sb < n_sb256; sb += 8) {
        load_chunk_256(sb);
        float ax[8];
        uint32_t signs = 0u, qx_lo = 0u, qx_hi = 0u;
        float s_x = 0.0f;
        load_ax_and_qx(ax, signs, qx_lo, qx_hi, s_x);

        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(ax[j], ax[j], ss);

        if constexpr (GROUP_SIZE == 256) {
            const float rms = sqrtf(warp_sum_f32(ss) * (1.0f / 256.0f));
            float d_g = rms * inv_cb_rms;
            if (rms > 1e-12f) {
                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    const int bk = vq8_find_best_centroid_dp4a(qx_lo, qx_hi, s_x, d_g, s_cb, s_cb_n2);
                    const float num = warp_sum_f32(vq8_dot_f32_cb(ax, s_cb[bk]));
                    const float den = warp_sum_f32(2.0f * s_cb_n2[bk]);
                    if (den > 1e-12f && num > 0.0f) d_g = num / den;
                }
            } else {
                d_g = 0.0f;
            }
            if (lane == 0 && sb < n_grp) {
                s_d_grp[sb] = d_g;
            }
        } else {
            // GROUP_SIZE == 128: two 16-lane sub-warps per warp!
            const int g_id = sb * 2 + (lane >> 4);
            const float rms = sqrtf(warp_sum16_f32(ss) * (1.0f / 128.0f));
            float d_g = rms * inv_cb_rms;
            if (rms > 1e-12f) {
                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    const int bk = vq8_find_best_centroid_dp4a(qx_lo, qx_hi, s_x, d_g, s_cb, s_cb_n2);
                    const float num = warp_sum16_f32(vq8_dot_f32_cb(ax, s_cb[bk]));
                    const float den = warp_sum16_f32(2.0f * s_cb_n2[bk]);
                    if (den > 1e-12f && num > 0.0f) d_g = num / den;
                }
            } else {
                d_g = 0.0f;
            }
            if ((lane & 15) == 0 && g_id < n_grp) {
                s_d_grp[g_id] = d_g;
            }
        }
    }
    __syncthreads();

    // Compute row_scale = max_g(d_g) / 255.0f and quantize q_scales[r, g] in 0..255
    float local_max_d = 0.0f;
    for (int g = tid; g < n_grp; g += 256) {
        local_max_d = fmaxf(local_max_d, s_d_grp[g]);
    }
    local_max_d = warp_max_f32(local_max_d);
    if (lane == 0) s_red[wid] = local_max_d;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_red[lane] : 0.0f;
        m = warp_max_f32(m);
        if (lane == 0) s_red[0] = m;
    }
    __syncthreads();

    const float row_max_d = s_red[0];
    const float row_sc = (row_max_d > 1e-12f) ? (row_max_d * (1.0f / 255.0f)) : 0.0f;
    const float inv_row_sc = (row_sc > 0.0f) ? (255.0f / row_max_d) : 0.0f;
    if (tid == 0) {
        d_dst_row_sc[row] = row_sc;
    }
    uint8_t* dst_qsc_row = d_dst_qsc + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    for (int g = tid; g < n_grp; g += 256) {
        const int q = (row_sc > 0.0f) ? min(255, max(0, __float2int_rn(s_d_grp[g] * inv_row_sc))) : 0;
        dst_qsc_row[g] = static_cast<uint8_t>(q);
        s_d_grp[g] = static_cast<float>(q) * row_sc;
    }
    __syncthreads();

    // Pass 2: Emit final 16-bit codes using exact quantized d_q = q_scales[r, g] * row_scales[r]
    const int n_codes_row = K >> 3;
    uint16_t* dst_codes_row = d_dst_codes + static_cast<size_t>(row) * static_cast<size_t>(n_codes_row);
    for (int sb = wid; sb < n_sb256; sb += 8) {
        load_chunk_256(sb);
        const int code_col = sb * 32 + lane;
        if (code_col >= n_codes_row) continue;

        float ax[8];
        uint32_t signs = 0u, qx_lo = 0u, qx_hi = 0u;
        float s_x = 0.0f;
        load_ax_and_qx(ax, signs, qx_lo, qx_hi, s_x);

        const int g_id = (GROUP_SIZE == 256) ? sb : (sb * 2 + (lane >> 4));
        const float d_q = s_d_grp[g_id];
        int bk = 0;
        if (d_q > 0.0f) {
            bk = vq8_find_best_centroid_dp4a(qx_lo, qx_hi, s_x, d_q, s_cb, s_cb_n2);
        }
        dst_codes_row[code_col] = static_cast<uint16_t>((signs << 8) | static_cast<uint32_t>(bk));
    }
}

template <int GROUP_SIZE>
__global__ void __launch_bounds__(256) kernel_dequant_sonic_vq8_to_f16(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes_u4,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_row_sc,
    __half* __restrict__ dst_f16,
    int N,
    int K) {
    __shared__ uint2 s_cb[256];
    load_vq8_codebook_u2_smem(W_cb, s_cb);
    __syncthreads();

    const int n_grp64 = K >> 6;
    const size_t total_g64 = static_cast<size_t>(N) * static_cast<size_t>(n_grp64);
    const size_t g_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_g64) return;

    const size_t row = g_idx / static_cast<size_t>(n_grp64);
    const size_t g64 = g_idx % static_cast<size_t>(n_grp64);
    constexpr int SC_SHIFT = (GROUP_SIZE == 256) ? 2 : 1;
    const size_t n_qsc = static_cast<size_t>(K / GROUP_SIZE);
    const float sc = static_cast<float>(__ldg(W_qsc + row * n_qsc + (g64 >> SC_SHIFT))) * __ldg(W_row_sc + row);

    const uint4 c = ld_global_cs_u4(W_codes_u4 + g_idx);
    const uint32_t pairs[4] = {c.x, c.y, c.z, c.w};
    __half2* out2 = reinterpret_cast<__half2*>(dst_f16 + g_idx * 64u);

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
        emit4(pi * 4 + 0, ptx_vq8_apply_signs(cb0.x, vq8_sign_mask4((c0 >> 8) & 0xFu)));
        emit4(pi * 4 + 1, ptx_vq8_apply_signs(cb0.y, vq8_sign_mask4(c0 >> 12)));

        const uint32_t c1  = pair >> 16;
        const uint2    cb1 = s_cb[c1 & 0xFFu];
        emit4(pi * 4 + 2, ptx_vq8_apply_signs(cb1.x, vq8_sign_mask4((c1 >> 8) & 0xFu)));
        emit4(pi * 4 + 3, ptx_vq8_apply_signs(cb1.y, vq8_sign_mask4(c1 >> 12)));
    }
}

// ============================================================================
// 3. Fused RMSNorm / PostNorm+Res+NextNorm / AttnGate / SwiGLU + WHT-64 -> Q8_1
// ============================================================================
template <bool APPLY_WHT64>
__global__ void __launch_bounds__(256) kernel_rms_norm_wht64_to_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out_f32,
    BlockQ8_1* __restrict__ out_q8,
    int M,
    int K,
    float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(K);
    float ss = 0.0f;
    if ((K & 3) == 0) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const int K4 = K >> 2;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(xr4 + i);
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            const float v = __ldg(xr + i);
            ss = fmaf(v, v, ss);
        }
    }

    ss = warp_sum_f32(ss);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    float* out_fr = out_f32 ? (out_f32 + static_cast<size_t>(row) * static_cast<size_t>(K)) : nullptr;
    const int n_q8 = K >> 5;
    BlockQ8_1* out_qr = out_q8 ? (out_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_q8)) : nullptr;

    const int n_g64 = K >> 6;
    for (int g = wid; g < n_g64; g += 8) {
        const int i0 = g * 64 + lane;
        const int i1 = i0 + 32;
        float a = __ldg(xr + i0) * inv_rms * (weight ? __ldg(weight + i0) : 1.0f);
        float b = __ldg(xr + i1) * inv_rms * (weight ? __ldg(weight + i1) : 1.0f);
        if (out_fr) {
            out_fr[i0] = a;
            out_fr[i1] = b;
        }
        if (out_qr) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            warp_quant_to_q8_1(a, out_qr[g * 2 + 0], lane);
            warp_quant_to_q8_1(b, out_qr[g * 2 + 1], lane);
        }
    }

    const int tail_start = n_g64 * 64;
    if (tail_start < K) {
        if (out_fr) {
            for (int i = tail_start + tid; i < K; i += 256) {
                out_fr[i] = __ldg(xr + i) * inv_rms * (weight ? __ldg(weight + i) : 1.0f);
            }
        }
        if (out_qr && (K - tail_start) >= 32 && wid == 0) {
            const int i0 = tail_start + lane;
            const float a = __ldg(xr + i0) * inv_rms * (weight ? __ldg(weight + i0) : 1.0f);
            warp_quant_to_q8_1(a, out_qr[n_g64 * 2], lane);
        }
    }
}

template <bool APPLY_WHT64, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_muse_post_norm_res_next_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ post_norm_w,
    float* __restrict__ residual_inout,
    const float* __restrict__ next_norm_w,
    float* __restrict__ out_next_f32,
    BlockQ8_1* __restrict__ out_next_q8,
    int M,
    int K,
    float post_eps,
    float next_eps,
    const float* __restrict__ d_lora_scalar,
    const float* __restrict__ lora_b) {
    extern __shared__ float s_res[];
    __shared__ float s_red[8];

    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(K);
    float* res_r = residual_inout + static_cast<size_t>(row) * static_cast<size_t>(K);
    const bool has_lora = (d_lora_scalar != nullptr) && (lora_b != nullptr);
    const float lora_s  = has_lora ? __ldg(d_lora_scalar + row) : 0.0f;

    float ss_post = 0.0f;
    if ((K & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
        (!has_lora || ((reinterpret_cast<uintptr_t>(lora_b) & 15u) == 0u))) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const float4* b4  = has_lora ? reinterpret_cast<const float4*>(lora_b) : nullptr;
        const int K4 = K >> 2;
        for (int i = tid; i < K4; i += 256) {
            float4 v = __ldg(xr4 + i);
            if (has_lora) {
                const float4 bv = __ldg(b4 + i);
                v.x = fmaf(lora_s, bv.x, v.x);
                v.y = fmaf(lora_s, bv.y, v.y);
                v.z = fmaf(lora_s, bv.z, v.z);
                v.w = fmaf(lora_s, bv.w, v.w);
            }
            ss_post = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss_post))));
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            float v = __ldg(xr + i);
            if (has_lora) v = fmaf(lora_s, __ldg(lora_b + i), v);
            ss_post = fmaf(v, v, ss_post);
        }
    }
    ss_post = warp_sum_f32(ss_post);
    if (lane == 0) s_red[wid] = ss_post;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(K) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_red[0];

    float ss_next = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float pw = post_norm_w ? __ldg(post_norm_w + i) : 1.0f;
        float xv = __ldg(xr + i);
        if (has_lora) xv = fmaf(lora_s, __ldg(lora_b + i), xv);
        const float rn = res_r[i] + xv * inv_post * pw;
        res_r[i] = rn;
        if constexpr (USE_SMEM) {
            s_res[i] = rn;
        }
        ss_next = fmaf(rn, rn, ss_next);
    }

    if (next_norm_w == nullptr) {
        return;
    }

    ss_next = warp_sum_f32(ss_next);
    if (lane == 0) s_red[wid] = ss_next;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(K) + next_eps);
    }
    __syncthreads();
    const float inv_next = s_red[0];

    const float* res_src = USE_SMEM ? s_res : res_r;
    float* out_fr = out_next_f32 ? (out_next_f32 + static_cast<size_t>(row) * static_cast<size_t>(K)) : nullptr;
    const int n_q8 = K >> 5;
    BlockQ8_1* out_qr = out_next_q8 ? (out_next_q8 + static_cast<size_t>(row) * static_cast<size_t>(n_q8)) : nullptr;

    const int n_g64 = K >> 6;
    for (int g = wid; g < n_g64; g += 8) {
        const int i0 = g * 64 + lane;
        const int i1 = i0 + 32;
        float a = res_src[i0] * inv_next * __ldg(next_norm_w + i0);
        float b = res_src[i1] * inv_next * __ldg(next_norm_w + i1);
        if (out_fr) {
            out_fr[i0] = a;
            out_fr[i1] = b;
        }
        if (out_qr) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            warp_quant_to_q8_1(a, out_qr[g * 2 + 0], lane);
            warp_quant_to_q8_1(b, out_qr[g * 2 + 1], lane);
        }
    }

    const int tail_start = n_g64 * 64;
    if (tail_start < K) {
        if (out_fr) {
            for (int i = tail_start + tid; i < K; i += 256) {
                out_fr[i] = res_src[i] * inv_next * __ldg(next_norm_w + i);
            }
        }
        if (out_qr && (K - tail_start) >= 32 && wid == 0) {
            const int i0 = tail_start + lane;
            const float a = res_src[i0] * inv_next * __ldg(next_norm_w + i0);
            warp_quant_to_q8_1(a, out_qr[n_g64 * 2], lane);
        }
    }
}

template <bool IS_SWIGLU, bool APPLY_WHT64>
__global__ void __launch_bounds__(128) kernel_muse_gated_act_wht64_to_q8_1(
    const float* __restrict__ lhs,
    const float* __restrict__ rhs,
    float* __restrict__ out_f32,
    BlockQ8_1* __restrict__ out_q8,
    int M,
    int K) {
    const int n_g64 = K >> 6;
    const size_t total_g64 = static_cast<size_t>(M) * static_cast<size_t>(n_g64);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 4u + static_cast<size_t>(wid);
    if (idx >= total_g64) return;

    const size_t row = idx / static_cast<size_t>(n_g64);
    const size_t g   = idx % static_cast<size_t>(n_g64);
    const size_t base = row * static_cast<size_t>(K) + g * 64u;

    const float l0 = __ldg(lhs + base + lane);
    const float r0 = __ldg(rhs + base + lane);
    const float l1 = __ldg(lhs + base + lane + 32);
    const float r1 = __ldg(rhs + base + lane + 32);

    float a = IS_SWIGLU ? (silu_dev(l0) * r0) : (l0 * sigmoid_dev(r0));
    float b = IS_SWIGLU ? (silu_dev(l1) * r1) : (l1 * sigmoid_dev(r1));

    if (out_f32) {
        out_f32[base + lane]      = a;
        out_f32[base + lane + 32] = b;
    }
    if (out_q8) {
        if constexpr (APPLY_WHT64) {
            warp_wht64(a, b, lane);
        }
        const size_t qbase = row * static_cast<size_t>(K >> 5) + g * 2u;
        warp_quant_to_q8_1(a, out_q8[qbase + 0u], lane);
        warp_quant_to_q8_1(b, out_q8[qbase + 1u], lane);
    }
}

// 1-CTA-per-row Fused Attention Output Sigmoid Gate + In-Register Rank-1 LoRA Dot + Optional WHT-64 -> Q8_1
// Computes d_lora_scalar_out[m] = lora_scale * dot(attn_out[m] * sigmoid(gate[m]), lora_a) strictly BEFORE WHT-64,
// with zero atomics, zero memset, and works cleanly even when out_f32 == nullptr!
template <bool APPLY_WHT64>
__global__ void __launch_bounds__(256) kernel_muse_attn_sigmoid_gate_lora_q8_1(
    const float* __restrict__ attn_out,
    const float* __restrict__ gate,
    float* __restrict__ out_f32,
    BlockQ8_1* __restrict__ out_q8,
    int M,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_g64 = K >> 6;
    const size_t rbase = static_cast<size_t>(row) * static_cast<size_t>(K);
    const size_t qbase = static_cast<size_t>(row) * static_cast<size_t>(K >> 5);

    const float* ar = attn_out + rbase;
    const float* gr = gate + rbase;
    float* out_fr = out_f32 ? (out_f32 + rbase) : nullptr;
    BlockQ8_1* out_qr = out_q8 ? (out_q8 + qbase) : nullptr;

    float lora_acc = 0.0f;
    for (int g = wid; g < n_g64; g += 8) {
        const int i0 = g * 64 + lane;
        const int i1 = i0 + 32;
        float a = __ldg(ar + i0) * sigmoid_dev(__ldg(gr + i0));
        float b = __ldg(ar + i1) * sigmoid_dev(__ldg(gr + i1));

        lora_acc = fmaf(a, __ldg(lora_a + i0), fmaf(b, __ldg(lora_a + i1), lora_acc));

        if (out_fr) {
            out_fr[i0] = a;
            out_fr[i1] = b;
        }
        if (out_qr) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            warp_quant_to_q8_1(a, out_qr[g * 2 + 0], lane);
            warp_quant_to_q8_1(b, out_qr[g * 2 + 1], lane);
        }
    }

    lora_acc = warp_sum_f32(lora_acc);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = lora_acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) d_lora_scalar_out[row] = t * lora_scale;
    }
}

// ============================================================================
// 4. Ultra-Fast Rank-1, Sparse Rank-1, and Rank-R LoRA Kernels (CUDA-Graph-Safe)
// ============================================================================
__global__ void __launch_bounds__(256) kernel_apply_lora_rank1_f32(
    const float* __restrict__ X,
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    float* __restrict__ Y_inout,
    float scale,
    int M,
    int N,
    int K) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xr = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    float acc = 0.0f;
    if ((K & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(lora_a) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(lora_a);
        const int K4 = K >> 2;
        for (int i = tid; i < K4; i += 256) {
            const float4 vx = __ldg(x4 + i);
            const float4 va = __ldg(a4 + i);
            acc = fmaf(vx.x, va.x, fmaf(vx.y, va.y, fmaf(vx.z, va.z, fmaf(vx.w, va.w, acc))));
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            acc = fmaf(__ldg(xr + i), __ldg(lora_a + i), acc);
        }
    }

    acc = warp_sum_f32(acc);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_red[0] = t * scale;
    }
    __syncthreads();

    const float s = s_red[0];
    if (s == 0.0f) return;

    float* yr = Y_inout + static_cast<size_t>(m) * static_cast<size_t>(N);
    if ((N & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(yr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(lora_b) & 15u) == 0u) {
        float4* y4 = reinterpret_cast<float4*>(yr);
        const float4* b4 = reinterpret_cast<const float4*>(lora_b);
        const int N4 = N >> 2;
        for (int i = tid; i < N4; i += 256) {
            float4 vy = y4[i];
            const float4 vb = __ldg(b4 + i);
            vy.x = fmaf(s, vb.x, vy.x);
            vy.y = fmaf(s, vb.y, vy.y);
            vy.z = fmaf(s, vb.z, vy.z);
            vy.w = fmaf(s, vb.w, vy.w);
            y4[i] = vy;
        }
    } else {
        for (int i = tid; i < N; i += 256) {
            yr[i] = fmaf(s, __ldg(lora_b + i), yr[i]);
        }
    }
}

__global__ void __launch_bounds__(256) kernel_apply_lora_rank1_sparse_f32(
    const int32_t* __restrict__ d_active_idx,
    const float* __restrict__ d_active_vals,
    const int32_t* __restrict__ d_active_count,
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    float* __restrict__ Y_inout,
    float scale,
    int N) {
    const int active_count = __ldg(d_active_count);
    if (active_count <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    for (int k = tid; k < active_count; k += 256) {
        const int32_t idx = __ldg(d_active_idx + k);
        acc = fmaf(__ldg(d_active_vals + k), __ldg(lora_a + idx), acc);
    }

    acc = warp_sum_f32(acc);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) s_red[0] = t * scale;
    }
    __syncthreads();

    const float s = s_red[0];
    if (s == 0.0f) return;

    if ((N & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(Y_inout) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(lora_b) & 15u) == 0u) {
        float4* y4 = reinterpret_cast<float4*>(Y_inout);
        const float4* b4 = reinterpret_cast<const float4*>(lora_b);
        const int N4 = N >> 2;
        for (int i = tid; i < N4; i += 256) {
            float4 vy = y4[i];
            const float4 vb = __ldg(b4 + i);
            vy.x = fmaf(s, vb.x, vy.x);
            vy.y = fmaf(s, vb.y, vy.y);
            vy.z = fmaf(s, vb.z, vy.z);
            vy.w = fmaf(s, vb.w, vy.w);
            y4[i] = vy;
        }
    } else {
        for (int i = tid; i < N; i += 256) {
            Y_inout[i] = fmaf(s, __ldg(lora_b + i), Y_inout[i]);
        }
    }
}

__global__ void __launch_bounds__(256) kernel_lora_stage1_xa(
    const float* __restrict__ X,
    const float* __restrict__ lora_a,
    float* __restrict__ tmp_mr,
    float scale,
    int M,
    int K,
    int R) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    if (r >= R || m >= M) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* xr = X      + static_cast<size_t>(m) * static_cast<size_t>(K);
    const float* ar = lora_a + static_cast<size_t>(r) * static_cast<size_t>(K);

    float acc = 0.0f;
    if ((K & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(xr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(ar) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(ar);
        const int K4 = K >> 2;
        for (int i = tid; i < K4; i += 256) {
            const float4 vx = __ldg(x4 + i);
            const float4 va = __ldg(a4 + i);
            acc = fmaf(vx.x, va.x, fmaf(vx.y, va.y, fmaf(vx.z, va.z, fmaf(vx.w, va.w, acc))));
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            acc = fmaf(__ldg(xr + i), __ldg(ar + i), acc);
        }
    }

    acc = warp_sum_f32(acc);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) {
            tmp_mr[static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(r)] = t * scale;
        }
    }
}

__global__ void __launch_bounds__(256) kernel_lora_stage2_add_b(
    const float* __restrict__ tmp_mr,
    const float* __restrict__ lora_b,
    float* __restrict__ Y_inout,
    int M,
    int N,
    int R) {
    const int m = blockIdx.y;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (m >= M) return;

    __shared__ float s_tmp[1024];
    const bool use_smem = (R <= 1024);
    const float* t_row = tmp_mr + static_cast<size_t>(m) * static_cast<size_t>(R);
    if (use_smem) {
        for (int r = threadIdx.x; r < R; r += 256) {
            s_tmp[r] = __ldg(t_row + r);
        }
        __syncthreads();
    }
    if (n >= N) return;

    const float* br = lora_b + static_cast<size_t>(n) * static_cast<size_t>(R);
    const float* tp = use_smem ? s_tmp : t_row;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(tp[r], __ldg(br + r), acc);
    }
    Y_inout[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] += acc;
}

// ============================================================================
// 5. Unified Bank-Conflict-Free sm_89 INT8 Tensor Core Primitives (M = 2..32+)
//    - XTileSoA: SoA layout [ks][j][lane] -> LITERAL 0 bank conflicts + LDS.64 xd broadcast!
//    - Strictly aligned LDG.64 / STS.128 loads & stores!
//    - Supports Q2_LM64, Q2_LM128, TQ1_256, VQ8_256, VQ8_128, AND Q3_G64!
// ============================================================================
template <int BN_TILES>
struct alignas(16) XTileSoA {
    uint32_t q_lo[8][BN_TILES][32]; // [ks][j][lane = g*4 + t]
    uint32_t q_hi[8][BN_TILES][32]; // [ks][j][lane = g*4 + t]
    float    d[8][BN_TILES * 8];    // [ks][tok], 32B-aligned per ks for float2 broadcast
};

template <bool ENABLED, int BN_TILES>
struct XsSmem {
    float v[8][BN_TILES * 8];
};

template <int BN_TILES>
struct XsSmem<false, BN_TILES> {
    float v[1][1];
};

template <int BN_TILES, bool LOAD_XS = false>
__device__ __forceinline__ void load_xtile_k256_to_smem(
    const BlockQ8_1* __restrict__ X_q8,
    XTileSoA<BN_TILES>& s_x,
    float (*s_xs)[BN_TILES * 8],
    int k_start_q8,
    int n_blks,
    int M_cur,
    int n_q8) {
    constexpr int M_PAD = BN_TILES * 8;
    const int total = M_PAD * 8;
    for (int b = threadIdx.x; b < total; b += blockDim.x) {
        const int tok = b >> 3;
        const int ks  = b & 7;
        const int j   = tok >> 3;
        const int g   = tok & 7;
        uint4* dst_lo = reinterpret_cast<uint4*>(&s_x.q_lo[ks][j][g * 4]);
        uint4* dst_hi = reinterpret_cast<uint4*>(&s_x.q_hi[ks][j][g * 4]);
        if (tok < M_cur && ks < n_blks) {
            const BlockQ8_1& src = X_q8[static_cast<size_t>(tok) * static_cast<size_t>(n_q8) +
                                        static_cast<size_t>(k_start_q8 + ks)];
            if constexpr (LOAD_XS) {
                const float2 ds = __ldg(reinterpret_cast<const float2*>(&src.d));
                s_x.d[ks][tok] = ds.x;
                s_xs[ks][tok]  = ds.y;
            } else {
                s_x.d[ks][tok] = __ldg(&src.d);
            }
            const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
            const uint2 a  = __ldg(sq2 + 0);
            const uint2 b2 = __ldg(sq2 + 1);
            const uint2 c  = __ldg(sq2 + 2);
            const uint2 d2 = __ldg(sq2 + 3);
            *dst_lo = make_uint4(a.x, a.y, b2.x, b2.y);
            *dst_hi = make_uint4(c.x, c.y, d2.x, d2.y);
        } else {
            s_x.d[ks][tok] = 0.0f;
            if constexpr (LOAD_XS) {
                s_xs[ks][tok] = 0.0f;
            }
            *dst_lo = make_uint4(0u, 0u, 0u, 0u);
            *dst_hi = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// IEEE-754 zero-I2F integer-to-float bias for sm_89 INT8 Tensor Core mma.sync.m16n8k32:
// Max |dot(int8[32], int8[32])| <= 32 * 128 * 128 = 524,288 << 2^22 (4,194,304).
// Passing 0x4B400000 (12582912.0f = 1.5 * 2^23) as MMA C-accumulator yields the EXACT
// IEEE-754 float (12582912.0f + dot) for FREE; __fsub_rn recovers exact float(dot) on the
// 128-wide FP32 pipe with ZERO XU/MIO I2F instructions!
constexpr int   kMmaI2fBiasInt = 0x4B400000;
constexpr float kMmaI2fBiasF32 = 12582912.0f;

template <int BN_TILES>
__device__ __forceinline__ void warp_mma_step_smem_x(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float sc_lo, float sc_hi,
    const XTileSoA<BN_TILES>& s_x,
    int ks, int lane, int t,
    float acc[BN_TILES][4]) {
    const float2* xd2 = reinterpret_cast<const float2*>(s_x.d[ks]);
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const uint32_t b0 = s_x.q_lo[ks][j][lane];
        const uint32_t b1 = s_x.q_hi[ks][j][lane];
        if constexpr (BN_TILES == 2 || BN_TILES == 3) {
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const float2 xd = xd2[j * 4 + t];
            acc[j][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), acc[j][0]);
            acc[j][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), acc[j][1]);
            acc[j][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), acc[j][2]);
            acc[j][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), acc[j][3]);
        } else {
            int c0, c1, c2, c3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const float2 xd = xd2[j * 4 + t];
            acc[j][0] = fmaf(sc_lo * xd.x, __int2float_rn(c0), acc[j][0]);
            acc[j][1] = fmaf(sc_lo * xd.y, __int2float_rn(c1), acc[j][1]);
            acc[j][2] = fmaf(sc_hi * xd.x, __int2float_rn(c2), acc[j][2]);
            acc[j][3] = fmaf(sc_hi * xd.y, __int2float_rn(c3), acc[j][3]);
        }
    }
}

template <int BN_TILES>
__device__ __forceinline__ void warp_mma_step_smem_x_unscaled(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    const XTileSoA<BN_TILES>& s_x,
    int ks, int lane, int t,
    float grp[BN_TILES][4]) {
    const float2* xd2 = reinterpret_cast<const float2*>(s_x.d[ks]);
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const uint32_t b0 = s_x.q_lo[ks][j][lane];
        const uint32_t b1 = s_x.q_hi[ks][j][lane];
        int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        const float2 xd = xd2[j * 4 + t];
        grp[j][0] = fmaf(xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), grp[j][0]);
        grp[j][1] = fmaf(xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), grp[j][1]);
        grp[j][2] = fmaf(xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), grp[j][2]);
        grp[j][3] = fmaf(xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), grp[j][3]);
    }
}

template <int BN_TILES>
__device__ __forceinline__ void warp_mma_step_smem_x_q3(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float2 sz_lo, float2 sz_hi,
    const XTileSoA<BN_TILES>& s_x,
    const float s_xs_ks[BN_TILES * 8],
    int ks, int lane, int t,
    float acc[BN_TILES][4]) {
    const float2* xd2 = reinterpret_cast<const float2*>(s_x.d[ks]);
    const float2* xs2 = reinterpret_cast<const float2*>(s_xs_ks);
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const uint32_t b0 = s_x.q_lo[ks][j][lane];
        const uint32_t b1 = s_x.q_hi[ks][j][lane];
        const float2 xd = xd2[j * 4 + t];
        const float2 xs = xs2[j * 4 + t];
        if constexpr (BN_TILES >= 2) {
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            acc[j][0] = fmaf(sz_lo.x * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.x, acc[j][0]));
            acc[j][1] = fmaf(sz_lo.x * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.y, acc[j][1]));
            acc[j][2] = fmaf(sz_hi.x * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.x, acc[j][2]));
            acc[j][3] = fmaf(sz_hi.x * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.y, acc[j][3]));
        } else {
            int c0, c1, c2, c3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            acc[j][0] = fmaf(sz_lo.x * xd.x, __int2float_rn(c0), fmaf(sz_lo.y, xs.x, acc[j][0]));
            acc[j][1] = fmaf(sz_lo.x * xd.y, __int2float_rn(c1), fmaf(sz_lo.y, xs.y, acc[j][1]));
            acc[j][2] = fmaf(sz_hi.x * xd.x, __int2float_rn(c2), fmaf(sz_hi.y, xs.x, acc[j][2]));
            acc[j][3] = fmaf(sz_hi.x * xd.y, __int2float_rn(c3), fmaf(sz_hi.y, xs.y, acc[j][3]));
        }
    }
}

// Unified 16-row x 256-K-element INT8 Tensor Core warp kernel reading bank-conflict-free XTileSoA!
// Supports Q2_LM64, Q2_LM128, TQ1_256, VQ8_256, VQ8_128, and Q3_G64!
template <MuseFmt FMT, int BN_TILES>
__device__ __forceinline__ void warp_mma_k256_smem(
    const MuseMatrixPtrs& mat,
    int row_base,
    int sb,
    int N,
    int K,
    const XTileSoA<BN_TILES>& s_x,
    const float (*s_xs)[BN_TILES * 8],
    int g,
    int t,
    uint32_t lane_shift,
    const uint32_t* __restrict__ s_lut0,   // s_lo4 (TQ1) or reinterpret_cast<uint32_t*>(s_cb) (VQ8)
    const uint8_t*  __restrict__ s_t4,     // s_t4 (TQ1 only)
    float acc[BN_TILES][4]) {
    const int lane = (g << 2) | t;
    const int r_lo = row_base + g;
    const int r_hi = row_base + g + 8;
    const bool valid_lo = (r_lo < N);
    const bool valid_hi = (r_hi < N);

    if constexpr (FMT == MuseFmt::Q2_LM64 || FMT == MuseFmt::Q2_LM128) {
        constexpr bool IS_LM128 = (FMT == MuseFmt::Q2_LM128);
        const int n_grp64 = K >> 6;
        const int n_sc    = IS_LM128 ? (K >> 7) : n_grp64;
        const int g_base  = sb * 4;
        const int g_ld    = g_base + t;
        const bool g_ok   = (g_ld < n_grp64);
        const int sc_ld   = IS_LM128 ? (g_ld >> 1) : g_ld;

        const uint4*  W_qs = static_cast<const uint4*>(mat.p0);
        const __half* W_sc = static_cast<const __half*>(mat.p1);

        uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
        float sc_lo_in = 0.0f;
        float sc_hi_in = 0.0f;
        if (g_ok) {
            if (valid_lo) {
                q_lo_in  = ld_global_cs_u4(W_qs + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + g_ld);
                sc_lo_in = ld_half_cs_f32(W_sc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sc) + sc_ld);
            }
            if (valid_hi) {
                q_hi_in  = ld_global_cs_u4(W_qs + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + g_ld);
                sc_hi_in = ld_half_cs_f32(W_sc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sc) + sc_ld);
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (g_base + s >= n_grp64) break;
            const int src_lane = g * 4 + s;
            const float sc_lo = __shfl_sync(0xFFFFFFFFu, sc_lo_in, src_lane);
            const float sc_hi = __shfl_sync(0xFFFFFFFFu, sc_hi_in, src_lane);

            {
                const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                warp_mma_step_smem_x<BN_TILES>(
                    unpack_q2_word_dyn(qlo_x, lane_shift), unpack_q2_word_dyn(qhi_x, lane_shift),
                    unpack_q2_word_dyn(qlo_y, lane_shift), unpack_q2_word_dyn(qhi_y, lane_shift),
                    sc_lo, sc_hi, s_x, s * 2 + 0, lane, t, acc);
            }
            {
                const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                warp_mma_step_smem_x<BN_TILES>(
                    unpack_q2_word_dyn(qlo_z, lane_shift), unpack_q2_word_dyn(qhi_z, lane_shift),
                    unpack_q2_word_dyn(qlo_w, lane_shift), unpack_q2_word_dyn(qhi_w, lane_shift),
                    sc_lo, sc_hi, s_x, s * 2 + 1, lane, t, acc);
            }
        }
    } else if constexpr (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128) {
        const int n_grp64 = K >> 6;
        const int g_base  = sb * 4;
        const int g_ld    = g_base + t;
        const bool g_ok   = (g_ld < n_grp64);

        const uint4*   W_codes = static_cast<const uint4*>(mat.p1);
        const uint8_t* W_qsc   = static_cast<const uint8_t*>(mat.p2);

        const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
        const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
        const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

        uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
        if (g_ok) {
            if (valid_lo) q_lo_in = ld_global_cs_u4(W_codes + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + g_ld);
            if (valid_hi) q_hi_in = ld_global_cs_u4(W_codes + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + g_ld);
        }

        if constexpr (FMT == MuseFmt::VQ8_256) {
            // Scale is CONSTANT across all 4 s-steps (256 K-elements): 0 scale shuffles, 8x fewer FMULs!
            const int n_qsc = K >> 8;
            const float sc_lo = (valid_lo && sb < n_qsc)
                ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
            const float sc_hi = (valid_hi && sb < n_qsc)
                ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;

            if constexpr (BN_TILES <= 2) {
                float grp[BN_TILES][4];
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    grp[j][0] = 0.0f; grp[j][1] = 0.0f; grp[j][2] = 0.0f; grp[j][3] = 0.0f;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (g_base + s >= n_grp64) break;
                    const int src_lane = g * 4 + s;
                    {
                        const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                        const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                        const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                        const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                        warp_mma_step_smem_x_unscaled<BN_TILES>(
                            unpack_vq8_mma_frag(qlo_x, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_x, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qlo_y, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_y, pair_shift, s4_shift, cb_hi, s_lut0),
                            s_x, s * 2 + 0, lane, t, grp);
                    }
                    {
                        const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                        const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                        const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                        const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                        warp_mma_step_smem_x_unscaled<BN_TILES>(
                            unpack_vq8_mma_frag(qlo_z, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_z, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qlo_w, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_w, pair_shift, s4_shift, cb_hi, s_lut0),
                            s_x, s * 2 + 1, lane, t, grp);
                    }
                }
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    acc[j][0] = fmaf(sc_lo, grp[j][0], acc[j][0]);
                    acc[j][1] = fmaf(sc_lo, grp[j][1], acc[j][1]);
                    acc[j][2] = fmaf(sc_hi, grp[j][2], acc[j][2]);
                    acc[j][3] = fmaf(sc_hi, grp[j][3], acc[j][3]);
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (g_base + s >= n_grp64) break;
                    const int src_lane = g * 4 + s;
                    {
                        const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                        const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                        const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                        const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                        warp_mma_step_smem_x<BN_TILES>(
                            unpack_vq8_mma_frag(qlo_x, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_x, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qlo_y, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_y, pair_shift, s4_shift, cb_hi, s_lut0),
                            sc_lo, sc_hi, s_x, s * 2 + 0, lane, t, acc);
                    }
                    {
                        const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                        const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                        const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                        const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                        warp_mma_step_smem_x<BN_TILES>(
                            unpack_vq8_mma_frag(qlo_z, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_z, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qlo_w, pair_shift, s4_shift, cb_hi, s_lut0),
                            unpack_vq8_mma_frag(qhi_w, pair_shift, s4_shift, cb_hi, s_lut0),
                            sc_lo, sc_hi, s_x, s * 2 + 1, lane, t, acc);
                    }
                }
            }
        } else {
            // VQ8_128: two scales per sb (s=0,1 share sc0; s=2,3 share sc1), zero scale shuffles!
            const int n_qsc = K >> 7;
            const int sc0_i = sb * 2;
            const int sc1_i = sc0_i + 1;
            const float sc_lo0 = (valid_lo && sc0_i < n_qsc)
                ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sc0_i)) : 0.0f;
            const float sc_hi0 = (valid_hi && sc0_i < n_qsc)
                ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sc0_i)) : 0.0f;
            const float sc_lo1 = (valid_lo && sc1_i < n_qsc)
                ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sc1_i)) : 0.0f;
            const float sc_hi1 = (valid_hi && sc1_i < n_qsc)
                ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sc1_i)) : 0.0f;

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (g_base + s >= n_grp64) break;
                const int src_lane = g * 4 + s;
                const float sc_lo = (s < 2) ? sc_lo0 : sc_lo1;
                const float sc_hi = (s < 2) ? sc_hi0 : sc_hi1;
                {
                    const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                    const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                    const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                    const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                    warp_mma_step_smem_x<BN_TILES>(
                        unpack_vq8_mma_frag(qlo_x, pair_shift, s4_shift, cb_hi, s_lut0),
                        unpack_vq8_mma_frag(qhi_x, pair_shift, s4_shift, cb_hi, s_lut0),
                        unpack_vq8_mma_frag(qlo_y, pair_shift, s4_shift, cb_hi, s_lut0),
                        unpack_vq8_mma_frag(qhi_y, pair_shift, s4_shift, cb_hi, s_lut0),
                        sc_lo, sc_hi, s_x, s * 2 + 0, lane, t, acc);
                }
                {
                    const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                    const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                    const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                    const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                    warp_mma_step_smem_x<BN_TILES>(
                        unpack_vq8_mma_frag(qlo_z, pair_shift, s4_shift, cb_hi, s_lut0),
                        unpack_vq8_mma_frag(qhi_z, pair_shift, s4_shift, cb_hi, s_lut0),
                        unpack_vq8_mma_frag(qlo_w, pair_shift, s4_shift, cb_hi, s_lut0),
                        unpack_vq8_mma_frag(qhi_w, pair_shift, s4_shift, cb_hi, s_lut0),
                        sc_lo, sc_hi, s_x, s * 2 + 1, lane, t, acc);
                }
            }
        }
    } else if constexpr (FMT == MuseFmt::Q3_G64) {
        const int n_grp64 = K >> 6;
        const int g_base  = sb * 4;
        const int g_ld    = g_base + t;
        const bool g_ok   = (g_ld < n_grp64);

        const uint4*    W_lo2 = static_cast<const uint4*>(mat.p0);
        const uint2*    W_hi1 = static_cast<const uint2*>(mat.p1);
        const uint32_t* W_sz  = static_cast<const uint32_t*>(mat.p2);

        uint4 lo_l_in = make_uint4(0u, 0u, 0u, 0u), lo_h_in = make_uint4(0u, 0u, 0u, 0u);
        uint2 hi_l_in = make_uint2(0u, 0u),         hi_h_in = make_uint2(0u, 0u);
        uint32_t sz_l_in = 0u, sz_h_in = 0u;
        if (g_ok) {
            if (valid_lo) {
                const size_t off = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + g_ld;
                lo_l_in = ld_global_cs_u4(W_lo2 + off);
                hi_l_in = ld_global_cs_u2(W_hi1 + off);
                sz_l_in = ld_global_cs_u32(W_sz + off);
            }
            if (valid_hi) {
                const size_t off = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + g_ld;
                lo_h_in = ld_global_cs_u4(W_lo2 + off);
                hi_h_in = ld_global_cs_u2(W_hi1 + off);
                sz_h_in = ld_global_cs_u32(W_sz + off);
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (g_base + s >= n_grp64) break;
            const int src_lane = g * 4 + s;
            const float2 sz_lo = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, sz_l_in, src_lane));
            const float2 sz_hi = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, sz_h_in, src_lane));

            {
                const uint32_t l_x = __shfl_sync(0xFFFFFFFFu, lo_l_in.x, src_lane);
                const uint32_t l_y = __shfl_sync(0xFFFFFFFFu, lo_l_in.y, src_lane);
                const uint32_t h_x = __shfl_sync(0xFFFFFFFFu, hi_l_in.x, src_lane);
                const uint32_t L_x = __shfl_sync(0xFFFFFFFFu, lo_h_in.x, src_lane);
                const uint32_t L_y = __shfl_sync(0xFFFFFFFFu, lo_h_in.y, src_lane);
                const uint32_t H_x = __shfl_sync(0xFFFFFFFFu, hi_h_in.x, src_lane);
                warp_mma_step_smem_x_q3<BN_TILES>(
                    unpack_q3_mma_lo(l_x, h_x, t), unpack_q3_mma_lo(L_x, H_x, t),
                    unpack_q3_mma_hi(l_y, h_x, t), unpack_q3_mma_hi(L_y, H_x, t),
                    sz_lo, sz_hi, s_x, s_xs[s * 2 + 0], s * 2 + 0, lane, t, acc);
            }
            {
                const uint32_t l_z = __shfl_sync(0xFFFFFFFFu, lo_l_in.z, src_lane);
                const uint32_t l_w = __shfl_sync(0xFFFFFFFFu, lo_l_in.w, src_lane);
                const uint32_t h_y = __shfl_sync(0xFFFFFFFFu, hi_l_in.y, src_lane);
                const uint32_t L_z = __shfl_sync(0xFFFFFFFFu, lo_h_in.z, src_lane);
                const uint32_t L_w = __shfl_sync(0xFFFFFFFFu, lo_h_in.w, src_lane);
                const uint32_t H_y = __shfl_sync(0xFFFFFFFFu, hi_h_in.y, src_lane);
                warp_mma_step_smem_x_q3<BN_TILES>(
                    unpack_q3_mma_lo(l_z, h_y, t), unpack_q3_mma_lo(L_z, H_y, t),
                    unpack_q3_mma_hi(l_w, h_y, t), unpack_q3_mma_hi(L_w, H_y, t),
                    sz_lo, sz_hi, s_x, s_xs[s * 2 + 1], s * 2 + 1, lane, t, acc);
            }
        }
    } else {
        // SONIC_TQ1_256 Native INT8 Tensor Core Unpack!
        const int n_sb = K >> 8;
        const uint4*    W_qs5_u4 = static_cast<const uint4*>(mat.p0);
        const uint32_t* W_qtail  = static_cast<const uint32_t*>(mat.p1);
        const uint32_t* W_d01    = static_cast<const uint32_t*>(mat.p2);

        const size_t sb_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + static_cast<size_t>(sb);
        const size_t sb_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + static_cast<size_t>(sb);

        uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
        if (t < 3) {
            if (valid_lo) v_lo = ld_global_cs_u4(W_qs5_u4 + sb_lo * 3u + static_cast<size_t>(t));
            if (valid_hi) v_hi = ld_global_cs_u4(W_qs5_u4 + sb_hi * 3u + static_cast<size_t>(t));
        } else {
            if (valid_lo) {
                v_lo.x = ld_global_cs_u32(W_qtail + sb_lo);
                v_lo.y = ld_global_cs_u32(W_d01   + sb_lo);
            }
            if (valid_hi) {
                v_hi.x = ld_global_cs_u32(W_qtail + sb_hi);
                v_hi.y = ld_global_cs_u32(W_d01   + sb_hi);
            }
        }

        const int l0 = g * 4 + 0, l1 = g * 4 + 1, l2 = g * 4 + 2, l3 = g * 4 + 3;
        const uint32_t qt_lo  = __shfl_sync(0xFFFFFFFFu, v_lo.x, l3);
        const uint32_t qt_hi  = __shfl_sync(0xFFFFFFFFu, v_hi.x, l3);
        const float2   d01_lo = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, v_lo.y, l3));
        const float2   d01_hi = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, v_hi.y, l3));
        const uint32_t bshift = static_cast<uint32_t>(t * 8);

        auto run_tq1_half = [&](int h,
                                uint32_t u0_lo, uint32_t u1_lo, uint32_t u2_lo, uint32_t u3_lo, uint32_t u4_lo, uint32_t u5_lo,
                                uint32_t u0_hi, uint32_t u1_hi, uint32_t u2_hi, uint32_t u3_hi, uint32_t u4_hi, uint32_t u5_hi,
                                uint32_t tail_lo, uint32_t tail_hi,
                                float sc_lo, float sc_hi) {
            const int ks_base = h * 4;
            warp_mma_step_smem_x<BN_TILES>(
                s_lut0[(u0_lo >> bshift) & 0xFFu], s_lut0[(u0_hi >> bshift) & 0xFFu],
                s_lut0[(u1_lo >> bshift) & 0xFFu], s_lut0[(u1_hi >> bshift) & 0xFFu], sc_lo, sc_hi, s_x, ks_base + 0, lane, t, acc);
            warp_mma_step_smem_x<BN_TILES>(
                s_lut0[(u2_lo >> bshift) & 0xFFu], s_lut0[(u2_hi >> bshift) & 0xFFu],
                s_lut0[(u3_lo >> bshift) & 0xFFu], s_lut0[(u3_hi >> bshift) & 0xFFu], sc_lo, sc_hi, s_x, ks_base + 1, lane, t, acc);
            warp_mma_step_smem_x<BN_TILES>(
                s_lut0[(u4_lo >> bshift) & 0xFFu], s_lut0[(u4_hi >> bshift) & 0xFFu],
                s_lut0[(u5_lo >> bshift) & 0xFFu], s_lut0[(u5_hi >> bshift) & 0xFFu], sc_lo, sc_hi, s_x, ks_base + 2, lane, t, acc);
            const uint32_t ua_lo = (t == 0) ? u0_lo : ((t == 1) ? u1_lo : ((t == 2) ? u2_lo : u3_lo));
            const uint32_t ua_hi = (t == 0) ? u0_hi : ((t == 1) ? u1_hi : ((t == 2) ? u2_hi : u3_hi));
            const uint32_t a0 = pack_t4_u32(ua_lo, s_t4);
            const uint32_t a1 = pack_t4_u32(ua_hi, s_t4);
            uint32_t a2, a3;
            if (t < 2) {
                a2 = pack_t4_u32((t == 0) ? u4_lo : u5_lo, s_t4);
                a3 = pack_t4_u32((t == 0) ? u4_hi : u5_hi, s_t4);
            } else {
                const uint32_t sh = static_cast<uint32_t>((t - 2) * 2);
                a2 = ptx_prmt_trit((tail_lo >> sh) & 0x3333u);
                a3 = ptx_prmt_trit((tail_hi >> sh) & 0x3333u);
            }
            warp_mma_step_smem_x<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, s_x, ks_base + 3, lane, t, acc);
        };

        run_tq1_half(0,
            __shfl_sync(0xFFFFFFFFu, v_lo.x, l0), __shfl_sync(0xFFFFFFFFu, v_lo.y, l0),
            __shfl_sync(0xFFFFFFFFu, v_lo.z, l0), __shfl_sync(0xFFFFFFFFu, v_lo.w, l0),
            __shfl_sync(0xFFFFFFFFu, v_lo.x, l1), __shfl_sync(0xFFFFFFFFu, v_lo.y, l1),
            __shfl_sync(0xFFFFFFFFu, v_hi.x, l0), __shfl_sync(0xFFFFFFFFu, v_hi.y, l0),
            __shfl_sync(0xFFFFFFFFu, v_hi.z, l0), __shfl_sync(0xFFFFFFFFu, v_hi.w, l0),
            __shfl_sync(0xFFFFFFFFu, v_hi.x, l1), __shfl_sync(0xFFFFFFFFu, v_hi.y, l1),
            qt_lo & 0xFFFFu, qt_hi & 0xFFFFu, d01_lo.x, d01_hi.x);
        run_tq1_half(1,
            __shfl_sync(0xFFFFFFFFu, v_lo.z, l1), __shfl_sync(0xFFFFFFFFu, v_lo.w, l1),
            __shfl_sync(0xFFFFFFFFu, v_lo.x, l2), __shfl_sync(0xFFFFFFFFu, v_lo.y, l2),
            __shfl_sync(0xFFFFFFFFu, v_lo.z, l2), __shfl_sync(0xFFFFFFFFu, v_lo.w, l2),
            __shfl_sync(0xFFFFFFFFu, v_hi.z, l1), __shfl_sync(0xFFFFFFFFu, v_hi.w, l1),
            __shfl_sync(0xFFFFFFFFu, v_hi.x, l2), __shfl_sync(0xFFFFFFFFu, v_hi.y, l2),
            __shfl_sync(0xFFFFFFFFu, v_hi.z, l2), __shfl_sync(0xFFFFFFFFu, v_hi.w, l2),
            qt_lo >> 16, qt_hi >> 16, d01_lo.y, d01_hi.y);
    }
}

// High-Bandwidth 64-Row Smem-Staged INT8 Tensor Core Matmul (4 warps x 16 rows/warp)
// Supports L2-resident swapped 2D Split-K (grid = dim3(sk, grid64)) and fused logit epilogue!
template <MuseFmt FMT, int BN_TILES, bool FUSED_LOGIT_EPILOGUE = false, bool USE_SPLIT_K = false>
__global__ void __launch_bounds__(128) kernel_matmul_hyper_tc_64row(
    MuseMatrixPtrs mat,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float inv_cap = 1.0f,
    float softcap = 0.0f) {
    constexpr bool IS_Q3  = (FMT == MuseFmt::Q3_G64);
    constexpr bool IS_TQ1 = (FMT == MuseFmt::TQ1_256);
    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);

    __shared__ XTileSoA<BN_TILES> s_x;
    __shared__ XsSmem<IS_Q3, BN_TILES> s_xs;
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        uint2 cb[256];
    } s_lut;

    if constexpr (IS_TQ1) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
        __syncthreads();
    } else if constexpr (IS_VQ8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat.p0), s_lut.cb);
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint32_t lane_shift = static_cast<uint32_t>(((t & 2) << 3) | ((t & 1) << 1));

    const int row_tile = USE_SPLIT_K ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int row_base = row_tile * 64 + wid * 16;
    const int n_q8     = K >> 5;
    const int n_sb256  = (K + 255) >> 8;

    int sb_begin = 0;
    int sb_end   = n_sb256;
    if constexpr (USE_SPLIT_K) {
        const int sk   = static_cast<int>(gridDim.x);
        const int part = static_cast<int>(blockIdx.x);
        sb_begin = (part * n_sb256) / sk;
        sb_end   = ((part + 1) * n_sb256) / sk;
        if (sb_begin >= sb_end) return;
    }

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    const uint32_t* lut0 = IS_VQ8 ? reinterpret_cast<const uint32_t*>(s_lut.cb) : s_lut.tq1.lo4;
    const uint8_t*  lut1 = s_lut.tq1.t4;
    float (*xs_ptr)[BN_TILES * 8] = nullptr;
    if constexpr (IS_Q3) {
        xs_ptr = s_xs.v;
    }

    for (int sb = sb_begin; sb < sb_end; ++sb) {
        const int k_start_q8 = sb * 8;
        const int n_blks = min(8, n_q8 - k_start_q8);
        load_xtile_k256_to_smem<BN_TILES, IS_Q3>(X_q8, s_x, xs_ptr, k_start_q8, n_blks, M_cur, n_q8);
        __syncthreads();

        if (row_base < N) {
            warp_mma_k256_smem<FMT, BN_TILES>(
                mat, row_base, sb, N, K, s_x, xs_ptr, g, t, lane_shift, lut0, lut1, acc);
        }
        __syncthreads();
    }

    if (row_base >= N) return;
    const int r_lo = row_base + g;
    const int r_hi = row_base + g + 8;

    float rsc_lo = 1.0f, rsc_hi = 1.0f;
    if constexpr (IS_VQ8) {
        const float* row_sc = static_cast<const float*>(mat.p3);
        if (r_lo < N) rsc_lo = __ldg(row_sc + r_lo);
        if (r_hi < N) rsc_hi = __ldg(row_sc + r_hi);
    }

    float* y_base = USE_SPLIT_K
        ? (Y + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(M_cur) * static_cast<size_t>(N))
        : Y;
    auto store_out = [&](int tok, int r, float v) {
        float* dst = y_base + static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(r);
        if constexpr (FUSED_LOGIT_EPILOGUE && !USE_SPLIT_K) {
            *dst = apply_logit_epilogue(v, inv_cap, softcap);
        } else {
            *dst = v;
        }
    };

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (r_lo < N) {
            if (tok0 < M_cur) store_out(tok0, r_lo, acc[j][0] * rsc_lo);
            if (tok1 < M_cur) store_out(tok1, r_lo, acc[j][1] * rsc_lo);
        }
        if (r_hi < N) {
            if (tok0 < M_cur) store_out(tok0, r_hi, acc[j][2] * rsc_hi);
            if (tok1 < M_cur) store_out(tok1, r_hi, acc[j][3] * rsc_hi);
        }
    }
}

// ============================================================================
// Wave-6 Ultra-Compact 8-Warp (128-Row) Skewed-Codebook Double-Buffered VQ8 TC Primitives:
// - XTileSoA2: uint2 q[8][BN][32] (1 LDS.64 for {b0,b1}) + permuted float4 d[8][4] (1 LDS.128 @ BN=2)
//   cuts s_x LDS traffic by 50% (92 -> 65 LDS/sb) and uses 256-thread 2x-MLP coalesced loading!
// - Skewed codebook s_cb[512] (cb_hi at 256 + (i ^ 16)): 0 t=0/t=1 bank conflicts on real random
//   VQ8 weights AND single-LOP3 index (((pair >> psh) & 0xFF) ^ cb_xor) eliminating 32 IMAD.SHL/sb!
// - Dual-MMA asm with zero C-bias registers (I2FP): 0 spills / 0 stack at <=64 regs (4 CTAs/SM = 32 warps/SM)
//   and s_x[2] double-buffering (1 __syncthreads() per sb instead of 2)!
// ============================================================================
template <int BN_TILES>
struct alignas(16) XTileSoA2 {
    uint2 q[8][BN_TILES][32];
    float d[8][BN_TILES * 8];
};

template <int BN_TILES>
__device__ __forceinline__ void load_x_soa2_256(
    const BlockQ8_1* __restrict__ X_q8,
    XTileSoA2<BN_TILES>& sx,
    int sb,
    int M_cur,
    int n_q8) {
    constexpr int kTotalHalf = BN_TILES * 128;
    auto load_one = [&](int idx) {
        const int b   = idx >> 1;
        const int sub = idx & 1; // 0 -> {qs[0..7], qs[16..23]}, 1 -> {qs[8..15], qs[24..31]}
        const int tok = b >> 3;
        const int ks  = b & 7;
        const int j   = tok >> 3;
        const int gg  = tok & 7;
        uint4* dst = reinterpret_cast<uint4*>(&sx.q[ks][j][gg * 4]) + sub;
        if (tok < M_cur && sb * 8 + ks < n_q8) {
            const BlockQ8_1& src = X_q8[static_cast<size_t>(tok) * static_cast<size_t>(n_q8) +
                                        static_cast<size_t>(sb * 8 + ks)];
            if (sub == 0) {
                const int d_idx = (BN_TILES == 2) ? (((gg & 6) << 1) | (j << 1) | (gg & 1)) : tok;
                sx.d[ks][d_idx] = __ldg(&src.d);
            }
            const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
            const uint2 lo = __ldg(sq2 + sub);
            const uint2 hi = __ldg(sq2 + 2 + sub);
            *dst = make_uint4(lo.x, hi.x, lo.y, hi.y);
        } else {
            if (sub == 0) {
                const int d_idx = (BN_TILES == 2) ? (((gg & 6) << 1) | (j << 1) | (gg & 1)) : tok;
                sx.d[ks][d_idx] = 0.0f;
            }
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    if constexpr (BN_TILES <= 2) {
        if (threadIdx.x < kTotalHalf) {
            load_one(threadIdx.x);
        }
    } else {
        #pragma unroll
        for (int idx = threadIdx.x; idx < kTotalHalf; idx += 256) {
            load_one(idx);
        }
    }
}

__device__ __forceinline__ uint32_t unpack_vq8_mma_frag_skew(
    uint32_t pair,
    uint32_t pair_shift,
    uint32_t s4_shift,
    uint32_t cb_xor,
    const uint32_t* __restrict__ s_cb_skew) {
    const uint32_t idx   = ((pair >> pair_shift) & 0xFFu) ^ cb_xor;
    const uint32_t s4    = (pair >> s4_shift) & 0xFu;
    const uint32_t mag   = s_cb_skew[idx];
    const uint32_t xmask = vq8_sign_mask4(s4);
    return ptx_vq8_apply_signs(mag, xmask);
}

template <int BN_TILES>
__device__ __forceinline__ void warp_mma_step_soa2_i2f(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    const XTileSoA2<BN_TILES>& sx,
    int ks, int lane, int t,
    float grp[BN_TILES][4]) {
    // Wave-11 Zero-I2F In-Place Sequential-MMA (0x4B400000 / 12582912.0f):
    // In-place "+r"(c0..c3) initializes C-accumulator in the SAME 4-reg vector as output (ZERO extra
    // bias regs!), and sequential j-MMA + sequential float2 xd loads cut peak live regs by 12,
    // eliminating all 32..96 quarter-rate I2F ops/sb at occ=4 (<= 64 regs, 0 spills)!
    if constexpr (BN_TILES == 3) {
        const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const uint2 b_j = sx.q[ks][j][lane];
            const float2 xd = xd2[j * 4 + t];
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_j.x), "r"(b_j.y));
            grp[j][0] = fmaf(xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), grp[j][0]);
            grp[j][1] = fmaf(xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), grp[j][1]);
            grp[j][2] = fmaf(xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), grp[j][2]);
            grp[j][3] = fmaf(xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), grp[j][3]);
        }
    } else if constexpr (BN_TILES == 2) {
        const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
        {
            const uint2 b_0 = sx.q[ks][0][lane];
            const float2 xd = xd2[t * 2 + 0];
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0.x), "r"(b_0.y));
            grp[0][0] = fmaf(xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), grp[0][0]);
            grp[0][1] = fmaf(xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), grp[0][1]);
            grp[0][2] = fmaf(xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), grp[0][2]);
            grp[0][3] = fmaf(xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), grp[0][3]);
        }
        {
            const uint2 b_1 = sx.q[ks][1][lane];
            const float2 xd = xd2[t * 2 + 1];
            int d0 = kMmaI2fBiasInt, d1 = kMmaI2fBiasInt, d2 = kMmaI2fBiasInt, d3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_1.x), "r"(b_1.y));
            grp[1][0] = fmaf(xd.x, __fsub_rn(__int_as_float(d0), kMmaI2fBiasF32), grp[1][0]);
            grp[1][1] = fmaf(xd.y, __fsub_rn(__int_as_float(d1), kMmaI2fBiasF32), grp[1][1]);
            grp[1][2] = fmaf(xd.x, __fsub_rn(__int_as_float(d2), kMmaI2fBiasF32), grp[1][2]);
            grp[1][3] = fmaf(xd.y, __fsub_rn(__int_as_float(d3), kMmaI2fBiasF32), grp[1][3]);
        }
    } else {
        const uint2 b_0 = sx.q[ks][0][lane];
        const float2 xd = reinterpret_cast<const float2*>(sx.d[ks])[t];
        int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0.x), "r"(b_0.y));
        grp[0][0] = fmaf(xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), grp[0][0]);
        grp[0][1] = fmaf(xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), grp[0][1]);
        grp[0][2] = fmaf(xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), grp[0][2]);
        grp[0][3] = fmaf(xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), grp[0][3]);
    }
}

// Zero-I2F In-Place Sequential-MMA accumulating directly with (sc_lo, sc_hi) into acc (no grp[BN][4] buffer!).
// Saves 8 regs @ BN=2 and 12 regs @ BN=3 so VQ8_128 and indexed VQ8 hit occ=4 (<=64 regs) with ZERO spills!
template <int BN_TILES>
__device__ __forceinline__ void warp_mma_step_soa2_scaled(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float sc_lo, float sc_hi,
    const XTileSoA2<BN_TILES>& sx,
    int ks, int lane, int t,
    float acc[BN_TILES][4]) {
    if constexpr (BN_TILES == 3) {
        const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const uint2 b_j = sx.q[ks][j][lane];
            const float2 xd = xd2[j * 4 + t];
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_j.x), "r"(b_j.y));
            acc[j][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), acc[j][0]);
            acc[j][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), acc[j][1]);
            acc[j][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), acc[j][2]);
            acc[j][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), acc[j][3]);
        }
    } else if constexpr (BN_TILES == 2) {
        const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
        {
            const uint2 b_0 = sx.q[ks][0][lane];
            const float2 xd = xd2[t * 2 + 0];
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0.x), "r"(b_0.y));
            acc[0][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), acc[0][0]);
            acc[0][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), acc[0][1]);
            acc[0][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), acc[0][2]);
            acc[0][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), acc[0][3]);
        }
        {
            const uint2 b_1 = sx.q[ks][1][lane];
            const float2 xd = xd2[t * 2 + 1];
            int d0 = kMmaI2fBiasInt, d1 = kMmaI2fBiasInt, d2 = kMmaI2fBiasInt, d3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_1.x), "r"(b_1.y));
            acc[1][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(d0), kMmaI2fBiasF32), acc[1][0]);
            acc[1][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(d1), kMmaI2fBiasF32), acc[1][1]);
            acc[1][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(d2), kMmaI2fBiasF32), acc[1][2]);
            acc[1][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(d3), kMmaI2fBiasF32), acc[1][3]);
        }
    } else {
        const uint2 b_0 = sx.q[ks][0][lane];
        const float2 xd = reinterpret_cast<const float2*>(sx.d[ks])[t];
        int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0.x), "r"(b_0.y));
        acc[0][0] = fmaf(sc_lo * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), acc[0][0]);
        acc[0][1] = fmaf(sc_lo * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), acc[0][1]);
        acc[0][2] = fmaf(sc_hi * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), acc[0][2]);
        acc[0][3] = fmaf(sc_hi * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), acc[0][3]);
    }
}

template <MuseFmt FMT, int BN_TILES, bool USE_SPLIT_K, bool FUSED_LOGIT_EPILOGUE = false>
__global__ void __launch_bounds__(256, (BN_TILES == 3) ? 3 : 4) kernel_matmul_vq8_8w_tc(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float inv_cap = 1.0f,
    float softcap = 0.0f) {
    static_assert(FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128, "VQ8 only");
    static_assert(BN_TILES == 1 || BN_TILES == 2 || BN_TILES == 3, "BN_TILES must be 1, 2, or 3");

    __shared__ uint32_t s_cb[512];
    __shared__ XTileSoA2<BN_TILES> s_x[2];

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_qsc   = (FMT == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
    const int n_sb    = (K + 255) >> 8;

    int sb0 = 0;
    int sb1 = n_sb;
    int tile_y = static_cast<int>(blockIdx.x);
    if constexpr (USE_SPLIT_K) {
        const int sk   = static_cast<int>(gridDim.x);
        const int part = static_cast<int>(blockIdx.x);
        sb0    = (part * n_sb) / sk;
        sb1    = ((part + 1) * n_sb) / sk;
        tile_y = static_cast<int>(blockIdx.y);
        if (sb0 >= sb1) return;
    }

    // Fused prologue: load skewed codebook AND first X tile before a SINGLE __syncthreads()!
    {
        const int i = threadIdx.x;
        s_cb[i]              = ld_global_nc_u32(W_cb + i);
        s_cb[256 + (i ^ 16)] = ld_global_nc_u32(W_cb + 256 + i);
    }
    load_x_soa2_256<BN_TILES>(X_q8, s_x[0], sb0, M_cur, n_q8);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor     = cb_hi ? 0x110u : 0u;
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const int row_base = tile_y * 128 + wid * 16;
    const int r_lo     = row_base + g;
    const int r_hi     = row_base + g + 8;
    const bool vlo     = (r_lo < N);
    const bool vhi     = (r_hi < N);

    const uint4* c_lo_bn1 = (BN_TILES == 1 && vlo) ? (W_codes + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : nullptr;
    const uint4* c_hi_bn1 = (BN_TILES == 1 && vhi) ? (W_codes + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : nullptr;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = sb0; sb < sb1; ++sb) {
        // Weight-first software overlap: issue 350-cycle GDDR6 weight loads BEFORE X[sb+1] staging!
        const int g_base = sb * 4;
        const int g_ld   = g_base + t;
        uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
        if (row_base < N && g_ld < n_grp64) {
            if constexpr (BN_TILES == 1) {
                if (vlo) q_lo_in = ld_global_cs_u4(c_lo_bn1 + g_ld);
                if (vhi) q_hi_in = ld_global_cs_u4(c_hi_bn1 + g_ld);
            } else {
                if (vlo) q_lo_in = ld_global_cs_u4(W_codes + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + g_ld);
                if (vhi) q_hi_in = ld_global_cs_u4(W_codes + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + g_ld);
            }
        }

        if (sb + 1 < sb1) {
            load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if (row_base < N) {
            const XTileSoA2<BN_TILES>& sx = s_x[cur];
            if constexpr (FMT == MuseFmt::VQ8_256) {
                const float sc_lo = (vlo && sb < n_qsc)
                    ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                const float sc_hi = (vhi && sb < n_qsc)
                    ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                float grp[BN_TILES][4];
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    grp[j][0] = 0.0f; grp[j][1] = 0.0f; grp[j][2] = 0.0f; grp[j][3] = 0.0f;
                }
                // Branch-free unroll: load_x_soa2_256 zero-pads any tail ks >= n_q8 (sx.q=0, sx.d=0)
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = g * 4 + s;
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 0, lane, t, grp);
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 1, lane, t, grp);
                }
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    acc[j][0] = fmaf(sc_lo, grp[j][0], acc[j][0]);
                    acc[j][1] = fmaf(sc_lo, grp[j][1], acc[j][1]);
                    acc[j][2] = fmaf(sc_hi, grp[j][2], acc[j][2]);
                    acc[j][3] = fmaf(sc_hi, grp[j][3], acc[j][3]);
                }
            } else {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int sc_i = sb * 2 + half;
                    const float sc_lo = (vlo && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    const float sc_hi = (vhi && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    #pragma unroll
                    for (int ds = 0; ds < 2; ++ds) {
                        const int s = half * 2 + ds;
                        const int src_lane = g * 4 + s;
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                    }
                }
            }
        }
        if (sb + 1 < sb1) {
            __syncthreads();
        }
        cur ^= 1;
    }

    if (row_base >= N) return;
    const float rsc_lo = vlo ? __ldg(W_rsc + r_lo) : 0.0f;
    const float rsc_hi = vhi ? __ldg(W_rsc + r_hi) : 0.0f;

    float* y_base = USE_SPLIT_K
        ? (Y + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(M_cur) * static_cast<size_t>(N))
        : Y;
    auto emit_out = [&](int tok, int r, float v) {
        float* dst = y_base + static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(r);
        if constexpr (FUSED_LOGIT_EPILOGUE && !USE_SPLIT_K) {
            *dst = apply_logit_epilogue(v, inv_cap, softcap);
        } else {
            *dst = v;
        }
    };

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (vlo) {
            if (tok0 < M_cur) emit_out(tok0, r_lo, acc[j][0] * rsc_lo);
            if (tok1 < M_cur) emit_out(tok1, r_lo, acc[j][1] * rsc_lo);
        }
        if (vhi) {
            if (tok0 < M_cur) emit_out(tok0, r_hi, acc[j][2] * rsc_hi);
            if (tok1 < M_cur) emit_out(tok1, r_hi, acc[j][3] * rsc_hi);
        }
    }
}

// ============================================================================
// Wave-7 Single-Launch Fused Dual-Matrix VQ8 Primitives (attn_q + attn_gate):
// - M == 1: 8-warp (4w W_a + 4w W_b) sharing one smem X load (~270 GB/s on RTX 4060!)
// - M >= 2: Interleaved In-Warp Dual-Matrix INT8 TC (128r W_a + 128r W_b per CTA),
//   loading each XTileSoA2 fragment {b_0, b_1, xd} ONCE into registers to feed BOTH
//   W_a and W_b MMAs with 2x fewer s_x loads/LDS/barriers and 0 register spills (<=80 regs)!
//   Supports ALL 4 format pairs of (VQ8_256, VQ8_128) cleanly.
// ============================================================================
template <int BN_TILES>
__device__ __forceinline__ void warp_mma_dual_step_soa2_i2f(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3,
    float scA_lo, float scA_hi, float scB_lo, float scB_hi,
    const XTileSoA2<BN_TILES>& sx, int ks, int lane, int t,
    float accA[BN_TILES][4], float accB[BN_TILES][4]) {
    // Wave-11 Zero-I2F In-Place Sequential-MMA for dual-matrix VQ8 (attn_q + attn_gate):
    // In-place "+r"(c0..c3) + sequential float2 xd loads eliminate all I2F ops with 0 extra bias regs!
    if constexpr (BN_TILES == 2) {
        const uint2 b_0 = sx.q[ks][0][lane];
        const uint2 b_1 = sx.q[ks][1][lane];
        const float4 xd = reinterpret_cast<const float4*>(sx.d[ks])[t];
        int c0, c1, c2, c3, d0, d1, d2, d3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%8, %9, %10, %11}, {%12, %13}, {0, 0, 0, 0};\n"
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%4, %5, %6, %7}, {%8, %9, %10, %11}, {%14, %15}, {0, 0, 0, 0};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3),
              "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b_0.x), "r"(b_0.y), "r"(b_1.x), "r"(b_1.y));
        accA[0][0] = fmaf(scA_lo * xd.x, __int2float_rn(c0), accA[0][0]);
        accA[0][1] = fmaf(scA_lo * xd.y, __int2float_rn(c1), accA[0][1]);
        accA[0][2] = fmaf(scA_hi * xd.x, __int2float_rn(c2), accA[0][2]);
        accA[0][3] = fmaf(scA_hi * xd.y, __int2float_rn(c3), accA[0][3]);
        accA[1][0] = fmaf(scA_lo * xd.z, __int2float_rn(d0), accA[1][0]);
        accA[1][1] = fmaf(scA_lo * xd.w, __int2float_rn(d1), accA[1][1]);
        accA[1][2] = fmaf(scA_hi * xd.z, __int2float_rn(d2), accA[1][2]);
        accA[1][3] = fmaf(scA_hi * xd.w, __int2float_rn(d3), accA[1][3]);

        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%8, %9, %10, %11}, {%12, %13}, {0, 0, 0, 0};\n"
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%4, %5, %6, %7}, {%8, %9, %10, %11}, {%14, %15}, {0, 0, 0, 0};\n"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3),
              "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(e0), "r"(e1), "r"(e2), "r"(e3),
              "r"(b_0.x), "r"(b_0.y), "r"(b_1.x), "r"(b_1.y));
        accB[0][0] = fmaf(scB_lo * xd.x, __int2float_rn(c0), accB[0][0]);
        accB[0][1] = fmaf(scB_lo * xd.y, __int2float_rn(c1), accB[0][1]);
        accB[0][2] = fmaf(scB_hi * xd.x, __int2float_rn(c2), accB[0][2]);
        accB[0][3] = fmaf(scB_hi * xd.y, __int2float_rn(c3), accB[0][3]);
        accB[1][0] = fmaf(scB_lo * xd.z, __int2float_rn(d0), accB[1][0]);
        accB[1][1] = fmaf(scB_lo * xd.w, __int2float_rn(d1), accB[1][1]);
        accB[1][2] = fmaf(scB_hi * xd.z, __int2float_rn(d2), accB[1][2]);
        accB[1][3] = fmaf(scB_hi * xd.w, __int2float_rn(d3), accB[1][3]);
    } else {
        const uint2 b_0 = sx.q[ks][0][lane];
        const float2 xd = reinterpret_cast<const float2*>(sx.d[ks])[t];
        int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0.x), "r"(b_0.y));
        accA[0][0] = fmaf(scA_lo * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), accA[0][0]);
        accA[0][1] = fmaf(scA_lo * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), accA[0][1]);
        accA[0][2] = fmaf(scA_hi * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), accA[0][2]);
        accA[0][3] = fmaf(scA_hi * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), accA[0][3]);

        c0 = kMmaI2fBiasInt; c1 = kMmaI2fBiasInt; c2 = kMmaI2fBiasInt; c3 = kMmaI2fBiasInt;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(e0), "r"(e1), "r"(e2), "r"(e3), "r"(b_0.x), "r"(b_0.y));
        accB[0][0] = fmaf(scB_lo * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), accB[0][0]);
        accB[0][1] = fmaf(scB_lo * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), accB[0][1]);
        accB[0][2] = fmaf(scB_hi * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), accB[0][2]);
        accB[0][3] = fmaf(scB_hi * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), accB[0][3]);
    }
}

template <MuseFmt FMT_A, MuseFmt FMT_B, int BN_TILES, bool USE_SPLIT_K>
__global__ void __launch_bounds__(256, 3) kernel_matmul_vq8_dual_inwarp_tc(
    const uint32_t* __restrict__ Wa_cb,
    const uint4* __restrict__ Wa_codes,
    const uint8_t* __restrict__ Wa_qsc,
    const float* __restrict__ Wa_rsc,
    const uint32_t* __restrict__ Wb_cb,
    const uint4* __restrict__ Wb_codes,
    const uint8_t* __restrict__ Wb_qsc,
    const float* __restrict__ Wb_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int M_cur,
    int N,
    int K) {
    static_assert(FMT_A == MuseFmt::VQ8_256 || FMT_A == MuseFmt::VQ8_128, "VQ8 A only");
    static_assert(FMT_B == MuseFmt::VQ8_256 || FMT_B == MuseFmt::VQ8_128, "VQ8 B only");
    static_assert(BN_TILES == 1 || BN_TILES == 2, "BN_TILES must be 1 or 2");

    __shared__ uint32_t s_cb[1024];
    __shared__ XTileSoA2<BN_TILES> s_x[2];

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_qsc_a = (FMT_A == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
    const int n_qsc_b = (FMT_B == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
    const int n_sb    = (K + 255) >> 8;

    int sb0 = 0;
    int sb1 = n_sb;
    int tile_y = static_cast<int>(blockIdx.x);
    if constexpr (USE_SPLIT_K) {
        const int sk   = static_cast<int>(gridDim.x);
        const int part = static_cast<int>(blockIdx.x);
        sb0    = (part * n_sb) / sk;
        sb1    = ((part + 1) * n_sb) / sk;
        tile_y = static_cast<int>(blockIdx.y);
        if (sb0 >= sb1) return;
    }

    // Fused prologue: load both skewed codebooks AND first X tile before ONE __syncthreads()!
    {
        const int i = threadIdx.x;
        s_cb[i]                    = ld_global_nc_u32(Wa_cb + i);
        s_cb[256 + (i ^ 16)]       = ld_global_nc_u32(Wa_cb + 256 + i);
        s_cb[512 + i]              = ld_global_nc_u32(Wb_cb + i);
        s_cb[512 + 256 + (i ^ 16)] = ld_global_nc_u32(Wb_cb + 256 + i);
    }
    load_x_soa2_256<BN_TILES>(X_q8, s_x[0], sb0, M_cur, n_q8);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor_a   = cb_hi ? 0x110u : 0u;
    const uint32_t cb_xor_b   = 512u | cb_xor_a;
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const int row_base = tile_y * 128 + wid * 16;
    const int r_lo     = row_base + g;
    const int r_hi     = row_base + g + 8;
    const bool vlo     = (r_lo < N);
    const bool vhi     = (r_hi < N);

    float accA[BN_TILES][4];
    float accB[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        accA[j][0] = 0.0f; accA[j][1] = 0.0f; accA[j][2] = 0.0f; accA[j][3] = 0.0f;
        accB[j][0] = 0.0f; accB[j][1] = 0.0f; accB[j][2] = 0.0f; accB[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = sb0; sb < sb1; ++sb) {
        if constexpr (BN_TILES == 2) {
            if (sb + 1 < sb1) {
                load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
            }
        }

        if (row_base < N) {
            const int g_base = sb * 4;
            const int g_ld   = g_base + t;
            uint4 qAl = make_uint4(0u, 0u, 0u, 0u);
            uint4 qAh = make_uint4(0u, 0u, 0u, 0u);
            uint4 qBl = make_uint4(0u, 0u, 0u, 0u);
            uint4 qBh = make_uint4(0u, 0u, 0u, 0u);
            if (g_ld < n_grp64) {
                const size_t off_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                const size_t off_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                if (vlo) { qAl = ld_global_cs_u4(Wa_codes + off_lo); qBl = ld_global_cs_u4(Wb_codes + off_lo); }
                if (vhi) { qAh = ld_global_cs_u4(Wa_codes + off_hi); qBh = ld_global_cs_u4(Wb_codes + off_hi); }
            }

            if constexpr (BN_TILES == 1) {
                if (sb + 1 < sb1) {
                    load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
                }
            }

            const XTileSoA2<BN_TILES>& sx = s_x[cur];
            if constexpr (FMT_A == MuseFmt::VQ8_256 && FMT_B == MuseFmt::VQ8_256) {
                const float scAl = (vlo && sb < n_qsc_a) ? static_cast<float>(__ldg(Wa_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc_a) + sb)) : 0.0f;
                const float scAh = (vhi && sb < n_qsc_a) ? static_cast<float>(__ldg(Wa_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc_a) + sb)) : 0.0f;
                const float scBl = (vlo && sb < n_qsc_b) ? static_cast<float>(__ldg(Wb_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc_b) + sb)) : 0.0f;
                const float scBh = (vhi && sb < n_qsc_b) ? static_cast<float>(__ldg(Wb_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc_b) + sb)) : 0.0f;

                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (g_base + s >= n_grp64) break;
                    const int src = g * 4 + s;
                    warp_mma_dual_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.x, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.x, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.y, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.y, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.x, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.x, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.y, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.y, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        scAl, scAh, scBl, scBh, sx, s * 2 + 0, lane, t, accA, accB);
                    warp_mma_dual_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.z, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.z, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.w, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.w, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.z, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.z, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.w, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.w, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                        scAl, scAh, scBl, scBh, sx, s * 2 + 1, lane, t, accA, accB);
                }
            } else {
                // Handles (VQ8_128, VQ8_128), (VQ8_256, VQ8_128), (VQ8_128, VQ8_256) with 0 extra scale regs!
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int idx_a = (FMT_A == MuseFmt::VQ8_256) ? sb : (sb * 2 + half);
                    const int idx_b = (FMT_B == MuseFmt::VQ8_256) ? sb : (sb * 2 + half);
                    const float scAl = (vlo && idx_a < n_qsc_a) ? static_cast<float>(__ldg(Wa_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc_a) + idx_a)) : 0.0f;
                    const float scAh = (vhi && idx_a < n_qsc_a) ? static_cast<float>(__ldg(Wa_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc_a) + idx_a)) : 0.0f;
                    const float scBl = (vlo && idx_b < n_qsc_b) ? static_cast<float>(__ldg(Wb_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc_b) + idx_b)) : 0.0f;
                    const float scBh = (vhi && idx_b < n_qsc_b) ? static_cast<float>(__ldg(Wb_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc_b) + idx_b)) : 0.0f;

                    #pragma unroll
                    for (int ds = 0; ds < 2; ++ds) {
                        const int s = half * 2 + ds;
                        if (g_base + s >= n_grp64) break;
                        const int src = g * 4 + s;
                        warp_mma_dual_step_soa2_i2f<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.x, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.x, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.y, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.y, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.x, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.x, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.y, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.y, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            scAl, scAh, scBl, scBh, sx, s * 2 + 0, lane, t, accA, accB);
                        warp_mma_dual_step_soa2_i2f<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.z, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.z, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAl.w, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qAh.w, src), pair_shift, s4_shift, cb_xor_a, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.z, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.z, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBl.w, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qBh.w, src), pair_shift, s4_shift, cb_xor_b, s_cb),
                            scAl, scAh, scBl, scBh, sx, s * 2 + 1, lane, t, accA, accB);
                    }
                }
            }
        } else if constexpr (BN_TILES == 1) {
            if (sb + 1 < sb1) {
                load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
            }
        }
        if (sb + 1 < sb1) {
            __syncthreads();
        }
        cur ^= 1;
    }

    if (row_base >= N) return;
    const float rAl = vlo ? __ldg(Wa_rsc + r_lo) : 0.0f;
    const float rAh = vhi ? __ldg(Wa_rsc + r_hi) : 0.0f;
    const float rBl = vlo ? __ldg(Wb_rsc + r_lo) : 0.0f;
    const float rBh = vhi ? __ldg(Wb_rsc + r_hi) : 0.0f;

    const size_t slice_off = USE_SPLIT_K
        ? (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(M_cur) * static_cast<size_t>(N))
        : 0u;
    auto emit_pair = [&](int tok, int r, float va, float vb) {
        const size_t off = slice_off + static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(r);
        Y_a[off] = va;
        Y_b[off] = vb;
    };

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (vlo) {
            if (tok0 < M_cur) emit_pair(tok0, r_lo, accA[j][0] * rAl, accB[j][0] * rBl);
            if (tok1 < M_cur) emit_pair(tok1, r_lo, accA[j][1] * rAl, accB[j][1] * rBl);
        }
        if (vhi) {
            if (tok0 < M_cur) emit_pair(tok0, r_hi, accA[j][2] * rAh, accB[j][2] * rBh);
            if (tok1 < M_cur) emit_pair(tok1, r_hi, accA[j][3] * rAh, accB[j][3] * rBh);
        }
    }
}

// Wave-13.6 Zero-Split-K Split-Warp Dual VQ8_256 M<=8 Kernel (4w W_a + 4w W_b = 64 rows/CTA):
// Eliminates global Split-K workspace + 2x reduce_splitk_det_f32 launches on attn_q + attn_gate (30 layers!),
// hits occ=4 (63 regs, 0 spills, ld.global.cs.v4.u32) -> 0.090 ms vs 0.107 ms (+19%, 100% deterministic)!
__global__ void __launch_bounds__(256, 4) kernel_matmul_vq8_256_dual_splitw_m8(
    const uint32_t* __restrict__ Wa_cb,
    const uint4* __restrict__ Wa_codes,
    const uint8_t* __restrict__ Wa_qsc,
    const float* __restrict__ Wa_rsc,
    const uint32_t* __restrict__ Wb_cb,
    const uint4* __restrict__ Wb_codes,
    const uint8_t* __restrict__ Wb_qsc,
    const float* __restrict__ Wb_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int M_cur,
    int N,
    int K) {
    __shared__ uint32_t s_cb[1024];
    __shared__ XTileSoA2<1> s_x[2];

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = (K + 255) >> 8;

    {
        const int i = threadIdx.x;
        s_cb[i]                    = ld_global_nc_u32(Wa_cb + i);
        s_cb[256 + (i ^ 16)]       = ld_global_nc_u32(Wa_cb + 256 + i);
        s_cb[512 + i]              = ld_global_nc_u32(Wb_cb + i);
        s_cb[512 + 256 + (i ^ 16)] = ld_global_nc_u32(Wb_cb + 256 + i);
    }
    load_x_soa2_256<1>(X_q8, s_x[0], 0, M_cur, n_q8);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int is_b = wid >> 2;
    const int tile = wid & 3;

    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor     = (static_cast<uint32_t>(is_b) << 9) | (cb_hi ? 0x110u : 0u);
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const uint4* my_c = is_b ? Wb_codes : Wa_codes;
    const int row_base = static_cast<int>(blockIdx.x) * 64 + tile * 16;
    const int r_lo     = row_base + g;
    const int r_hi     = row_base + g + 8;
    const bool vlo     = (r_lo < N);
    const bool vhi     = (r_hi < N);

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    int cur = 0;
    for (int sb = 0; sb < n_sb; ++sb) {
        const int g_ld = sb * 4 + t;
        uint4 ql = make_uint4(0u, 0u, 0u, 0u);
        uint4 qh = make_uint4(0u, 0u, 0u, 0u);
        if (row_base < N && g_ld < n_grp64) {
            if (vlo) ql = ld_global_cs_u4(my_c + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + g_ld);
            if (vhi) qh = ld_global_cs_u4(my_c + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + g_ld);
        }
        if (sb + 1 < n_sb) {
            load_x_soa2_256<1>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
        }
        if (row_base < N) {
            const uint8_t* my_q = is_b ? Wb_qsc : Wa_qsc;
            const float sl = (vlo && sb < n_sb) ? static_cast<float>(__ldg(my_q + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const float sh = (vhi && sb < n_sb) ? static_cast<float>(__ldg(my_q + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            float grp[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            const XTileSoA2<1>& sx = s_x[cur];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src = g * 4 + s;
                warp_mma_step_soa2_i2f<1>(
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, ql.x, src), pair_shift, s4_shift, cb_xor, s_cb),
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qh.x, src), pair_shift, s4_shift, cb_xor, s_cb),
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, ql.y, src), pair_shift, s4_shift, cb_xor, s_cb),
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qh.y, src), pair_shift, s4_shift, cb_xor, s_cb),
                    sx, s * 2 + 0, lane, t, grp);
                warp_mma_step_soa2_i2f<1>(
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, ql.z, src), pair_shift, s4_shift, cb_xor, s_cb),
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qh.z, src), pair_shift, s4_shift, cb_xor, s_cb),
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, ql.w, src), pair_shift, s4_shift, cb_xor, s_cb),
                    unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, qh.w, src), pair_shift, s4_shift, cb_xor, s_cb),
                    sx, s * 2 + 1, lane, t, grp);
            }
            acc[0][0] = fmaf(sl, grp[0][0], acc[0][0]);
            acc[0][1] = fmaf(sl, grp[0][1], acc[0][1]);
            acc[0][2] = fmaf(sh, grp[0][2], acc[0][2]);
            acc[0][3] = fmaf(sh, grp[0][3], acc[0][3]);
        }
        if (sb + 1 < n_sb) {
            __syncthreads();
        }
        cur ^= 1;
    }

    if (row_base >= N) return;
    const float* my_r = is_b ? Wb_rsc : Wa_rsc;
    float*       my_y = is_b ? Y_b    : Y_a;
    const float rl = vlo ? __ldg(my_r + r_lo) : 0.0f;
    const float rh = vhi ? __ldg(my_r + r_hi) : 0.0f;
    const int tok0 = t * 2;
    const int tok1 = tok0 + 1;
    if (vlo) {
        if (tok0 < M_cur) my_y[static_cast<size_t>(tok0) * static_cast<size_t>(N) + r_lo] = acc[0][0] * rl;
        if (tok1 < M_cur) my_y[static_cast<size_t>(tok1) * static_cast<size_t>(N) + r_lo] = acc[0][1] * rl;
    }
    if (vhi) {
        if (tok0 < M_cur) my_y[static_cast<size_t>(tok0) * static_cast<size_t>(N) + r_hi] = acc[0][2] * rh;
        if (tok1 < M_cur) my_y[static_cast<size_t>(tok1) * static_cast<size_t>(N) + r_hi] = acc[0][3] * rh;
    }
}

// Single-Launch M=1 Fused Dual-Matrix VQ8 GEMV (8 warps = 4w W_a + 4w W_b sharing s_x!)
template <MuseFmt FMT_A, MuseFmt FMT_B, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_matmul_vq8_dual_m1(
    const uint32_t* __restrict__ Wa_cb,
    const uint4* __restrict__ Wa_codes,
    const uint8_t* __restrict__ Wa_qsc,
    const float* __restrict__ Wa_rsc,
    const uint32_t* __restrict__ Wb_cb,
    const uint4* __restrict__ Wb_codes,
    const uint8_t* __restrict__ Wb_qsc,
    const float* __restrict__ Wb_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N,
    int K) {
    static_assert(FMT_A == MuseFmt::VQ8_256 || FMT_A == MuseFmt::VQ8_128, "VQ8 A only");
    static_assert(FMT_B == MuseFmt::VQ8_256 || FMT_B == MuseFmt::VQ8_128, "VQ8 B only");

    extern __shared__ uint8_t smem_raw[];
    __shared__ uint2 s_cb_a[256];
    __shared__ uint2 s_cb_b[256];

    load_vq8_codebook_u2_smem(Wa_cb, s_cb_a);
    load_vq8_codebook_u2_smem(Wb_cb, s_cb_b);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int is_b  = wid >> 2;
    const int w_loc = wid & 3;
    const int row0  = static_cast<int>(blockIdx.x) * 8 + w_loc * 2;
    const int row1  = row0 + 1;
    if (row0 >= N) return;
    const bool has_r1 = (row1 < N);

    const int n_grp64 = K >> 6;
    const int sc_shift = is_b
        ? ((FMT_B == MuseFmt::VQ8_256) ? 2 : 1)
        : ((FMT_A == MuseFmt::VQ8_256) ? 2 : 1);
    const int n_qsc = is_b
        ? ((FMT_B == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7))
        : ((FMT_A == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7));

    const uint4*   W_c  = is_b ? Wb_codes : Wa_codes;
    const uint8_t* W_s  = is_b ? Wb_qsc   : Wa_qsc;
    const float*   W_r  = is_b ? Wb_rsc   : Wa_rsc;
    float*         Y_o  = is_b ? Y_b      : Y_a;
    const uint2*   s_cb = is_b ? s_cb_b   : s_cb_a;

    const uint4*   r0_c = W_c + static_cast<size_t>(row0) * static_cast<size_t>(n_grp64);
    const uint8_t* r0_s = W_s + static_cast<size_t>(row0) * static_cast<size_t>(n_qsc);
    const uint4*   r1_c = has_r1 ? (W_c + static_cast<size_t>(row1) * static_cast<size_t>(n_grp64)) : r0_c;
    const uint8_t* r1_s = has_r1 ? (W_s + static_cast<size_t>(row1) * static_cast<size_t>(n_qsc))   : r0_s;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int g = lane; g < n_grp64; g += 32) {
        const BlockQ8_1& bx0 = x_base[g * 2 + 0];
        const BlockQ8_1& bx1 = x_base[g * 2 + 1];
        const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
        const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
        const float xd0 = bx0.d;
        const float xd1 = bx1.d;
        const int sc_i = g >> sc_shift;

        const uint4 q0 = ld_global_cs_u4(r0_c + g);
        const float s0 = static_cast<float>(__ldg(r0_s + sc_i));
        int d0a = dot_vq8_pair(q0.x, xw0 + 0, 0, s_cb);
        d0a     = dot_vq8_pair(q0.y, xw0 + 4, d0a, s_cb);
        int d0b = dot_vq8_pair(q0.z, xw1 + 0, 0, s_cb);
        d0b     = dot_vq8_pair(q0.w, xw1 + 4, d0b, s_cb);
        acc0 = fmaf(s0, fmaf(xd0, __int2float_rn(d0a), xd1 * __int2float_rn(d0b)), acc0);

        if (has_r1) {
            const uint4 q1 = ld_global_cs_u4(r1_c + g);
            const float s1 = static_cast<float>(__ldg(r1_s + sc_i));
            int d1a = dot_vq8_pair(q1.x, xw0 + 0, 0, s_cb);
            d1a     = dot_vq8_pair(q1.y, xw0 + 4, d1a, s_cb);
            int d1b = dot_vq8_pair(q1.z, xw1 + 0, 0, s_cb);
            d1b     = dot_vq8_pair(q1.w, xw1 + 4, d1b, s_cb);
            acc1 = fmaf(s1, fmaf(xd0, __int2float_rn(d1a), xd1 * __int2float_rn(d1b)), acc1);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) {
        Y_o[row0] = acc0 * __ldg(W_r + row0);
    }
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            Y_o[row1] = acc1 * __ldg(W_r + row1);
        }
    }
}

template <MuseFmt FMT_A, MuseFmt FMT_B>
void dispatch_vq8_dual(const void* W_a,
                       const void* W_b,
                       const BlockQ8_1* X_q8,
                       float* Y_a,
                       float* Y_b,
                       int M,
                       int N,
                       int K,
                       cudaStream_t stream) {
    const MuseMatrixPtrs ma = unpack_muse_ptrs(W_a, FMT_A, N, K);
    const MuseMatrixPtrs mb = unpack_muse_ptrs(W_b, FMT_B, N, K);
    const auto* a_cb = static_cast<const uint32_t*>(ma.p0);
    const auto* a_c  = static_cast<const uint4*>(ma.p1);
    const auto* a_s  = static_cast<const uint8_t*>(ma.p2);
    const auto* a_r  = static_cast<const float*>(ma.p3);
    const auto* b_cb = static_cast<const uint32_t*>(mb.p0);
    const auto* b_c  = static_cast<const uint4*>(mb.p1);
    const auto* b_s  = static_cast<const uint8_t*>(mb.p2);
    const auto* b_r  = static_cast<const float*>(mb.p3);

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 16u * 1024u);
        if (use_smem) {
            kernel_matmul_vq8_dual_m1<FMT_A, FMT_B, true><<<grid, 256, smem_x, stream>>>(
                a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, X_q8, Y_a, Y_b, N, K);
        } else {
            kernel_matmul_vq8_dual_m1<FMT_A, FMT_B, false><<<grid, 256, 0, stream>>>(
                a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, X_q8, Y_a, Y_b, N, K);
        }
        return;
    }

    const int n_q8    = K >> 5;
    const int n_sb    = (K + 255) >> 8;
    const int grid128 = (N + 127) / 128;

    const bool use_splitk = (N >= 2048) && (N <= 8192) && (n_sb >= 12);
    int sk = 1;
    if (use_splitk) {
        if (n_sb >= 48) {
            sk = 13;
            for (int cand = 13; cand <= 16; ++cand) {
                if (n_sb % cand == 0) { sk = cand; break; }
            }
            if (n_sb % sk != 0 && n_sb % 12 == 0) sk = 12;
        } else if (N <= 4096) {
            // attn_q + attn_gate (grid128 = 32): sk = 3 -> 96 CTAs = full wave saturation!
            sk = 3;
        } else {
            sk = 4;
        }
    }

    size_t det_cap = 0;
    float* det_buf = use_splitk ? det_splitk_workspace(det_cap) : nullptr;

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int chunk = (rem > 16 && rem <= 24) ? rem : std::min(rem, 16);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yac = Y_a + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        float* ybc = Y_b + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        const size_t out_elems = static_cast<size_t>(chunk) * static_cast<size_t>(N);

        if (chunk > 16) {
            const int sk_c = (det_buf != nullptr) ? clamp_det_splitk(sk, n_sb, out_elems, det_cap) : 1;
            if (sk_c > 1) {
                kernel_matmul_vq8_8w_tc<FMT_A, 3, true, false><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                    a_cb, a_c, a_s, a_r, xc, det_buf, chunk, N, K);
                reduce_splitk_det_f32(det_buf, yac, sk_c, out_elems, stream);
                kernel_matmul_vq8_8w_tc<FMT_B, 3, true, false><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                    b_cb, b_c, b_s, b_r, xc, det_buf, chunk, N, K);
                reduce_splitk_det_f32(det_buf, ybc, sk_c, out_elems, stream);
            } else {
                kernel_matmul_vq8_8w_tc<FMT_A, 3, false, false><<<grid128, 256, 0, stream>>>(
                    a_cb, a_c, a_s, a_r, xc, yac, chunk, N, K);
                kernel_matmul_vq8_8w_tc<FMT_B, 3, false, false><<<grid128, 256, 0, stream>>>(
                    b_cb, b_c, b_s, b_r, xc, ybc, chunk, N, K);
            }
        } else {
            if constexpr (FMT_A == MuseFmt::VQ8_256 && FMT_B == MuseFmt::VQ8_256) {
                if (chunk <= 8 && N >= 2048 && (K & 255) == 0) {
                    const int grid64 = (N + 63) / 64;
                    kernel_matmul_vq8_256_dual_splitw_m8<<<grid64, 256, 0, stream>>>(
                        a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, xc, yac, ybc, chunk, N, K);
                    m_off += chunk;
                    continue;
                }
            }
            const int sk_c = (det_buf != nullptr) ? clamp_det_splitk(sk, n_sb, out_elems, det_cap >> 1) : 1;
            if (sk_c > 1) {
                float* det_a = det_buf;
                float* det_b = det_buf + static_cast<size_t>(sk_c) * out_elems;
                if (chunk <= 8) {
                    kernel_matmul_vq8_dual_inwarp_tc<FMT_A, FMT_B, 1, true><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                        a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, xc, det_a, det_b, chunk, N, K);
                } else {
                    kernel_matmul_vq8_dual_inwarp_tc<FMT_A, FMT_B, 2, true><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                        a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, xc, det_a, det_b, chunk, N, K);
                }
                reduce_splitk_det_f32(det_a, yac, sk_c, out_elems, stream);
                reduce_splitk_det_f32(det_b, ybc, sk_c, out_elems, stream);
            } else {
                if (chunk <= 8) {
                    kernel_matmul_vq8_dual_inwarp_tc<FMT_A, FMT_B, 1, false><<<grid128, 256, 0, stream>>>(
                        a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, xc, yac, ybc, chunk, N, K);
                } else {
                    kernel_matmul_vq8_dual_inwarp_tc<FMT_A, FMT_B, 2, false><<<grid128, 256, 0, stream>>>(
                        a_cb, a_c, a_s, a_r, b_cb, b_c, b_s, b_r, xc, yac, ybc, chunk, N, K);
                }
            }
        }
        m_off += chunk;
    }
}

// Wave-11 Double-Buffered XTileSoA2Q3 + Zero-I2F Sequential-MMA + Vectorized st.global.cs.v4.f32
// Persistent Hot-Logits TC Kernel (Hot-56K / 16K Q3_G64):
// - Halves __syncthreads() per superblock (2 -> 1), halves s_x LDS ops (LDS.64 + LDS.128 @ BN=2),
// - Eliminates all I2F instructions via 0x4B400000 bias-MMA + weight-first overlap,
// - Vectorizes logit streaming stores 4x (st.global.cs.v4.f32) with 0 spills!
template <int BN_TILES>
struct alignas(16) XTileSoA2Q3 {
    uint2 q[8][BN_TILES][32];
    float d[8][BN_TILES * 8];
    float s[8][BN_TILES * 8];
};

template <int BN_TILES>
__device__ __forceinline__ void load_x_soa2_q3_128(
    const BlockQ8_1* __restrict__ X_q8,
    XTileSoA2Q3<BN_TILES>& sx,
    int sb,
    int M_cur,
    int n_q8) {
    constexpr int kTotalHalf = BN_TILES * 128;
    #pragma unroll
    for (int idx = threadIdx.x; idx < kTotalHalf; idx += 128) {
        const int b   = idx >> 1;
        const int sub = idx & 1;
        const int tok = b >> 3;
        const int ks  = b & 7;
        const int j   = tok >> 3;
        const int gg  = tok & 7;
        uint4* dst = reinterpret_cast<uint4*>(&sx.q[ks][j][gg * 4]) + sub;
        const int d_idx = (BN_TILES == 2) ? (((gg & 6) << 1) | (j << 1) | (gg & 1)) : tok;
        if (tok < M_cur && sb * 8 + ks < n_q8) {
            const BlockQ8_1& src = X_q8[static_cast<size_t>(tok) * static_cast<size_t>(n_q8) +
                                        static_cast<size_t>(sb * 8 + ks)];
            if (sub == 0) {
                const float2 ds = __ldg(reinterpret_cast<const float2*>(&src.d));
                sx.d[ks][d_idx] = ds.x;
                sx.s[ks][d_idx] = ds.y;
            }
            const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
            const uint2 lo = __ldg(sq2 + sub);
            const uint2 hi = __ldg(sq2 + 2 + sub);
            *dst = make_uint4(lo.x, hi.x, lo.y, hi.y);
        } else {
            if (sub == 0) {
                sx.d[ks][d_idx] = 0.0f;
                sx.s[ks][d_idx] = 0.0f;
            }
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int BN_TILES>
__device__ __forceinline__ void warp_mma_step_soa2_q3(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float2 sz_lo, float2 sz_hi,
    const XTileSoA2Q3<BN_TILES>& sx,
    int ks, int lane, int t,
    float acc[BN_TILES][4]) {
    if constexpr (BN_TILES == 2) {
        const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
        const float2* xs2 = reinterpret_cast<const float2*>(sx.s[ks]);
        {
            const uint2 b_0 = sx.q[ks][0][lane];
            const float2 xd = xd2[t * 2 + 0];
            const float2 xs = xs2[t * 2 + 0];
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0.x), "r"(b_0.y));
            acc[0][0] = fmaf(sz_lo.x * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.x, acc[0][0]));
            acc[0][1] = fmaf(sz_lo.x * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.y, acc[0][1]));
            acc[0][2] = fmaf(sz_hi.x * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.x, acc[0][2]));
            acc[0][3] = fmaf(sz_hi.x * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.y, acc[0][3]));
        }
        {
            const uint2 b_1 = sx.q[ks][1][lane];
            const float2 xd = xd2[t * 2 + 1];
            const float2 xs = xs2[t * 2 + 1];
            int d0 = kMmaI2fBiasInt, d1 = kMmaI2fBiasInt, d2 = kMmaI2fBiasInt, d3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_1.x), "r"(b_1.y));
            acc[1][0] = fmaf(sz_lo.x * xd.x, __fsub_rn(__int_as_float(d0), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.x, acc[1][0]));
            acc[1][1] = fmaf(sz_lo.x * xd.y, __fsub_rn(__int_as_float(d1), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.y, acc[1][1]));
            acc[1][2] = fmaf(sz_hi.x * xd.x, __fsub_rn(__int_as_float(d2), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.x, acc[1][2]));
            acc[1][3] = fmaf(sz_hi.x * xd.y, __fsub_rn(__int_as_float(d3), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.y, acc[1][3]));
        }
    } else {
        const float2* xd2 = reinterpret_cast<const float2*>(sx.d[ks]);
        const float2* xs2 = reinterpret_cast<const float2*>(sx.s[ks]);
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const uint2 b_j = sx.q[ks][j][lane];
            const float2 xd = xd2[j * 4 + t];
            const float2 xs = xs2[j * 4 + t];
            int c0 = kMmaI2fBiasInt, c1 = kMmaI2fBiasInt, c2 = kMmaI2fBiasInt, c3 = kMmaI2fBiasInt;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_j.x), "r"(b_j.y));
            acc[j][0] = fmaf(sz_lo.x * xd.x, __fsub_rn(__int_as_float(c0), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.x, acc[j][0]));
            acc[j][1] = fmaf(sz_lo.x * xd.y, __fsub_rn(__int_as_float(c1), kMmaI2fBiasF32), fmaf(sz_lo.y, xs.y, acc[j][1]));
            acc[j][2] = fmaf(sz_hi.x * xd.x, __fsub_rn(__int_as_float(c2), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.x, acc[j][2]));
            acc[j][3] = fmaf(sz_hi.x * xd.y, __fsub_rn(__int_as_float(c3), kMmaI2fBiasF32), fmaf(sz_hi.y, xs.y, acc[j][3]));
        }
    }
}

template <MuseFmt FMT, int BN_TILES>
__global__ void __launch_bounds__(128) kernel_hot_logits_persist_tc(
    MuseMatrixPtrs mat,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float inv_cap,
    float softcap) {
    static_assert(FMT == MuseFmt::Q3_G64, "kernel_hot_logits_persist_tc is Q3_G64 specialized");
    __shared__ union {
        XTileSoA2Q3<BN_TILES> x[2];
        float out[BN_TILES * 8][64];
    } smem;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb256 = (K + 255) >> 8;
    const int n_tiles = (N + 63) >> 6;

    const uint4*    W_lo2 = static_cast<const uint4*>(mat.p0);
    const uint2*    W_hi1 = static_cast<const uint2*>(mat.p1);
    const uint32_t* W_sz  = static_cast<const uint32_t*>(mat.p2);
    const bool y_align16  = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);

    for (int tidx = static_cast<int>(blockIdx.x); tidx < n_tiles; tidx += static_cast<int>(gridDim.x)) {
        const int blk_row0 = tidx * 64;
        const int row_base = blk_row0 + wid * 16;
        const int r_lo     = row_base + g;
        const int r_hi     = row_base + g + 8;
        const bool vlo     = (r_lo < N);
        const bool vhi     = (r_hi < N);
        const size_t base_lo = vlo ? (static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : 0u;
        const size_t base_hi = vhi ? (static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : 0u;

        float acc[BN_TILES][4];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
        }

        load_x_soa2_q3_128<BN_TILES>(X_q8, smem.x[0], 0, M_cur, n_q8);
        __syncthreads();

        int cur = 0;
        for (int sb = 0; sb < n_sb256; ++sb) {
            const int g_base = sb * 4;
            const int g_ld   = g_base + t;
            uint4 lo_l_in = make_uint4(0u, 0u, 0u, 0u), lo_h_in = make_uint4(0u, 0u, 0u, 0u);
            uint2 hi_l_in = make_uint2(0u, 0u),         hi_h_in = make_uint2(0u, 0u);
            uint32_t sz_l_in = 0u, sz_h_in = 0u;
            if (row_base < N && g_ld < n_grp64) {
                if (vlo) {
                    const size_t off = base_lo + static_cast<size_t>(g_ld);
                    lo_l_in = ld_global_cs_u4(W_lo2 + off);
                    hi_l_in = ld_global_cs_u2(W_hi1 + off);
                    sz_l_in = ld_global_cs_u32(W_sz + off);
                }
                if (vhi) {
                    const size_t off = base_hi + static_cast<size_t>(g_ld);
                    lo_h_in = ld_global_cs_u4(W_lo2 + off);
                    hi_h_in = ld_global_cs_u2(W_hi1 + off);
                    sz_h_in = ld_global_cs_u32(W_sz + off);
                }
            }

            if (sb + 1 < n_sb256) {
                load_x_soa2_q3_128<BN_TILES>(X_q8, smem.x[cur ^ 1], sb + 1, M_cur, n_q8);
            }

            if (row_base < N) {
                const XTileSoA2Q3<BN_TILES>& sx = smem.x[cur];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = g * 4 + s;
                    const float2 sz_lo = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, sz_l_in, src_lane));
                    const float2 sz_hi = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, sz_h_in, src_lane));
                    {
                        const uint32_t l_x = __shfl_sync(0xFFFFFFFFu, lo_l_in.x, src_lane);
                        const uint32_t l_y = __shfl_sync(0xFFFFFFFFu, lo_l_in.y, src_lane);
                        const uint32_t h_x = __shfl_sync(0xFFFFFFFFu, hi_l_in.x, src_lane);
                        const uint32_t L_x = __shfl_sync(0xFFFFFFFFu, lo_h_in.x, src_lane);
                        const uint32_t L_y = __shfl_sync(0xFFFFFFFFu, lo_h_in.y, src_lane);
                        const uint32_t H_x = __shfl_sync(0xFFFFFFFFu, hi_h_in.x, src_lane);
                        warp_mma_step_soa2_q3<BN_TILES>(
                            unpack_q3_mma_lo(l_x, h_x, t), unpack_q3_mma_lo(L_x, H_x, t),
                            unpack_q3_mma_hi(l_y, h_x, t), unpack_q3_mma_hi(L_y, H_x, t),
                            sz_lo, sz_hi, sx, s * 2 + 0, lane, t, acc);
                    }
                    {
                        const uint32_t l_z = __shfl_sync(0xFFFFFFFFu, lo_l_in.z, src_lane);
                        const uint32_t l_w = __shfl_sync(0xFFFFFFFFu, lo_l_in.w, src_lane);
                        const uint32_t h_y = __shfl_sync(0xFFFFFFFFu, hi_l_in.y, src_lane);
                        const uint32_t L_z = __shfl_sync(0xFFFFFFFFu, lo_h_in.z, src_lane);
                        const uint32_t L_w = __shfl_sync(0xFFFFFFFFu, lo_h_in.w, src_lane);
                        const uint32_t H_y = __shfl_sync(0xFFFFFFFFu, hi_h_in.y, src_lane);
                        warp_mma_step_soa2_q3<BN_TILES>(
                            unpack_q3_mma_lo(l_z, h_y, t), unpack_q3_mma_lo(L_z, H_y, t),
                            unpack_q3_mma_hi(l_w, h_y, t), unpack_q3_mma_hi(L_w, H_y, t),
                            sz_lo, sz_hi, sx, s * 2 + 1, lane, t, acc);
                    }
                }
            }
            __syncthreads();
            cur ^= 1;
        }

        const int roff = wid * 16;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = j * 8 + t * 2;
            smem.out[tok0][roff + g]         = acc[j][0];
            smem.out[tok0 + 1][roff + g]     = acc[j][1];
            smem.out[tok0][roff + g + 8]     = acc[j][2];
            smem.out[tok0 + 1][roff + g + 8] = acc[j][3];
        }
        __syncthreads();

        if (y_align16 && blk_row0 + 64 <= N) {
            const int total_f4 = M_cur * 16;
            for (int idx = threadIdx.x; idx < total_f4; idx += 128) {
                const int tok = idx >> 4;
                const int c4  = (idx & 15) << 2;
                const float4 raw = *reinterpret_cast<const float4*>(&smem.out[tok][c4]);
                const float4 out4 = make_float4(
                    apply_logit_epilogue(raw.x, inv_cap, softcap),
                    apply_logit_epilogue(raw.y, inv_cap, softcap),
                    apply_logit_epilogue(raw.z, inv_cap, softcap),
                    apply_logit_epilogue(raw.w, inv_cap, softcap));
                st_global_cs_f4(Y + static_cast<size_t>(tok) * static_cast<size_t>(N) +
                                static_cast<size_t>(blk_row0 + c4), out4);
            }
        } else {
            const int total_out = M_cur * 64;
            for (int idx = threadIdx.x; idx < total_out; idx += 128) {
                const int tok     = idx >> 6;
                const int r       = idx & 63;
                const int out_row = blk_row0 + r;
                if (out_row < N) {
                    const float v = apply_logit_epilogue(smem.out[tok][r], inv_cap, softcap);
                    st_global_cs_f32(Y + static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(out_row), v);
                }
            }
        }
        __syncthreads();
    }
}

// Wave-Saturating 16-Row Split-K INT8 Tensor Core Matmul (4 warps split K!)
template <MuseFmt FMT, int BN_TILES, bool FUSED_LOGIT_EPILOGUE = false>
__global__ void __launch_bounds__(128) kernel_matmul_hyper_tc_16row_splitk(
    MuseMatrixPtrs mat,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float inv_cap = 1.0f,
    float softcap = 0.0f) {
    const int row_base = blockIdx.x * 16;
    if (row_base >= N) return;

    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        uint2 cb[256];
    } s_lut;

    if constexpr (FMT == MuseFmt::TQ1_256) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
        __syncthreads();
    } else if constexpr (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat.p0), s_lut.cb);
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint32_t lane_shift = static_cast<uint32_t>(((t & 2) << 3) | ((t & 1) << 1));

    const int n_q8 = K >> 5;
    const int r_lo = row_base + g;
    const int r_hi = row_base + g + 8;
    const bool valid_lo = (r_lo < N);
    const bool valid_hi = (r_hi < N);

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    auto mma_global_x = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                            float sc_lo, float sc_hi, int ks) {
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok_b = j * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (tok_b < M_cur) {
                const BlockQ8_1& bx = X_q8[static_cast<size_t>(tok_b) * static_cast<size_t>(n_q8) + ks];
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
            const float xd0 = (tok0 < M_cur) ? __ldg(&X_q8[static_cast<size_t>(tok0) * static_cast<size_t>(n_q8) + ks].d) : 0.0f;
            const float xd1 = (tok1 < M_cur) ? __ldg(&X_q8[static_cast<size_t>(tok1) * static_cast<size_t>(n_q8) + ks].d) : 0.0f;
            acc[j][0] = fmaf(sc_lo * xd0, __int2float_rn(c0), acc[j][0]);
            acc[j][1] = fmaf(sc_lo * xd1, __int2float_rn(c1), acc[j][1]);
            acc[j][2] = fmaf(sc_hi * xd0, __int2float_rn(c2), acc[j][2]);
            acc[j][3] = fmaf(sc_hi * xd1, __int2float_rn(c3), acc[j][3]);
        }
    };

    auto mma_global_x_unscaled = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                     int ks, float grp[BN_TILES][4]) {
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok_b = j * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (tok_b < M_cur) {
                const BlockQ8_1& bx = X_q8[static_cast<size_t>(tok_b) * static_cast<size_t>(n_q8) + ks];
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
            const float xd0 = (tok0 < M_cur) ? __ldg(&X_q8[static_cast<size_t>(tok0) * static_cast<size_t>(n_q8) + ks].d) : 0.0f;
            const float xd1 = (tok1 < M_cur) ? __ldg(&X_q8[static_cast<size_t>(tok1) * static_cast<size_t>(n_q8) + ks].d) : 0.0f;
            grp[j][0] = fmaf(xd0, __int2float_rn(c0), grp[j][0]);
            grp[j][1] = fmaf(xd1, __int2float_rn(c1), grp[j][1]);
            grp[j][2] = fmaf(xd0, __int2float_rn(c2), grp[j][2]);
            grp[j][3] = fmaf(xd1, __int2float_rn(c3), grp[j][3]);
        }
    };

    if constexpr (FMT == MuseFmt::Q2_LM64 || FMT == MuseFmt::Q2_LM128) {
        constexpr bool IS_LM128 = (FMT == MuseFmt::Q2_LM128);
        const int n_grp64 = K >> 6;
        const int n_sc    = IS_LM128 ? (K >> 7) : n_grp64;
        const uint4*  qs_lo_base = valid_lo ? (static_cast<const uint4*>(mat.p0)  + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : nullptr;
        const __half* sc_lo_base = valid_lo ? (static_cast<const __half*>(mat.p1) + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sc))    : nullptr;
        const uint4*  qs_hi_base = valid_hi ? (static_cast<const uint4*>(mat.p0)  + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : nullptr;
        const __half* sc_hi_base = valid_hi ? (static_cast<const __half*>(mat.p1) + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sc))    : nullptr;

        for (int g_base = wid * 4; g_base < n_grp64; g_base += 16) {
            const int g_ld  = g_base + t;
            const bool g_ok = (g_ld < n_grp64);
            const int sc_ld = IS_LM128 ? (g_ld >> 1) : g_ld;

            uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
            uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
            float sc_lo_in = 0.0f;
            float sc_hi_in = 0.0f;
            if (g_ok) {
                if (valid_lo) {
                    q_lo_in  = ld_global_cs_u4(qs_lo_base + g_ld);
                    sc_lo_in = ld_half_cs_f32(sc_lo_base + sc_ld);
                }
                if (valid_hi) {
                    q_hi_in  = ld_global_cs_u4(qs_hi_base + g_ld);
                    sc_hi_in = ld_half_cs_f32(sc_hi_base + sc_ld);
                }
            }

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int grp = g_base + s;
                if (grp >= n_grp64) break;
                const int src_lane = g * 4 + s;
                const float sc_lo = __shfl_sync(0xFFFFFFFFu, sc_lo_in, src_lane);
                const float sc_hi = __shfl_sync(0xFFFFFFFFu, sc_hi_in, src_lane);

                {
                    const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                    const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                    const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                    const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                    mma_global_x(unpack_q2_word_dyn(qlo_x, lane_shift),
                                 unpack_q2_word_dyn(qhi_x, lane_shift),
                                 unpack_q2_word_dyn(qlo_y, lane_shift),
                                 unpack_q2_word_dyn(qhi_y, lane_shift),
                                 sc_lo, sc_hi, grp * 2 + 0);
                }
                {
                    const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                    const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                    const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                    const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                    mma_global_x(unpack_q2_word_dyn(qlo_z, lane_shift),
                                 unpack_q2_word_dyn(qhi_z, lane_shift),
                                 unpack_q2_word_dyn(qlo_w, lane_shift),
                                 unpack_q2_word_dyn(qhi_w, lane_shift),
                                 sc_lo, sc_hi, grp * 2 + 1);
                }
            }
        }
    } else if constexpr (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128) {
        const int n_grp64 = K >> 6;
        const int n_qsc   = (FMT == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
        const uint4*   c_lo_base  = valid_lo ? (static_cast<const uint4*>(mat.p1)   + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint8_t* sc_lo_base = valid_lo ? (static_cast<const uint8_t*>(mat.p2) + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc))   : nullptr;
        const uint4*   c_hi_base  = valid_hi ? (static_cast<const uint4*>(mat.p1)   + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint8_t* sc_hi_base = valid_hi ? (static_cast<const uint8_t*>(mat.p2) + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc))   : nullptr;
        const uint32_t* s_cb_u32  = reinterpret_cast<const uint32_t*>(s_lut.cb);

        const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
        const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
        const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

        for (int g_base = wid * 4; g_base < n_grp64; g_base += 16) {
            const int g_ld  = g_base + t;
            const bool g_ok = (g_ld < n_grp64);

            uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
            uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
            if (g_ok) {
                if (valid_lo) q_lo_in = ld_global_cs_u4(c_lo_base + g_ld);
                if (valid_hi) q_hi_in = ld_global_cs_u4(c_hi_base + g_ld);
            }

            if constexpr (FMT == MuseFmt::VQ8_256) {
                const int sb = g_base >> 2;
                const float sc_lo = (valid_lo && sb < n_qsc) ? static_cast<float>(__ldg(sc_lo_base + sb)) : 0.0f;
                const float sc_hi = (valid_hi && sb < n_qsc) ? static_cast<float>(__ldg(sc_hi_base + sb)) : 0.0f;

                if constexpr (BN_TILES <= 2) {
                    float grp_acc[BN_TILES][4];
                    #pragma unroll
                    for (int j = 0; j < BN_TILES; ++j) {
                        grp_acc[j][0] = 0.0f; grp_acc[j][1] = 0.0f; grp_acc[j][2] = 0.0f; grp_acc[j][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int grp = g_base + s;
                        if (grp >= n_grp64) break;
                        const int src_lane = g * 4 + s;
                        {
                            const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                            const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                            const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                            const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                            mma_global_x_unscaled(
                                unpack_vq8_mma_frag(qlo_x, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_x, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qlo_y, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_y, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                grp * 2 + 0, grp_acc);
                        }
                        {
                            const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                            const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                            const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                            const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                            mma_global_x_unscaled(
                                unpack_vq8_mma_frag(qlo_z, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_z, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qlo_w, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_w, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                grp * 2 + 1, grp_acc);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < BN_TILES; ++j) {
                        acc[j][0] = fmaf(sc_lo, grp_acc[j][0], acc[j][0]);
                        acc[j][1] = fmaf(sc_lo, grp_acc[j][1], acc[j][1]);
                        acc[j][2] = fmaf(sc_hi, grp_acc[j][2], acc[j][2]);
                        acc[j][3] = fmaf(sc_hi, grp_acc[j][3], acc[j][3]);
                    }
                } else {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int grp = g_base + s;
                        if (grp >= n_grp64) break;
                        const int src_lane = g * 4 + s;
                        {
                            const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                            const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                            const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                            const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                            mma_global_x(
                                unpack_vq8_mma_frag(qlo_x, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_x, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qlo_y, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_y, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                sc_lo, sc_hi, grp * 2 + 0);
                        }
                        {
                            const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                            const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                            const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                            const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                            mma_global_x(
                                unpack_vq8_mma_frag(qlo_z, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_z, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qlo_w, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                unpack_vq8_mma_frag(qhi_w, pair_shift, s4_shift, cb_hi, s_cb_u32),
                                sc_lo, sc_hi, grp * 2 + 1);
                        }
                    }
                }
            } else {
                const int sc0_i = g_base >> 1;
                const int sc1_i = sc0_i + 1;
                const float sc_lo0 = (valid_lo && sc0_i < n_qsc) ? static_cast<float>(__ldg(sc_lo_base + sc0_i)) : 0.0f;
                const float sc_hi0 = (valid_hi && sc0_i < n_qsc) ? static_cast<float>(__ldg(sc_hi_base + sc0_i)) : 0.0f;
                const float sc_lo1 = (valid_lo && sc1_i < n_qsc) ? static_cast<float>(__ldg(sc_lo_base + sc1_i)) : 0.0f;
                const float sc_hi1 = (valid_hi && sc1_i < n_qsc) ? static_cast<float>(__ldg(sc_hi_base + sc1_i)) : 0.0f;

                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int grp = g_base + s;
                    if (grp >= n_grp64) break;
                    const int src_lane = g * 4 + s;
                    const float sc_lo = (s < 2) ? sc_lo0 : sc_lo1;
                    const float sc_hi = (s < 2) ? sc_hi0 : sc_hi1;
                    {
                        const uint32_t qlo_x = __shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane);
                        const uint32_t qlo_y = __shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane);
                        const uint32_t qhi_x = __shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane);
                        const uint32_t qhi_y = __shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane);
                        mma_global_x(
                            unpack_vq8_mma_frag(qlo_x, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            unpack_vq8_mma_frag(qhi_x, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            unpack_vq8_mma_frag(qlo_y, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            unpack_vq8_mma_frag(qhi_y, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            sc_lo, sc_hi, grp * 2 + 0);
                    }
                    {
                        const uint32_t qlo_z = __shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane);
                        const uint32_t qlo_w = __shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane);
                        const uint32_t qhi_z = __shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane);
                        const uint32_t qhi_w = __shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane);
                        mma_global_x(
                            unpack_vq8_mma_frag(qlo_z, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            unpack_vq8_mma_frag(qhi_z, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            unpack_vq8_mma_frag(qlo_w, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            unpack_vq8_mma_frag(qhi_w, pair_shift, s4_shift, cb_hi, s_cb_u32),
                            sc_lo, sc_hi, grp * 2 + 1);
                    }
                }
            }
        }
    } else if constexpr (FMT == MuseFmt::Q3_G64) {
        const int n_grp64 = K >> 6;
        const uint4*    lo_lo_base = valid_lo ? (static_cast<const uint4*>(mat.p0)    + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint2*    hi_lo_base = valid_lo ? (static_cast<const uint2*>(mat.p1)    + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint32_t* sz_lo_base = valid_lo ? (static_cast<const uint32_t*>(mat.p2) + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint4*    lo_hi_base = valid_hi ? (static_cast<const uint4*>(mat.p0)    + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint2*    hi_hi_base = valid_hi ? (static_cast<const uint2*>(mat.p1)    + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : nullptr;
        const uint32_t* sz_hi_base = valid_hi ? (static_cast<const uint32_t*>(mat.p2) + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64)) : nullptr;

        auto mma_global_x_q3 = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                   float2 sz_lo, float2 sz_hi, int ks) {
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = j * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (tok_b < M_cur) {
                    const BlockQ8_1& bx = X_q8[static_cast<size_t>(tok_b) * static_cast<size_t>(n_q8) + ks];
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
                const float2 ds0 = (tok0 < M_cur) ? __ldg(reinterpret_cast<const float2*>(&X_q8[static_cast<size_t>(tok0) * static_cast<size_t>(n_q8) + ks].d)) : make_float2(0.0f, 0.0f);
                const float2 ds1 = (tok1 < M_cur) ? __ldg(reinterpret_cast<const float2*>(&X_q8[static_cast<size_t>(tok1) * static_cast<size_t>(n_q8) + ks].d)) : make_float2(0.0f, 0.0f);
                acc[j][0] = fmaf(sz_lo.x * ds0.x, __int2float_rn(c0), fmaf(sz_lo.y, ds0.y, acc[j][0]));
                acc[j][1] = fmaf(sz_lo.x * ds1.x, __int2float_rn(c1), fmaf(sz_lo.y, ds1.y, acc[j][1]));
                acc[j][2] = fmaf(sz_hi.x * ds0.x, __int2float_rn(c2), fmaf(sz_hi.y, ds0.y, acc[j][2]));
                acc[j][3] = fmaf(sz_hi.x * ds1.x, __int2float_rn(c3), fmaf(sz_hi.y, ds1.y, acc[j][3]));
            }
        };

        for (int g_base = wid * 4; g_base < n_grp64; g_base += 16) {
            const int g_ld  = g_base + t;
            const bool g_ok = (g_ld < n_grp64);
            uint4 lo_l_in = make_uint4(0u, 0u, 0u, 0u), lo_h_in = make_uint4(0u, 0u, 0u, 0u);
            uint2 hi_l_in = make_uint2(0u, 0u),         hi_h_in = make_uint2(0u, 0u);
            uint32_t sz_l_in = 0u, sz_h_in = 0u;
            if (g_ok) {
                if (valid_lo) { lo_l_in = ld_global_cs_u4(lo_lo_base + g_ld); hi_l_in = ld_global_cs_u2(hi_lo_base + g_ld); sz_l_in = ld_global_cs_u32(sz_lo_base + g_ld); }
                if (valid_hi) { lo_h_in = ld_global_cs_u4(lo_hi_base + g_ld); hi_h_in = ld_global_cs_u2(hi_hi_base + g_ld); sz_h_in = ld_global_cs_u32(sz_hi_base + g_ld); }
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int grp = g_base + s;
                if (grp >= n_grp64) break;
                const int src_lane = g * 4 + s;
                const float2 sz_lo = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, sz_l_in, src_lane));
                const float2 sz_hi = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, sz_h_in, src_lane));
                {
                    const uint32_t l_x = __shfl_sync(0xFFFFFFFFu, lo_l_in.x, src_lane);
                    const uint32_t l_y = __shfl_sync(0xFFFFFFFFu, lo_l_in.y, src_lane);
                    const uint32_t h_x = __shfl_sync(0xFFFFFFFFu, hi_l_in.x, src_lane);
                    const uint32_t L_x = __shfl_sync(0xFFFFFFFFu, lo_h_in.x, src_lane);
                    const uint32_t L_y = __shfl_sync(0xFFFFFFFFu, lo_h_in.y, src_lane);
                    const uint32_t H_x = __shfl_sync(0xFFFFFFFFu, hi_h_in.x, src_lane);
                    mma_global_x_q3(unpack_q3_mma_lo(l_x, h_x, t), unpack_q3_mma_lo(L_x, H_x, t),
                                    unpack_q3_mma_hi(l_y, h_x, t), unpack_q3_mma_hi(L_y, H_x, t),
                                    sz_lo, sz_hi, grp * 2 + 0);
                }
                {
                    const uint32_t l_z = __shfl_sync(0xFFFFFFFFu, lo_l_in.z, src_lane);
                    const uint32_t l_w = __shfl_sync(0xFFFFFFFFu, lo_l_in.w, src_lane);
                    const uint32_t h_y = __shfl_sync(0xFFFFFFFFu, hi_l_in.y, src_lane);
                    const uint32_t L_z = __shfl_sync(0xFFFFFFFFu, lo_h_in.z, src_lane);
                    const uint32_t L_w = __shfl_sync(0xFFFFFFFFu, lo_h_in.w, src_lane);
                    const uint32_t H_y = __shfl_sync(0xFFFFFFFFu, hi_h_in.y, src_lane);
                    mma_global_x_q3(unpack_q3_mma_lo(l_z, h_y, t), unpack_q3_mma_lo(L_z, H_y, t),
                                    unpack_q3_mma_hi(l_w, h_y, t), unpack_q3_mma_hi(L_w, H_y, t),
                                    sz_lo, sz_hi, grp * 2 + 1);
                }
            }
        }
    } else {
        const int n_sb = K >> 8;
        const uint4*    W_qs5_u4 = static_cast<const uint4*>(mat.p0);
        const uint32_t* W_qtail  = static_cast<const uint32_t*>(mat.p1);
        const uint32_t* W_d01    = static_cast<const uint32_t*>(mat.p2);
        const int l0 = g * 4 + 0, l1 = g * 4 + 1, l2 = g * 4 + 2, l3 = g * 4 + 3;
        const uint32_t bshift = static_cast<uint32_t>(t * 8);

        for (int sb = wid; sb < n_sb; sb += 4) {
            const size_t sb_lo = static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + static_cast<size_t>(sb);
            const size_t sb_hi = static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + static_cast<size_t>(sb);

            uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
            if (t < 3) {
                if (valid_lo) v_lo = ld_global_cs_u4(W_qs5_u4 + sb_lo * 3u + static_cast<size_t>(t));
                if (valid_hi) v_hi = ld_global_cs_u4(W_qs5_u4 + sb_hi * 3u + static_cast<size_t>(t));
            } else {
                if (valid_lo) { v_lo.x = ld_global_cs_u32(W_qtail + sb_lo); v_lo.y = ld_global_cs_u32(W_d01 + sb_lo); }
                if (valid_hi) { v_hi.x = ld_global_cs_u32(W_qtail + sb_hi); v_hi.y = ld_global_cs_u32(W_d01 + sb_hi); }
            }

            const uint32_t qt_lo  = __shfl_sync(0xFFFFFFFFu, v_lo.x, l3);
            const uint32_t qt_hi  = __shfl_sync(0xFFFFFFFFu, v_hi.x, l3);
            const float2   d01_lo = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, v_lo.y, l3));
            const float2   d01_hi = unpack_half2_raw(__shfl_sync(0xFFFFFFFFu, v_hi.y, l3));

            auto run_half_g = [&](int h,
                                  uint32_t u0_lo, uint32_t u1_lo, uint32_t u2_lo, uint32_t u3_lo, uint32_t u4_lo, uint32_t u5_lo,
                                  uint32_t u0_hi, uint32_t u1_hi, uint32_t u2_hi, uint32_t u3_hi, uint32_t u4_hi, uint32_t u5_hi,
                                  uint32_t tail_lo, uint32_t tail_hi, float sc_lo, float sc_hi) {
                const int ks_base = sb * 8 + h * 4;
                mma_global_x(s_lut.tq1.lo4[(u0_lo >> bshift) & 0xFFu], s_lut.tq1.lo4[(u0_hi >> bshift) & 0xFFu],
                             s_lut.tq1.lo4[(u1_lo >> bshift) & 0xFFu], s_lut.tq1.lo4[(u1_hi >> bshift) & 0xFFu], sc_lo, sc_hi, ks_base + 0);
                mma_global_x(s_lut.tq1.lo4[(u2_lo >> bshift) & 0xFFu], s_lut.tq1.lo4[(u2_hi >> bshift) & 0xFFu],
                             s_lut.tq1.lo4[(u3_lo >> bshift) & 0xFFu], s_lut.tq1.lo4[(u3_hi >> bshift) & 0xFFu], sc_lo, sc_hi, ks_base + 1);
                mma_global_x(s_lut.tq1.lo4[(u4_lo >> bshift) & 0xFFu], s_lut.tq1.lo4[(u4_hi >> bshift) & 0xFFu],
                             s_lut.tq1.lo4[(u5_lo >> bshift) & 0xFFu], s_lut.tq1.lo4[(u5_hi >> bshift) & 0xFFu], sc_lo, sc_hi, ks_base + 2);
                const uint32_t ua_lo = (t == 0) ? u0_lo : ((t == 1) ? u1_lo : ((t == 2) ? u2_lo : u3_lo));
                const uint32_t ua_hi = (t == 0) ? u0_hi : ((t == 1) ? u1_hi : ((t == 2) ? u2_hi : u3_hi));
                const uint32_t a0 = pack_t4_u32(ua_lo, s_lut.tq1.t4);
                const uint32_t a1 = pack_t4_u32(ua_hi, s_lut.tq1.t4);
                uint32_t a2, a3;
                if (t < 2) {
                    a2 = pack_t4_u32((t == 0) ? u4_lo : u5_lo, s_lut.tq1.t4);
                    a3 = pack_t4_u32((t == 0) ? u4_hi : u5_hi, s_lut.tq1.t4);
                } else {
                    const uint32_t sh = static_cast<uint32_t>((t - 2) * 2);
                    a2 = ptx_prmt_trit((tail_lo >> sh) & 0x3333u);
                    a3 = ptx_prmt_trit((tail_hi >> sh) & 0x3333u);
                }
                mma_global_x(a0, a1, a2, a3, sc_lo, sc_hi, ks_base + 3);
            };

            run_half_g(0,
                __shfl_sync(0xFFFFFFFFu, v_lo.x, l0), __shfl_sync(0xFFFFFFFFu, v_lo.y, l0),
                __shfl_sync(0xFFFFFFFFu, v_lo.z, l0), __shfl_sync(0xFFFFFFFFu, v_lo.w, l0),
                __shfl_sync(0xFFFFFFFFu, v_lo.x, l1), __shfl_sync(0xFFFFFFFFu, v_lo.y, l1),
                __shfl_sync(0xFFFFFFFFu, v_hi.x, l0), __shfl_sync(0xFFFFFFFFu, v_hi.y, l0),
                __shfl_sync(0xFFFFFFFFu, v_hi.z, l0), __shfl_sync(0xFFFFFFFFu, v_hi.w, l0),
                __shfl_sync(0xFFFFFFFFu, v_hi.x, l1), __shfl_sync(0xFFFFFFFFu, v_hi.y, l1),
                qt_lo & 0xFFFFu, qt_hi & 0xFFFFu, d01_lo.x, d01_hi.x);
            run_half_g(1,
                __shfl_sync(0xFFFFFFFFu, v_lo.z, l1), __shfl_sync(0xFFFFFFFFu, v_lo.w, l1),
                __shfl_sync(0xFFFFFFFFu, v_lo.x, l2), __shfl_sync(0xFFFFFFFFu, v_lo.y, l2),
                __shfl_sync(0xFFFFFFFFu, v_lo.z, l2), __shfl_sync(0xFFFFFFFFu, v_lo.w, l2),
                __shfl_sync(0xFFFFFFFFu, v_hi.z, l1), __shfl_sync(0xFFFFFFFFu, v_hi.w, l1),
                __shfl_sync(0xFFFFFFFFu, v_hi.x, l2), __shfl_sync(0xFFFFFFFFu, v_hi.y, l2),
                __shfl_sync(0xFFFFFFFFu, v_hi.z, l2), __shfl_sync(0xFFFFFFFFu, v_hi.w, l2),
                qt_lo >> 16, qt_hi >> 16, d01_lo.y, d01_hi.y);
        }
    }

    __shared__ float s_part[4][BN_TILES * 8][16];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int t0 = j * 8 + t * 2;
        s_part[wid][t0][g]         = acc[j][0];
        s_part[wid][t0 + 1][g]     = acc[j][1];
        s_part[wid][t0][g + 8]     = acc[j][2];
        s_part[wid][t0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();

    const int total_out = M_cur * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        const int tok = idx >> 4;
        const int r   = idx & 15;
        const int out_row = row_base + r;
        if (out_row < N) {
            float val = s_part[0][tok][r] + s_part[1][tok][r] + s_part[2][tok][r] + s_part[3][tok][r];
            if constexpr (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128) {
                val *= __ldg(static_cast<const float*>(mat.p3) + out_row);
            }
            if constexpr (FUSED_LOGIT_EPILOGUE) {
                val = apply_logit_epilogue(val, inv_cap, softcap);
            }
            Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(out_row)] = val;
        }
    }
}

// ============================================================================
// 6. M=1 Ultra-Fast GEMVs (Q2_LM64/128, TQ1_256, VQ8_256/128) & Fused Q+Gate+K+V
// ============================================================================
template <bool IS_LM128, bool USE_SMEM, bool FUSED_LOGIT_EPILOGUE = false>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_q2_m1(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K,
    float inv_cap = 1.0f,
    float softcap = 0.0f) {
    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);

    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + wid * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_r1 = (row1 < N);

    const int n_grp64 = K >> 6;
    const int n_sc    = IS_LM128 ? (K >> 7) : n_grp64;

    const uint4*  r0_qs = W_qs + static_cast<size_t>(row0) * static_cast<size_t>(n_grp64);
    const __half* r0_sc = W_sc + static_cast<size_t>(row0) * static_cast<size_t>(n_sc);
    const uint4*  r1_qs = has_r1 ? (W_qs + static_cast<size_t>(row1) * static_cast<size_t>(n_grp64)) : r0_qs;
    const __half* r1_sc = has_r1 ? (W_sc + static_cast<size_t>(row1) * static_cast<size_t>(n_sc))    : r0_sc;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int g = lane; g < n_grp64; g += 32) {
        const BlockQ8_1& bx0 = x_base[g * 2 + 0];
        const BlockQ8_1& bx1 = x_base[g * 2 + 1];
        const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
        const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
        const float xd0 = bx0.d;
        const float xd1 = bx1.d;
        const int sc_i = IS_LM128 ? (g >> 1) : g;

        const uint4 q0 = ld_global_cs_u4(r0_qs + g);
        const float s0 = ld_half_cs_f32(r0_sc + sc_i);
        int d0a = dot_q2_u32_x4(q0.x, xw0 + 0, 0);
        d0a     = dot_q2_u32_x4(q0.y, xw0 + 4, d0a);
        int d0b = dot_q2_u32_x4(q0.z, xw1 + 0, 0);
        d0b     = dot_q2_u32_x4(q0.w, xw1 + 4, d0b);
        acc0 = fmaf(s0, fmaf(xd0, __int2float_rn(d0a), xd1 * __int2float_rn(d0b)), acc0);

        if (has_r1) {
            const uint4 q1 = ld_global_cs_u4(r1_qs + g);
            const float s1 = ld_half_cs_f32(r1_sc + sc_i);
            int d1a = dot_q2_u32_x4(q1.x, xw0 + 0, 0);
            d1a     = dot_q2_u32_x4(q1.y, xw0 + 4, d1a);
            int d1b = dot_q2_u32_x4(q1.z, xw1 + 0, 0);
            d1b     = dot_q2_u32_x4(q1.w, xw1 + 4, d1b);
            acc1 = fmaf(s1, fmaf(xd0, __int2float_rn(d1a), xd1 * __int2float_rn(d1b)), acc1);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) {
        Y[row0] = FUSED_LOGIT_EPILOGUE ? apply_logit_epilogue(acc0, inv_cap, softcap) : acc0;
    }
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            Y[row1] = FUSED_LOGIT_EPILOGUE ? apply_logit_epilogue(acc1, inv_cap, softcap) : acc1;
        }
    }
}

template <int GROUP_SIZE, bool USE_SMEM, bool FUSED_LOGIT_EPILOGUE = false>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_vq8_m1(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes_u4,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_row_sc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K,
    float inv_cap = 1.0f,
    float softcap = 0.0f) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint2 s_cb[256];

    load_vq8_codebook_u2_smem(W_cb, s_cb);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + wid * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_r1 = (row1 < N);

    constexpr int SC_SHIFT = (GROUP_SIZE == 256) ? 2 : 1;
    const int n_grp64 = K >> 6;
    const int n_qsc   = K / GROUP_SIZE;

    const uint4*   r0_codes = W_codes_u4 + static_cast<size_t>(row0) * static_cast<size_t>(n_grp64);
    const uint8_t* r0_qsc   = W_qsc      + static_cast<size_t>(row0) * static_cast<size_t>(n_qsc);
    const uint4*   r1_codes = has_r1 ? (W_codes_u4 + static_cast<size_t>(row1) * static_cast<size_t>(n_grp64)) : r0_codes;
    const uint8_t* r1_qsc   = has_r1 ? (W_qsc      + static_cast<size_t>(row1) * static_cast<size_t>(n_qsc))   : r0_qsc;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int g = lane; g < n_grp64; g += 32) {
        const BlockQ8_1& bx0 = x_base[g * 2 + 0];
        const BlockQ8_1& bx1 = x_base[g * 2 + 1];
        const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
        const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
        const float xd0 = bx0.d;
        const float xd1 = bx1.d;
        const int sc_i = g >> SC_SHIFT;

        const uint4 q0 = ld_global_cs_u4(r0_codes + g);
        const float s0 = static_cast<float>(__ldg(r0_qsc + sc_i));
        int d0a = dot_vq8_pair(q0.x, xw0 + 0, 0, s_cb);
        d0a     = dot_vq8_pair(q0.y, xw0 + 4, d0a, s_cb);
        int d0b = dot_vq8_pair(q0.z, xw1 + 0, 0, s_cb);
        d0b     = dot_vq8_pair(q0.w, xw1 + 4, d0b, s_cb);
        acc0 = fmaf(s0, fmaf(xd0, __int2float_rn(d0a), xd1 * __int2float_rn(d0b)), acc0);

        if (has_r1) {
            const uint4 q1 = ld_global_cs_u4(r1_codes + g);
            const float s1 = static_cast<float>(__ldg(r1_qsc + sc_i));
            int d1a = dot_vq8_pair(q1.x, xw0 + 0, 0, s_cb);
            d1a     = dot_vq8_pair(q1.y, xw0 + 4, d1a, s_cb);
            int d1b = dot_vq8_pair(q1.z, xw1 + 0, 0, s_cb);
            d1b     = dot_vq8_pair(q1.w, xw1 + 4, d1b, s_cb);
            acc1 = fmaf(s1, fmaf(xd0, __int2float_rn(d1a), xd1 * __int2float_rn(d1b)), acc1);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) {
        const float v0 = acc0 * __ldg(W_row_sc + row0);
        Y[row0] = FUSED_LOGIT_EPILOGUE ? apply_logit_epilogue(v0, inv_cap, softcap) : v0;
    }
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            const float v1 = acc1 * __ldg(W_row_sc + row1);
            Y[row1] = FUSED_LOGIT_EPILOGUE ? apply_logit_epilogue(v1, inv_cap, softcap) : v1;
        }
    }
}

template <bool USE_SMEM, bool FUSED_LOGIT_EPILOGUE = false>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_tq1_256_m1(
    const uint8_t* __restrict__ W_qs5,
    const uint32_t* __restrict__ W_qtail,
    const uint32_t* __restrict__ W_d01,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K,
    float inv_cap = 1.0f,
    float softcap = 0.0f) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint32_t s_lo4[256];
    __shared__ uint8_t  s_t4[256];
    init_tq1_smem_lut(s_lo4, s_t4);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + wid * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_r1 = (row1 < N);

    const int n_sb   = K >> 8;
    const int n_half = K >> 7;
    const size_t sb_off0 = static_cast<size_t>(row0) * static_cast<size_t>(n_sb);
    const size_t sb_off1 = has_r1 ? (static_cast<size_t>(row1) * static_cast<size_t>(n_sb)) : sb_off0;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int hi = lane; hi < n_half; hi += 32) {
        const int sb = hi >> 1;
        const int h  = hi & 1;
        const BlockQ8_1* bx = x_base + hi * 4;

        {
            const size_t g_sb = sb_off0 + static_cast<size_t>(sb);
            const uint2* qs5_h = reinterpret_cast<const uint2*>(W_qs5 + g_sb * 48u + static_cast<size_t>(h) * 24u);
            const uint32_t qt = ld_global_cs_u32(W_qtail + g_sb);
            const uint32_t tail_h = h ? (qt >> 16) : (qt & 0xFFFFu);
            const float2 d01 = unpack_half2_raw(ld_global_cs_u32(W_d01 + g_sb));
            acc0 += dot_tq1_half128_x_q8(qs5_h, tail_h, h ? d01.y : d01.x, bx, s_lo4, s_t4);
        }
        if (has_r1) {
            const size_t g_sb = sb_off1 + static_cast<size_t>(sb);
            const uint2* qs5_h = reinterpret_cast<const uint2*>(W_qs5 + g_sb * 48u + static_cast<size_t>(h) * 24u);
            const uint32_t qt = ld_global_cs_u32(W_qtail + g_sb);
            const uint32_t tail_h = h ? (qt >> 16) : (qt & 0xFFFFu);
            const float2 d01 = unpack_half2_raw(ld_global_cs_u32(W_d01 + g_sb));
            acc1 += dot_tq1_half128_x_q8(qs5_h, tail_h, h ? d01.y : d01.x, bx, s_lo4, s_t4);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) {
        Y[row0] = FUSED_LOGIT_EPILOGUE ? apply_logit_epilogue(acc0, inv_cap, softcap) : acc0;
    }
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            Y[row1] = FUSED_LOGIT_EPILOGUE ? apply_logit_epilogue(acc1, inv_cap, softcap) : acc1;
        }
    }
}

// Unified single-row M=1 dot helper supporting ALL 7 formats (Q2, TQ1, Q4, Q3, VQ8_256, VQ8_128)
template <MuseFmt FMT>
__device__ __forceinline__ float warp_dot_row_m1(
    const MuseMatrixPtrs& mat,
    int row,
    const BlockQ8_1* __restrict__ x_base,
    int K,
    int lane,
    const void* __restrict__ s_lut0,     // s_lo4 (TQ1) or uint2 s_cb (VQ8)
    const uint8_t* __restrict__ s_t4) {  // s_t4 (TQ1 only)
    float acc = 0.0f;
    if constexpr (FMT == MuseFmt::Q2_LM64 || FMT == MuseFmt::Q2_LM128) {
        constexpr bool IS_LM128 = (FMT == MuseFmt::Q2_LM128);
        const int n_grp64 = K >> 6;
        const int n_sc    = IS_LM128 ? (K >> 7) : n_grp64;
        const uint4*  rqs = static_cast<const uint4*>(mat.p0)  + static_cast<size_t>(row) * static_cast<size_t>(n_grp64);
        const __half* rsc = static_cast<const __half*>(mat.p1) + static_cast<size_t>(row) * static_cast<size_t>(n_sc);
        for (int g = lane; g < n_grp64; g += 32) {
            const uint4 q = ld_global_cs_u4(rqs + g);
            const float s = ld_half_cs_f32(rsc + (IS_LM128 ? (g >> 1) : g));
            const BlockQ8_1& bx0 = x_base[g * 2 + 0];
            const BlockQ8_1& bx1 = x_base[g * 2 + 1];
            const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
            const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
            int d0 = dot_q2_u32_x4(q.x, xw0 + 0, 0);
            d0     = dot_q2_u32_x4(q.y, xw0 + 4, d0);
            int d1 = dot_q2_u32_x4(q.z, xw1 + 0, 0);
            d1     = dot_q2_u32_x4(q.w, xw1 + 4, d1);
            acc = fmaf(s, fmaf(bx0.d, __int2float_rn(d0), bx1.d * __int2float_rn(d1)), acc);
        }
        return warp_sum_f32(acc);
    } else if constexpr (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128) {
        constexpr int SC_SHIFT = (FMT == MuseFmt::VQ8_256) ? 2 : 1;
        const int n_grp64 = K >> 6;
        const int n_qsc   = (FMT == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
        const uint4*   rcodes = static_cast<const uint4*>(mat.p1)   + static_cast<size_t>(row) * static_cast<size_t>(n_grp64);
        const uint8_t* rqsc   = static_cast<const uint8_t*>(mat.p2) + static_cast<size_t>(row) * static_cast<size_t>(n_qsc);
        const uint2*   s_cb   = static_cast<const uint2*>(s_lut0);
        for (int g = lane; g < n_grp64; g += 32) {
            const uint4 q = ld_global_cs_u4(rcodes + g);
            const float s = static_cast<float>(__ldg(rqsc + (g >> SC_SHIFT)));
            const BlockQ8_1& bx0 = x_base[g * 2 + 0];
            const BlockQ8_1& bx1 = x_base[g * 2 + 1];
            const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
            const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
            int d0 = dot_vq8_pair(q.x, xw0 + 0, 0, s_cb);
            d0     = dot_vq8_pair(q.y, xw0 + 4, d0, s_cb);
            int d1 = dot_vq8_pair(q.z, xw1 + 0, 0, s_cb);
            d1     = dot_vq8_pair(q.w, xw1 + 4, d1, s_cb);
            acc = fmaf(s, fmaf(bx0.d, __int2float_rn(d0), bx1.d * __int2float_rn(d1)), acc);
        }
        return warp_sum_f32(acc) * __ldg(static_cast<const float*>(mat.p3) + row);
    } else if constexpr (FMT == MuseFmt::TQ1_256) {
        const int n_sb   = K >> 8;
        const int n_half = K >> 7;
        const size_t sb_off = static_cast<size_t>(row) * static_cast<size_t>(n_sb);
        const uint8_t*  qs5   = static_cast<const uint8_t*>(mat.p0);
        const uint32_t* qtail = static_cast<const uint32_t*>(mat.p1);
        const uint32_t* d01p  = static_cast<const uint32_t*>(mat.p2);
        const uint32_t* s_lo4 = static_cast<const uint32_t*>(s_lut0);
        for (int hi = lane; hi < n_half; hi += 32) {
            const int sb = hi >> 1;
            const int h  = hi & 1;
            const size_t g_sb = sb_off + static_cast<size_t>(sb);
            const uint2* qs5_h = reinterpret_cast<const uint2*>(qs5 + g_sb * 48u + static_cast<size_t>(h) * 24u);
            const uint32_t qt = ld_global_cs_u32(qtail + g_sb);
            const uint32_t tail_h = h ? (qt >> 16) : (qt & 0xFFFFu);
            const float2 d01 = unpack_half2_raw(ld_global_cs_u32(d01p + g_sb));
            acc += dot_tq1_half128_x_q8(qs5_h, tail_h, h ? d01.y : d01.x, x_base + hi * 4, s_lo4, s_t4);
        }
        return warp_sum_f32(acc);
    } else if constexpr (FMT == MuseFmt::Q4_G32) {
        const int n_grp32 = K >> 5;
        const uint4*  rqs = static_cast<const uint4*>(mat.p0)  + static_cast<size_t>(row) * static_cast<size_t>(n_grp32);
        const __half* rsc = static_cast<const __half*>(mat.p1) + static_cast<size_t>(row) * static_cast<size_t>(n_grp32);
        for (int g = lane; g < n_grp32; g += 32) {
            const uint4 q = ld_global_cs_u4(rqs + g);
            const float wd = ld_half_cs_f32(rsc + g);
            const BlockQ8_1& bx = x_base[g];
            const int* xw = reinterpret_cast<const int*>(bx.qs);
            int dot = ptx_dp4a_s32(ptx_lop3_and(q.x, 0x0F0F0F0Fu), xw[0], 0);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.y, 0x0F0F0F0Fu), xw[1], dot);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.z, 0x0F0F0F0Fu), xw[2], dot);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.w, 0x0F0F0F0Fu), xw[3], dot);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu), xw[4], dot);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu), xw[5], dot);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu), xw[6], dot);
            dot     = ptx_dp4a_s32(ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu), xw[7], dot);
            acc = fmaf(wd, fmaf(bx.d, __int2float_rn(dot), -8.0f * bx.s), acc);
        }
        return warp_sum_f32(acc);
    } else {
        const int n_grp64 = K >> 6;
        const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(n_grp64);
        const uint4*    rlo = static_cast<const uint4*>(mat.p0)    + row_off;
        const uint2*    rhi = static_cast<const uint2*>(mat.p1)    + row_off;
        const uint32_t* rsz = static_cast<const uint32_t*>(mat.p2) + row_off;
        for (int g = lane; g < n_grp64; g += 32) {
            const uint4  lo = ld_global_cs_u4(rlo + g);
            const uint2  hi = ld_global_cs_u2(rhi + g);
            const float2 sz = unpack_half2_raw(ld_global_cs_u32(rsz + g));
            const BlockQ8_1& bx0 = x_base[g * 2 + 0];
            const BlockQ8_1& bx1 = x_base[g * 2 + 1];
            const int d0 = dot_q3_32_x_q8_hn(lo.x, lo.y, hi.x, reinterpret_cast<const int*>(bx0.qs));
            const int d1 = dot_q3_32_x_q8_hn(lo.z, lo.w, hi.y, reinterpret_cast<const int*>(bx1.qs));
            const float prod = fmaf(bx0.d, __int2float_rn(d0), bx1.d * __int2float_rn(d1));
            acc = fmaf(sz.x, prod, fmaf(sz.y, bx0.s + bx1.s, acc));
        }
        return warp_sum_f32(acc);
    }
}

// Generic M=1 Hot-Logits kernel (used for Q3_G64 / Q4_G32 hot_logits)
template <MuseFmt FMT, bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_matmul_hot_logits_generic_m1(
    MuseMatrixPtrs mat,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K,
    float inv_cap,
    float softcap) {
    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + wid * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    const float v0 = warp_dot_row_m1<FMT>(mat, row0, x_base, K, lane, nullptr, nullptr);
    if (lane == 0) Y[row0] = apply_logit_epilogue(v0, inv_cap, softcap);
    if (row1 < N) {
        const float v1 = warp_dot_row_m1<FMT>(mat, row1, x_base, K, lane, nullptr, nullptr);
        if (lane == 0) Y[row1] = apply_logit_epilogue(v1, inv_cap, softcap);
    }
}

// Single-Launch M=1 Fused Q + Gate + K + V Kernel (supports Q2, TQ1, Q4, Q3, VQ8_256, VQ8_128!)
struct QkvgProjDesc {
    MuseMatrixPtrs mat;
    float*         Y;
    int            N;
    int            cta_end;
    MuseFmt        fmt;
};

struct QkvgPack {
    QkvgProjDesc p[4];
};

template <bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_matmul_muse_qkvg_m1(
    QkvgPack pack,
    const BlockQ8_1* __restrict__ X_q8,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        uint2 cb[256];
    } s_lut;

    const int bx_id = static_cast<int>(blockIdx.x);
    int pi = 3;
    int local_cta = bx_id;
    if (bx_id < pack.p[0].cta_end) {
        pi = 0; local_cta = bx_id;
    } else if (bx_id < pack.p[1].cta_end) {
        pi = 1; local_cta = bx_id - pack.p[0].cta_end;
    } else if (bx_id < pack.p[2].cta_end) {
        pi = 2; local_cta = bx_id - pack.p[1].cta_end;
    } else {
        pi = 3; local_cta = bx_id - pack.p[2].cta_end;
    }

    const QkvgProjDesc proj = pack.p[pi];
    const bool is_vq8 = (proj.fmt == MuseFmt::VQ8_256 || proj.fmt == MuseFmt::VQ8_128);
    if (proj.fmt == MuseFmt::TQ1_256) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
    } else if (is_vq8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(proj.mat.p0), s_lut.cb);
    }

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    if (USE_SMEM || proj.fmt == MuseFmt::TQ1_256 || is_vq8) {
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = local_cta * 8 + wid * 2;
    const int row1 = row0 + 1;
    if (row0 >= proj.N) return;
    const bool has_r1 = (row1 < proj.N);
    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    switch (proj.fmt) {
        case MuseFmt::Q2_LM64:
        case MuseFmt::Q2_LM128: {
            const bool is_128 = (proj.fmt == MuseFmt::Q2_LM128);
            const int n_grp64 = K >> 6;
            const int n_sc    = is_128 ? (K >> 7) : n_grp64;
            const uint4*  r0_qs = static_cast<const uint4*>(proj.mat.p0)  + static_cast<size_t>(row0) * static_cast<size_t>(n_grp64);
            const __half* r0_sc = static_cast<const __half*>(proj.mat.p1) + static_cast<size_t>(row0) * static_cast<size_t>(n_sc);
            const uint4*  r1_qs = has_r1 ? (static_cast<const uint4*>(proj.mat.p0)  + static_cast<size_t>(row1) * static_cast<size_t>(n_grp64)) : r0_qs;
            const __half* r1_sc = has_r1 ? (static_cast<const __half*>(proj.mat.p1) + static_cast<size_t>(row1) * static_cast<size_t>(n_sc))    : r0_sc;
            for (int g = lane; g < n_grp64; g += 32) {
                const BlockQ8_1& bx0 = x_base[g * 2 + 0];
                const BlockQ8_1& bx1 = x_base[g * 2 + 1];
                const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
                const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
                const float xd0 = bx0.d, xd1 = bx1.d;
                const int sc_i = is_128 ? (g >> 1) : g;

                const uint4 q0 = ld_global_cs_u4(r0_qs + g);
                const float s0 = ld_half_cs_f32(r0_sc + sc_i);
                int d0a = dot_q2_u32_x4(q0.x, xw0 + 0, 0);
                d0a     = dot_q2_u32_x4(q0.y, xw0 + 4, d0a);
                int d0b = dot_q2_u32_x4(q0.z, xw1 + 0, 0);
                d0b     = dot_q2_u32_x4(q0.w, xw1 + 4, d0b);
                acc0 = fmaf(s0, fmaf(xd0, __int2float_rn(d0a), xd1 * __int2float_rn(d0b)), acc0);

                if (has_r1) {
                    const uint4 q1 = ld_global_cs_u4(r1_qs + g);
                    const float s1 = ld_half_cs_f32(r1_sc + sc_i);
                    int d1a = dot_q2_u32_x4(q1.x, xw0 + 0, 0);
                    d1a     = dot_q2_u32_x4(q1.y, xw0 + 4, d1a);
                    int d1b = dot_q2_u32_x4(q1.z, xw1 + 0, 0);
                    d1b     = dot_q2_u32_x4(q1.w, xw1 + 4, d1b);
                    acc1 = fmaf(s1, fmaf(xd0, __int2float_rn(d1a), xd1 * __int2float_rn(d1b)), acc1);
                }
            }
            acc0 = warp_sum_f32(acc0);
            if (has_r1) acc1 = warp_sum_f32(acc1);
            break;
        }
        case MuseFmt::VQ8_256:
        case MuseFmt::VQ8_128: {
            const int sc_shift = (proj.fmt == MuseFmt::VQ8_256) ? 2 : 1;
            const int n_grp64 = K >> 6;
            const int n_qsc   = (proj.fmt == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
            const uint4*   r0_c = static_cast<const uint4*>(proj.mat.p1)   + static_cast<size_t>(row0) * static_cast<size_t>(n_grp64);
            const uint8_t* r0_s = static_cast<const uint8_t*>(proj.mat.p2) + static_cast<size_t>(row0) * static_cast<size_t>(n_qsc);
            const uint4*   r1_c = has_r1 ? (static_cast<const uint4*>(proj.mat.p1)   + static_cast<size_t>(row1) * static_cast<size_t>(n_grp64)) : r0_c;
            const uint8_t* r1_s = has_r1 ? (static_cast<const uint8_t*>(proj.mat.p2) + static_cast<size_t>(row1) * static_cast<size_t>(n_qsc))   : r0_s;
            for (int g = lane; g < n_grp64; g += 32) {
                const BlockQ8_1& bx0 = x_base[g * 2 + 0];
                const BlockQ8_1& bx1 = x_base[g * 2 + 1];
                const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
                const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
                const float xd0 = bx0.d, xd1 = bx1.d;
                const int sc_i = g >> sc_shift;

                const uint4 q0 = ld_global_cs_u4(r0_c + g);
                const float s0 = static_cast<float>(__ldg(r0_s + sc_i));
                int d0a = dot_vq8_pair(q0.x, xw0 + 0, 0, s_lut.cb);
                d0a     = dot_vq8_pair(q0.y, xw0 + 4, d0a, s_lut.cb);
                int d0b = dot_vq8_pair(q0.z, xw1 + 0, 0, s_lut.cb);
                d0b     = dot_vq8_pair(q0.w, xw1 + 4, d0b, s_lut.cb);
                acc0 = fmaf(s0, fmaf(xd0, __int2float_rn(d0a), xd1 * __int2float_rn(d0b)), acc0);

                if (has_r1) {
                    const uint4 q1 = ld_global_cs_u4(r1_c + g);
                    const float s1 = static_cast<float>(__ldg(r1_s + sc_i));
                    int d1a = dot_vq8_pair(q1.x, xw0 + 0, 0, s_lut.cb);
                    d1a     = dot_vq8_pair(q1.y, xw0 + 4, d1a, s_lut.cb);
                    int d1b = dot_vq8_pair(q1.z, xw1 + 0, 0, s_lut.cb);
                    d1b     = dot_vq8_pair(q1.w, xw1 + 4, d1b, s_lut.cb);
                    acc1 = fmaf(s1, fmaf(xd0, __int2float_rn(d1a), xd1 * __int2float_rn(d1b)), acc1);
                }
            }
            const float* row_sc = static_cast<const float*>(proj.mat.p3);
            acc0 = warp_sum_f32(acc0) * __ldg(row_sc + row0);
            if (has_r1) acc1 = warp_sum_f32(acc1) * __ldg(row_sc + row1);
            break;
        }
        case MuseFmt::TQ1_256: {
            acc0 = warp_dot_row_m1<MuseFmt::TQ1_256>(proj.mat, row0, x_base, K, lane, s_lut.tq1.lo4, s_lut.tq1.t4);
            if (has_r1) acc1 = warp_dot_row_m1<MuseFmt::TQ1_256>(proj.mat, row1, x_base, K, lane, s_lut.tq1.lo4, s_lut.tq1.t4);
            break;
        }
        case MuseFmt::Q4_G32: {
            const int n_grp32 = K >> 5;
            const uint4*  r0_qs = static_cast<const uint4*>(proj.mat.p0)  + static_cast<size_t>(row0) * static_cast<size_t>(n_grp32);
            const __half* r0_sc = static_cast<const __half*>(proj.mat.p1) + static_cast<size_t>(row0) * static_cast<size_t>(n_grp32);
            const uint4*  r1_qs = has_r1 ? (static_cast<const uint4*>(proj.mat.p0)  + static_cast<size_t>(row1) * static_cast<size_t>(n_grp32)) : r0_qs;
            const __half* r1_sc = has_r1 ? (static_cast<const __half*>(proj.mat.p1) + static_cast<size_t>(row1) * static_cast<size_t>(n_grp32)) : r0_sc;
            for (int g = lane; g < n_grp32; g += 32) {
                const BlockQ8_1& bx = x_base[g];
                const int* xw = reinterpret_cast<const int*>(bx.qs);
                const float xd = bx.d, xs = bx.s;

                const uint4 q0 = ld_global_cs_u4(r0_qs + g);
                const float s0 = ld_half_cs_f32(r0_sc + g);
                int d0 = ptx_dp4a_s32(ptx_lop3_and(q0.x, 0x0F0F0F0Fu), xw[0], 0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.y, 0x0F0F0F0Fu), xw[1], d0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.z, 0x0F0F0F0Fu), xw[2], d0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.w, 0x0F0F0F0Fu), xw[3], d0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.x >> 4, 0x0F0F0F0Fu), xw[4], d0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.y >> 4, 0x0F0F0F0Fu), xw[5], d0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.z >> 4, 0x0F0F0F0Fu), xw[6], d0);
                d0     = ptx_dp4a_s32(ptx_lop3_and(q0.w >> 4, 0x0F0F0F0Fu), xw[7], d0);
                acc0 = fmaf(s0, fmaf(xd, __int2float_rn(d0), -8.0f * xs), acc0);

                if (has_r1) {
                    const uint4 q1 = ld_global_cs_u4(r1_qs + g);
                    const float s1 = ld_half_cs_f32(r1_sc + g);
                    int d1 = ptx_dp4a_s32(ptx_lop3_and(q1.x, 0x0F0F0F0Fu), xw[0], 0);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.y, 0x0F0F0F0Fu), xw[1], d1);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.z, 0x0F0F0F0Fu), xw[2], d1);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.w, 0x0F0F0F0Fu), xw[3], d1);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.x >> 4, 0x0F0F0F0Fu), xw[4], d1);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.y >> 4, 0x0F0F0F0Fu), xw[5], d1);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.z >> 4, 0x0F0F0F0Fu), xw[6], d1);
                    d1     = ptx_dp4a_s32(ptx_lop3_and(q1.w >> 4, 0x0F0F0F0Fu), xw[7], d1);
                    acc1 = fmaf(s1, fmaf(xd, __int2float_rn(d1), -8.0f * xs), acc1);
                }
            }
            acc0 = warp_sum_f32(acc0);
            if (has_r1) acc1 = warp_sum_f32(acc1);
            break;
        }
        case MuseFmt::Q3_G64: {
            acc0 = warp_dot_row_m1<MuseFmt::Q3_G64>(proj.mat, row0, x_base, K, lane, nullptr, nullptr);
            if (has_r1) acc1 = warp_dot_row_m1<MuseFmt::Q3_G64>(proj.mat, row1, x_base, K, lane, nullptr, nullptr);
            break;
        }
    }

    if (lane == 0) {
        proj.Y[row0] = acc0;
        if (has_r1) proj.Y[row1] = acc1;
    }
}

// ============================================================================
// 7. Fused FFN Gate + Up + SwiGLU (+ Optional WHT-64 -> BlockQ8_1)
//    Supports ALL combinations of Q2_LM64, Q2_LM128, TQ1_256, VQ8_256, VQ8_128!
//    - Separate uint2 s_cb_g[256] & uint2 s_cb_u[256] (1 LDS.64 / 8 weights, 0 smask)!
// ============================================================================
template <MuseFmt FMT, bool APPLY_WHT64, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_gate_up_swiglu_m1_same(
    MuseMatrixPtrs mat_g,
    MuseMatrixPtrs mat_u,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ float s_act[64];
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        struct { uint2 cb_g[256]; uint2 cb_u[256]; } vq8;
    } s_lut;

    constexpr bool IS_TQ1 = (FMT == MuseFmt::TQ1_256);
    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);

    if constexpr (IS_TQ1) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
    } else if constexpr (IS_VQ8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_g.p0), s_lut.vq8.cb_g);
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_u.p0), s_lut.vq8.cb_u);
    }

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    if constexpr (USE_SMEM || IS_TQ1 || IS_VQ8) {
        __syncthreads();
    }

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 64;

    const void* g_l0 = IS_VQ8 ? static_cast<const void*>(s_lut.vq8.cb_g) : static_cast<const void*>(s_lut.tq1.lo4);
    const void* u_l0 = IS_VQ8 ? static_cast<const void*>(s_lut.vq8.cb_u) : static_cast<const void*>(s_lut.tq1.lo4);
    const uint8_t* l1 = s_lut.tq1.t4;

    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int local_r = wid * 8 + r_it;
        const int row     = row_base + local_r;
        if (row < N) {
            const float vg = warp_dot_row_m1<FMT>(mat_g, row, x_base, K, lane, g_l0, l1);
            const float vu = warp_dot_row_m1<FMT>(mat_u, row, x_base, K, lane, u_l0, l1);
            if (lane == 0) {
                const float act = silu_dev(vg) * vu;
                s_act[local_r] = act;
                if (Y_f32) Y_f32[row] = act;
            }
        } else if (lane == 0) {
            s_act[local_r] = 0.0f;
        }
    }

    if (Y_q8 || (lora_a && d_lora_scalar_out)) {
        __syncthreads();
        if (wid == 0) {
            float a = s_act[lane];
            float b = s_act[lane + 32];
            if (lora_a && d_lora_scalar_out) {
                const int r0 = row_base + lane;
                const int r1 = r0 + 32;
                float ld = 0.0f;
                if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
                if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
                ld = warp_sum_f32(ld);
                if (lane == 0) d_lora_scalar_out[blockIdx.x] = ld * lora_scale;
            }
            if (Y_q8) {
                if constexpr (APPLY_WHT64) {
                    warp_wht64(a, b, lane);
                }
                const int n_out_blk = (N + 31) >> 5;
                const int blk0 = blockIdx.x * 2;
                if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[blk0],     lane);
                if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[blk0 + 1], lane);
            }
        }
    }
}

template <bool APPLY_WHT64, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_gate_up_swiglu_m1_mixed(
    MuseMatrixPtrs mat_g,
    MuseFmt fg,
    MuseMatrixPtrs mat_u,
    MuseFmt fu,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ float    s_act[64];
    __shared__ uint32_t s_lo4[256];
    __shared__ uint8_t  s_t4[256];
    __shared__ uint2    s_cb_g[256];
    __shared__ uint2    s_cb_u[256];

    const bool g_vq8 = (fg == MuseFmt::VQ8_256 || fg == MuseFmt::VQ8_128);
    const bool u_vq8 = (fu == MuseFmt::VQ8_256 || fu == MuseFmt::VQ8_128);
    if (fg == MuseFmt::TQ1_256 || fu == MuseFmt::TQ1_256) init_tq1_smem_lut(s_lo4, s_t4);
    if (g_vq8) load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_g.p0), s_cb_g);
    if (u_vq8) load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_u.p0), s_cb_u);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 64;

    auto dot_dyn = [&](const MuseMatrixPtrs& m, MuseFmt fmt, int row, const uint2* cb_p) -> float {
        switch (fmt) {
            case MuseFmt::Q2_LM64:  return warp_dot_row_m1<MuseFmt::Q2_LM64 >(m, row, x_base, K, lane, nullptr, nullptr);
            case MuseFmt::Q2_LM128: return warp_dot_row_m1<MuseFmt::Q2_LM128>(m, row, x_base, K, lane, nullptr, nullptr);
            case MuseFmt::TQ1_256:  return warp_dot_row_m1<MuseFmt::TQ1_256 >(m, row, x_base, K, lane, s_lo4, s_t4);
            case MuseFmt::VQ8_256:  return warp_dot_row_m1<MuseFmt::VQ8_256 >(m, row, x_base, K, lane, cb_p, nullptr);
            case MuseFmt::VQ8_128:  return warp_dot_row_m1<MuseFmt::VQ8_128 >(m, row, x_base, K, lane, cb_p, nullptr);
            case MuseFmt::Q4_G32:   return warp_dot_row_m1<MuseFmt::Q4_G32  >(m, row, x_base, K, lane, nullptr, nullptr);
            default:                return warp_dot_row_m1<MuseFmt::Q3_G64  >(m, row, x_base, K, lane, nullptr, nullptr);
        }
    };

    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int local_r = wid * 8 + r_it;
        const int row     = row_base + local_r;
        if (row < N) {
            const float vg = dot_dyn(mat_g, fg, row, s_cb_g);
            const float vu = dot_dyn(mat_u, fu, row, s_cb_u);
            if (lane == 0) {
                const float act = silu_dev(vg) * vu;
                s_act[local_r] = act;
                if (Y_f32) Y_f32[row] = act;
            }
        } else if (lane == 0) {
            s_act[local_r] = 0.0f;
        }
    }

    if (Y_q8 || (lora_a && d_lora_scalar_out)) {
        __syncthreads();
        if (wid == 0) {
            float a = s_act[lane];
            float b = s_act[lane + 32];
            if (lora_a && d_lora_scalar_out) {
                const int r0 = row_base + lane;
                const int r1 = r0 + 32;
                float ld = 0.0f;
                if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
                if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
                ld = warp_sum_f32(ld);
                if (lane == 0) d_lora_scalar_out[blockIdx.x] = ld * lora_scale;
            }
            if (Y_q8) {
                if constexpr (APPLY_WHT64) {
                    warp_wht64(a, b, lane);
                }
                const int n_out_blk = (N + 31) >> 5;
                const int blk0 = blockIdx.x * 2;
                if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[blk0],     lane);
                if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[blk0 + 1], lane);
            }
        }
    }
}

// 8-Warp (256-thread) INT8 Tensor Core Gate + Up + SwiGLU (same-format fast path)
template <MuseFmt FMT, int BN_TILES, bool APPLY_WHT64>
__global__ void __launch_bounds__(256, (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128) ? 4 : 1)
kernel_gate_up_swiglu_tc_same(
    MuseMatrixPtrs mat_g,
    MuseMatrixPtrs mat_u,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int M_cur,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    __shared__ union {
        XTileSoA<BN_TILES> s_x;
        float              s_gu[2][BN_TILES * 8][64];
    } smem;
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        struct { uint2 cb_g[256]; uint2 cb_u[256]; } vq8;
    } s_lut;

    constexpr bool IS_TQ1 = (FMT == MuseFmt::TQ1_256);
    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);

    if constexpr (IS_TQ1) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
        __syncthreads();
    } else if constexpr (IS_VQ8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_g.p0), s_lut.vq8.cb_g);
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_u.p0), s_lut.vq8.cb_u);
        __syncthreads();
    }

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int is_up = wid >> 2;
    const int tile  = wid & 3;
    const uint32_t lane_shift = static_cast<uint32_t>(((t & 2) << 3) | ((t & 1) << 1));

    const int blk_row_base = blockIdx.x * 64;
    const int row_base     = blk_row_base + tile * 16;
    const int n_q8         = K >> 5;
    const int n_sb256      = (K + 255) >> 8;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    const MuseMatrixPtrs my_mat = (is_up == 0) ? mat_g : mat_u;
    const uint32_t* my_l0 = IS_VQ8
        ? reinterpret_cast<const uint32_t*>((is_up == 0) ? s_lut.vq8.cb_g : s_lut.vq8.cb_u)
        : s_lut.tq1.lo4;
    const uint8_t*  my_l1 = s_lut.tq1.t4;

    constexpr int kXLoadTotal = BN_TILES * 64; // 64 (BN=1) or 128 (BN=2) <= 256 threads!
    for (int sb = 0; sb < n_sb256; ++sb) {
        const int k_start_q8 = sb * 8;
        if (threadIdx.x < kXLoadTotal) {
            const int tok = threadIdx.x >> 3;
            const int ks  = threadIdx.x & 7;
            const int j   = tok >> 3;
            const int gg  = tok & 7;
            uint4* dst_lo = reinterpret_cast<uint4*>(&smem.s_x.q_lo[ks][j][gg * 4]);
            uint4* dst_hi = reinterpret_cast<uint4*>(&smem.s_x.q_hi[ks][j][gg * 4]);
            if (tok < M_cur && k_start_q8 + ks < n_q8) {
                const BlockQ8_1& src = X_q8[static_cast<size_t>(tok) * static_cast<size_t>(n_q8) +
                                            static_cast<size_t>(k_start_q8 + ks)];
                smem.s_x.d[ks][tok] = __ldg(&src.d);
                const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
                const uint2 a  = __ldg(sq2 + 0);
                const uint2 b2 = __ldg(sq2 + 1);
                const uint2 c  = __ldg(sq2 + 2);
                const uint2 d2 = __ldg(sq2 + 3);
                *dst_lo = make_uint4(a.x, a.y, b2.x, b2.y);
                *dst_hi = make_uint4(c.x, c.y, d2.x, d2.y);
            } else {
                smem.s_x.d[ks][tok] = 0.0f;
                *dst_lo = make_uint4(0u, 0u, 0u, 0u);
                *dst_hi = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (row_base < N) {
            warp_mma_k256_smem<FMT, BN_TILES>(
                my_mat, row_base, sb, N, K, smem.s_x, nullptr, g, t, lane_shift, my_l0, my_l1, acc);
        }
        __syncthreads();
    }

    float rsc_lo = 1.0f, rsc_hi = 1.0f;
    if constexpr (IS_VQ8) {
        const float* row_sc = static_cast<const float*>(my_mat.p3);
        if (row_base + g < N)     rsc_lo = __ldg(row_sc + row_base + g);
        if (row_base + g + 8 < N) rsc_hi = __ldg(row_sc + row_base + g + 8);
    }

    const int r_off = tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.s_gu[is_up][tok0][r_off + g]         = acc[j][0] * rsc_lo;
        smem.s_gu[is_up][tok0 + 1][r_off + g]     = acc[j][1] * rsc_lo;
        smem.s_gu[is_up][tok0][r_off + g + 8]     = acc[j][2] * rsc_hi;
        smem.s_gu[is_up][tok0 + 1][r_off + g + 8] = acc[j][3] * rsc_hi;
    }
    __syncthreads();

    const int n_out_blk = (N + 31) >> 5;
    const int blk0 = blockIdx.x * 2;
    for (int tok = wid; tok < M_cur; tok += 8) {
        const int r0 = blk_row_base + lane;
        const int r1 = r0 + 32;
        float a = (r0 < N) ? (silu_dev(smem.s_gu[0][tok][lane])      * smem.s_gu[1][tok][lane])      : 0.0f;
        float b = (r1 < N) ? (silu_dev(smem.s_gu[0][tok][lane + 32]) * smem.s_gu[1][tok][lane + 32]) : 0.0f;

        if (lora_a && d_lora_scalar_out) {
            float ld = 0.0f;
            if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
            if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
            ld = warp_sum_f32(ld);
            if (lane == 0) {
                d_lora_scalar_out[static_cast<size_t>(tok) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)] = ld * lora_scale;
            }
        }
        if (Y_f32) {
            const size_t ybase = static_cast<size_t>(tok) * static_cast<size_t>(N);
            if (r0 < N) Y_f32[ybase + static_cast<size_t>(r0)] = a;
            if (r1 < N) Y_f32[ybase + static_cast<size_t>(r1)] = b;
        }
        if (Y_q8) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            const size_t qbase = static_cast<size_t>(tok) * static_cast<size_t>(n_out_blk);
            if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[qbase + static_cast<size_t>(blk0)],     lane);
            if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[qbase + static_cast<size_t>(blk0 + 1)], lane);
        }
    }
}

// 8-Warp INT8 TC Gate + Up + SwiGLU for ANY mixed format pair (fg != fu)
template <int BN_TILES, bool APPLY_WHT64>
__global__ void __launch_bounds__(256) kernel_gate_up_swiglu_tc_mixed(
    MuseMatrixPtrs mat_g,
    MuseFmt fg,
    MuseMatrixPtrs mat_u,
    MuseFmt fu,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int M_cur,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    __shared__ union {
        XTileSoA<BN_TILES> s_x;
        float              s_gu[2][BN_TILES * 8][64];
    } smem;
    __shared__ uint32_t s_lo4[256];
    __shared__ uint8_t  s_t4[256];
    __shared__ uint2    s_cb_g[256];
    __shared__ uint2    s_cb_u[256];

    const bool g_vq8 = (fg == MuseFmt::VQ8_256 || fg == MuseFmt::VQ8_128);
    const bool u_vq8 = (fu == MuseFmt::VQ8_256 || fu == MuseFmt::VQ8_128);
    if (fg == MuseFmt::TQ1_256 || fu == MuseFmt::TQ1_256) init_tq1_smem_lut(s_lo4, s_t4);
    if (g_vq8) load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_g.p0), s_cb_g);
    if (u_vq8) load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_u.p0), s_cb_u);
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int is_up = wid >> 2;
    const int tile  = wid & 3;
    const uint32_t lane_shift = static_cast<uint32_t>(((t & 2) << 3) | ((t & 1) << 1));

    const int blk_row_base = blockIdx.x * 64;
    const int row_base     = blk_row_base + tile * 16;
    const int n_q8         = K >> 5;
    const int n_sb256      = (K + 255) >> 8;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    const MuseMatrixPtrs my_mat = (is_up == 0) ? mat_g : mat_u;
    const MuseFmt my_fmt        = (is_up == 0) ? fg : fu;
    const uint32_t* my_cb_u32   = reinterpret_cast<const uint32_t*>((is_up == 0) ? s_cb_g : s_cb_u);

    for (int sb = 0; sb < n_sb256; ++sb) {
        const int k_start_q8 = sb * 8;
        const int n_blks = min(8, n_q8 - k_start_q8);
        load_xtile_k256_to_smem<BN_TILES, false>(X_q8, smem.s_x, nullptr, k_start_q8, n_blks, M_cur, n_q8);
        __syncthreads();

        if (row_base < N) {
            switch (my_fmt) {
                case MuseFmt::Q2_LM64:
                    warp_mma_k256_smem<MuseFmt::Q2_LM64, BN_TILES>(my_mat, row_base, sb, N, K, smem.s_x, nullptr, g, t, lane_shift, nullptr, nullptr, acc);
                    break;
                case MuseFmt::Q2_LM128:
                    warp_mma_k256_smem<MuseFmt::Q2_LM128, BN_TILES>(my_mat, row_base, sb, N, K, smem.s_x, nullptr, g, t, lane_shift, nullptr, nullptr, acc);
                    break;
                case MuseFmt::TQ1_256:
                    warp_mma_k256_smem<MuseFmt::TQ1_256, BN_TILES>(my_mat, row_base, sb, N, K, smem.s_x, nullptr, g, t, lane_shift, s_lo4, s_t4, acc);
                    break;
                case MuseFmt::VQ8_256:
                    warp_mma_k256_smem<MuseFmt::VQ8_256, BN_TILES>(my_mat, row_base, sb, N, K, smem.s_x, nullptr, g, t, lane_shift, my_cb_u32, nullptr, acc);
                    break;
                default:
                    warp_mma_k256_smem<MuseFmt::VQ8_128, BN_TILES>(my_mat, row_base, sb, N, K, smem.s_x, nullptr, g, t, lane_shift, my_cb_u32, nullptr, acc);
                    break;
            }
        }
        __syncthreads();
    }

    float rsc_lo = 1.0f, rsc_hi = 1.0f;
    if (my_fmt == MuseFmt::VQ8_256 || my_fmt == MuseFmt::VQ8_128) {
        const float* row_sc = static_cast<const float*>(my_mat.p3);
        if (row_base + g < N)     rsc_lo = __ldg(row_sc + row_base + g);
        if (row_base + g + 8 < N) rsc_hi = __ldg(row_sc + row_base + g + 8);
    }

    const int r_off = tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.s_gu[is_up][tok0][r_off + g]         = acc[j][0] * rsc_lo;
        smem.s_gu[is_up][tok0 + 1][r_off + g]     = acc[j][1] * rsc_lo;
        smem.s_gu[is_up][tok0][r_off + g + 8]     = acc[j][2] * rsc_hi;
        smem.s_gu[is_up][tok0 + 1][r_off + g + 8] = acc[j][3] * rsc_hi;
    }
    __syncthreads();

    const int n_out_blk = (N + 31) >> 5;
    const int blk0 = blockIdx.x * 2;
    for (int tok = wid; tok < M_cur; tok += 8) {
        const int r0 = blk_row_base + lane;
        const int r1 = r0 + 32;
        float a = (r0 < N) ? (silu_dev(smem.s_gu[0][tok][lane])      * smem.s_gu[1][tok][lane])      : 0.0f;
        float b = (r1 < N) ? (silu_dev(smem.s_gu[0][tok][lane + 32]) * smem.s_gu[1][tok][lane + 32]) : 0.0f;

        if (lora_a && d_lora_scalar_out) {
            float ld = 0.0f;
            if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
            if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
            ld = warp_sum_f32(ld);
            if (lane == 0) {
                d_lora_scalar_out[static_cast<size_t>(tok) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)] = ld * lora_scale;
            }
        }
        if (Y_f32) {
            const size_t ybase = static_cast<size_t>(tok) * static_cast<size_t>(N);
            if (r0 < N) Y_f32[ybase + static_cast<size_t>(r0)] = a;
            if (r1 < N) Y_f32[ybase + static_cast<size_t>(r1)] = b;
        }
        if (Y_q8) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            const size_t qbase = static_cast<size_t>(tok) * static_cast<size_t>(n_out_blk);
            if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[qbase + static_cast<size_t>(blk0)],     lane);
            if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[qbase + static_cast<size_t>(blk0 + 1)], lane);
        }
    }
}

// Dedicated Wave-6 8-Warp Skewed-Codebook Double-Buffered VQ8 Gate + Up + SwiGLU TC Kernel:
// Dual skewed codebook s_cb[1024] (0 bank conflicts, 0 dynamic base pointer), hoisted row pointers,
// XTileSoA2[2] double-buffering (1 barrier/sb), 256-thread cooperative X load -> 241 GB/s @ M=8, 227 GB/s @ M=16!
template <MuseFmt FMT, int BN_TILES, bool APPLY_WHT64>
__global__ void __launch_bounds__(256, (BN_TILES == 3) ? 3 : 4) kernel_gate_up_swiglu_vq8_tc(
    const uint32_t* __restrict__ Wg_cb,
    const uint4* __restrict__ Wg_codes,
    const uint8_t* __restrict__ Wg_qsc,
    const float* __restrict__ Wg_rsc,
    const uint32_t* __restrict__ Wu_cb,
    const uint4* __restrict__ Wu_codes,
    const uint8_t* __restrict__ Wu_qsc,
    const float* __restrict__ Wu_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int M_cur,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    static_assert(FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128, "VQ8 only");
    static_assert(BN_TILES == 1 || BN_TILES == 2 || BN_TILES == 3, "BN_TILES must be 1, 2, or 3");

    __shared__ uint32_t s_cb[1024];
    __shared__ union {
        XTileSoA2<BN_TILES> x[2];
        float s_gu[2][BN_TILES * 8][64];
    } smem;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_qsc   = (FMT == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
    const int n_sb    = (K + 255) >> 8;

    // Fused prologue: load both skewed codebooks AND first X tile before ONE __syncthreads()!
    {
        const int i = threadIdx.x;
        s_cb[i]                    = ld_global_nc_u32(Wg_cb + i);
        s_cb[256 + (i ^ 16)]       = ld_global_nc_u32(Wg_cb + 256 + i);
        s_cb[512 + i]              = ld_global_nc_u32(Wu_cb + i);
        s_cb[512 + 256 + (i ^ 16)] = ld_global_nc_u32(Wu_cb + 256 + i);
    }
    load_x_soa2_256<BN_TILES>(X_q8, smem.x[0], 0, M_cur, n_q8);
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int is_up = wid >> 2;
    const int tile  = wid & 3;

    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor     = (static_cast<uint32_t>(is_up) << 9) | (cb_hi ? 0x110u : 0u);
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const int blk_row_base = static_cast<int>(blockIdx.x) * 64;
    const int row_base     = blk_row_base + tile * 16;
    const int r_lo         = row_base + g;
    const int r_hi         = row_base + g + 8;
    const bool vlo         = (r_lo < N);
    const bool vhi         = (r_hi < N);

    const uint4*   my_c = is_up ? Wu_codes : Wg_codes;
    const uint8_t* my_s = is_up ? Wu_qsc   : Wg_qsc;
    const float*   my_r = is_up ? Wu_rsc   : Wg_rsc;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = 0; sb < n_sb; ++sb) {
        // Weight-first software overlap: issue 350-cycle GDDR6 weight loads BEFORE X[sb+1] staging!
        const int g_base = sb * 4;
        const int g_ld   = g_base + t;
        uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
        if (row_base < N && g_ld < n_grp64) {
            if (vlo) q_lo_in = ld_global_cs_u4(my_c + static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + g_ld);
            if (vhi) q_hi_in = ld_global_cs_u4(my_c + static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + g_ld);
        }

        if (sb + 1 < n_sb) {
            load_x_soa2_256<BN_TILES>(X_q8, smem.x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if (row_base < N) {
            const XTileSoA2<BN_TILES>& sx = smem.x[cur];
            if constexpr (FMT == MuseFmt::VQ8_256) {
                const float sc_lo = (vlo && sb < n_qsc)
                    ? static_cast<float>(__ldg(my_s + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                const float sc_hi = (vhi && sb < n_qsc)
                    ? static_cast<float>(__ldg(my_s + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                float grp[BN_TILES][4];
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    grp[j][0] = 0.0f; grp[j][1] = 0.0f; grp[j][2] = 0.0f; grp[j][3] = 0.0f;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = g * 4 + s;
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 0, lane, t, grp);
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 1, lane, t, grp);
                }
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    acc[j][0] = fmaf(sc_lo, grp[j][0], acc[j][0]);
                    acc[j][1] = fmaf(sc_lo, grp[j][1], acc[j][1]);
                    acc[j][2] = fmaf(sc_hi, grp[j][2], acc[j][2]);
                    acc[j][3] = fmaf(sc_hi, grp[j][3], acc[j][3]);
                }
            } else {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int sc_i = sb * 2 + half;
                    const float sc_lo = (vlo && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(my_s + static_cast<size_t>(r_lo) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    const float sc_hi = (vhi && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(my_s + static_cast<size_t>(r_hi) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    #pragma unroll
                    for (int ds = 0; ds < 2; ++ds) {
                        const int s = half * 2 + ds;
                        const int src_lane = g * 4 + s;
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                    }
                }
            }
        }
        __syncthreads();
        cur ^= 1;
    }

    const float rsc_lo = vlo ? __ldg(my_r + r_lo) : 0.0f;
    const float rsc_hi = vhi ? __ldg(my_r + r_hi) : 0.0f;
    const int r_off = tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.s_gu[is_up][tok0][r_off + g]         = acc[j][0] * rsc_lo;
        smem.s_gu[is_up][tok0 + 1][r_off + g]     = acc[j][1] * rsc_lo;
        smem.s_gu[is_up][tok0][r_off + g + 8]     = acc[j][2] * rsc_hi;
        smem.s_gu[is_up][tok0 + 1][r_off + g + 8] = acc[j][3] * rsc_hi;
    }
    __syncthreads();

    const int n_out_blk = (N + 31) >> 5;
    const int blk0 = static_cast<int>(blockIdx.x) * 2;
    for (int tok = wid; tok < M_cur; tok += 8) {
        const int r0 = blk_row_base + lane;
        const int r1 = r0 + 32;
        float a = (r0 < N) ? (silu_dev(smem.s_gu[0][tok][lane])      * smem.s_gu[1][tok][lane])      : 0.0f;
        float b = (r1 < N) ? (silu_dev(smem.s_gu[0][tok][lane + 32]) * smem.s_gu[1][tok][lane + 32]) : 0.0f;

        if (lora_a && d_lora_scalar_out) {
            float ld = 0.0f;
            if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
            if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
            ld = warp_sum_f32(ld);
            if (lane == 0) {
                d_lora_scalar_out[static_cast<size_t>(tok) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)] = ld * lora_scale;
            }
        }
        if (Y_f32) {
            const size_t ybase = static_cast<size_t>(tok) * static_cast<size_t>(N);
            if (r0 < N) Y_f32[ybase + static_cast<size_t>(r0)] = a;
            if (r1 < N) Y_f32[ybase + static_cast<size_t>(r1)] = b;
        }
        if (Y_q8) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            const size_t qbase = static_cast<size_t>(tok) * static_cast<size_t>(n_out_blk);
            if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[qbase + static_cast<size_t>(blk0)],     lane);
            if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[qbase + static_cast<size_t>(blk0 + 1)], lane);
        }
    }
}

template <MuseFmt FMT>
void dispatch_gate_up_swiglu_same(const void* W_gate,
                                  const void* W_up,
                                  const BlockQ8_1* X_q8,
                                  float* Y_f32,
                                  BlockQ8_1* Y_q8,
                                  int M,
                                  int N,
                                  int K,
                                  bool apply_wht64,
                                  cudaStream_t stream,
                                  const float* lora_a,
                                  float lora_scale,
                                  float* d_lora_scalar_out) {
    const MuseMatrixPtrs mg = unpack_muse_ptrs(W_gate, FMT, N, K);
    const MuseMatrixPtrs mu = unpack_muse_ptrs(W_up,   FMT, N, K);
    const int grid = (N + 63) / 64;
    const bool det_lora = (lora_a != nullptr) && (d_lora_scalar_out != nullptr) && (grid <= kDetLoraMaxGrid);
    float* lora_part = det_lora ? det_lora_partial_ptr() : nullptr;

    if (M == 1) {
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 38u * 1024u);
        if (apply_wht64) {
            if (use_smem) {
                kernel_gate_up_swiglu_m1_same<FMT, true, true><<<grid, 256, smem_x, stream>>>(
                    mg, mu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a : nullptr, lora_scale, lora_part);
            } else {
                kernel_gate_up_swiglu_m1_same<FMT, true, false><<<grid, 256, 0, stream>>>(
                    mg, mu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a : nullptr, lora_scale, lora_part);
            }
        } else {
            if (use_smem) {
                kernel_gate_up_swiglu_m1_same<FMT, false, true><<<grid, 256, smem_x, stream>>>(
                    mg, mu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a : nullptr, lora_scale, lora_part);
            } else {
                kernel_gate_up_swiglu_m1_same<FMT, false, false><<<grid, 256, 0, stream>>>(
                    mg, mu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a : nullptr, lora_scale, lora_part);
            }
        }
        if (det_lora) {
            kernel_reduce_lora_scalar_det<<<1, 256, 0, stream>>>(lora_part, d_lora_scalar_out, grid, 1);
        }
        return;
    }

    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);
    const int n_q8_in  = K >> 5;
    const int n_q8_out = (N + 31) >> 5;
    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int chunk = (IS_VQ8 && rem > 16 && rem <= 24) ? rem : std::min(rem, 16);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8_in);
        float* yf_c = Y_f32 ? (Y_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(N)) : nullptr;
        BlockQ8_1* yq_c = Y_q8 ? (Y_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8_out)) : nullptr;
        float* lora_sc_c = d_lora_scalar_out ? (d_lora_scalar_out + m_off) : nullptr;
        const float* la_c = det_lora ? lora_a : nullptr;

        if constexpr (IS_VQ8) {
            const auto* g_cb = static_cast<const uint32_t*>(mg.p0);
            const auto* g_c  = static_cast<const uint4*>(mg.p1);
            const auto* g_s  = static_cast<const uint8_t*>(mg.p2);
            const auto* g_r  = static_cast<const float*>(mg.p3);
            const auto* u_cb = static_cast<const uint32_t*>(mu.p0);
            const auto* u_c  = static_cast<const uint4*>(mu.p1);
            const auto* u_s  = static_cast<const uint8_t*>(mu.p2);
            const auto* u_r  = static_cast<const float*>(mu.p3);
            if (chunk <= 8) {
                if (apply_wht64) {
                    kernel_gate_up_swiglu_vq8_tc<FMT, 1, true><<<grid, 256, 0, stream>>>(
                        g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                } else {
                    kernel_gate_up_swiglu_vq8_tc<FMT, 1, false><<<grid, 256, 0, stream>>>(
                        g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                }
            } else if (chunk <= 16) {
                if (apply_wht64) {
                    kernel_gate_up_swiglu_vq8_tc<FMT, 2, true><<<grid, 256, 0, stream>>>(
                        g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                } else {
                    kernel_gate_up_swiglu_vq8_tc<FMT, 2, false><<<grid, 256, 0, stream>>>(
                        g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                }
            } else {
                if (apply_wht64) {
                    kernel_gate_up_swiglu_vq8_tc<FMT, 3, true><<<grid, 256, 0, stream>>>(
                        g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                } else {
                    kernel_gate_up_swiglu_vq8_tc<FMT, 3, false><<<grid, 256, 0, stream>>>(
                        g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                }
            }
        } else {
            if (chunk <= 8) {
                if (apply_wht64) {
                    kernel_gate_up_swiglu_tc_same<FMT, 1, true><<<grid, 256, 0, stream>>>(
                        mg, mu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                } else {
                    kernel_gate_up_swiglu_tc_same<FMT, 1, false><<<grid, 256, 0, stream>>>(
                        mg, mu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                }
            } else {
                if (apply_wht64) {
                    kernel_gate_up_swiglu_tc_same<FMT, 2, true><<<grid, 256, 0, stream>>>(
                        mg, mu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                } else {
                    kernel_gate_up_swiglu_tc_same<FMT, 2, false><<<grid, 256, 0, stream>>>(
                        mg, mu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
                }
            }
        }
        if (det_lora && lora_sc_c != nullptr) {
            kernel_reduce_lora_scalar_det<<<chunk, 256, 0, stream>>>(lora_part, lora_sc_c, grid, chunk);
        }
        m_off += chunk;
    }
}

// ============================================================================
// 8. Dynamic SwiGLU Activation-Sparse FFN (TEAL / CATS)
// ============================================================================
__global__ void __launch_bounds__(256) kernel_muse_sparse_ffn_select_active(
    const float* __restrict__ gate_out,
    int32_t* __restrict__ d_active_idx,
    float* __restrict__ d_active_silu,
    int32_t* __restrict__ d_active_count,
    int N_ff,
    float abs_threshold) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    bool active = false;
    float s = 0.0f;
    if (i < N_ff) {
        const float g = __ldg(gate_out + i);
        s = silu_dev(g);
        active = (fabsf(s) >= abs_threshold);
    }

    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
    if (mask != 0u) {
        const int lane = threadIdx.x & 31;
        int base = 0;
        if (lane == 0) {
            base = atomicAdd(d_active_count, __popc(mask));
        }
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (active) {
            const uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
            const int pos = base + __popc(mask & lower_mask);
            d_active_idx[pos]  = i;
            d_active_silu[pos] = s;
        }
    }
}

template <MuseFmt FMT_UP, bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_sparse_ffn_up_pass_m1(
    MuseMatrixPtrs mat_up,
    const BlockQ8_1* __restrict__ X_q8,
    const int32_t* __restrict__ d_active_idx,
    const float* __restrict__ d_active_silu,
    const int32_t* __restrict__ d_active_count,
    float* __restrict__ d_act_vals,
    int N_ff,
    int N_embd) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        uint2 cb[256];
    } s_lut;

    const int active_count = min(N_ff, __ldg(d_active_count));
    if (active_count <= 0) return;

    constexpr bool IS_TQ1 = (FMT_UP == MuseFmt::TQ1_256);
    constexpr bool IS_VQ8 = (FMT_UP == MuseFmt::VQ8_256 || FMT_UP == MuseFmt::VQ8_128);
    if constexpr (IS_TQ1) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
    } else if constexpr (IS_VQ8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat_up.p0), s_lut.cb);
    }

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = N_embd >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    if constexpr (USE_SMEM || IS_TQ1 || IS_VQ8) {
        __syncthreads();
    }

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * 4;
    const int start_w = blockIdx.x * 4 + wid;
    const void*    l0 = IS_VQ8 ? static_cast<const void*>(s_lut.cb) : static_cast<const void*>(s_lut.tq1.lo4);
    const uint8_t* l1 = s_lut.tq1.t4;

    for (int k = start_w; k < active_count; k += total_warps) {
        const int row = __ldg(d_active_idx + k);
        const float dot_u = warp_dot_row_m1<FMT_UP>(mat_up, row, x_base, N_embd, lane, l0, l1);
        if (lane == 0) {
            d_act_vals[k] = __ldg(d_active_silu + k) * dot_u;
        }
    }
}

template <bool IS_LM128>
__global__ void __launch_bounds__(256) kernel_sparse_ffn_down_q2_nm(
    const uint32_t* __restrict__ W_qs_u32,
    const __half* __restrict__ W_sc,
    const int32_t* __restrict__ d_active_idx,
    const float* __restrict__ d_act_vals,
    const int32_t* __restrict__ d_active_count,
    float* __restrict__ Y_out,
    int N_ff,
    int N_embd) {
    const int tile128 = blockIdx.x;
    const int col_base = tile128 * 128;
    if (col_base >= N_embd) return;

    const int tid = threadIdx.x;
    const int active_count = min(N_ff, __ldg(d_active_count));
    if (active_count <= 0) {
        if (tid < 128 && (col_base + tid) < N_embd) {
            Y_out[col_base + tid] = 0.0f;
        }
        return;
    }

    const int st = tid & 7;
    const int slot = tid >> 3;
    const int g_in_tile = st >> 2;
    const int grp64 = tile128 * 2 + g_in_tile;
    const int n_grp64 = N_embd >> 6;
    const int n_sc = IS_LM128 ? (N_embd >> 7) : n_grp64;
    const bool grp_valid = (grp64 < n_grp64);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    if (grp_valid) {
        const int row_stride_u32 = n_grp64 * 4;
        const int u32_in_row = tile128 * 8 + st;
        const int sc_in_row = IS_LM128 ? tile128 : grp64;

        for (int k = slot; k < active_count; k += 32) {
            const int neuron = __ldg(d_active_idx + k);
            const float act  = __ldg(d_act_vals + k);
            const float sc   = ld_half_cs_f32(W_sc + static_cast<size_t>(neuron) * static_cast<size_t>(n_sc) + sc_in_row);
            const float asc  = act * sc;
            const uint32_t raw = ld_global_cs_u32(
                W_qs_u32 + static_cast<size_t>(neuron) * static_cast<size_t>(row_stride_u32) + u32_in_row);

            const uint32_t even = raw & 0x33333333u;
            const uint32_t odd  = (raw >> 2) & 0x33333333u;
            const uint32_t w0 = ptx_prmt_q2(even);
            const uint32_t w1 = ptx_prmt_q2(odd);
            const uint32_t w2 = ptx_prmt_q2(even >> 16);
            const uint32_t w3 = ptx_prmt_q2(odd >> 16);

            acc[0]  = fmaf(asc, static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),         acc[0]);
            acc[1]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),  acc[1]);
            acc[2]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)), acc[2]);
            acc[3]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)), acc[3]);

            acc[4]  = fmaf(asc, static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),         acc[4]);
            acc[5]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),  acc[5]);
            acc[6]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)), acc[6]);
            acc[7]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)), acc[7]);

            acc[8]  = fmaf(asc, static_cast<float>(static_cast<int8_t>(w2 & 0xFFu)),         acc[8]);
            acc[9]  = fmaf(asc, static_cast<float>(static_cast<int8_t>((w2 >> 8) & 0xFFu)),  acc[9]);
            acc[10] = fmaf(asc, static_cast<float>(static_cast<int8_t>((w2 >> 16) & 0xFFu)), acc[10]);
            acc[11] = fmaf(asc, static_cast<float>(static_cast<int8_t>((w2 >> 24) & 0xFFu)), acc[11]);

            acc[12] = fmaf(asc, static_cast<float>(static_cast<int8_t>(w3 & 0xFFu)),         acc[12]);
            acc[13] = fmaf(asc, static_cast<float>(static_cast<int8_t>((w3 >> 8) & 0xFFu)),  acc[13]);
            acc[14] = fmaf(asc, static_cast<float>(static_cast<int8_t>((w3 >> 16) & 0xFFu)), acc[14]);
            acc[15] = fmaf(asc, static_cast<float>(static_cast<int8_t>((w3 >> 24) & 0xFFu)), acc[15]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16);
    }

    __shared__ float s_out[8][128];
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (lane < 8) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_out[wid][lane * 16 + i] = acc[i];
        }
    }
    __syncthreads();

    if (tid < 128 && (col_base + tid) < N_embd) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_out[w][tid];
        }
        Y_out[col_base + tid] = total;
    }
}

__global__ void __launch_bounds__(256) kernel_sparse_ffn_down_tq1_nm(
    const uint8_t* __restrict__ W_qs5,
    const uint32_t* __restrict__ W_qtail,
    const uint32_t* __restrict__ W_d01,
    const int32_t* __restrict__ d_active_idx,
    const float* __restrict__ d_act_vals,
    const int32_t* __restrict__ d_active_count,
    float* __restrict__ Y_out,
    int N_ff,
    int N_embd) {
    const int half_idx = blockIdx.x;
    const int col_base = half_idx * 128;
    if (col_base >= N_embd) return;

    const int tid = threadIdx.x;
    const int active_count = min(N_ff, __ldg(d_active_count));
    if (active_count <= 0) {
        if (tid < 128 && (col_base + tid) < N_embd) {
            Y_out[col_base + tid] = 0.0f;
        }
        return;
    }

    __shared__ uint32_t s_lo4[256];
    __shared__ uint8_t  s_t4[256];
    init_tq1_smem_lut(s_lo4, s_t4);
    __syncthreads();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int sb_col = half_idx >> 1;
    const int h      = half_idx & 1;
    const int n_sb   = N_embd >> 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int k = wid; k < active_count; k += 8) {
        const int neuron = __ldg(d_active_idx + k);
        const float act  = __ldg(d_act_vals + k);
        const size_t g_sb = static_cast<size_t>(neuron) * static_cast<size_t>(n_sb) + static_cast<size_t>(sb_col);

        const float2 d01 = unpack_half2_raw(ld_global_cs_u32(W_d01 + g_sb));
        const float asc  = act * (h ? d01.y : d01.x);

        uint32_t my_byte = 0u;
        if (lane < 24) {
            my_byte = W_qs5[g_sb * 48u + static_cast<size_t>(h) * 24u + static_cast<size_t>(lane)];
        }
        uint32_t tail_raw = 0u;
        if (lane == 30) {
            const uint32_t qt = ld_global_cs_u32(W_qtail + g_sb);
            tail_raw = h ? (qt >> 16) : (qt & 0xFFFFu);
        }

        const int j = (lane >= 24 && lane < 30) ? (lane - 24) : 0;
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_byte, j * 4 + 0);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_byte, j * 4 + 1);
        const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_byte, j * 4 + 2);
        const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, my_byte, j * 4 + 3);
        const uint32_t tail_h = __shfl_sync(0xFFFFFFFFu, tail_raw, 30);

        uint32_t w4 = 0u;
        if (lane < 24) {
            w4 = s_lo4[my_byte];
        } else if (lane < 30) {
            w4 = static_cast<uint32_t>(s_t4[b0]) |
                 (static_cast<uint32_t>(s_t4[b1]) << 8) |
                 (static_cast<uint32_t>(s_t4[b2]) << 16) |
                 (static_cast<uint32_t>(s_t4[b3]) << 24);
        } else if (lane == 30) {
            w4 = ptx_prmt_trit(tail_h & 0x3333u);
        } else {
            w4 = ptx_prmt_trit((tail_h >> 2) & 0x3333u);
        }

        a0 = fmaf(asc, static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)),         a0);
        a1 = fmaf(asc, static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)),  a1);
        a2 = fmaf(asc, static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)), a2);
        a3 = fmaf(asc, static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)), a3);
    }

    __shared__ float s_out[8][128];
    s_out[wid][lane * 4 + 0] = a0;
    s_out[wid][lane * 4 + 1] = a1;
    s_out[wid][lane * 4 + 2] = a2;
    s_out[wid][lane * 4 + 3] = a3;
    __syncthreads();

    if (tid < 128 && (col_base + tid) < N_embd) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_out[w][tid];
        }
        Y_out[col_base + tid] = total;
    }
}

// ============================================================================
// 9. Adaptive Hot-Vocab LM Head (Q2_LM64, Q2_LM128, TQ1_256, Q3_G64, Q4_G32, VQ8!)
//    - M == 1: Smem-cached X_q8 DP4A stage1 + stage2 (0 spills!)
//    - M >= 2: Inline-PTX sm_89 INT8 Tensor Core mma.sync.aligned.m16n8k32 with
//      XTile32 smem staging (< 0.7 ms at M=8 for 32K Q3_G64!), exact top1/top2/margin!
// ============================================================================
struct alignas(16) MuseTop2 {
    float   v1;
    int32_t i1;
    float   v2;
    int32_t i2;
};

__device__ __forceinline__ void top2_insert_hn(MuseTop2& t, float v, int32_t idx) {
    if (v > t.v1 || (v == t.v1 && idx < t.i1)) {
        t.v2 = t.v1;
        t.i2 = t.i1;
        t.v1 = v;
        t.i1 = idx;
    } else if (v > t.v2 || (v == t.v2 && idx < t.i2)) {
        t.v2 = v;
        t.i2 = idx;
    }
}

__device__ __forceinline__ void top2_merge_hn(MuseTop2& a, const MuseTop2& b) {
    if (b.i1 >= 0) top2_insert_hn(a, b.v1, b.i1);
    if (b.i2 >= 0) top2_insert_hn(a, b.v2, b.i2);
}

__device__ __forceinline__ MuseTop2 shfl_xor_top2(const MuseTop2& t, int mask) {
    MuseTop2 o;
    o.v1 = __shfl_xor_sync(0xFFFFFFFFu, t.v1, mask);
    o.i1 = __shfl_xor_sync(0xFFFFFFFFu, t.i1, mask);
    o.v2 = __shfl_xor_sync(0xFFFFFFFFu, t.v2, mask);
    o.i2 = __shfl_xor_sync(0xFFFFFFFFu, t.i2, mask);
    return o;
}

template <MuseFmt FMT, bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_lm_argmax_stage1_m1(
    MuseMatrixPtrs mat,
    const int32_t* __restrict__ d_hot_ids,
    int n_hot,
    const BlockQ8_1* __restrict__ X_q8,
    MuseTop2* __restrict__ block_out,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        uint2 cb[256];
    } s_lut;

    constexpr bool IS_TQ1 = (FMT == MuseFmt::TQ1_256);
    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);
    if constexpr (IS_TQ1) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
    } else if constexpr (IS_VQ8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat.p0), s_lut.cb);
    }

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    if constexpr (USE_SMEM || IS_TQ1 || IS_VQ8) {
        __syncthreads();
    }

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const void*    l0 = IS_VQ8 ? static_cast<const void*>(s_lut.cb) : static_cast<const void*>(s_lut.tq1.lo4);
    const uint8_t* l1 = s_lut.tq1.t4;

    MuseTop2 best{-1e30f, -1, -1e30f, -1};
    for (int row = blockIdx.x * 4 + wid; row < n_hot; row += gridDim.x * 4) {
        const float val = warp_dot_row_m1<FMT>(mat, row, x_base, K, lane, l0, l1);
        if (lane == 0) {
            const int32_t tok_id = d_hot_ids ? __ldg(d_hot_ids + row) : row;
            top2_insert_hn(best, val, tok_id);
        }
    }

    __shared__ MuseTop2 s_wp[4];
    if (lane == 0) s_wp[wid] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        MuseTop2 out = s_wp[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) top2_merge_hn(out, s_wp[w]);
        block_out[blockIdx.x] = out;
    }
}

// INT8 Tensor Core Hot-Vocab LM Head Stage 1 (M >= 2)!
// 4 warps = 64 rows per sweep, XTileSoA 0-bank-conflict smem staging, zero spills!
template <MuseFmt FMT, int BN_TILES>
__global__ void __launch_bounds__(128) kernel_lm_argmax_stage1_tc(
    MuseMatrixPtrs mat,
    const int32_t* __restrict__ d_hot_ids,
    int n_hot,
    const BlockQ8_1* __restrict__ X_q8,
    MuseTop2* __restrict__ block_out,
    int M_cur,
    int K) {
    constexpr bool IS_Q3  = (FMT == MuseFmt::Q3_G64);
    constexpr bool IS_TQ1 = (FMT == MuseFmt::TQ1_256);
    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);

    __shared__ XTileSoA<BN_TILES>    s_x;
    __shared__ XsSmem<IS_Q3, BN_TILES> s_xs;
    __shared__ union {
        struct { uint32_t lo4[256]; uint8_t t4[256]; } tq1;
        uint2 cb[256];
    } s_lut;

    if constexpr (IS_TQ1) {
        init_tq1_smem_lut(s_lut.tq1.lo4, s_lut.tq1.t4);
        __syncthreads();
    } else if constexpr (IS_VQ8) {
        load_vq8_codebook_u2_smem(static_cast<const uint32_t*>(mat.p0), s_lut.cb);
        __syncthreads();
    }

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint32_t lane_shift = static_cast<uint32_t>(((t & 2) << 3) | ((t & 1) << 1));

    const int n_q8    = K >> 5;
    const int n_sb256 = (K + 255) >> 8;
    const uint32_t* lut0 = IS_VQ8 ? reinterpret_cast<const uint32_t*>(s_lut.cb) : s_lut.tq1.lo4;
    const uint8_t*  lut1 = s_lut.tq1.t4;
    float (*xs_ptr)[BN_TILES * 8] = nullptr;
    if constexpr (IS_Q3) {
        xs_ptr = s_xs.v;
    }

    // Each lane (g, t) owns ONLY 2 tokens per BN_TILES slice: tok0 = j*8 + t*2, tok1 = tok0 + 1!
    MuseTop2 best[BN_TILES][2];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        best[j][0] = {-1e30f, -1, -1e30f, -1};
        best[j][1] = {-1e30f, -1, -1e30f, -1};
    }

    const int row_step = gridDim.x * 64;
    for (int tile_row0 = blockIdx.x * 64; tile_row0 < n_hot; tile_row0 += row_step) {
        const int row_base = tile_row0 + wid * 16;
        float acc[BN_TILES][4];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
        }

        for (int sb = 0; sb < n_sb256; ++sb) {
            const int k_start_q8 = sb * 8;
            const int n_blks = min(8, n_q8 - k_start_q8);
            load_xtile_k256_to_smem<BN_TILES, IS_Q3>(X_q8, s_x, xs_ptr, k_start_q8, n_blks, M_cur, n_q8);
            __syncthreads();

            if (row_base < n_hot) {
                warp_mma_k256_smem<FMT, BN_TILES>(
                    mat, row_base, sb, n_hot, K, s_x, xs_ptr, g, t, lane_shift, lut0, lut1, acc);
            }
            __syncthreads();
        }

        if (row_base < n_hot) {
            const int r_lo = row_base + g;
            const int r_hi = row_base + g + 8;
            const bool ok_lo = (r_lo < n_hot);
            const bool ok_hi = (r_hi < n_hot);

            float rsc_lo = 1.0f, rsc_hi = 1.0f;
            if constexpr (IS_VQ8) {
                const float* row_sc = static_cast<const float*>(mat.p3);
                if (ok_lo) rsc_lo = __ldg(row_sc + r_lo);
                if (ok_hi) rsc_hi = __ldg(row_sc + r_hi);
            }

            const int32_t id_lo = ok_lo ? (d_hot_ids ? __ldg(d_hot_ids + r_lo) : r_lo) : -1;
            const int32_t id_hi = ok_hi ? (d_hot_ids ? __ldg(d_hot_ids + r_hi) : r_hi) : -1;

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                if (ok_lo) {
                    top2_insert_hn(best[j][0], acc[j][0] * rsc_lo, id_lo);
                    top2_insert_hn(best[j][1], acc[j][1] * rsc_lo, id_lo);
                }
                if (ok_hi) {
                    top2_insert_hn(best[j][0], acc[j][2] * rsc_hi, id_hi);
                    top2_insert_hn(best[j][1], acc[j][3] * rsc_hi, id_hi);
                }
            }
        }
    }

    // Reduce across g = 0..7 (lanes separated by 4, 8, 16) within each warp
    __shared__ MuseTop2 s_wp[4][BN_TILES * 8];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            MuseTop2 cur = best[j][p];
            top2_merge_hn(cur, shfl_xor_top2(cur, 16));
            top2_merge_hn(cur, shfl_xor_top2(cur, 8));
            top2_merge_hn(cur, shfl_xor_top2(cur, 4));
            if (g == 0) {
                s_wp[wid][j * 8 + t * 2 + p] = cur;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < M_cur) {
        const int m = threadIdx.x;
        MuseTop2 out = s_wp[0][m];
        #pragma unroll
        for (int w = 1; w < 4; ++w) top2_merge_hn(out, s_wp[w][m]);
        block_out[static_cast<size_t>(m) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)] = out;
    }
}

// Fallback multi-token stage 1 for SONIC_Q4_G32 (rarely used for Hot-LM)
template <int M_CAP>
__global__ void __launch_bounds__(128) kernel_lm_argmax_stage1_q4_small_m(
    MuseMatrixPtrs mat,
    const int32_t* __restrict__ d_hot_ids,
    int n_hot,
    const BlockQ8_1* __restrict__ X_q8,
    MuseTop2* __restrict__ block_out,
    int M_cur,
    int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_q8 = K >> 5;

    MuseTop2 best[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) best[m] = {-1e30f, -1, -1e30f, -1};

    for (int row = blockIdx.x * 4 + wid; row < n_hot; row += gridDim.x * 4) {
        const uint4*  rqs = static_cast<const uint4*>(mat.p0)  + static_cast<size_t>(row) * static_cast<size_t>(n_q8);
        const __half* rsc = static_cast<const __half*>(mat.p1) + static_cast<size_t>(row) * static_cast<size_t>(n_q8);
        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        for (int g = lane; g < n_q8; g += 32) {
            const uint4 q = ld_global_cs_u4(rqs + g);
            const float wd = ld_half_cs_f32(rsc + g);
            const uint32_t l0 = ptx_lop3_and(q.x, 0x0F0F0F0Fu), l1 = ptx_lop3_and(q.y, 0x0F0F0F0Fu);
            const uint32_t l2 = ptx_lop3_and(q.z, 0x0F0F0F0Fu), l3 = ptx_lop3_and(q.w, 0x0F0F0F0Fu);
            const uint32_t h0 = ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu), h1 = ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu);
            const uint32_t h2 = ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu), h3 = ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < M_cur) {
                    const BlockQ8_1& bx = X_q8[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + g];
                    const int* xw = reinterpret_cast<const int*>(bx.qs);
                    int dot = ptx_dp4a_s32(l0, __ldg(xw + 0), 0);
                    dot     = ptx_dp4a_s32(l1, __ldg(xw + 1), dot);
                    dot     = ptx_dp4a_s32(l2, __ldg(xw + 2), dot);
                    dot     = ptx_dp4a_s32(l3, __ldg(xw + 3), dot);
                    dot     = ptx_dp4a_s32(h0, __ldg(xw + 4), dot);
                    dot     = ptx_dp4a_s32(h1, __ldg(xw + 5), dot);
                    dot     = ptx_dp4a_s32(h2, __ldg(xw + 6), dot);
                    dot     = ptx_dp4a_s32(h3, __ldg(xw + 7), dot);
                    acc[m] = fmaf(wd, fmaf(__ldg(&bx.d), __int2float_rn(dot), -8.0f * __ldg(&bx.s)), acc[m]);
                }
            }
        }
        const int32_t tok_id = d_hot_ids ? __ldg(d_hot_ids + row) : row;
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M_cur) {
                const float v = warp_sum_f32(acc[m]);
                if (lane == 0) top2_insert_hn(best[m], v, tok_id);
            }
        }
    }

    __shared__ MuseTop2 s_wp[M_CAP][4];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) s_wp[m][wid] = best[m];
    }
    __syncthreads();
    if (threadIdx.x < M_cur) {
        const int m = threadIdx.x;
        MuseTop2 out = s_wp[m][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) top2_merge_hn(out, s_wp[m][w]);
        block_out[static_cast<size_t>(m) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)] = out;
    }
}

__global__ void __launch_bounds__(128) kernel_lm_argmax_stage2(
    const MuseTop2* __restrict__ in_pairs,
    int n_blocks,
    int32_t* __restrict__ d_out_id,
    float* __restrict__ d_out_margin,
    int32_t* __restrict__ d_out_top2,
    int M) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const MuseTop2* row_p = in_pairs + static_cast<size_t>(m) * static_cast<size_t>(n_blocks);
    __shared__ MuseTop2 s_p[128];
    s_p[tid] = (tid < n_blocks) ? row_p[tid] : MuseTop2{-1e30f, -1, -1e30f, -1};
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) top2_merge_hn(s_p[tid], s_p[tid + s]);
        __syncthreads();
    }

    if (tid == 0) {
        d_out_id[m] = s_p[0].i1;
        if (d_out_margin) {
            d_out_margin[m] = (s_p[0].i2 >= 0) ? (s_p[0].v1 - s_p[0].v2) : 1e30f;
        }
        if (d_out_top2) {
            d_out_top2[m] = (s_p[0].i2 >= 0) ? s_p[0].i2 : s_p[0].i1;
        }
    }
}

template <MuseFmt FMT>
void dispatch_lm_argmax(const void* W_hot,
                        const int32_t* d_hot_ids,
                        int n_hot,
                        int n_total_rows,
                        const BlockQ8_1* X_q8,
                        int32_t* d_out_id,
                        float* d_out_margin,
                        int32_t* d_out_top2,
                        void* d_scratch,
                        int M,
                        int K,
                        cudaStream_t stream) {
    const int N_stride = (n_total_rows > 0) ? n_total_rows : n_hot;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W_hot, FMT, N_stride, K);
    auto* pairs = static_cast<MuseTop2*>(d_scratch);

    if (M == 1) {
        constexpr int NBLK = 96;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 40u * 1024u);
        if (use_smem) {
            kernel_lm_argmax_stage1_m1<FMT, true><<<NBLK, 128, smem_x, stream>>>(
                mat, d_hot_ids, n_hot, X_q8, pairs, K);
        } else {
            kernel_lm_argmax_stage1_m1<FMT, false><<<NBLK, 128, 0, stream>>>(
                mat, d_hot_ids, n_hot, X_q8, pairs, K);
        }
        kernel_lm_argmax_stage2<<<1, 128, 0, stream>>>(pairs, NBLK, d_out_id, d_out_margin, d_out_top2, 1);
        return;
    }

    const int n_tiles = (n_hot + 63) / 64;
    const int n_q8 = K >> 5;
    if constexpr (FMT == MuseFmt::Q4_G32) {
        constexpr int NBLK = 64;
        int m_off = 0;
        while (m_off < M) {
            const int rem   = M - m_off;
            const int chunk = std::min(rem, 8);
            const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
            MuseTop2* pc = pairs + static_cast<size_t>(m_off) * static_cast<size_t>(NBLK);
            if (chunk <= 4) {
                kernel_lm_argmax_stage1_q4_small_m<4><<<NBLK, 128, 0, stream>>>(
                    mat, d_hot_ids, n_hot, xc, pc, chunk, K);
            } else {
                kernel_lm_argmax_stage1_q4_small_m<8><<<NBLK, 128, 0, stream>>>(
                    mat, d_hot_ids, n_hot, xc, pc, chunk, K);
            }
            m_off += chunk;
        }
        kernel_lm_argmax_stage2<<<M, 128, 0, stream>>>(pairs, NBLK, d_out_id, d_out_margin, d_out_top2, M);
    } else {
        // Full sm_89 INT8 Tensor Core Stage 1 for M >= 2!
        // For Q3_G64, NBLK=48 (M<=8) / NBLK=72 (M>8) keeps 3-plane DRAM streaming at 215+ GB/s!
        const int nblk = (FMT == MuseFmt::Q3_G64)
            ? std::min(n_tiles, (M <= 8) ? 48 : 72)
            : std::min(n_tiles, 64);
        int m_off = 0;
        while (m_off < M) {
            const int rem   = M - m_off;
            constexpr bool ALLOW_BN3 = (FMT != MuseFmt::TQ1_256);
            const int chunk = (ALLOW_BN3 && rem > 16 && rem <= 24) ? rem : std::min(rem, 16);
            const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
            MuseTop2* pc = pairs + static_cast<size_t>(m_off) * static_cast<size_t>(nblk);
            if (chunk <= 8) {
                kernel_lm_argmax_stage1_tc<FMT, 1><<<nblk, 128, 0, stream>>>(
                    mat, d_hot_ids, n_hot, xc, pc, chunk, K);
            } else if (chunk <= 16) {
                kernel_lm_argmax_stage1_tc<FMT, 2><<<nblk, 128, 0, stream>>>(
                    mat, d_hot_ids, n_hot, xc, pc, chunk, K);
            } else {
                if constexpr (ALLOW_BN3) {
                    kernel_lm_argmax_stage1_tc<FMT, 3><<<nblk, 128, 0, stream>>>(
                        mat, d_hot_ids, n_hot, xc, pc, chunk, K);
                }
            }
            m_off += chunk;
        }
        kernel_lm_argmax_stage2<<<M, 128, 0, stream>>>(pairs, nblk, d_out_id, d_out_margin, d_out_top2, M);
    }
}

// Fallback multi-token Hot-Logits kernel for SONIC_Q4_G32
template <int M_CAP>
__global__ void __launch_bounds__(128) kernel_hot_logits_q4_small_m(
    MuseMatrixPtrs mat,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K,
    float inv_cap,
    float softcap) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int n_q8 = K >> 5;
    const uint4*  rqs = static_cast<const uint4*>(mat.p0)  + static_cast<size_t>(row) * static_cast<size_t>(n_q8);
    const __half* rsc = static_cast<const __half*>(mat.p1) + static_cast<size_t>(row) * static_cast<size_t>(n_q8);

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int g = lane; g < n_q8; g += 32) {
        const uint4 q = ld_global_cs_u4(rqs + g);
        const float wd = ld_half_cs_f32(rsc + g);
        const uint32_t l0 = ptx_lop3_and(q.x, 0x0F0F0F0Fu), l1 = ptx_lop3_and(q.y, 0x0F0F0F0Fu);
        const uint32_t l2 = ptx_lop3_and(q.z, 0x0F0F0F0Fu), l3 = ptx_lop3_and(q.w, 0x0F0F0F0Fu);
        const uint32_t h0 = ptx_lop3_and(q.x >> 4, 0x0F0F0F0Fu), h1 = ptx_lop3_and(q.y >> 4, 0x0F0F0F0Fu);
        const uint32_t h2 = ptx_lop3_and(q.z >> 4, 0x0F0F0F0Fu), h3 = ptx_lop3_and(q.w >> 4, 0x0F0F0F0Fu);
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M_cur) {
                const BlockQ8_1& bx = X_q8[static_cast<size_t>(m) * static_cast<size_t>(n_q8) + g];
                const int* xw = reinterpret_cast<const int*>(bx.qs);
                int dot = ptx_dp4a_s32(l0, __ldg(xw + 0), 0);
                dot     = ptx_dp4a_s32(l1, __ldg(xw + 1), dot);
                dot     = ptx_dp4a_s32(l2, __ldg(xw + 2), dot);
                dot     = ptx_dp4a_s32(l3, __ldg(xw + 3), dot);
                dot     = ptx_dp4a_s32(h0, __ldg(xw + 4), dot);
                dot     = ptx_dp4a_s32(h1, __ldg(xw + 5), dot);
                dot     = ptx_dp4a_s32(h2, __ldg(xw + 6), dot);
                dot     = ptx_dp4a_s32(h3, __ldg(xw + 7), dot);
                acc[m] = fmaf(wd, fmaf(__ldg(&bx.d), __int2float_rn(dot), -8.0f * __ldg(&bx.s)), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M_cur) {
            const float v = warp_sum_f32(acc[m]);
            if (lane == 0) {
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
                    apply_logit_epilogue(v, inv_cap, softcap);
            }
        }
    }
}

// ============================================================================
// 10. Muse-Glimmer Fused Logit Scale + Softcap Kernel
// ============================================================================
__global__ void __launch_bounds__(256) kernel_muse_scale_softcap_f32_vec4(
    float4* __restrict__ logits4,
    float inv_cap,
    float softcap,
    int64_t n4) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n4; i += stride) {
        float4 v = logits4[i];
        v.x = softcap * tanhf(v.x * inv_cap);
        v.y = softcap * tanhf(v.y * inv_cap);
        v.z = softcap * tanhf(v.z * inv_cap);
        v.w = softcap * tanhf(v.w * inv_cap);
        logits4[i] = v;
    }
}

__global__ void __launch_bounds__(256) kernel_muse_scale_softcap_f32_scalar(
    float* __restrict__ logits,
    float logit_scale,
    float softcap,
    int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    const bool do_cap = (softcap > 0.0f);
    const float inv_cap = do_cap ? (logit_scale / softcap) : logit_scale;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += stride) {
        const float v = logits[i];
        logits[i] = do_cap ? (softcap * tanhf(v * inv_cap)) : (v * inv_cap);
    }
}

// Unified M >= 2 INT8 Tensor Core dispatch across Q2_LM64, Q2_LM128, TQ1_256, VQ8_256, VQ8_128, Q3_G64
template <MuseFmt FMT, bool FUSED_LOGIT_EPILOGUE = false>
void dispatch_hyper_tc_multi_m(const MuseMatrixPtrs& mat,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream,
                               float inv_cap = 1.0f,
                               float softcap = 0.0f) {
    constexpr bool IS_VQ8 = (FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128);
    constexpr bool IS_Q3  = (FMT == MuseFmt::Q3_G64);

    const int n_q8    = K >> 5;
    const int n_sb256 = (K + 255) >> 8;
    const int grid16  = (N + 15) / 16;
    const int grid64  = (N + 63) / 64;
    const int grid128 = (N + 127) / 128;

    // Dispatch tuning measured on RTX 4060 (sm_89, 24 SMs, 24 MB L2):
    // - VQ8 N in [2048..8192] with K >= 3072 (ffn_down, attn_q, attn_o): 8-warp (128-row) skewed-CB
    //   double-buffered swapped 2D Split-K dim3(sk, grid128) — 2x X-load amortization, 1 barrier/sb,
    //   0 spills at 60-64 regs (ffn_down: 236 GB/s @ M=8, 208+ GB/s @ M=16; attn_q/o: 202-215 / 169-176 GB/s)!
    // - VQ8 N > 8192 (hot_lm 80K): 8-warp (128-row) skewed-CB double-buffered direct store (249 @ M=8, 229 @ M=16)!
    // - Q3_G64 fused hot-logits (56K & 16K prefix): persistent grid (48 @ M<=8, 72 @ M<=16) +
    //   coalesced smem output -> st.global.cs.f32 (208 GB/s @ M=8, 204 GB/s @ M=16, +66 GB/s!).
    // - N < 2048 (attn_k/v 512): 16row_splitk (32+ CTAs -> saturates all 24 SMs!).
    const bool use_splitk_64 = (!FUSED_LOGIT_EPILOGUE) && (N >= 2048) && (N <= 8192) && (n_sb256 >= 12);
    int split_k_lo = 1;
    int split_k_hi = 1;
    if (use_splitk_64) {
        if constexpr (IS_VQ8) {
            if (n_sb256 >= 48) {
                // Measured RTX 4060 cold-L2 with ld_global_cs_u4: pick exact divisor for 19968 (78%13=0),
                // 18432 (72%12=0), and 17408 (68%17=0) @ M<=8 (all fit 4.50 MiB det_buf with zero extra VRAM!),
                // and sk=11 @ M=9..16:
                split_k_lo = (n_sb256 % 13 == 0) ? 13 : ((n_sb256 % 12 == 0) ? 12 : ((n_sb256 % 17 == 0) ? 17 : 12));
                split_k_hi = 11;
            } else if (N <= 4096) {
                // 4096 x 6656 (Q/G): sk=6 @ M<=8 (0.051 ms), sk=3 @ M=9..16 (0.055 ms)
                split_k_lo = 6;
                split_k_hi = 3;
            } else {
                // 6656 x 4096 (O): sk=1 @ M<=8 (0.054 ms, zero reduce!), sk=3 @ M=9..16 (0.058 ms)
                split_k_lo = 1;
                split_k_hi = 3;
            }
        } else {
            split_k_lo = (n_sb256 >= 48) ? 8 : 3;
            split_k_hi = split_k_lo;
        }
    }
    size_t det_cap = 0;
    float* det_buf = use_splitk_64 ? det_splitk_workspace(det_cap) : nullptr;

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int max_c = (IS_Q3 && FUSED_LOGIT_EPILOGUE)
            ? ((rem > 16 && rem <= 24) ? 24 : 16)
            : (IS_VQ8
                ? ((rem > 16 && rem <= 24 && N >= 1024) ? 24 : 16)
                : ((N >= 1024) ? 32 : 16));
        const int chunk = std::min(rem, max_c);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yc = Y + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        const size_t out_elems = static_cast<size_t>(chunk) * static_cast<size_t>(N);
        const int sk_c = (use_splitk_64 && det_buf != nullptr)
            ? clamp_det_splitk((chunk <= 8) ? split_k_lo : split_k_hi, n_sb256, out_elems, det_cap)
            : 1;

        if constexpr (IS_Q3 && FUSED_LOGIT_EPILOGUE) {
            if (chunk <= 8) {
                const int nblk = std::min(grid64, 48);
                kernel_hot_logits_persist_tc<MuseFmt::Q3_G64, 1><<<nblk, 128, 0, stream>>>(
                    mat, xc, yc, chunk, N, K, inv_cap, softcap);
            } else if (chunk <= 16) {
                const int nblk = std::min(grid64, 72);
                kernel_hot_logits_persist_tc<MuseFmt::Q3_G64, 2><<<nblk, 128, 0, stream>>>(
                    mat, xc, yc, chunk, N, K, inv_cap, softcap);
            } else {
                const int nblk = std::min(grid64, 72);
                kernel_hot_logits_persist_tc<MuseFmt::Q3_G64, 3><<<nblk, 128, 0, stream>>>(
                    mat, xc, yc, chunk, N, K, inv_cap, softcap);
            }
        } else if (chunk <= 8) {
            if (sk_c > 1) {
                if constexpr (IS_VQ8) {
                    kernel_matmul_vq8_8w_tc<FMT, 1, true, false><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                        static_cast<const uint32_t*>(mat.p0),
                        static_cast<const uint4*>(mat.p1),
                        static_cast<const uint8_t*>(mat.p2),
                        static_cast<const float*>(mat.p3),
                        xc, det_buf, chunk, N, K);
                } else {
                    kernel_matmul_hyper_tc_64row<FMT, 1, false, true><<<dim3(sk_c, grid64), 128, 0, stream>>>(
                        mat, xc, det_buf, chunk, N, K, inv_cap, softcap);
                }
                reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
            } else if (N > 8192 || use_splitk_64) {
                if constexpr (IS_VQ8) {
                    kernel_matmul_vq8_8w_tc<FMT, 1, false, FUSED_LOGIT_EPILOGUE><<<grid128, 256, 0, stream>>>(
                        static_cast<const uint32_t*>(mat.p0),
                        static_cast<const uint4*>(mat.p1),
                        static_cast<const uint8_t*>(mat.p2),
                        static_cast<const float*>(mat.p3),
                        xc, yc, chunk, N, K, inv_cap, softcap);
                } else {
                    kernel_matmul_hyper_tc_64row<FMT, 1, FUSED_LOGIT_EPILOGUE, false><<<grid64, 128, 0, stream>>>(
                        mat, xc, yc, chunk, N, K, inv_cap, softcap);
                }
            } else {
                kernel_matmul_hyper_tc_16row_splitk<FMT, 1, FUSED_LOGIT_EPILOGUE><<<grid16, 128, 0, stream>>>(
                    mat, xc, yc, chunk, N, K, inv_cap, softcap);
            }
        } else if (chunk <= 16) {
            if (sk_c > 1) {
                if constexpr (IS_VQ8) {
                    kernel_matmul_vq8_8w_tc<FMT, 2, true, false><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                        static_cast<const uint32_t*>(mat.p0),
                        static_cast<const uint4*>(mat.p1),
                        static_cast<const uint8_t*>(mat.p2),
                        static_cast<const float*>(mat.p3),
                        xc, det_buf, chunk, N, K);
                } else {
                    kernel_matmul_hyper_tc_64row<FMT, 2, false, true><<<dim3(sk_c, grid64), 128, 0, stream>>>(
                        mat, xc, det_buf, chunk, N, K, inv_cap, softcap);
                }
                reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
            } else if (N >= 1024) {
                if constexpr (IS_VQ8) {
                    kernel_matmul_vq8_8w_tc<FMT, 2, false, FUSED_LOGIT_EPILOGUE><<<grid128, 256, 0, stream>>>(
                        static_cast<const uint32_t*>(mat.p0),
                        static_cast<const uint4*>(mat.p1),
                        static_cast<const uint8_t*>(mat.p2),
                        static_cast<const float*>(mat.p3),
                        xc, yc, chunk, N, K, inv_cap, softcap);
                } else {
                    kernel_matmul_hyper_tc_64row<FMT, 2, FUSED_LOGIT_EPILOGUE, false><<<grid64, 128, 0, stream>>>(
                        mat, xc, yc, chunk, N, K, inv_cap, softcap);
                }
            } else {
                kernel_matmul_hyper_tc_16row_splitk<FMT, 2, FUSED_LOGIT_EPILOGUE><<<grid16, 128, 0, stream>>>(
                    mat, xc, yc, chunk, N, K, inv_cap, softcap);
            }
        } else if constexpr (IS_VQ8) {
            if (sk_c > 1) {
                kernel_matmul_vq8_8w_tc<FMT, 3, true, false><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                    static_cast<const uint32_t*>(mat.p0),
                    static_cast<const uint4*>(mat.p1),
                    static_cast<const uint8_t*>(mat.p2),
                    static_cast<const float*>(mat.p3),
                    xc, det_buf, chunk, N, K);
                reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
            } else {
                kernel_matmul_vq8_8w_tc<FMT, 3, false, FUSED_LOGIT_EPILOGUE><<<grid128, 256, 0, stream>>>(
                    static_cast<const uint32_t*>(mat.p0),
                    static_cast<const uint4*>(mat.p1),
                    static_cast<const uint8_t*>(mat.p2),
                    static_cast<const float*>(mat.p3),
                    xc, yc, chunk, N, K, inv_cap, softcap);
            }
        } else {
            if (sk_c > 1) {
                kernel_matmul_hyper_tc_64row<FMT, 4, false, true><<<dim3(sk_c, grid64), 128, 0, stream>>>(
                    mat, xc, det_buf, chunk, N, K, inv_cap, softcap);
                reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
            } else {
                kernel_matmul_hyper_tc_64row<FMT, 4, FUSED_LOGIT_EPILOGUE, false><<<grid64, 128, 0, stream>>>(
                    mat, xc, yc, chunk, N, K, inv_cap, softcap);
            }
        }
        m_off += chunk;
    }
}

} // namespace

// ============================================================================
// Public API Implementations (All 36 Symbols in engine/include/sonic/muse_kernels.h)
// ============================================================================

void fwht64_inplace_cpu(float* data, int N, int K) {
    if (!data || N <= 0 || K < 64) return;
    const int n_blk = K >> 6;
    for (int r = 0; r < N; ++r) {
        float* row = data + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int b = 0; b < n_blk; ++b) {
            fwht64_block_cpu(row + static_cast<size_t>(b) * 64u);
        }
    }
}

void fwht64_inplace_gpu(float* data, int N, int K, cudaStream_t stream) {
    if (!data || N <= 0 || K < 64) return;
    const size_t total_blk = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_blk + 3u) / 4u);
    kernel_fwht64_inplace<<<grid, 128, 0, stream>>>(data, N, K);
}

void quantize_f32_to_sonic_q2_lm64_cpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm64_layout(N, K, off_sc, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    std::memset(base, 0, total_bytes);

    auto* dst_qs = reinterpret_cast<uint32_t*>(base);
    auto* dst_sc = reinterpret_cast<uint16_t*>(base + off_sc);
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);

    float buf[64];
    uint8_t q[64];
    uint32_t words[4];

    for (size_t g = 0; g < total_grp; ++g) {
        std::memcpy(buf, src_f32 + g * 64u, sizeof(buf));
        if (apply_wht64) {
            fwht64_block_cpu(buf);
        }
        dst_sc[g] = fit_q2_lm_scale_cpu(buf, 64, q);
        pack_q2_64_cpu(q, words);
        std::memcpy(dst_qs + g * 4u, words, 16u);
    }
}

void quantize_f32_to_sonic_q2_lm128_cpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (K & 127) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm128_layout(N, K, off_sc, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    std::memset(base, 0, total_bytes);

    auto* dst_qs = reinterpret_cast<uint32_t*>(base);
    auto* dst_sc = reinterpret_cast<uint16_t*>(base + off_sc);
    const size_t total_grp128 = static_cast<size_t>(N) * static_cast<size_t>(K >> 7);

    float buf[128];
    uint8_t q[128];
    uint32_t words[4];

    for (size_t g = 0; g < total_grp128; ++g) {
        std::memcpy(buf, src_f32 + g * 128u, sizeof(buf));
        if (apply_wht64) {
            fwht64_block_cpu(buf);
            fwht64_block_cpu(buf + 64);
        }
        dst_sc[g] = fit_q2_lm_scale_cpu(buf, 128, q);
        pack_q2_64_cpu(q, words);
        std::memcpy(dst_qs + (g * 2u + 0u) * 4u, words, 16u);
        pack_q2_64_cpu(q + 64, words);
        std::memcpy(dst_qs + (g * 2u + 1u) * 4u, words, 16u);
    }
}

void quantize_f32_to_sonic_tq1_256_cpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (K & 255) != 0) return;
    size_t off_tail = 0, off_d = 0, total_bytes = 0;
    sonic_tq1_256_layout(N, K, off_tail, off_d, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    std::memset(base, 0, total_bytes);

    auto* dst_qs5   = base;
    auto* dst_qtail = reinterpret_cast<uint32_t*>(base + off_tail);
    auto* dst_d01   = reinterpret_cast<uint16_t*>(base + off_d);
    const size_t total_sb = static_cast<size_t>(N) * static_cast<size_t>(K >> 8);

    float buf[256];
    uint8_t trits[128];

    for (size_t sb = 0; sb < total_sb; ++sb) {
        std::memcpy(buf, src_f32 + sb * 256u, sizeof(buf));
        if (apply_wht64) {
            fwht64_block_cpu(buf + 0);
            fwht64_block_cpu(buf + 64);
            fwht64_block_cpu(buf + 128);
            fwht64_block_cpu(buf + 192);
        }
        uint32_t qtail_val = 0u;
        for (int h = 0; h < 2; ++h) {
            const uint16_t dh = fit_tq1_128_cpu(buf + h * 128, trits);
            dst_d01[sb * 2u + static_cast<size_t>(h)] = dh;

            uint8_t* out5 = dst_qs5 + sb * 48u + static_cast<size_t>(h) * 24u;
            for (int b = 0; b < 24; ++b) {
                out5[b] = static_cast<uint8_t>(
                    trits[b * 4 + 0] +
                    3u  * trits[b * 4 + 1] +
                    9u  * trits[b * 4 + 2] +
                    27u * trits[b * 4 + 3] +
                    81u * trits[96 + b]);
            }
            uint32_t tail_h = 0u;
            for (int k = 0; k < 4; ++k) {
                tail_h |= (static_cast<uint32_t>(trits[120 + k]) << (k * 4 + 0));
                tail_h |= (static_cast<uint32_t>(trits[124 + k]) << (k * 4 + 2));
            }
            qtail_val |= (tail_h << (h * 16));
        }
        dst_qtail[sb] = qtail_val;
    }
}

void dequant_sonic_q2_lm64_to_f32_cpu(const void* src, float* dst_f32, int N, int K, bool inverse_wht64) {
    if (!src || !dst_f32 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm64_layout(N, K, off_sc, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const auto* src_qs = reinterpret_cast<const uint32_t*>(base);
    const auto* src_sc = reinterpret_cast<const uint16_t*>(base + off_sc);
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);

    uint32_t words[4];
    for (size_t g = 0; g < total_grp; ++g) {
        std::memcpy(words, src_qs + g * 4u, 16u);
        const float sc = host_f16_to_f32_hn(src_sc[g]);
        float* out = dst_f32 + g * 64u;
        unpack_q2_64_cpu(words, sc, out);
        if (inverse_wht64) {
            fwht64_block_cpu(out);
        }
    }
}

void dequant_sonic_q2_lm128_to_f32_cpu(const void* src, float* dst_f32, int N, int K, bool inverse_wht64) {
    if (!src || !dst_f32 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm128_layout(N, K, off_sc, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const auto* src_qs = reinterpret_cast<const uint32_t*>(base);
    const auto* src_sc = reinterpret_cast<const uint16_t*>(base + off_sc);
    const size_t total_grp128 = static_cast<size_t>(N) * static_cast<size_t>(K >> 7);

    uint32_t words[4];
    for (size_t g = 0; g < total_grp128; ++g) {
        const float sc = host_f16_to_f32_hn(src_sc[g]);
        float* out = dst_f32 + g * 128u;
        std::memcpy(words, src_qs + (g * 2u + 0u) * 4u, 16u);
        unpack_q2_64_cpu(words, sc, out);
        std::memcpy(words, src_qs + (g * 2u + 1u) * 4u, 16u);
        unpack_q2_64_cpu(words, sc, out + 64);
        if (inverse_wht64) {
            fwht64_block_cpu(out);
            fwht64_block_cpu(out + 64);
        }
    }
}

void dequant_sonic_tq1_256_to_f32_cpu(const void* src, float* dst_f32, int N, int K, bool inverse_wht64) {
    if (!src || !dst_f32 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    size_t off_tail = 0, off_d = 0, total_bytes = 0;
    sonic_tq1_256_layout(N, K, off_tail, off_d, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const auto* src_qs5   = base;
    const auto* src_qtail = reinterpret_cast<const uint32_t*>(base + off_tail);
    const auto* src_d01   = reinterpret_cast<const uint16_t*>(base + off_d);
    const size_t total_sb = static_cast<size_t>(N) * static_cast<size_t>(K >> 8);

    for (size_t sb = 0; sb < total_sb; ++sb) {
        const uint32_t qt = src_qtail[sb];
        float* out_sb = dst_f32 + sb * 256u;
        for (int h = 0; h < 2; ++h) {
            const float sc = host_f16_to_f32_hn(src_d01[sb * 2u + static_cast<size_t>(h)]);
            float* out = out_sb + h * 128;
            const uint8_t* in5 = src_qs5 + sb * 48u + static_cast<size_t>(h) * 24u;
            for (int b = 0; b < 24; ++b) {
                int v = in5[b];
                const int t0 = (v % 3) - 1; v /= 3;
                const int t1 = (v % 3) - 1; v /= 3;
                const int t2 = (v % 3) - 1; v /= 3;
                const int t3 = (v % 3) - 1; v /= 3;
                const int t4 = (v % 3) - 1;
                out[b * 4 + 0] = static_cast<float>(t0) * sc;
                out[b * 4 + 1] = static_cast<float>(t1) * sc;
                out[b * 4 + 2] = static_cast<float>(t2) * sc;
                out[b * 4 + 3] = static_cast<float>(t3) * sc;
                out[96 + b]    = static_cast<float>(t4) * sc;
            }
            const uint32_t tail_h = h ? (qt >> 16) : (qt & 0xFFFFu);
            for (int k = 0; k < 4; ++k) {
                const uint32_t c0 = (tail_h >> (k * 4 + 0)) & 3u;
                const uint32_t c1 = (tail_h >> (k * 4 + 2)) & 3u;
                const int t0 = (c0 == 0u) ? -1 : ((c0 == 2u) ? 1 : 0);
                const int t1 = (c1 == 0u) ? -1 : ((c1 == 2u) ? 1 : 0);
                out[120 + k] = static_cast<float>(t0) * sc;
                out[124 + k] = static_cast<float>(t1) * sc;
            }
            if (inverse_wht64) {
                fwht64_block_cpu(out);
                fwht64_block_cpu(out + 64);
            }
        }
    }
}

void quantize_f32_to_sonic_q2_lm64_gpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64, cudaStream_t stream) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm64_layout(N, K, off_sc, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    zero_gpu_gap(base, total_grp * 16u, off_sc, stream);
    zero_gpu_gap(base, off_sc + total_grp * 2u, total_bytes, stream);

    const int grid = static_cast<int>((total_grp + 3u) / 4u);
    auto* dst_qs = reinterpret_cast<uint4*>(base);
    auto* dst_sc = reinterpret_cast<__half*>(base + off_sc);
    if (apply_wht64) {
        kernel_quantize_f32_to_sonic_q2_lm64<true><<<grid, 128, 0, stream>>>(src_f32, dst_qs, dst_sc, N, K);
    } else {
        kernel_quantize_f32_to_sonic_q2_lm64<false><<<grid, 128, 0, stream>>>(src_f32, dst_qs, dst_sc, N, K);
    }
}

void quantize_f32_to_sonic_q2_lm128_gpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64, cudaStream_t stream) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (K & 127) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm128_layout(N, K, off_sc, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    const size_t n_g64  = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t n_g128 = static_cast<size_t>(N) * static_cast<size_t>(K >> 7);
    zero_gpu_gap(base, n_g64 * 16u, off_sc, stream);
    zero_gpu_gap(base, off_sc + n_g128 * 2u, total_bytes, stream);

    const int grid = static_cast<int>((n_g128 + 3u) / 4u);
    auto* dst_qs = reinterpret_cast<uint4*>(base);
    auto* dst_sc = reinterpret_cast<__half*>(base + off_sc);
    if (apply_wht64) {
        kernel_quantize_f32_to_sonic_q2_lm128<true><<<grid, 128, 0, stream>>>(src_f32, dst_qs, dst_sc, N, K);
    } else {
        kernel_quantize_f32_to_sonic_q2_lm128<false><<<grid, 128, 0, stream>>>(src_f32, dst_qs, dst_sc, N, K);
    }
}

void quantize_f32_to_sonic_tq1_256_gpu(const float* src_f32, void* dst, int N, int K, bool apply_wht64, cudaStream_t stream) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (K & 255) != 0) return;
    size_t off_tail = 0, off_d = 0, total_bytes = 0;
    sonic_tq1_256_layout(N, K, off_tail, off_d, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    const size_t total_sb = static_cast<size_t>(N) * static_cast<size_t>(K >> 8);
    zero_gpu_gap(base, total_sb * 48u, off_tail, stream);
    zero_gpu_gap(base, off_tail + total_sb * 4u, off_d, stream);
    zero_gpu_gap(base, off_d + total_sb * 4u, total_bytes, stream);

    const int grid = static_cast<int>((total_sb + 3u) / 4u);
    auto* dst_qs5   = base;
    auto* dst_qtail = reinterpret_cast<uint32_t*>(base + off_tail);
    auto* dst_d01   = reinterpret_cast<uint32_t*>(base + off_d);
    if (apply_wht64) {
        kernel_quantize_f32_to_sonic_tq1_256<true><<<grid, 128, 0, stream>>>(src_f32, dst_qs5, dst_qtail, dst_d01, N, K);
    } else {
        kernel_quantize_f32_to_sonic_tq1_256<false><<<grid, 128, 0, stream>>>(src_f32, dst_qs5, dst_qtail, dst_d01, N, K);
    }
}

void dequant_sonic_q2_lm64_to_f16_gpu(const void* src, void* dst_f16, int N, int K, cudaStream_t stream) {
    if (!src || !dst_f16 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm64_layout(N, K, off_sc, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_grp + 255u) / 256u);
    kernel_dequant_sonic_q2_to_f16<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const __half*>(base + off_sc),
        static_cast<__half*>(dst_f16), N, K);
}

void dequant_sonic_q2_lm128_to_f16_gpu(const void* src, void* dst_f16, int N, int K, cudaStream_t stream) {
    if (!src || !dst_f16 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    size_t off_sc = 0, total_bytes = 0;
    sonic_q2_lm128_layout(N, K, off_sc, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const size_t total_grp = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_grp + 255u) / 256u);
    kernel_dequant_sonic_q2_to_f16<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(base),
        reinterpret_cast<const __half*>(base + off_sc),
        static_cast<__half*>(dst_f16), N, K);
}

void dequant_sonic_tq1_256_to_f16_gpu(const void* src, void* dst_f16, int N, int K, cudaStream_t stream) {
    if (!src || !dst_f16 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    size_t off_tail = 0, off_d = 0, total_bytes = 0;
    sonic_tq1_256_layout(N, K, off_tail, off_d, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const size_t total_half = static_cast<size_t>(N) * static_cast<size_t>(K >> 7);
    const int grid = static_cast<int>((total_half + 255u) / 256u);
    kernel_dequant_sonic_tq1_256_to_f16<<<grid, 256, 0, stream>>>(
        base,
        reinterpret_cast<const uint32_t*>(base + off_tail),
        reinterpret_cast<const uint32_t*>(base + off_d),
        static_cast<__half*>(dst_f16), N, K);
}

// ============================================================================
// SONIC_VQ8_256 / SONIC_VQ8_128 CPU & GPU Public Implementations
// ============================================================================
void quantize_f32_to_sonic_vq8_cpu(const float* src_f32, void* dst, int N, int K, int group_size, bool apply_wht64) {
    if (!src_f32 || !dst || N <= 0 || K <= 0 || (group_size != 128 && group_size != 256) ||
        (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }

    size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, total_bytes = 0;
    sonic_vq8_layout(N, K, group_size, off_codes, off_qsc, off_row_sc, total_bytes);
    auto* base = static_cast<uint8_t*>(dst);
    std::memset(base, 0, total_bytes);

    auto* dst_cb_lo  = reinterpret_cast<uint32_t*>(base);
    auto* dst_cb_hi  = reinterpret_cast<uint32_t*>(base + 1024u);
    auto* dst_codes  = reinterpret_cast<uint16_t*>(base + off_codes);
    auto* dst_qsc    = base + off_qsc;
    auto* dst_row_sc = reinterpret_cast<float*>(base + off_row_sc);

    // 1. Sample up to 8,192 normalized positive 8-vectors for CPU K-means
    const size_t total_b64 = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int n_b64_samp = static_cast<int>(std::min<size_t>(1024u, total_b64));
    const int n_vec = n_b64_samp * 8;
    std::vector<float> vecs(static_cast<size_t>(n_vec) * 8u, 0.0f);
    float b64_buf[64];

    for (int s = 0; s < n_b64_samp; ++s) {
        const size_t b64_id = (static_cast<size_t>(s) * total_b64) / static_cast<size_t>(n_b64_samp);
        const size_t row    = b64_id / static_cast<size_t>(K >> 6);
        const size_t b_col  = b64_id % static_cast<size_t>(K >> 6);
        const size_t g_col  = (b_col * 64u) / static_cast<size_t>(group_size);
        const float* grp_p  = src_f32 + row * static_cast<size_t>(K) + g_col * static_cast<size_t>(group_size);

        float g_ss = 0.0f;
        for (int i = 0; i < group_size; ++i) g_ss += grp_p[i] * grp_p[i];
        const float grp_rms = std::sqrt(g_ss / static_cast<float>(group_size));
        const float inv_rms = (grp_rms > 1e-12f) ? (1.0f / grp_rms) : 0.0f;

        std::memcpy(b64_buf, src_f32 + row * static_cast<size_t>(K) + b_col * 64u, sizeof(b64_buf));
        if (apply_wht64) fwht64_block_cpu(b64_buf);
        float* out_v = vecs.data() + static_cast<size_t>(s) * 64u;
        for (int i = 0; i < 64; ++i) out_v[i] = std::fabs(b64_buf[i]) * inv_rms;
    }

    // 2. Deterministic Farthest-Point K-Means++ Init + 16-iteration Lloyd K-means
    float cent[256][8];
    {
        float mean_v[8] = {0.0f};
        for (int v = 0; v < n_vec; ++v) {
            const float* vp = vecs.data() + static_cast<size_t>(v) * 8u;
            for (int j = 0; j < 8; ++j) mean_v[j] += vp[j];
        }
        const float inv_n = 1.0f / static_cast<float>(std::max(n_vec, 1));
        for (int j = 0; j < 8; ++j) mean_v[j] *= inv_n;

        float best0_d = 1e30f;
        int best0_i = 0;
        for (int v = 0; v < n_vec; ++v) {
            const float* vp = vecs.data() + static_cast<size_t>(v) * 8u;
            float dist = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float df = vp[j] - mean_v[j];
                dist += df * df;
            }
            if (dist < best0_d) { best0_d = dist; best0_i = v; }
        }
        for (int j = 0; j < 8; ++j) cent[0][j] = vecs[static_cast<size_t>(best0_i) * 8u + static_cast<size_t>(j)];

        std::vector<float> min_dist(static_cast<size_t>(n_vec), 1e30f);
        for (int k = 1; k < 256; ++k) {
            const float* prev_c = cent[k - 1];
            float far_d = -1.0f;
            int far_i = k % n_vec;
            for (int v = 0; v < n_vec; ++v) {
                const float* vp = vecs.data() + static_cast<size_t>(v) * 8u;
                float dist = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float df = vp[j] - prev_c[j];
                    dist += df * df;
                }
                if (dist < min_dist[static_cast<size_t>(v)]) min_dist[static_cast<size_t>(v)] = dist;
                if (min_dist[static_cast<size_t>(v)] > far_d) {
                    far_d = min_dist[static_cast<size_t>(v)];
                    far_i = v;
                }
            }
            const int chosen = (far_d > 0.0f) ? far_i : (k % n_vec);
            for (int j = 0; j < 8; ++j) cent[k][j] = vecs[static_cast<size_t>(chosen) * 8u + static_cast<size_t>(j)];
        }
    }

    float sum_c[256][8];
    int   cnt_c[256];
    float half_n2[256];

    for (int iter = 0; iter < 16; ++iter) {
        std::memset(sum_c, 0, sizeof(sum_c));
        std::memset(cnt_c, 0, sizeof(cnt_c));
        for (int k = 0; k < 256; ++k) {
            float n2 = 0.0f;
            for (int j = 0; j < 8; ++j) n2 += cent[k][j] * cent[k][j];
            half_n2[k] = 0.5f * n2;
        }
        float max_err = -1.0f;
        int worst_idx = 0;
        for (int v = 0; v < n_vec; ++v) {
            const float* vp = vecs.data() + static_cast<size_t>(v) * 8u;
            float x_n2 = 0.0f;
            for (int j = 0; j < 8; ++j) x_n2 += vp[j] * vp[j];
            float best_s = -1e30f;
            int best_k = 0;
            for (int k = 0; k < 256; ++k) {
                float dot = 0.0f;
                for (int j = 0; j < 8; ++j) dot += vp[j] * cent[k][j];
                const float s = dot - half_n2[k];
                if (s > best_s) { best_s = s; best_k = k; }
            }
            const float err = std::max(0.0f, x_n2 - 2.0f * best_s);
            if (err > max_err) { max_err = err; worst_idx = v; }
            for (int j = 0; j < 8; ++j) sum_c[best_k][j] += vp[j];
            cnt_c[best_k] += 1;
        }
        for (int k = 0; k < 256; ++k) {
            if (cnt_c[k] > 0) {
                const float inv = 1.0f / static_cast<float>(cnt_c[k]);
                for (int j = 0; j < 8; ++j) cent[k][j] = sum_c[k][j] * inv;
            } else {
                const int rs = (worst_idx + k * 131 + iter * 997) % n_vec;
                for (int j = 0; j < 8; ++j) cent[k][j] = vecs[static_cast<size_t>(rs) * 8u + static_cast<size_t>(j)];
            }
        }
    }

    // 3. Quantize codebook centroids to positive int8 [0..127]
    float max_cb = 0.0f;
    for (int k = 0; k < 256; ++k) {
        for (int j = 0; j < 8; ++j) {
            if (cent[k][j] < 0.0f) cent[k][j] = 0.0f;
            if (cent[k][j] > max_cb) max_cb = cent[k][j];
        }
    }
    const float cb_scale = (max_cb > 1e-12f) ? (127.0f / max_cb) : 0.0f;
    float cb_f[256][8];
    float cb_half_n2[256];
    float tot_cb_n2 = 0.0f;
    for (int k = 0; k < 256; ++k) {
        uint32_t lo = 0u, hi = 0u;
        float n2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int q = std::min(127, std::max(0, static_cast<int>(std::lrintf(cent[k][j] * cb_scale))));
            cb_f[k][j] = static_cast<float>(q);
            n2 += cb_f[k][j] * cb_f[k][j];
            if (j < 4) lo |= (static_cast<uint32_t>(q) << (j * 8));
            else       hi |= (static_cast<uint32_t>(q) << ((j - 4) * 8));
        }
        dst_cb_lo[k] = lo;
        dst_cb_hi[k] = hi;
        cb_half_n2[k] = 0.5f * n2;
        tot_cb_n2 += n2;
    }
    const float inv_cb_rms = 1.0f / std::sqrt(std::max(tot_cb_n2 / (256.0f * 8.0f), 1e-6f));

    // 4. Quantize each row: 3-iter continuous d_g -> row_scale -> q_scales -> final codes
    const int n_grp = K / group_size;
    const int v_per_g = group_size >> 3;
    std::vector<float> row_rot(static_cast<size_t>(K));
    std::vector<float> d_grp(static_cast<size_t>(n_grp), 0.0f);

    auto find_best_k = [&](const float ax[8], float d_sc) -> int {
        float best_s = -1e30f;
        int best_k = 0;
        for (int k = 0; k < 256; ++k) {
            float dot = 0.0f;
            for (int j = 0; j < 8; ++j) dot += ax[j] * cb_f[k][j];
            const float s = dot - d_sc * cb_half_n2[k];
            if (s > best_s) { best_s = s; best_k = k; }
        }
        return best_k;
    };

    for (int r = 0; r < N; ++r) {
        std::memcpy(row_rot.data(), src_f32 + static_cast<size_t>(r) * static_cast<size_t>(K),
                    static_cast<size_t>(K) * sizeof(float));
        if (apply_wht64) {
            for (int c = 0; c < K; c += 64) fwht64_block_cpu(row_rot.data() + c);
        }

        float row_max_d = 0.0f;
        for (int g = 0; g < n_grp; ++g) {
            const float* gp = row_rot.data() + static_cast<size_t>(g) * static_cast<size_t>(group_size);
            float ss = 0.0f;
            for (int i = 0; i < group_size; ++i) ss += gp[i] * gp[i];
            const float rms = std::sqrt(ss / static_cast<float>(group_size));
            float dg = 0.0f;
            if (rms > 1e-12f) {
                dg = rms * inv_cb_rms;
                for (int it = 0; it < 3; ++it) {
                    float num = 0.0f, den = 0.0f;
                    for (int v = 0; v < v_per_g; ++v) {
                        float ax[8];
                        for (int j = 0; j < 8; ++j) ax[j] = std::fabs(gp[v * 8 + j]);
                        const int bk = find_best_k(ax, dg);
                        for (int j = 0; j < 8; ++j) num += ax[j] * cb_f[bk][j];
                        den += 2.0f * cb_half_n2[bk];
                    }
                    if (den > 1e-12f && num > 0.0f) dg = num / den;
                }
            }
            d_grp[static_cast<size_t>(g)] = dg;
            if (dg > row_max_d) row_max_d = dg;
        }

        const float row_sc = (row_max_d > 1e-12f) ? (row_max_d / 255.0f) : 0.0f;
        const float inv_row_sc = (row_sc > 0.0f) ? (255.0f / row_max_d) : 0.0f;
        dst_row_sc[r] = row_sc;

        uint8_t*  qsc_r   = dst_qsc   + static_cast<size_t>(r) * static_cast<size_t>(n_grp);
        uint16_t* codes_r = dst_codes + static_cast<size_t>(r) * static_cast<size_t>(K >> 3);

        for (int g = 0; g < n_grp; ++g) {
            const int q = (row_sc > 0.0f)
                ? std::min(255, std::max(0, static_cast<int>(std::lrintf(d_grp[static_cast<size_t>(g)] * inv_row_sc))))
                : 0;
            qsc_r[g] = static_cast<uint8_t>(q);
            const float d_q = static_cast<float>(q) * row_sc;
            const float* gp = row_rot.data() + static_cast<size_t>(g) * static_cast<size_t>(group_size);

            for (int v = 0; v < v_per_g; ++v) {
                float ax[8];
                uint32_t signs = 0u;
                for (int j = 0; j < 8; ++j) {
                    const float val = gp[v * 8 + j];
                    if (val < 0.0f) signs |= (1u << j);
                    ax[j] = std::fabs(val);
                }
                const int bk = (d_q > 0.0f) ? find_best_k(ax, d_q) : 0;
                codes_r[g * v_per_g + v] = static_cast<uint16_t>((signs << 8) | static_cast<uint32_t>(bk));
            }
        }
    }
}

void dequant_sonic_vq8_to_f32_cpu(const void* src, float* dst_f32, int N, int K, int group_size, bool inverse_wht64) {
    if (!src || !dst_f32 || N <= 0 || K <= 0 || (group_size != 128 && group_size != 256) ||
        (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }

    size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, total_bytes = 0;
    sonic_vq8_layout(N, K, group_size, off_codes, off_qsc, off_row_sc, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const auto* cb_lo  = reinterpret_cast<const uint32_t*>(base);
    const auto* cb_hi  = reinterpret_cast<const uint32_t*>(base + 1024u);
    const auto* codes  = reinterpret_cast<const uint16_t*>(base + off_codes);
    const auto* qsc    = base + off_qsc;
    const auto* row_sc = reinterpret_cast<const float*>(base + off_row_sc);

    const int n_grp = K / group_size;
    const int n_codes = K >> 3;

    for (int r = 0; r < N; ++r) {
        const float rsc = row_sc[r];
        const uint8_t*  qsc_r   = qsc   + static_cast<size_t>(r) * static_cast<size_t>(n_grp);
        const uint16_t* codes_r = codes + static_cast<size_t>(r) * static_cast<size_t>(n_codes);
        float* out_r = dst_f32 + static_cast<size_t>(r) * static_cast<size_t>(K);

        for (int v = 0; v < n_codes; ++v) {
            const int g = (v * 8) / group_size;
            const float sc = static_cast<float>(qsc_r[g]) * rsc;
            const uint32_t code = codes_r[v];
            const uint32_t idx  = code & 0xFFu;
            const uint32_t signs = code >> 8;
            const uint32_t lo = cb_lo[idx];
            const uint32_t hi = cb_hi[idx];
            for (int j = 0; j < 4; ++j) {
                const float m0 = static_cast<float>((lo >> (j * 8)) & 0xFFu);
                const float m1 = static_cast<float>((hi >> (j * 8)) & 0xFFu);
                out_r[v * 8 + j]     = ((signs & (1u << j))       ? -m0 : m0) * sc;
                out_r[v * 8 + j + 4] = ((signs & (1u << (j + 4))) ? -m1 : m1) * sc;
            }
        }
        if (inverse_wht64) {
            for (int c = 0; c < K; c += 64) {
                fwht64_block_cpu(out_r + c);
            }
        }
    }
}

void train_sonic_vq8_codebook_gpu(const float* d_sample_f32, int n_sample_rows, int K, int group_size,
                                  bool apply_wht64, uint32_t* d_cb_lo, uint32_t* d_cb_hi, cudaStream_t stream) {
    if (!d_sample_f32 || !d_cb_lo || !d_cb_hi || n_sample_rows <= 0 || K <= 0 ||
        (group_size != 128 && group_size != 256) || (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }

    const size_t total_b64 = static_cast<size_t>(n_sample_rows) * static_cast<size_t>(K >> 6);
    const int n_b64_samp = static_cast<int>(std::min<size_t>(2048u, total_b64));
    const int n_vec = n_b64_samp * 8;

    // Allocate ~600 KB temporary training scratch and free cleanly after stream sync
    const size_t vecs_bytes = static_cast<size_t>(n_vec) * 8u * sizeof(float);
    const size_t mind_bytes = static_cast<size_t>(n_vec) * sizeof(float);
    const size_t cent_bytes = 256u * 8u * sizeof(float);
    const size_t sum_bytes  = 256u * 8u * sizeof(float);
    const size_t cnt_bytes  = 256u * sizeof(int32_t);
    const size_t merr_bytes = sizeof(unsigned long long);
    const size_t off_mind   = sonic_align_up_size(vecs_bytes, 64u);
    const size_t off_cent   = sonic_align_up_size(off_mind + mind_bytes, 64u);
    const size_t off_sum    = sonic_align_up_size(off_cent + cent_bytes, 64u);
    const size_t off_cnt    = sonic_align_up_size(off_sum + sum_bytes, 64u);
    const size_t off_merr   = sonic_align_up_size(off_cnt + cnt_bytes, 64u);
    const size_t total_tmp  = sonic_align_up_size(off_merr + merr_bytes, 64u);

    uint8_t* d_tmp = nullptr;
    SONIC_CUDA_CHECK(cudaMalloc(&d_tmp, total_tmp));

    float*              d_vecs     = reinterpret_cast<float*>(d_tmp);
    float*              d_min_dist = reinterpret_cast<float*>(d_tmp + off_mind);
    float*              d_cent     = reinterpret_cast<float*>(d_tmp + off_cent);
    float*              d_sum      = reinterpret_cast<float*>(d_tmp + off_sum);
    int32_t*            d_cnt      = reinterpret_cast<int32_t*>(d_tmp + off_cnt);
    unsigned long long* d_max_err  = reinterpret_cast<unsigned long long*>(d_tmp + off_merr);

    const int grid_samp = (n_b64_samp + 3) / 4;
    if (apply_wht64) {
        kernel_vq8_sample_vectors<true><<<grid_samp, 128, 0, stream>>>(
            d_sample_f32, n_sample_rows, K, group_size, n_b64_samp, d_vecs);
    } else {
        kernel_vq8_sample_vectors<false><<<grid_samp, 128, 0, stream>>>(
            d_sample_f32, n_sample_rows, K, group_size, n_b64_samp, d_vecs);
    }

    // Deterministic Farthest-Point K-Means++ Init + 16 Lloyd Iterations
    kernel_vq8_kmeanspp_init<<<1, 512, 0, stream>>>(d_vecs, n_vec, d_min_dist, d_cent);

    const int grid_assign = (n_vec + 255) / 256;
    const size_t reset_bytes = total_tmp - off_sum;
    for (int iter = 0; iter < 16; ++iter) {
        SONIC_CUDA_CHECK(cudaMemsetAsync(d_tmp + off_sum, 0, reset_bytes, stream));
        kernel_vq8_kmeans_assign_accum<<<grid_assign, 256, 0, stream>>>(
            d_vecs, n_vec, d_cent, d_sum, d_cnt, d_max_err);
        kernel_vq8_kmeans_update<<<1, 256, 0, stream>>>(
            d_sum, d_cnt, d_vecs, n_vec, iter, d_max_err, d_cent);
    }

    kernel_vq8_pack_codebook<<<1, 256, 0, stream>>>(d_cent, d_cb_lo, d_cb_hi);

    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    SONIC_CUDA_CHECK(cudaFree(d_tmp));
}

void quantize_f32_slab_to_sonic_vq8_gpu(const float* d_src_f32,
                                        const uint32_t* d_cb_lo,
                                        const uint32_t* d_cb_hi,
                                        uint16_t* d_dst_codes,
                                        uint8_t* d_dst_qsc,
                                        float* d_dst_row_sc,
                                        int rc,
                                        int K,
                                        int group_size,
                                        bool apply_wht64,
                                        cudaStream_t stream) {
    if (!d_src_f32 || !d_cb_lo || !d_cb_hi || !d_dst_codes || !d_dst_qsc || !d_dst_row_sc ||
        rc <= 0 || K <= 0 || (group_size != 128 && group_size != 256) || (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }

    if (group_size == 256) {
        if (apply_wht64) {
            kernel_quantize_f32_slab_to_sonic_vq8<256, true><<<rc, 256, 0, stream>>>(
                d_src_f32, d_cb_lo, d_cb_hi, d_dst_codes, d_dst_qsc, d_dst_row_sc, rc, K);
        } else {
            kernel_quantize_f32_slab_to_sonic_vq8<256, false><<<rc, 256, 0, stream>>>(
                d_src_f32, d_cb_lo, d_cb_hi, d_dst_codes, d_dst_qsc, d_dst_row_sc, rc, K);
        }
    } else {
        if (apply_wht64) {
            kernel_quantize_f32_slab_to_sonic_vq8<128, true><<<rc, 256, 0, stream>>>(
                d_src_f32, d_cb_lo, d_cb_hi, d_dst_codes, d_dst_qsc, d_dst_row_sc, rc, K);
        } else {
            kernel_quantize_f32_slab_to_sonic_vq8<128, false><<<rc, 256, 0, stream>>>(
                d_src_f32, d_cb_lo, d_cb_hi, d_dst_codes, d_dst_qsc, d_dst_row_sc, rc, K);
        }
    }
}

void dequant_sonic_vq8_to_f16_gpu(const void* src, void* dst_f16, int N, int K, int group_size,
                                  cudaStream_t stream, int n_total_rows) {
    if (!src || !dst_f16 || N <= 0 || K <= 0 || (group_size != 128 && group_size != 256) ||
        (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }
    const int N_stride = (n_total_rows > 0) ? n_total_rows : N;
    size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, total_bytes = 0;
    sonic_vq8_layout(N_stride, K, group_size, off_codes, off_qsc, off_row_sc, total_bytes);
    const auto* base = static_cast<const uint8_t*>(src);
    const size_t total_g64 = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_g64 + 255u) / 256u);

    if (group_size == 256) {
        kernel_dequant_sonic_vq8_to_f16<256><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(base),
            reinterpret_cast<const uint4*>(base + off_codes),
            base + off_qsc,
            reinterpret_cast<const float*>(base + off_row_sc),
            static_cast<__half*>(dst_f16), N, K);
    } else {
        kernel_dequant_sonic_vq8_to_f16<128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(base),
            reinterpret_cast<const uint4*>(base + off_codes),
            base + off_qsc,
            reinterpret_cast<const float*>(base + off_row_sc),
            static_cast<__half*>(dst_f16), N, K);
    }
}

void rms_norm_wht64_to_q8_1(const float* x,
                            const float* weight,
                            float* out_f32,
                            BlockQ8_1* out_q8,
                            int M,
                            int K,
                            float eps,
                            bool apply_wht64,
                            cudaStream_t stream) {
    if (!x || M <= 0 || K <= 0) return;
    if (apply_wht64) {
        kernel_rms_norm_wht64_to_q8_1<true><<<M, 256, 0, stream>>>(
            x, weight, out_f32, out_q8, M, K, eps);
    } else {
        kernel_rms_norm_wht64_to_q8_1<false><<<M, 256, 0, stream>>>(
            x, weight, out_f32, out_q8, M, K, eps);
    }
}

void muse_post_norm_res_next_norm_q8_1(const float* x,
                                       const float* post_norm_w,
                                       float* residual_inout,
                                       const float* next_norm_w,
                                       float* out_next_f32,
                                       BlockQ8_1* out_next_q8,
                                       int M,
                                       int K,
                                       float post_eps,
                                       float next_eps,
                                       bool apply_wht64,
                                       cudaStream_t stream,
                                       const float* d_lora_scalar,
                                       const float* lora_b) {
    if (!x || !residual_inout || M <= 0 || K <= 0) return;
    const size_t smem_bytes = (next_norm_w != nullptr) ? (static_cast<size_t>(K) * sizeof(float)) : 0u;
    const bool use_smem = (next_norm_w != nullptr) && (smem_bytes <= 44u * 1024u);

    if (apply_wht64) {
        if (use_smem) {
            kernel_muse_post_norm_res_next_norm_q8_1<true, true><<<M, 256, smem_bytes, stream>>>(
                x, post_norm_w, residual_inout, next_norm_w, out_next_f32, out_next_q8,
                M, K, post_eps, next_eps, d_lora_scalar, lora_b);
        } else {
            kernel_muse_post_norm_res_next_norm_q8_1<true, false><<<M, 256, 0, stream>>>(
                x, post_norm_w, residual_inout, next_norm_w, out_next_f32, out_next_q8,
                M, K, post_eps, next_eps, d_lora_scalar, lora_b);
        }
    } else {
        if (use_smem) {
            kernel_muse_post_norm_res_next_norm_q8_1<false, true><<<M, 256, smem_bytes, stream>>>(
                x, post_norm_w, residual_inout, next_norm_w, out_next_f32, out_next_q8,
                M, K, post_eps, next_eps, d_lora_scalar, lora_b);
        } else {
            kernel_muse_post_norm_res_next_norm_q8_1<false, false><<<M, 256, 0, stream>>>(
                x, post_norm_w, residual_inout, next_norm_w, out_next_f32, out_next_q8,
                M, K, post_eps, next_eps, d_lora_scalar, lora_b);
        }
    }
}

void muse_attn_sigmoid_gate_to_q8_1(const float* attn_out,
                                    const float* gate,
                                    float* out_f32,
                                    BlockQ8_1* out_q8,
                                    int M,
                                    int K,
                                    bool apply_wht64,
                                    cudaStream_t stream,
                                    const float* lora_a,
                                    float lora_scale,
                                    float* d_lora_scalar_out) {
    if (!attn_out || !gate || M <= 0 || K <= 0 || (K & 63) != 0) return;
    if (lora_a && d_lora_scalar_out) {
        if (apply_wht64) {
            kernel_muse_attn_sigmoid_gate_lora_q8_1<true><<<M, 256, 0, stream>>>(
                attn_out, gate, out_f32, out_q8, M, K, lora_a, lora_scale, d_lora_scalar_out);
        } else {
            kernel_muse_attn_sigmoid_gate_lora_q8_1<false><<<M, 256, 0, stream>>>(
                attn_out, gate, out_f32, out_q8, M, K, lora_a, lora_scale, d_lora_scalar_out);
        }
        return;
    }
    const size_t total_g64 = static_cast<size_t>(M) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_g64 + 3u) / 4u);
    if (apply_wht64) {
        kernel_muse_gated_act_wht64_to_q8_1<false, true><<<grid, 128, 0, stream>>>(
            attn_out, gate, out_f32, out_q8, M, K);
    } else {
        kernel_muse_gated_act_wht64_to_q8_1<false, false><<<grid, 128, 0, stream>>>(
            attn_out, gate, out_f32, out_q8, M, K);
    }
}

void muse_swiglu_wht64_to_q8_1(const float* gate,
                               const float* up,
                               float* out_f32,
                               BlockQ8_1* out_q8,
                               int M,
                               int K,
                               bool apply_wht64,
                               cudaStream_t stream) {
    if (!gate || !up || M <= 0 || K <= 0 || (K & 63) != 0) return;
    const size_t total_g64 = static_cast<size_t>(M) * static_cast<size_t>(K >> 6);
    const int grid = static_cast<int>((total_g64 + 3u) / 4u);
    if (apply_wht64) {
        kernel_muse_gated_act_wht64_to_q8_1<true, true><<<grid, 128, 0, stream>>>(
            gate, up, out_f32, out_q8, M, K);
    } else {
        kernel_muse_gated_act_wht64_to_q8_1<true, false><<<grid, 128, 0, stream>>>(
            gate, up, out_f32, out_q8, M, K);
    }
}

void apply_lora_rank1_f32(const float* X,
                          const float* lora_a,
                          const float* lora_b,
                          float* Y_inout,
                          float scale,
                          int M,
                          int N,
                          int K,
                          cudaStream_t stream) {
    if (!X || !lora_a || !lora_b || !Y_inout || scale == 0.0f || M <= 0 || N <= 0 || K <= 0) return;
    kernel_apply_lora_rank1_f32<<<M, 256, 0, stream>>>(X, lora_a, lora_b, Y_inout, scale, M, N, K);
}

void apply_lora_rank1_sparse_f32(const int32_t* d_active_idx,
                                 const float* d_active_vals,
                                 const int32_t* d_active_count,
                                 const float* lora_a,
                                 const float* lora_b,
                                 float* Y_inout,
                                 float scale,
                                 int N,
                                 cudaStream_t stream) {
    if (!d_active_idx || !d_active_vals || !d_active_count || !lora_a || !lora_b || !Y_inout ||
        scale == 0.0f || N <= 0) {
        return;
    }
    kernel_apply_lora_rank1_sparse_f32<<<1, 256, 0, stream>>>(
        d_active_idx, d_active_vals, d_active_count, lora_a, lora_b, Y_inout, scale, N);
}

void matmul_muse_qkvg_m1(const void* Wq, SonicWeightFormat fmt_q, float* Yq, int Nq,
                         const void* Wg, SonicWeightFormat fmt_g, float* Yg, int Ng,
                         const void* Wk, SonicWeightFormat fmt_k, float* Yk, int Nk,
                         const void* Wv, SonicWeightFormat fmt_v, float* Yv, int Nv,
                         const BlockQ8_1* X_q8,
                         int K,
                         cudaStream_t stream) {
    if (!X_q8 || K <= 0 || (K & 31) != 0) return;

    // Fast-path dispatch for any SONIC_VQ4_300 projections (uses 1 KB SMEM codebook DP4A / fused dual M=1)
    if (Wq && Yq && Nq > 0 && fmt_q == SonicWeightFormat::SONIC_VQ4_300 &&
        Wg && Yg && Ng > 0 && fmt_g == SonicWeightFormat::SONIC_VQ4_300 && Nq == Ng) {
        matmul_sonic_vq4_300_dual_q8_1(Wq, Wg, X_q8, Yq, Yg, 1, Nq, K, stream);
        Wq = nullptr;
        Wg = nullptr;
    } else {
        if (Wq && Yq && Nq > 0 && fmt_q == SonicWeightFormat::SONIC_VQ4_300) {
            matmul_sonic_vq4_300_q8_1(Wq, X_q8, Yq, 1, Nq, K, stream);
            Wq = nullptr;
        }
        if (Wg && Yg && Ng > 0 && fmt_g == SonicWeightFormat::SONIC_VQ4_300) {
            matmul_sonic_vq4_300_q8_1(Wg, X_q8, Yg, 1, Ng, K, stream);
            Wg = nullptr;
        }
    }
    if (Wk && Yk && Nk > 0 && fmt_k == SonicWeightFormat::SONIC_VQ4_300 &&
        Wv && Yv && Nv > 0 && fmt_v == SonicWeightFormat::SONIC_VQ4_300 && Nk == Nv) {
        matmul_sonic_vq4_300_dual_q8_1(Wk, Wv, X_q8, Yk, Yv, 1, Nk, K, stream);
        Wk = nullptr;
        Wv = nullptr;
    } else {
        if (Wk && Yk && Nk > 0 && fmt_k == SonicWeightFormat::SONIC_VQ4_300) {
            matmul_sonic_vq4_300_q8_1(Wk, X_q8, Yk, 1, Nk, K, stream);
            Wk = nullptr;
        }
        if (Wv && Yv && Nv > 0 && fmt_v == SonicWeightFormat::SONIC_VQ4_300) {
            matmul_sonic_vq4_300_q8_1(Wv, X_q8, Yv, 1, Nv, K, stream);
            Wv = nullptr;
        }
    }

    const int bq = (Wq && Yq && Nq > 0) ? ((Nq + 7) / 8) : 0;
    const int bg = (Wg && Yg && Ng > 0) ? ((Ng + 7) / 8) : 0;
    const int bk = (Wk && Yk && Nk > 0) ? ((Nk + 7) / 8) : 0;
    const int bv = (Wv && Yv && Nv > 0) ? ((Nv + 7) / 8) : 0;
    const int total_ctas = bq + bg + bk + bv;
    if (total_ctas <= 0) return;

    QkvgPack pack{};
    const MuseFmt fq = to_muse_fmt(fmt_q);
    const MuseFmt fg = to_muse_fmt(fmt_g);
    const MuseFmt fk = to_muse_fmt(fmt_k);
    const MuseFmt fv = to_muse_fmt(fmt_v);

    pack.p[0] = {bq > 0 ? unpack_muse_ptrs(Wq, fq, Nq, K) : MuseMatrixPtrs{nullptr, nullptr, nullptr, nullptr}, Yq, Nq, bq, fq};
    pack.p[1] = {bg > 0 ? unpack_muse_ptrs(Wg, fg, Ng, K) : MuseMatrixPtrs{nullptr, nullptr, nullptr, nullptr}, Yg, Ng, bq + bg, fg};
    pack.p[2] = {bk > 0 ? unpack_muse_ptrs(Wk, fk, Nk, K) : MuseMatrixPtrs{nullptr, nullptr, nullptr, nullptr}, Yk, Nk, bq + bg + bk, fk};
    pack.p[3] = {bv > 0 ? unpack_muse_ptrs(Wv, fv, Nv, K) : MuseMatrixPtrs{nullptr, nullptr, nullptr, nullptr}, Yv, Nv, total_ctas, fv};

    const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    if (smem_x <= 40u * 1024u) {
        kernel_matmul_muse_qkvg_m1<true><<<total_ctas, 128, smem_x, stream>>>(pack, X_q8, K);
    } else {
        kernel_matmul_muse_qkvg_m1<false><<<total_ctas, 128, 0, stream>>>(pack, X_q8, K);
    }
}

void apply_lora_f32(const float* X,
                    const float* lora_a,
                    const float* lora_b,
                    float* Y_inout,
                    float* d_tmp_mr,
                    float scale,
                    int M,
                    int N,
                    int K,
                    int R,
                    cudaStream_t stream) {
    if (!X || !lora_a || !lora_b || !Y_inout || scale == 0.0f || M <= 0 || N <= 0 || K <= 0 || R <= 0) return;
    if (R == 1) {
        apply_lora_rank1_f32(X, lora_a, lora_b, Y_inout, scale, M, N, K, stream);
        return;
    }
    if (!d_tmp_mr) return;
    kernel_lora_stage1_xa<<<dim3(R, M), 256, 0, stream>>>(X, lora_a, d_tmp_mr, scale, M, K, R);
    kernel_lora_stage2_add_b<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(d_tmp_mr, lora_b, Y_inout, M, N, R);
}

void matmul_sonic_q2_lm64_q8_1(const void* W,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream) {
    if (!W || !X_q8 || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W, MuseFmt::Q2_LM64, N, K);

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const auto* W_qs = static_cast<const uint4*>(mat.p0);
        const auto* W_sc = static_cast<const __half*>(mat.p1);
        if (smem_x <= 44u * 1024u) {
            kernel_matmul_sonic_q2_m1<false, true><<<grid, 128, smem_x, stream>>>(W_qs, W_sc, X_q8, Y, N, K);
        } else {
            kernel_matmul_sonic_q2_m1<false, false><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, Y, N, K);
        }
        return;
    }

    dispatch_hyper_tc_multi_m<MuseFmt::Q2_LM64>(mat, X_q8, Y, M, N, K, stream);
}

void matmul_sonic_q2_lm128_q8_1(const void* W,
                                const BlockQ8_1* X_q8,
                                float* Y,
                                int M,
                                int N,
                                int K,
                                cudaStream_t stream) {
    if (!W || !X_q8 || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W, MuseFmt::Q2_LM128, N, K);

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const auto* W_qs = static_cast<const uint4*>(mat.p0);
        const auto* W_sc = static_cast<const __half*>(mat.p1);
        if (smem_x <= 44u * 1024u) {
            kernel_matmul_sonic_q2_m1<true, true><<<grid, 128, smem_x, stream>>>(W_qs, W_sc, X_q8, Y, N, K);
        } else {
            kernel_matmul_sonic_q2_m1<true, false><<<grid, 128, 0, stream>>>(W_qs, W_sc, X_q8, Y, N, K);
        }
        return;
    }

    dispatch_hyper_tc_multi_m<MuseFmt::Q2_LM128>(mat, X_q8, Y, M, N, K, stream);
}

void matmul_sonic_tq1_256_q8_1(const void* W,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream) {
    if (!W || !X_q8 || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W, MuseFmt::TQ1_256, N, K);

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const auto* W_qs5   = static_cast<const uint8_t*>(mat.p0);
        const auto* W_qtail = static_cast<const uint32_t*>(mat.p1);
        const auto* W_d01   = static_cast<const uint32_t*>(mat.p2);
        if (smem_x <= 42u * 1024u) {
            kernel_matmul_sonic_tq1_256_m1<true><<<grid, 128, smem_x, stream>>>(
                W_qs5, W_qtail, W_d01, X_q8, Y, N, K);
        } else {
            kernel_matmul_sonic_tq1_256_m1<false><<<grid, 128, 0, stream>>>(
                W_qs5, W_qtail, W_d01, X_q8, Y, N, K);
        }
        return;
    }

    dispatch_hyper_tc_multi_m<MuseFmt::TQ1_256>(mat, X_q8, Y, M, N, K, stream);
}

void matmul_sonic_vq8_q8_1(const void* W,
                           const BlockQ8_1* X_q8,
                           float* Y,
                           int M,
                           int N,
                           int K,
                           int group_size,
                           cudaStream_t stream) {
    if (!W || !X_q8 || !Y || M <= 0 || N <= 0 || K <= 0 ||
        (group_size != 128 && group_size != 256) || (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }

    const MuseFmt fmt = (group_size == 128) ? MuseFmt::VQ8_128 : MuseFmt::VQ8_256;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W, fmt, N, K);

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        // Keep dynamic smem <= 16 KB so large-K matrices (ffn_down K=19968) preserve 8 CTAs/SM occupancy!
        const bool use_smem = (smem_x <= 16u * 1024u);
        const auto* W_cb    = static_cast<const uint32_t*>(mat.p0);
        const auto* W_codes = static_cast<const uint4*>(mat.p1);
        const auto* W_qsc   = static_cast<const uint8_t*>(mat.p2);
        const auto* W_rsc   = static_cast<const float*>(mat.p3);

        if (group_size == 256) {
            if (use_smem) {
                kernel_matmul_sonic_vq8_m1<256, true><<<grid, 128, smem_x, stream>>>(W_cb, W_codes, W_qsc, W_rsc, X_q8, Y, N, K);
            } else {
                kernel_matmul_sonic_vq8_m1<256, false><<<grid, 128, 0, stream>>>(W_cb, W_codes, W_qsc, W_rsc, X_q8, Y, N, K);
            }
        } else {
            if (use_smem) {
                kernel_matmul_sonic_vq8_m1<128, true><<<grid, 128, smem_x, stream>>>(W_cb, W_codes, W_qsc, W_rsc, X_q8, Y, N, K);
            } else {
                kernel_matmul_sonic_vq8_m1<128, false><<<grid, 128, 0, stream>>>(W_cb, W_codes, W_qsc, W_rsc, X_q8, Y, N, K);
            }
        }
        return;
    }

    if (group_size == 256) {
        dispatch_hyper_tc_multi_m<MuseFmt::VQ8_256>(mat, X_q8, Y, M, N, K, stream);
    } else {
        dispatch_hyper_tc_multi_m<MuseFmt::VQ8_128>(mat, X_q8, Y, M, N, K, stream);
    }
}

void matmul_sonic_vq8_dual_q8_1(const void* W_a, SonicWeightFormat fmt_a,
                                const void* W_b, SonicWeightFormat fmt_b,
                                const BlockQ8_1* X_q8,
                                float* Y_a, float* Y_b,
                                int M, int N, int K, cudaStream_t stream) {
    if (!W_a || !W_b || !X_q8 || !Y_a || !Y_b || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) {
        return;
    }

    const bool a_256 = (fmt_a == SonicWeightFormat::SONIC_VQ8_256);
    const bool a_128 = (fmt_a == SonicWeightFormat::SONIC_VQ8_128);
    const bool b_256 = (fmt_b == SonicWeightFormat::SONIC_VQ8_256);
    const bool b_128 = (fmt_b == SonicWeightFormat::SONIC_VQ8_128);
    const bool both_vq8 = (a_256 || a_128) && (b_256 || b_128);

    if (!both_vq8 || (M >= 2 && N < 512)) {
        auto run_single = [&](const void* W, SonicWeightFormat fmt, float* Y) {
            switch (fmt) {
                case SonicWeightFormat::SONIC_VQ8_256:  matmul_sonic_vq8_q8_1(W, X_q8, Y, M, N, K, 256, stream); break;
                case SonicWeightFormat::SONIC_VQ8_128:  matmul_sonic_vq8_q8_1(W, X_q8, Y, M, N, K, 128, stream); break;
                case SonicWeightFormat::SONIC_Q2_LM64:  matmul_sonic_q2_lm64_q8_1(W, X_q8, Y, M, N, K, stream); break;
                case SonicWeightFormat::SONIC_Q2_LM128: matmul_sonic_q2_lm128_q8_1(W, X_q8, Y, M, N, K, stream); break;
                case SonicWeightFormat::SONIC_TQ1_256:  matmul_sonic_tq1_256_q8_1(W, X_q8, Y, M, N, K, stream); break;
                default: break;
            }
        };
        run_single(W_a, fmt_a, Y_a);
        run_single(W_b, fmt_b, Y_b);
        return;
    }

    const int gs_a = a_256 ? 256 : 128;
    const int gs_b = b_256 ? 256 : 128;
    if ((K % gs_a) != 0 || (K % gs_b) != 0) {
        return;
    }

    if (a_256 && b_256) {
        dispatch_vq8_dual<MuseFmt::VQ8_256, MuseFmt::VQ8_256>(W_a, W_b, X_q8, Y_a, Y_b, M, N, K, stream);
    } else if (a_128 && b_128) {
        dispatch_vq8_dual<MuseFmt::VQ8_128, MuseFmt::VQ8_128>(W_a, W_b, X_q8, Y_a, Y_b, M, N, K, stream);
    } else if (a_256 && b_128) {
        dispatch_vq8_dual<MuseFmt::VQ8_256, MuseFmt::VQ8_128>(W_a, W_b, X_q8, Y_a, Y_b, M, N, K, stream);
    } else {
        dispatch_vq8_dual<MuseFmt::VQ8_128, MuseFmt::VQ8_256>(W_a, W_b, X_q8, Y_a, Y_b, M, N, K, stream);
    }
}

void matmul_sonic_q2_gate_up_swiglu(const void* W_gate,
                                    SonicWeightFormat fmt_gate,
                                    const void* W_up,
                                    SonicWeightFormat fmt_up,
                                    const BlockQ8_1* X_q8,
                                    float* Y_f32,
                                    BlockQ8_1* Y_q8,
                                    int M,
                                    int N,
                                    int K,
                                    bool apply_wht64,
                                    cudaStream_t stream,
                                    const float* lora_a,
                                    float lora_scale,
                                    float* d_lora_scalar_out) {
    if (!W_gate || !W_up || !X_q8 || M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    if (fmt_gate == SonicWeightFormat::SONIC_VQ4_300 && fmt_up == SonicWeightFormat::SONIC_VQ4_300) {
        matmul_sonic_vq4_300_gate_up_swiglu(
            W_gate, W_up, X_q8, Y_f32, Y_q8, M, N, K, apply_wht64, stream, lora_a, lora_scale, d_lora_scalar_out);
        return;
    }
    const bool do_lora = (lora_a != nullptr) && (d_lora_scalar_out != nullptr);
    if (do_lora && lora_scale == 0.0f) {
        SONIC_CUDA_CHECK(cudaMemsetAsync(d_lora_scalar_out, 0, static_cast<size_t>(M) * sizeof(float), stream));
    }
    const float* lora_a_eff = (do_lora && lora_scale != 0.0f) ? lora_a : nullptr;
    float* lora_sc_eff      = (do_lora && lora_scale != 0.0f) ? d_lora_scalar_out : nullptr;

    const MuseFmt fg = to_muse_fmt(fmt_gate);
    const MuseFmt fu = to_muse_fmt(fmt_up);

    if (fg == fu) {
        switch (fg) {
            case MuseFmt::Q2_LM64:  dispatch_gate_up_swiglu_same<MuseFmt::Q2_LM64 >(W_gate, W_up, X_q8, Y_f32, Y_q8, M, N, K, apply_wht64, stream, lora_a_eff, lora_scale, lora_sc_eff); return;
            case MuseFmt::Q2_LM128: dispatch_gate_up_swiglu_same<MuseFmt::Q2_LM128>(W_gate, W_up, X_q8, Y_f32, Y_q8, M, N, K, apply_wht64, stream, lora_a_eff, lora_scale, lora_sc_eff); return;
            case MuseFmt::TQ1_256:  dispatch_gate_up_swiglu_same<MuseFmt::TQ1_256 >(W_gate, W_up, X_q8, Y_f32, Y_q8, M, N, K, apply_wht64, stream, lora_a_eff, lora_scale, lora_sc_eff); return;
            case MuseFmt::VQ8_256:  dispatch_gate_up_swiglu_same<MuseFmt::VQ8_256 >(W_gate, W_up, X_q8, Y_f32, Y_q8, M, N, K, apply_wht64, stream, lora_a_eff, lora_scale, lora_sc_eff); return;
            case MuseFmt::VQ8_128:  dispatch_gate_up_swiglu_same<MuseFmt::VQ8_128 >(W_gate, W_up, X_q8, Y_f32, Y_q8, M, N, K, apply_wht64, stream, lora_a_eff, lora_scale, lora_sc_eff); return;
            default: break;
        }
    }

    // General mixed-format path (supports any pair of Q2 / TQ1 / VQ8_256 / VQ8_128!)
    const MuseMatrixPtrs mg = unpack_muse_ptrs(W_gate, fg, N, K);
    const MuseMatrixPtrs mu = unpack_muse_ptrs(W_up,   fu, N, K);
    const int grid = (N + 63) / 64;
    const bool det_lora = (lora_a_eff != nullptr) && (lora_sc_eff != nullptr) && (grid <= kDetLoraMaxGrid);
    float* lora_part = det_lora ? det_lora_partial_ptr() : nullptr;

    if (M == 1) {
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 36u * 1024u);
        if (apply_wht64) {
            if (use_smem) {
                kernel_gate_up_swiglu_m1_mixed<true, true><<<grid, 256, smem_x, stream>>>(
                    mg, fg, mu, fu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a_eff : nullptr, lora_scale, lora_part);
            } else {
                kernel_gate_up_swiglu_m1_mixed<true, false><<<grid, 256, 0, stream>>>(
                    mg, fg, mu, fu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a_eff : nullptr, lora_scale, lora_part);
            }
        } else {
            if (use_smem) {
                kernel_gate_up_swiglu_m1_mixed<false, true><<<grid, 256, smem_x, stream>>>(
                    mg, fg, mu, fu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a_eff : nullptr, lora_scale, lora_part);
            } else {
                kernel_gate_up_swiglu_m1_mixed<false, false><<<grid, 256, 0, stream>>>(
                    mg, fg, mu, fu, X_q8, Y_f32, Y_q8, N, K, det_lora ? lora_a_eff : nullptr, lora_scale, lora_part);
            }
        }
        if (det_lora) {
            kernel_reduce_lora_scalar_det<<<1, 256, 0, stream>>>(lora_part, lora_sc_eff, grid, 1);
        }
        return;
    }

    const int n_q8_in  = K >> 5;
    const int n_q8_out = (N + 31) >> 5;
    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int chunk = std::min(rem, 16);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8_in);
        float* yf_c = Y_f32 ? (Y_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(N)) : nullptr;
        BlockQ8_1* yq_c = Y_q8 ? (Y_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8_out)) : nullptr;
        float* lora_sc_c = lora_sc_eff ? (lora_sc_eff + m_off) : nullptr;
        const float* la_c = det_lora ? lora_a_eff : nullptr;

        if (chunk <= 8) {
            if (apply_wht64) {
                kernel_gate_up_swiglu_tc_mixed<1, true><<<grid, 256, 0, stream>>>(mg, fg, mu, fu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
            } else {
                kernel_gate_up_swiglu_tc_mixed<1, false><<<grid, 256, 0, stream>>>(mg, fg, mu, fu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
            }
        } else {
            if (apply_wht64) {
                kernel_gate_up_swiglu_tc_mixed<2, true><<<grid, 256, 0, stream>>>(mg, fg, mu, fu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
            } else {
                kernel_gate_up_swiglu_tc_mixed<2, false><<<grid, 256, 0, stream>>>(mg, fg, mu, fu, xc, yf_c, yq_c, chunk, N, K, la_c, lora_scale, lora_part);
            }
        }
        if (det_lora && lora_sc_c != nullptr) {
            kernel_reduce_lora_scalar_det<<<chunk, 256, 0, stream>>>(lora_part, lora_sc_c, grid, chunk);
        }
        m_off += chunk;
    }
}

void muse_sparse_ffn_select_active(const float* gate_out,
                                   int32_t* d_active_idx,
                                   float* d_active_silu,
                                   int32_t* d_active_count,
                                   int N_ff,
                                   float abs_threshold,
                                   cudaStream_t stream) {
    if (!gate_out || !d_active_idx || !d_active_silu || !d_active_count || N_ff <= 0) return;
    SONIC_CUDA_CHECK(cudaMemsetAsync(d_active_count, 0, sizeof(int32_t), stream));
    const int grid = (N_ff + 255) / 256;
    kernel_muse_sparse_ffn_select_active<<<grid, 256, 0, stream>>>(
        gate_out, d_active_idx, d_active_silu, d_active_count, N_ff, abs_threshold);
}

void muse_sparse_ffn_up_and_down_m1(const void* W_up,
                                    SonicWeightFormat fmt_up,
                                    const void* W_down_nm,
                                    SonicWeightFormat fmt_down_nm,
                                    const BlockQ8_1* X_q8,
                                    const int32_t* d_active_idx,
                                    const float* d_active_silu,
                                    const int32_t* d_active_count,
                                    float* d_act_vals,
                                    float* Y_out,
                                    int N_ff,
                                    int N_embd,
                                    cudaStream_t stream) {
    if (!W_up || !W_down_nm || !X_q8 || !d_active_idx || !d_active_silu || !d_active_count ||
        !d_act_vals || !Y_out || N_ff <= 0 || N_embd <= 0 || (N_embd & 63) != 0) {
        return;
    }

    const MuseFmt f_up = to_muse_fmt(fmt_up);
    const MuseMatrixPtrs m_up = unpack_muse_ptrs(W_up, f_up, N_ff, N_embd);
    const int grid_up = std::min(192, (N_ff + 3) / 4);
    const size_t smem_x = static_cast<size_t>(N_embd >> 5) * sizeof(BlockQ8_1);
    const bool use_smem = (smem_x <= 40u * 1024u);

    auto launch_up = [&](auto fmt_tag) {
        constexpr MuseFmt F = decltype(fmt_tag)::value;
        if (use_smem) {
            kernel_sparse_ffn_up_pass_m1<F, true><<<grid_up, 128, smem_x, stream>>>(
                m_up, X_q8, d_active_idx, d_active_silu, d_active_count, d_act_vals, N_ff, N_embd);
        } else {
            kernel_sparse_ffn_up_pass_m1<F, false><<<grid_up, 128, 0, stream>>>(
                m_up, X_q8, d_active_idx, d_active_silu, d_active_count, d_act_vals, N_ff, N_embd);
        }
    };

    switch (f_up) {
        case MuseFmt::Q2_LM64:  launch_up(std::integral_constant<MuseFmt, MuseFmt::Q2_LM64>{});  break;
        case MuseFmt::Q2_LM128: launch_up(std::integral_constant<MuseFmt, MuseFmt::Q2_LM128>{}); break;
        case MuseFmt::VQ8_256:  launch_up(std::integral_constant<MuseFmt, MuseFmt::VQ8_256>{});  break;
        case MuseFmt::VQ8_128:  launch_up(std::integral_constant<MuseFmt, MuseFmt::VQ8_128>{});  break;
        default:                launch_up(std::integral_constant<MuseFmt, MuseFmt::TQ1_256>{});  break;
    }

    const MuseFmt f_dn = to_muse_fmt(fmt_down_nm);
    const MuseMatrixPtrs m_dn = unpack_muse_ptrs(W_down_nm, f_dn, N_ff, N_embd);
    if (f_dn == MuseFmt::Q2_LM64) {
        const int grid_dn = (N_embd + 127) / 128;
        kernel_sparse_ffn_down_q2_nm<false><<<grid_dn, 256, 0, stream>>>(
            static_cast<const uint32_t*>(m_dn.p0),
            static_cast<const __half*>(m_dn.p1),
            d_active_idx, d_act_vals, d_active_count, Y_out, N_ff, N_embd);
    } else if (f_dn == MuseFmt::Q2_LM128) {
        const int grid_dn = (N_embd + 127) / 128;
        kernel_sparse_ffn_down_q2_nm<true><<<grid_dn, 256, 0, stream>>>(
            static_cast<const uint32_t*>(m_dn.p0),
            static_cast<const __half*>(m_dn.p1),
            d_active_idx, d_act_vals, d_active_count, Y_out, N_ff, N_embd);
    } else {
        const int grid_dn = N_embd >> 7;
        kernel_sparse_ffn_down_tq1_nm<<<grid_dn, 256, 0, stream>>>(
            static_cast<const uint8_t*>(m_dn.p0),
            static_cast<const uint32_t*>(m_dn.p1),
            static_cast<const uint32_t*>(m_dn.p2),
            d_active_idx, d_act_vals, d_active_count, Y_out, N_ff, N_embd);
    }
}

void matmul_sonic_q2_lm_argmax(const void* W_hot,
                               SonicWeightFormat fmt_hot,
                               const int32_t* d_hot_ids,
                               int n_hot,
                               const BlockQ8_1* X_q8,
                               int32_t* d_out_id,
                               float* d_out_margin,
                               void* d_scratch,
                               int M,
                               int K,
                               cudaStream_t stream,
                               int32_t* d_out_top2,
                               int n_total_rows) {
    if (!W_hot || !X_q8 || !d_out_id || !d_scratch || n_hot <= 0 || M <= 0 || K <= 0 || (K & 31) != 0) return;
    const MuseFmt fmt = to_muse_fmt(fmt_hot);
    switch (fmt) {
        case MuseFmt::Q2_LM64:
            dispatch_lm_argmax<MuseFmt::Q2_LM64>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
        case MuseFmt::Q2_LM128:
            dispatch_lm_argmax<MuseFmt::Q2_LM128>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
        case MuseFmt::TQ1_256:
            dispatch_lm_argmax<MuseFmt::TQ1_256>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
        case MuseFmt::Q4_G32:
            dispatch_lm_argmax<MuseFmt::Q4_G32>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
        case MuseFmt::Q3_G64:
            dispatch_lm_argmax<MuseFmt::Q3_G64>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
        case MuseFmt::VQ8_256:
            dispatch_lm_argmax<MuseFmt::VQ8_256>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
        case MuseFmt::VQ8_128:
            dispatch_lm_argmax<MuseFmt::VQ8_128>(W_hot, d_hot_ids, n_hot, n_total_rows, X_q8, d_out_id, d_out_margin, d_out_top2, d_scratch, M, K, stream);
            break;
    }
}

void matmul_sonic_vq8_hot_logits(const void* W_hot,
                                 SonicWeightFormat fmt_hot,
                                 const BlockQ8_1* X_q8,
                                 float* d_out_logits,
                                 int M,
                                 int n_hot,
                                 int K,
                                 float logit_scale,
                                 float softcap,
                                 cudaStream_t stream,
                                 int n_total_rows) {
    if (!W_hot || !X_q8 || !d_out_logits || M <= 0 || n_hot <= 0 || K <= 0 || (K & 31) != 0) return;

    const MuseFmt fmt = to_muse_fmt(fmt_hot);
    const int N_stride = (n_total_rows > 0) ? n_total_rows : n_hot;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W_hot, fmt, N_stride, K);
    const float inv_cap = (softcap > 0.0f) ? (logit_scale / softcap) : logit_scale;

    if (M == 1) {
        const int grid = (n_hot + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        switch (fmt) {
            case MuseFmt::VQ8_256: {
                const bool use_smem = (smem_x <= 40u * 1024u);
                const auto* W_cb    = static_cast<const uint32_t*>(mat.p0);
                const auto* W_codes = static_cast<const uint4*>(mat.p1);
                const auto* W_qsc   = static_cast<const uint8_t*>(mat.p2);
                const auto* W_rsc   = static_cast<const float*>(mat.p3);
                if (use_smem) {
                    kernel_matmul_sonic_vq8_m1<256, true, true><<<grid, 128, smem_x, stream>>>(
                        W_cb, W_codes, W_qsc, W_rsc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_sonic_vq8_m1<256, false, true><<<grid, 128, 0, stream>>>(
                        W_cb, W_codes, W_qsc, W_rsc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
            case MuseFmt::VQ8_128: {
                const bool use_smem = (smem_x <= 40u * 1024u);
                const auto* W_cb    = static_cast<const uint32_t*>(mat.p0);
                const auto* W_codes = static_cast<const uint4*>(mat.p1);
                const auto* W_qsc   = static_cast<const uint8_t*>(mat.p2);
                const auto* W_rsc   = static_cast<const float*>(mat.p3);
                if (use_smem) {
                    kernel_matmul_sonic_vq8_m1<128, true, true><<<grid, 128, smem_x, stream>>>(
                        W_cb, W_codes, W_qsc, W_rsc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_sonic_vq8_m1<128, false, true><<<grid, 128, 0, stream>>>(
                        W_cb, W_codes, W_qsc, W_rsc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
            case MuseFmt::Q2_LM64: {
                const bool use_smem = (smem_x <= 44u * 1024u);
                const auto* W_qs = static_cast<const uint4*>(mat.p0);
                const auto* W_sc = static_cast<const __half*>(mat.p1);
                if (use_smem) {
                    kernel_matmul_sonic_q2_m1<false, true, true><<<grid, 128, smem_x, stream>>>(
                        W_qs, W_sc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_sonic_q2_m1<false, false, true><<<grid, 128, 0, stream>>>(
                        W_qs, W_sc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
            case MuseFmt::Q2_LM128: {
                const bool use_smem = (smem_x <= 44u * 1024u);
                const auto* W_qs = static_cast<const uint4*>(mat.p0);
                const auto* W_sc = static_cast<const __half*>(mat.p1);
                if (use_smem) {
                    kernel_matmul_sonic_q2_m1<true, true, true><<<grid, 128, smem_x, stream>>>(
                        W_qs, W_sc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_sonic_q2_m1<true, false, true><<<grid, 128, 0, stream>>>(
                        W_qs, W_sc, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
            case MuseFmt::TQ1_256: {
                const bool use_smem = (smem_x <= 42u * 1024u);
                const auto* W_qs5   = static_cast<const uint8_t*>(mat.p0);
                const auto* W_qtail = static_cast<const uint32_t*>(mat.p1);
                const auto* W_d01   = static_cast<const uint32_t*>(mat.p2);
                if (use_smem) {
                    kernel_matmul_sonic_tq1_256_m1<true, true><<<grid, 128, smem_x, stream>>>(
                        W_qs5, W_qtail, W_d01, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_sonic_tq1_256_m1<false, true><<<grid, 128, 0, stream>>>(
                        W_qs5, W_qtail, W_d01, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
            case MuseFmt::Q3_G64: {
                const bool use_smem = (smem_x <= 44u * 1024u);
                if (use_smem) {
                    kernel_matmul_hot_logits_generic_m1<MuseFmt::Q3_G64, true><<<grid, 128, smem_x, stream>>>(
                        mat, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_hot_logits_generic_m1<MuseFmt::Q3_G64, false><<<grid, 128, 0, stream>>>(
                        mat, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
            case MuseFmt::Q4_G32: {
                const bool use_smem = (smem_x <= 44u * 1024u);
                if (use_smem) {
                    kernel_matmul_hot_logits_generic_m1<MuseFmt::Q4_G32, true><<<grid, 128, smem_x, stream>>>(
                        mat, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_matmul_hot_logits_generic_m1<MuseFmt::Q4_G32, false><<<grid, 128, 0, stream>>>(
                        mat, X_q8, d_out_logits, n_hot, K, inv_cap, softcap);
                }
                return;
            }
        }
        return;
    }

    switch (fmt) {
        case MuseFmt::VQ8_256:
            dispatch_hyper_tc_multi_m<MuseFmt::VQ8_256, true>(mat, X_q8, d_out_logits, M, n_hot, K, stream, inv_cap, softcap);
            break;
        case MuseFmt::VQ8_128:
            dispatch_hyper_tc_multi_m<MuseFmt::VQ8_128, true>(mat, X_q8, d_out_logits, M, n_hot, K, stream, inv_cap, softcap);
            break;
        case MuseFmt::Q3_G64:
            dispatch_hyper_tc_multi_m<MuseFmt::Q3_G64, true>(mat, X_q8, d_out_logits, M, n_hot, K, stream, inv_cap, softcap);
            break;
        case MuseFmt::Q2_LM64:
            dispatch_hyper_tc_multi_m<MuseFmt::Q2_LM64, true>(mat, X_q8, d_out_logits, M, n_hot, K, stream, inv_cap, softcap);
            break;
        case MuseFmt::Q2_LM128:
            dispatch_hyper_tc_multi_m<MuseFmt::Q2_LM128, true>(mat, X_q8, d_out_logits, M, n_hot, K, stream, inv_cap, softcap);
            break;
        case MuseFmt::TQ1_256:
            dispatch_hyper_tc_multi_m<MuseFmt::TQ1_256, true>(mat, X_q8, d_out_logits, M, n_hot, K, stream, inv_cap, softcap);
            break;
        case MuseFmt::Q4_G32: {
            const int n_q8 = K >> 5;
            const int grid = (n_hot + 3) / 4;
            int m_off = 0;
            while (m_off < M) {
                const int rem = M - m_off;
                const int chunk = std::min(rem, 8);
                const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
                float* yc = d_out_logits + static_cast<size_t>(m_off) * static_cast<size_t>(n_hot);
                if (chunk <= 4) {
                    kernel_hot_logits_q4_small_m<4><<<grid, 128, 0, stream>>>(
                        mat, xc, yc, chunk, n_hot, K, inv_cap, softcap);
                } else {
                    kernel_hot_logits_q4_small_m<8><<<grid, 128, 0, stream>>>(
                        mat, xc, yc, chunk, n_hot, K, inv_cap, softcap);
                }
                m_off += chunk;
            }
            break;
        }
    }
}

void muse_scale_softcap_f32(float* logits, float logit_scale, float softcap, int64_t n, cudaStream_t stream) {
    if (!logits || n <= 0) return;
    if (softcap <= 0.0f && logit_scale == 1.0f) return;

    if (softcap > 0.0f && (n & 3) == 0 && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) {
        const int64_t n4 = n >> 2;
        const int grid = static_cast<int>(std::min<int64_t>(65535, (n4 + 255) / 256));
        kernel_muse_scale_softcap_f32_vec4<<<grid, 256, 0, stream>>>(
            reinterpret_cast<float4*>(logits), logit_scale / softcap, softcap, n4);
        return;
    }

    const int grid = static_cast<int>(std::min<int64_t>(65535, (n + 255) / 256));
    kernel_muse_scale_softcap_f32_scalar<<<grid, 256, 0, stream>>>(logits, logit_scale, softcap, n);
}

// ============================================================================
// Wave-8 GRIFFIN Prompt-Flocking Sparse FFN Kernels (Static CUDA Graph Safe!)
// ============================================================================
namespace {

__global__ void __launch_bounds__(256) kernel_muse_griffin_accum_scores(
    const float* __restrict__ d_act,
    float* __restrict__ d_scores,
    int M,
    int n_ff,
    bool reset) {
    const int n = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (n >= n_ff) return;

    float sum = reset ? 0.0f : d_scores[n];
    for (int m = 0; m < M; ++m) {
        const float v = __ldg(d_act + static_cast<size_t>(m) * static_cast<size_t>(n_ff) + static_cast<size_t>(n));
        sum = fmaf(v, v, sum);
    }
    d_scores[n] = sum;
}

__global__ void __launch_bounds__(256) kernel_muse_cats_silu_scores(
    const float* __restrict__ d_gate,
    float* __restrict__ d_scores,
    int M,
    int n_ff) {
    const int n = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (n >= n_ff) return;

    float best = 0.0f;
    for (int m = 0; m < M; ++m) {
        const float z = __ldg(d_gate + static_cast<size_t>(m) * static_cast<size_t>(n_ff) + static_cast<size_t>(n));
        const float s = fabsf(silu_dev(z));
        best = fmaxf(best, s);
    }
    d_scores[n] = best;
}

__global__ void __launch_bounds__(256) kernel_griffin_iota(
    int32_t* __restrict__ d_out_idx,
    int n_ff) {
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n_ff) {
        d_out_idx[i] = i;
    }
}

__device__ __forceinline__ uint32_t griffin_float_to_ordered_u32(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) f = 0.0f; // normalize -0.0f -> +0.0f so zero ties break deterministically by lower ID
    const uint32_t b = __float_as_uint(f);
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// 1-CTA 4-pass 8-bit MSB IEEE-754 radix-select + Pass-5 ascending tie-broken write-out.
// Zero host sync, zero global scratch traffic, guaranteed exact count k_keep, strictly ascending,
// lower neuron ID wins boundary ties.
__global__ void __launch_bounds__(256) kernel_griffin_select_top_k(
    const float* __restrict__ d_scores,
    int n_ff,
    int k_keep,
    int32_t* __restrict__ d_out_idx) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ uint32_t s_warp_tk[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = static_cast<uint32_t>(k_keep);
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        const uint32_t pref = s_prefix;

        s_hist[tid] = 0u;
        __syncthreads();

        for (int i = tid; i < n_ff; i += 256) {
            const uint32_t key = griffin_float_to_ordered_u32(__ldg(d_scores + i));
            if ((key & mask) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t rem = s_rem;
            uint32_t gt_sum = 0u;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (gt_sum + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                gt_sum += c;
            }
            s_rem    = rem - gt_sum;
            s_prefix = pref | (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh    = s_prefix;
    const uint32_t n_eq_take = s_rem;
    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    uint32_t eq_seen     = 0u;
    uint32_t out_written = 0u;

    for (int base = 0; base < n_ff; base += 256) {
        const int i = base + tid;
        const bool valid = (i < n_ff);
        const uint32_t key = valid ? griffin_float_to_ordered_u32(__ldg(d_scores + i)) : 0u;
        const bool is_gt = valid && (key > thresh);
        const bool is_eq = valid && (key == thresh);

        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) s_warp_eq[wid] = __popc(eq_ballot);
        __syncthreads();

        uint32_t eq_w_off = 0u;
        uint32_t eq_tile_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = s_warp_eq[w];
            if (w < wid) eq_w_off += c;
            eq_tile_tot += c;
        }
        const uint32_t eq_rank = eq_seen + eq_w_off + __popc(eq_ballot & lane_mask);
        const bool take = is_gt || (is_eq && (eq_rank < n_eq_take));

        const uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0) s_warp_tk[wid] = __popc(tk_ballot);
        __syncthreads();

        uint32_t tk_w_off = 0u;
        uint32_t tk_tile_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = s_warp_tk[w];
            if (w < wid) tk_w_off += c;
            tk_tile_tot += c;
        }
        if (take) {
            const uint32_t pos = out_written + tk_w_off + __popc(tk_ballot & lane_mask);
            d_out_idx[pos] = i;
        }
        eq_seen     += eq_tile_tot;
        out_written += tk_tile_tot;
        __syncthreads();
    }
}

// ============================================================================
// Wave-8 Indexed Gate+Up+SwiGLU for SONIC_VQ8_256/128 (Same OR Mixed!)
// ============================================================================
template <MuseFmt FMT_G, MuseFmt FMT_U, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_gate_up_swiglu_vq8_indexed_m1(
    const uint32_t* __restrict__ Wg_cb,
    const uint4* __restrict__ Wg_codes,
    const uint8_t* __restrict__ Wg_qsc,
    const float* __restrict__ Wg_rsc,
    const uint32_t* __restrict__ Wu_cb,
    const uint4* __restrict__ Wu_codes,
    const uint8_t* __restrict__ Wu_qsc,
    const float* __restrict__ Wu_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    const int32_t* __restrict__ d_active_idx,
    float* __restrict__ Y_act_f32,
    int k_active,
    int K) {
    static_assert(FMT_G == MuseFmt::VQ8_256 || FMT_G == MuseFmt::VQ8_128, "VQ8 Gate only");
    static_assert(FMT_U == MuseFmt::VQ8_256 || FMT_U == MuseFmt::VQ8_128, "VQ8 Up only");
    constexpr int SC_SHIFT_G = (FMT_G == MuseFmt::VQ8_256) ? 2 : 1;
    constexpr int SC_SHIFT_U = (FMT_U == MuseFmt::VQ8_256) ? 2 : 1;

    extern __shared__ uint8_t smem_raw[];
    __shared__ uint2 s_cb_g[256];
    __shared__ uint2 s_cb_u[256];

    {
        const int i = threadIdx.x;
        s_cb_g[i] = make_uint2(ld_global_nc_u32(Wg_cb + i), ld_global_nc_u32(Wg_cb + 256 + i));
        s_cb_u[i] = make_uint2(ld_global_nc_u32(Wu_cb + i), ld_global_nc_u32(Wu_cb + 256 + i));
    }

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr0  = static_cast<int>(blockIdx.x) * 16 + wid * 2;
    const int lr1  = lr0 + 1;
    if (lr0 >= k_active) return;
    const bool has_r1 = (lr1 < k_active);

    const int pr0 = d_active_idx ? __ldg(d_active_idx + lr0) : lr0;
    const int pr1 = has_r1 ? (d_active_idx ? __ldg(d_active_idx + lr1) : lr1) : pr0;

    const int n_grp64 = K >> 6;
    const int n_qsc_g = (FMT_G == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
    const int n_qsc_u = (FMT_U == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);

    const uint4*   g0_c = Wg_codes + static_cast<size_t>(pr0) * static_cast<size_t>(n_grp64);
    const uint8_t* g0_s = Wg_qsc   + static_cast<size_t>(pr0) * static_cast<size_t>(n_qsc_g);
    const uint4*   u0_c = Wu_codes + static_cast<size_t>(pr0) * static_cast<size_t>(n_grp64);
    const uint8_t* u0_s = Wu_qsc   + static_cast<size_t>(pr0) * static_cast<size_t>(n_qsc_u);

    const uint4*   g1_c = Wg_codes + static_cast<size_t>(pr1) * static_cast<size_t>(n_grp64);
    const uint8_t* g1_s = Wg_qsc   + static_cast<size_t>(pr1) * static_cast<size_t>(n_qsc_g);
    const uint4*   u1_c = Wu_codes + static_cast<size_t>(pr1) * static_cast<size_t>(n_grp64);
    const uint8_t* u1_s = Wu_qsc   + static_cast<size_t>(pr1) * static_cast<size_t>(n_qsc_u);

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (int g = lane; g < n_grp64; g += 32) {
        const BlockQ8_1& bx0 = x_base[g * 2 + 0];
        const BlockQ8_1& bx1 = x_base[g * 2 + 1];
        const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
        const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
        const float xd0 = bx0.d;
        const float xd1 = bx1.d;
        const int sc_ig = g >> SC_SHIFT_G;
        const int sc_iu = g >> SC_SHIFT_U;

        {
            const uint4 qg = ld_global_cs_u4(g0_c + g);
            const float sg = static_cast<float>(__ldg(g0_s + sc_ig));
            int dg0 = dot_vq8_pair(qg.x, xw0 + 0, 0, s_cb_g);
            dg0     = dot_vq8_pair(qg.y, xw0 + 4, dg0, s_cb_g);
            int dg1 = dot_vq8_pair(qg.z, xw1 + 0, 0, s_cb_g);
            dg1     = dot_vq8_pair(qg.w, xw1 + 4, dg1, s_cb_g);
            acc_g0 = fmaf(sg, fmaf(xd0, __int2float_rn(dg0), xd1 * __int2float_rn(dg1)), acc_g0);

            const uint4 qu = ld_global_cs_u4(u0_c + g);
            const float su = static_cast<float>(__ldg(u0_s + sc_iu));
            int du0 = dot_vq8_pair(qu.x, xw0 + 0, 0, s_cb_u);
            du0     = dot_vq8_pair(qu.y, xw0 + 4, du0, s_cb_u);
            int du1 = dot_vq8_pair(qu.z, xw1 + 0, 0, s_cb_u);
            du1     = dot_vq8_pair(qu.w, xw1 + 4, du1, s_cb_u);
            acc_u0 = fmaf(su, fmaf(xd0, __int2float_rn(du0), xd1 * __int2float_rn(du1)), acc_u0);
        }
        if (has_r1) {
            const uint4 qg = ld_global_cs_u4(g1_c + g);
            const float sg = static_cast<float>(__ldg(g1_s + sc_ig));
            int dg0 = dot_vq8_pair(qg.x, xw0 + 0, 0, s_cb_g);
            dg0     = dot_vq8_pair(qg.y, xw0 + 4, dg0, s_cb_g);
            int dg1 = dot_vq8_pair(qg.z, xw1 + 0, 0, s_cb_g);
            dg1     = dot_vq8_pair(qg.w, xw1 + 4, dg1, s_cb_g);
            acc_g1 = fmaf(sg, fmaf(xd0, __int2float_rn(dg0), xd1 * __int2float_rn(dg1)), acc_g1);

            const uint4 qu = ld_global_cs_u4(u1_c + g);
            const float su = static_cast<float>(__ldg(u1_s + sc_iu));
            int du0 = dot_vq8_pair(qu.x, xw0 + 0, 0, s_cb_u);
            du0     = dot_vq8_pair(qu.y, xw0 + 4, du0, s_cb_u);
            int du1 = dot_vq8_pair(qu.z, xw1 + 0, 0, s_cb_u);
            du1     = dot_vq8_pair(qu.w, xw1 + 4, du1, s_cb_u);
            acc_u1 = fmaf(su, fmaf(xd0, __int2float_rn(du0), xd1 * __int2float_rn(du1)), acc_u1);
        }
    }

    acc_g0 = warp_sum_f32(acc_g0);
    acc_u0 = warp_sum_f32(acc_u0);
    if (lane == 0) {
        const float vg = acc_g0 * __ldg(Wg_rsc + pr0);
        const float vu = acc_u0 * __ldg(Wu_rsc + pr0);
        Y_act_f32[lr0] = silu_dev(vg) * vu;
    }
    if (has_r1) {
        acc_g1 = warp_sum_f32(acc_g1);
        acc_u1 = warp_sum_f32(acc_u1);
        if (lane == 0) {
            const float vg = acc_g1 * __ldg(Wg_rsc + pr1);
            const float vu = acc_u1 * __ldg(Wu_rsc + pr1);
            Y_act_f32[lr1] = silu_dev(vg) * vu;
        }
    }
}

// 8-Warp (32-row/CTA, 2x CTA-Internal K-Phase) Indexed VQ8 Gate+Up+SwiGLU TC Kernel for sparse k_active (<= 10240):
// Full 32 warps/SM (4 CTAs/SM), 248 CTAs at k_active=7936 (eliminates tail-wave stall!),
// warps 0..3 process even sb (smem.x[0]) and warps 4..7 process odd sb (smem.x[1]) in parallel,
// reducing both K-phases inside smem.s_gu[2][2][BN*8][32] before SwiGLU (ZERO atomics, ZERO extra smem, ZERO spills!)
template <MuseFmt FMT_G, MuseFmt FMT_U, int BN_TILES>
__global__ void __launch_bounds__(256, (FMT_G == MuseFmt::VQ8_256 && FMT_U == MuseFmt::VQ8_256) ? 4 : ((BN_TILES == 2) ? 3 : 4))
kernel_gate_up_swiglu_vq8_indexed_32r_k2_tc(
    const uint32_t* __restrict__ Wg_cb,
    const uint4* __restrict__ Wg_codes,
    const uint8_t* __restrict__ Wg_qsc,
    const float* __restrict__ Wg_rsc,
    const uint32_t* __restrict__ Wu_cb,
    const uint4* __restrict__ Wu_codes,
    const uint8_t* __restrict__ Wu_qsc,
    const float* __restrict__ Wu_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    const int32_t* __restrict__ d_active_idx,
    float* __restrict__ Y_act_f32,
    int M_cur,
    int k_active,
    int K) {
    static_assert(FMT_G == MuseFmt::VQ8_256 || FMT_G == MuseFmt::VQ8_128, "VQ8 Gate only");
    static_assert(FMT_U == MuseFmt::VQ8_256 || FMT_U == MuseFmt::VQ8_128, "VQ8 Up only");
    static_assert(BN_TILES == 1 || BN_TILES == 2, "BN_TILES must be 1 or 2");

    __shared__ uint32_t s_cb[1024];
    __shared__ union {
        XTileSoA2<BN_TILES> x[2];
        float s_gu[2][2][BN_TILES * 8][32];
    } smem;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = (K + 255) >> 8;

    {
        const int i = threadIdx.x;
        s_cb[i]                    = ld_global_nc_u32(Wg_cb + i);
        s_cb[256 + (i ^ 16)]       = ld_global_nc_u32(Wg_cb + 256 + i);
        s_cb[512 + i]              = ld_global_nc_u32(Wu_cb + i);
        s_cb[512 + 256 + (i ^ 16)] = ld_global_nc_u32(Wu_cb + 256 + i);
    }
    load_x_soa2_256<BN_TILES>(X_q8, smem.x[0], 0, M_cur, n_q8);
    if (1 < n_sb) {
        load_x_soa2_256<BN_TILES>(X_q8, smem.x[1], 1, M_cur, n_q8);
    }
    __syncthreads();

    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int k_phase = wid >> 2;       // 0: even sb, 1: odd sb
    const int is_up   = (wid >> 1) & 1; // 0: Gate, 1: Up
    const int tile    = wid & 1;        // 0..1 -> 32 logical rows/CTA

    const bool my_is_256 = (FMT_G == FMT_U)
        ? (FMT_G == MuseFmt::VQ8_256)
        : (is_up ? (FMT_U == MuseFmt::VQ8_256) : (FMT_G == MuseFmt::VQ8_256));
    const int n_qsc = my_is_256 ? (K >> 8) : (K >> 7);

    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor     = (static_cast<uint32_t>(is_up) << 9) | (cb_hi ? 0x110u : 0u);
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const uint4*   my_c = is_up ? Wu_codes : Wg_codes;
    const uint8_t* my_s = is_up ? Wu_qsc   : Wg_qsc;
    int pr_lo = -1;
    int pr_hi = -1;
    {
        const int lrow_base = static_cast<int>(blockIdx.x) * 32 + tile * 16;
        const int lr_lo = lrow_base + g;
        const int lr_hi = lrow_base + g + 8;
        if (lr_lo < k_active) pr_lo = d_active_idx ? __ldg(d_active_idx + lr_lo) : lr_lo;
        if (lr_hi < k_active) pr_hi = d_active_idx ? __ldg(d_active_idx + lr_hi) : lr_hi;
    }

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb_pair = 0; sb_pair < n_sb; sb_pair += 2) {
        const int sb = sb_pair + k_phase;
        if (sb < n_sb && (static_cast<int>(blockIdx.x) * 32 + tile * 16) < k_active) {
            const int g_base = sb * 4;
            const int g_ld   = g_base + t;
            uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
            uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
            if (g_ld < n_grp64) {
                if (pr_lo >= 0) q_lo_in = ld_global_cg_u4(my_c + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_grp64) + g_ld);
                if (pr_hi >= 0) q_hi_in = ld_global_cg_u4(my_c + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_grp64) + g_ld);
            }

            const XTileSoA2<BN_TILES>& sx = smem.x[wid >> 2];

            if (my_is_256) {
                const float sc_lo = (pr_lo >= 0 && sb < n_qsc)
                    ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                const float sc_hi = (pr_hi >= 0 && sb < n_qsc)
                    ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                float grp[BN_TILES][4];
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    grp[j][0] = 0.0f; grp[j][1] = 0.0f; grp[j][2] = 0.0f; grp[j][3] = 0.0f;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = g * 4 + s;
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 0, lane, t, grp);
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 1, lane, t, grp);
                }
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    acc[j][0] = fmaf(sc_lo, grp[j][0], acc[j][0]);
                    acc[j][1] = fmaf(sc_lo, grp[j][1], acc[j][1]);
                    acc[j][2] = fmaf(sc_hi, grp[j][2], acc[j][2]);
                    acc[j][3] = fmaf(sc_hi, grp[j][3], acc[j][3]);
                }
            } else {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int sc_i = sb * 2 + half;
                    const float sc_lo = (pr_lo >= 0 && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    const float sc_hi = (pr_hi >= 0 && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    #pragma unroll
                    for (int ds = 0; ds < 2; ++ds) {
                        const int s = half * 2 + ds;
                        const int src_lane = g * 4 + s;
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                    }
                }
            }
        }
        __syncthreads();
        if (sb_pair + 2 < n_sb) {
            load_x_soa2_256<BN_TILES>(X_q8, smem.x[0], sb_pair + 2, M_cur, n_q8);
            if (sb_pair + 3 < n_sb) {
                load_x_soa2_256<BN_TILES>(X_q8, smem.x[1], sb_pair + 3, M_cur, n_q8);
            }
            __syncthreads();
        }
    }

    const int blk_lrow = static_cast<int>(blockIdx.x) * 32;
    const float* my_r  = is_up ? Wu_rsc : Wg_rsc;
    const float rsc_lo = (pr_lo >= 0) ? __ldg(my_r + pr_lo) : 0.0f;
    const float rsc_hi = (pr_hi >= 0) ? __ldg(my_r + pr_hi) : 0.0f;
    const int r_off = tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.s_gu[k_phase][is_up][tok0][r_off + g]         = acc[j][0] * rsc_lo;
        smem.s_gu[k_phase][is_up][tok0 + 1][r_off + g]     = acc[j][1] * rsc_lo;
        smem.s_gu[k_phase][is_up][tok0][r_off + g + 8]     = acc[j][2] * rsc_hi;
        smem.s_gu[k_phase][is_up][tok0 + 1][r_off + g + 8] = acc[j][3] * rsc_hi;
    }
    __syncthreads();

    for (int tok = wid; tok < M_cur; tok += 8) {
        const int r0 = blk_lrow + lane;
        if (r0 < k_active) {
            const float vg = smem.s_gu[0][0][tok][lane] + smem.s_gu[1][0][tok][lane];
            const float vu = smem.s_gu[0][1][tok][lane] + smem.s_gu[1][1][tok][lane];
            Y_act_f32[static_cast<size_t>(tok) * static_cast<size_t>(k_active) + static_cast<size_t>(r0)] =
                silu_dev(vg) * vu;
        }
    }
}

template <MuseFmt FMT_G, MuseFmt FMT_U, int BN_TILES>
__global__ void __launch_bounds__(256, (FMT_G == FMT_U) ? 4 : 3) kernel_gate_up_swiglu_vq8_indexed_tc(
    const uint32_t* __restrict__ Wg_cb,
    const uint4* __restrict__ Wg_codes,
    const uint8_t* __restrict__ Wg_qsc,
    const float* __restrict__ Wg_rsc,
    const uint32_t* __restrict__ Wu_cb,
    const uint4* __restrict__ Wu_codes,
    const uint8_t* __restrict__ Wu_qsc,
    const float* __restrict__ Wu_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    const int32_t* __restrict__ d_active_idx,
    float* __restrict__ Y_act_f32,
    int M_cur,
    int k_active,
    int K) {
    static_assert(FMT_G == MuseFmt::VQ8_256 || FMT_G == MuseFmt::VQ8_128, "VQ8 Gate only");
    static_assert(FMT_U == MuseFmt::VQ8_256 || FMT_U == MuseFmt::VQ8_128, "VQ8 Up only");
    static_assert(BN_TILES == 1 || BN_TILES == 2, "BN_TILES must be 1 or 2");

    __shared__ uint32_t s_cb[1024];
    __shared__ union {
        XTileSoA2<BN_TILES> x[2];
        float s_gu[2][BN_TILES * 8][64];
    } smem;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = (K + 255) >> 8;

    {
        const int i = threadIdx.x;
        s_cb[i]                    = ld_global_nc_u32(Wg_cb + i);
        s_cb[256 + (i ^ 16)]       = ld_global_nc_u32(Wg_cb + 256 + i);
        s_cb[512 + i]              = ld_global_nc_u32(Wu_cb + i);
        s_cb[512 + 256 + (i ^ 16)] = ld_global_nc_u32(Wu_cb + 256 + i);
    }
    load_x_soa2_256<BN_TILES>(X_q8, smem.x[0], 0, M_cur, n_q8);
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int is_up = wid >> 2;
    const int tile  = wid & 3;

    const bool my_is_256 = (FMT_G == FMT_U)
        ? (FMT_G == MuseFmt::VQ8_256)
        : (is_up ? (FMT_U == MuseFmt::VQ8_256) : (FMT_G == MuseFmt::VQ8_256));
    const int n_qsc = my_is_256 ? (K >> 8) : (K >> 7);

    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor     = (static_cast<uint32_t>(is_up) << 9) | (cb_hi ? 0x110u : 0u);
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const uint4*   my_c = is_up ? Wu_codes : Wg_codes;
    const uint8_t* my_s = is_up ? Wu_qsc   : Wg_qsc;
    int pr_lo = -1;
    int pr_hi = -1;
    {
        const int lrow_base = static_cast<int>(blockIdx.x) * 64 + tile * 16;
        const int lr_lo = lrow_base + g;
        const int lr_hi = lrow_base + g + 8;
        if (lr_lo < k_active) pr_lo = d_active_idx ? __ldg(d_active_idx + lr_lo) : lr_lo;
        if (lr_hi < k_active) pr_hi = d_active_idx ? __ldg(d_active_idx + lr_hi) : lr_hi;
    }

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = 0; sb < n_sb; ++sb) {
        const int g_base = sb * 4;
        const int g_ld   = g_base + t;
        uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
        if ((static_cast<int>(blockIdx.x) * 64 + tile * 16) < k_active && g_ld < n_grp64) {
            if (pr_lo >= 0) q_lo_in = ld_global_cs_u4(my_c + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_grp64) + g_ld);
            if (pr_hi >= 0) q_hi_in = ld_global_cs_u4(my_c + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_grp64) + g_ld);
        }

        if (sb + 1 < n_sb) {
            load_x_soa2_256<BN_TILES>(X_q8, smem.x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if ((static_cast<int>(blockIdx.x) * 64 + tile * 16) < k_active) {
            const XTileSoA2<BN_TILES>& sx = smem.x[cur];
            if (my_is_256) {
                const float sc_lo = (pr_lo >= 0 && sb < n_qsc)
                    ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                const float sc_hi = (pr_hi >= 0 && sb < n_qsc)
                    ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                float grp[BN_TILES][4];
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    grp[j][0] = 0.0f; grp[j][1] = 0.0f; grp[j][2] = 0.0f; grp[j][3] = 0.0f;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = g * 4 + s;
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 0, lane, t, grp);
                    warp_mma_step_soa2_i2f<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sx, s * 2 + 1, lane, t, grp);
                }
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    acc[j][0] = fmaf(sc_lo, grp[j][0], acc[j][0]);
                    acc[j][1] = fmaf(sc_lo, grp[j][1], acc[j][1]);
                    acc[j][2] = fmaf(sc_hi, grp[j][2], acc[j][2]);
                    acc[j][3] = fmaf(sc_hi, grp[j][3], acc[j][3]);
                }
            } else {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int sc_i = sb * 2 + half;
                    const float sc_lo = (pr_lo >= 0 && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    const float sc_hi = (pr_hi >= 0 && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(my_s + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    #pragma unroll
                    for (int ds = 0; ds < 2; ++ds) {
                        const int s = half * 2 + ds;
                        const int src_lane = g * 4 + s;
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                    }
                }
            }
        }
        __syncthreads();
        cur ^= 1;
    }

    const int blk_lrow = static_cast<int>(blockIdx.x) * 64;
    const float* my_r  = is_up ? Wu_rsc : Wg_rsc;
    const float rsc_lo = (pr_lo >= 0) ? __ldg(my_r + pr_lo) : 0.0f;
    const float rsc_hi = (pr_hi >= 0) ? __ldg(my_r + pr_hi) : 0.0f;
    const int r_off = tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.s_gu[is_up][tok0][r_off + g]         = acc[j][0] * rsc_lo;
        smem.s_gu[is_up][tok0 + 1][r_off + g]     = acc[j][1] * rsc_lo;
        smem.s_gu[is_up][tok0][r_off + g + 8]     = acc[j][2] * rsc_hi;
        smem.s_gu[is_up][tok0 + 1][r_off + g + 8] = acc[j][3] * rsc_hi;
    }
    __syncthreads();

    for (int tok = wid; tok < M_cur; tok += 8) {
        const int r0 = blk_lrow + lane;
        const int r1 = r0 + 32;
        const size_t ybase = static_cast<size_t>(tok) * static_cast<size_t>(k_active);
        if (r0 < k_active) {
            Y_act_f32[ybase + static_cast<size_t>(r0)] = silu_dev(smem.s_gu[0][tok][lane]) * smem.s_gu[1][tok][lane];
        }
        if (r1 < k_active) {
            Y_act_f32[ybase + static_cast<size_t>(r1)] = silu_dev(smem.s_gu[0][tok][lane + 32]) * smem.s_gu[1][tok][lane + 32];
        }
    }
}

template <MuseFmt FMT_G, MuseFmt FMT_U>
void dispatch_vq8_gate_up_swiglu_indexed(
    const void* W_gate,
    const void* W_up,
    const BlockQ8_1* X_q8,
    const int32_t* d_active_idx,
    int k_active,
    float* Y_act_f32,
    int M,
    int N_ff_total,
    int K,
    cudaStream_t stream) {
    const MuseMatrixPtrs mg = unpack_muse_ptrs(W_gate, FMT_G, N_ff_total, K);
    const MuseMatrixPtrs mu = unpack_muse_ptrs(W_up,   FMT_U, N_ff_total, K);

    const auto* g_cb = static_cast<const uint32_t*>(mg.p0);
    const auto* g_c  = static_cast<const uint4*>(mg.p1);
    const auto* g_s  = static_cast<const uint8_t*>(mg.p2);
    const auto* g_r  = static_cast<const float*>(mg.p3);
    const auto* u_cb = static_cast<const uint32_t*>(mu.p0);
    const auto* u_c  = static_cast<const uint4*>(mu.p1);
    const auto* u_s  = static_cast<const uint8_t*>(mu.p2);
    const auto* u_r  = static_cast<const float*>(mu.p3);

    if (M == 1) {
        const int grid = (k_active + 15) / 16;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 16u * 1024u);
        if (use_smem) {
            kernel_gate_up_swiglu_vq8_indexed_m1<FMT_G, FMT_U, true><<<grid, 256, smem_x, stream>>>(
                g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, X_q8, d_active_idx, Y_act_f32, k_active, K);
        } else {
            kernel_gate_up_swiglu_vq8_indexed_m1<FMT_G, FMT_U, false><<<grid, 256, 0, stream>>>(
                g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, X_q8, d_active_idx, Y_act_f32, k_active, K);
        }
        return;
    }

    const bool use_32r_k2 = (k_active <= 10240);
    const int grid = use_32r_k2 ? ((k_active + 31) / 32) : ((k_active + 63) / 64);
    const int n_q8 = K >> 5;
    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int chunk = std::min(rem, 16);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yc = Y_act_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(k_active);
        if (use_32r_k2) {
            if (chunk <= 8) {
                kernel_gate_up_swiglu_vq8_indexed_32r_k2_tc<FMT_G, FMT_U, 1><<<grid, 256, 0, stream>>>(
                    g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, d_active_idx, yc, chunk, k_active, K);
            } else {
                kernel_gate_up_swiglu_vq8_indexed_32r_k2_tc<FMT_G, FMT_U, 2><<<grid, 256, 0, stream>>>(
                    g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, d_active_idx, yc, chunk, k_active, K);
            }
        } else {
            if (chunk <= 8) {
                kernel_gate_up_swiglu_vq8_indexed_tc<FMT_G, FMT_U, 1><<<grid, 256, 0, stream>>>(
                    g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, d_active_idx, yc, chunk, k_active, K);
            } else {
                kernel_gate_up_swiglu_vq8_indexed_tc<FMT_G, FMT_U, 2><<<grid, 256, 0, stream>>>(
                    g_cb, g_c, g_s, g_r, u_cb, u_c, u_s, u_r, xc, d_active_idx, yc, chunk, k_active, K);
            }
        }
        m_off += chunk;
    }
}

// ============================================================================
// Wave-8 Indexed Single-Matrix SONIC_VQ8_256/128 (e.g. ffn_up on IQ1-gate layers)
// ============================================================================
template <int GROUP_SIZE, bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_matmul_vq8_indexed_m1(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes_u4,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_row_sc,
    const BlockQ8_1* __restrict__ X_q8,
    const int32_t* __restrict__ d_active_idx,
    float* __restrict__ Y_out_f32,
    int k_active,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint2 s_cb[256];

    load_vq8_codebook_u2_smem(W_cb, s_cb);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32 = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr0  = static_cast<int>(blockIdx.x) * 8 + wid * 2;
    const int lr1  = lr0 + 1;
    if (lr0 >= k_active) return;
    const bool has_r1 = (lr1 < k_active);

    const int pr0 = d_active_idx ? __ldg(d_active_idx + lr0) : lr0;
    const int pr1 = has_r1 ? (d_active_idx ? __ldg(d_active_idx + lr1) : lr1) : pr0;

    constexpr int SC_SHIFT = (GROUP_SIZE == 256) ? 2 : 1;
    const int n_grp64 = K >> 6;
    const int n_qsc   = K / GROUP_SIZE;

    const uint4*   r0_codes = W_codes_u4 + static_cast<size_t>(pr0) * static_cast<size_t>(n_grp64);
    const uint8_t* r0_qsc   = W_qsc      + static_cast<size_t>(pr0) * static_cast<size_t>(n_qsc);
    const uint4*   r1_codes = W_codes_u4 + static_cast<size_t>(pr1) * static_cast<size_t>(n_grp64);
    const uint8_t* r1_qsc   = W_qsc      + static_cast<size_t>(pr1) * static_cast<size_t>(n_qsc);

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int g = lane; g < n_grp64; g += 32) {
        const BlockQ8_1& bx0 = x_base[g * 2 + 0];
        const BlockQ8_1& bx1 = x_base[g * 2 + 1];
        const int* xw0 = reinterpret_cast<const int*>(bx0.qs);
        const int* xw1 = reinterpret_cast<const int*>(bx1.qs);
        const float xd0 = bx0.d;
        const float xd1 = bx1.d;
        const int sc_i = g >> SC_SHIFT;

        const uint4 q0 = ld_global_cs_u4(r0_codes + g);
        const float s0 = static_cast<float>(__ldg(r0_qsc + sc_i));
        int d0a = dot_vq8_pair(q0.x, xw0 + 0, 0, s_cb);
        d0a     = dot_vq8_pair(q0.y, xw0 + 4, d0a, s_cb);
        int d0b = dot_vq8_pair(q0.z, xw1 + 0, 0, s_cb);
        d0b     = dot_vq8_pair(q0.w, xw1 + 4, d0b, s_cb);
        acc0 = fmaf(s0, fmaf(xd0, __int2float_rn(d0a), xd1 * __int2float_rn(d0b)), acc0);

        if (has_r1) {
            const uint4 q1 = ld_global_cs_u4(r1_codes + g);
            const float s1 = static_cast<float>(__ldg(r1_qsc + sc_i));
            int d1a = dot_vq8_pair(q1.x, xw0 + 0, 0, s_cb);
            d1a     = dot_vq8_pair(q1.y, xw0 + 4, d1a, s_cb);
            int d1b = dot_vq8_pair(q1.z, xw1 + 0, 0, s_cb);
            d1b     = dot_vq8_pair(q1.w, xw1 + 4, d1b, s_cb);
            acc1 = fmaf(s1, fmaf(xd0, __int2float_rn(d1a), xd1 * __int2float_rn(d1b)), acc1);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) {
        Y_out_f32[lr0] = acc0 * __ldg(W_row_sc + pr0);
    }
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) {
            Y_out_f32[lr1] = acc1 * __ldg(W_row_sc + pr1);
        }
    }
}

template <MuseFmt FMT, int BN_TILES, bool USE_SPLIT_K>
__global__ void __launch_bounds__(256, 4) kernel_matmul_vq8_indexed_8w_tc(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    const int32_t* __restrict__ d_active_idx,
    float* __restrict__ Y_out_f32,
    int M_cur,
    int k_active,
    int K) {
    static_assert(FMT == MuseFmt::VQ8_256 || FMT == MuseFmt::VQ8_128, "VQ8 only");
    static_assert(BN_TILES == 1 || BN_TILES == 2, "BN_TILES must be 1 or 2");

    __shared__ uint32_t s_cb[512];
    __shared__ XTileSoA2<BN_TILES> s_x[2];

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_qsc   = (FMT == MuseFmt::VQ8_256) ? (K >> 8) : (K >> 7);
    const int n_sb    = (K + 255) >> 8;

    int sb0 = 0;
    int sb1 = n_sb;
    int tile_y = static_cast<int>(blockIdx.x);
    if constexpr (USE_SPLIT_K) {
        const int sk   = static_cast<int>(gridDim.x);
        const int part = static_cast<int>(blockIdx.x);
        sb0    = (part * n_sb) / sk;
        sb1    = ((part + 1) * n_sb) / sk;
        tile_y = static_cast<int>(blockIdx.y);
        if (sb0 >= sb1) return;
    }

    {
        const int i = threadIdx.x;
        s_cb[i]              = ld_global_nc_u32(W_cb + i);
        s_cb[256 + (i ^ 16)] = ld_global_nc_u32(W_cb + 256 + i);
    }
    load_x_soa2_256<BN_TILES>(X_q8, s_x[0], sb0, M_cur, n_q8);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint32_t pair_shift = static_cast<uint32_t>((t & 2) << 3);
    const uint32_t cb_hi      = static_cast<uint32_t>(t & 1);
    const uint32_t cb_xor     = cb_hi ? 0x110u : 0u;
    const uint32_t s4_shift   = pair_shift + 8u + (cb_hi << 2);

    const int lrow_base = tile_y * 128 + wid * 16;
    const int lr_lo     = lrow_base + g;
    const int lr_hi     = lrow_base + g + 8;
    const bool vlo      = (lr_lo < k_active);
    const bool vhi      = (lr_hi < k_active);

    const int pr_lo = vlo ? (d_active_idx ? __ldg(d_active_idx + lr_lo) : lr_lo) : -1;
    const int pr_hi = vhi ? (d_active_idx ? __ldg(d_active_idx + lr_hi) : lr_hi) : -1;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = sb0; sb < sb1; ++sb) {
        const int g_base = sb * 4;
        const int g_ld   = g_base + t;
        uint4 q_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi_in = make_uint4(0u, 0u, 0u, 0u);
        if (lrow_base < k_active && g_ld < n_grp64) {
            if constexpr (USE_SPLIT_K) {
                if (pr_lo >= 0) q_lo_in = ld_global_cg_u4(W_codes + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_grp64) + g_ld);
                if (pr_hi >= 0) q_hi_in = ld_global_cg_u4(W_codes + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_grp64) + g_ld);
            } else {
                if (pr_lo >= 0) q_lo_in = ld_global_cs_u4(W_codes + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_grp64) + g_ld);
                if (pr_hi >= 0) q_hi_in = ld_global_cs_u4(W_codes + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_grp64) + g_ld);
            }
        }

        if (sb + 1 < sb1) {
            load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if (lrow_base < k_active) {
            const XTileSoA2<BN_TILES>& sx = s_x[cur];
            if constexpr (FMT == MuseFmt::VQ8_256) {
                const float sc_lo = (pr_lo >= 0 && sb < n_qsc)
                    ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                const float sc_hi = (pr_hi >= 0 && sb < n_qsc)
                    ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_qsc) + sb)) : 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int src_lane = g * 4 + s;
                    warp_mma_step_soa2_scaled<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                    warp_mma_step_soa2_scaled<BN_TILES>(
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                        sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                }
            } else {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int sc_i = sb * 2 + half;
                    const float sc_lo = (pr_lo >= 0 && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pr_lo) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    const float sc_hi = (pr_hi >= 0 && sc_i < n_qsc)
                        ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pr_hi) * static_cast<size_t>(n_qsc) + sc_i)) : 0.0f;
                    #pragma unroll
                    for (int ds = 0; ds < 2; ++ds) {
                        const int s = half * 2 + ds;
                        const int src_lane = g * 4 + s;
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.x, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.y, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                        warp_mma_step_soa2_scaled<BN_TILES>(
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.z, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_lo_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            unpack_vq8_mma_frag_skew(__shfl_sync(0xFFFFFFFFu, q_hi_in.w, src_lane), pair_shift, s4_shift, cb_xor, s_cb),
                            sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                    }
                }
            }
        }
        if (sb + 1 < sb1) {
            __syncthreads();
        }
        cur ^= 1;
    }

    if (lrow_base >= k_active) return;
    const float rsc_lo = (pr_lo >= 0) ? __ldg(W_rsc + pr_lo) : 0.0f;
    const float rsc_hi = (pr_hi >= 0) ? __ldg(W_rsc + pr_hi) : 0.0f;

    float* y_base = USE_SPLIT_K
        ? (Y_out_f32 + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(M_cur) * static_cast<size_t>(k_active))
        : Y_out_f32;
    auto emit_out = [&](int tok, int lr, float v) {
        y_base[static_cast<size_t>(tok) * static_cast<size_t>(k_active) + static_cast<size_t>(lr)] = v;
    };

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (vlo) {
            if (tok0 < M_cur) emit_out(tok0, lr_lo, acc[j][0] * rsc_lo);
            if (tok1 < M_cur) emit_out(tok1, lr_lo, acc[j][1] * rsc_lo);
        }
        if (vhi) {
            if (tok0 < M_cur) emit_out(tok0, lr_hi, acc[j][2] * rsc_hi);
            if (tok1 < M_cur) emit_out(tok1, lr_hi, acc[j][3] * rsc_hi);
        }
    }
}

template <MuseFmt FMT>
void dispatch_vq8_indexed_single(
    const void* W,
    const BlockQ8_1* X_q8,
    const int32_t* d_active_idx,
    int k_active,
    float* Y_out_f32,
    int M,
    int N_total,
    int K,
    cudaStream_t stream) {
    constexpr int GS = (FMT == MuseFmt::VQ8_256) ? 256 : 128;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W, FMT, N_total, K);
    const auto* W_cb    = static_cast<const uint32_t*>(mat.p0);
    const auto* W_codes = static_cast<const uint4*>(mat.p1);
    const auto* W_qsc   = static_cast<const uint8_t*>(mat.p2);
    const auto* W_rsc   = static_cast<const float*>(mat.p3);

    if (M == 1) {
        const int grid = (k_active + 7) / 8;
        const size_t smem_x = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 16u * 1024u);
        if (use_smem) {
            kernel_matmul_vq8_indexed_m1<GS, true><<<grid, 128, smem_x, stream>>>(
                W_cb, W_codes, W_qsc, W_rsc, X_q8, d_active_idx, Y_out_f32, k_active, K);
        } else {
            kernel_matmul_vq8_indexed_m1<GS, false><<<grid, 128, 0, stream>>>(
                W_cb, W_codes, W_qsc, W_rsc, X_q8, d_active_idx, Y_out_f32, k_active, K);
        }
        return;
    }

    const int n_q8    = K >> 5;
    const int n_sb    = (K + 255) >> 8;
    const int grid128 = (k_active + 127) / 128;
    int sk = 1;
    if (grid128 < 96 && n_sb >= 12) {
        // Pick sk in 2..4 maximizing 96-CTA wave fill on RTX 4060 (e.g., grid128=62 -> sk=3 -> 186/192 = 96.9%!)
        float best_eff = 0.0f;
        for (int cand = 2; cand <= 4; ++cand) {
            const int ctas = grid128 * cand;
            if (ctas < 96) continue;
            const int waves = (ctas + 95) / 96;
            const float eff = static_cast<float>(ctas) / static_cast<float>(waves * 96);
            if (eff > best_eff + 0.02f) {
                best_eff = eff;
                sk = cand;
            }
        }
        if (sk == 1) sk = 2;
    }
    size_t det_cap = 0;
    float* det_buf = (sk > 1) ? det_splitk_workspace(det_cap) : nullptr;

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int chunk = std::min(rem, 16);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yc = Y_out_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(k_active);
        const size_t out_elems = static_cast<size_t>(chunk) * static_cast<size_t>(k_active);
        const int sk_c = (sk > 1 && det_buf != nullptr) ? clamp_det_splitk(sk, n_sb, out_elems, det_cap) : 1;
        if (sk_c > 1) {
            const dim3 grid(sk_c, grid128);
            if (chunk <= 8) {
                kernel_matmul_vq8_indexed_8w_tc<FMT, 1, true><<<grid, 256, 0, stream>>>(
                    W_cb, W_codes, W_qsc, W_rsc, xc, d_active_idx, det_buf, chunk, k_active, K);
            } else {
                kernel_matmul_vq8_indexed_8w_tc<FMT, 2, true><<<grid, 256, 0, stream>>>(
                    W_cb, W_codes, W_qsc, W_rsc, xc, d_active_idx, det_buf, chunk, k_active, K);
            }
            reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
        } else {
            if (chunk <= 8) {
                kernel_matmul_vq8_indexed_8w_tc<FMT, 1, false><<<grid128, 256, 0, stream>>>(
                    W_cb, W_codes, W_qsc, W_rsc, xc, d_active_idx, yc, chunk, k_active, K);
            } else {
                kernel_matmul_vq8_indexed_8w_tc<FMT, 2, false><<<grid128, 256, 0, stream>>>(
                    W_cb, W_codes, W_qsc, W_rsc, xc, d_active_idx, yc, chunk, k_active, K);
            }
        }
        m_off += chunk;
    }
}

// ============================================================================
// Wave-8 Hybrid Gather+SwiGLU (Full Gate [M, N_ff_total] + Compact Up [M, k_active])
// ============================================================================
__global__ void __launch_bounds__(256) kernel_muse_swiglu_indexed_gate_full_f32(
    const float* __restrict__ d_gate_full,
    const float* __restrict__ d_up_compact,
    const int32_t* __restrict__ d_active_idx,
    float* __restrict__ d_act_compact,
    int M,
    int N_ff_total,
    int k_active) {
    const int k = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (k >= k_active || m >= M) return;

    const int phys = d_active_idx ? __ldg(d_active_idx + k) : k;
    const float g = __ldg(d_gate_full + static_cast<size_t>(m) * static_cast<size_t>(N_ff_total) + static_cast<size_t>(phys));
    const size_t c_idx = static_cast<size_t>(m) * static_cast<size_t>(k_active) + static_cast<size_t>(k);
    const float u = d_up_compact[c_idx];
    d_act_compact[c_idx] = silu_dev(g) * u;
}

// ============================================================================
// Wave-8 Neuron-Major SONIC_VQ8_256/128 Down Projection ("SUPERNOVA NM-DOWN")
// - M == 1: 4-warp zero-I2F FP32 (`uint2 s_cb[256]`, `prmt(0x4B400000) - 12582912.0f`),
//   512 cols/CTA, 128B exact cache-line `ld.global.cg.u32`, 6 CTAs/SM, 0 spills (~180 GB/s!)
// - M >= 2: 8-warp 3-limb Exact-FP32 INT8 Tensor Core (`m16n8k32.s32.s8.s8.s32`) with
//   hardware `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` + 4x `prmt.b32`,
//   warp-0..BN-1 SoA X-quantization, warp-7 double-buffered metadata prefetch,
//   Zero-I2F Bias-MMA (exact per-limb bias subtraction -> rel_err < 1e-6), 4 CTAs/SM, 0 spills!
// ============================================================================
__device__ __forceinline__ uint32_t ptx_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

__device__ __forceinline__ uint32_t ld_global_cg_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_global_cg_u2(const uint2* p) {
    uint2 r;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ void ptx_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ float nm_u8_to_f32_no_i2f(uint32_t w, uint32_t byte_sel, uint32_t sbit) {
    const uint32_t fbits = ptx_prmt_b32(w, 0x4B400000u, 0x7650u | byte_sel);
    const float mag = __fsub_rn(__uint_as_float(fbits), 12582912.0f);
    return __uint_as_float(__float_as_uint(mag) ^ (sbit << 31));
}

__device__ __forceinline__ uint32_t nm_mround_byte(float x, float& rf) {
    constexpr float kMagic = 12582912.0f;
    const float t = __fadd_rn(x, kMagic);
    rf = __fsub_rn(t, kMagic);
    return __float_as_uint(t) & 0xFFu;
}

__device__ __forceinline__ void nm_quant4_3limb(
    float v0, float v1, float v2, float v3, float inv,
    uint32_t& p0, uint32_t& p1, uint32_t& p2) {
    float rf;
    const float s0 = v0 * inv;
    const uint32_t q0_0 = nm_mround_byte(s0, rf);
    const float r1_0 = (s0 - rf) * 128.0f;
    const uint32_t q1_0 = nm_mround_byte(r1_0, rf);
    const uint32_t q2_0 = nm_mround_byte((r1_0 - rf) * 128.0f, rf);

    const float s1 = v1 * inv;
    const uint32_t q0_1 = nm_mround_byte(s1, rf);
    const float r1_1 = (s1 - rf) * 128.0f;
    const uint32_t q1_1 = nm_mround_byte(r1_1, rf);
    const uint32_t q2_1 = nm_mround_byte((r1_1 - rf) * 128.0f, rf);

    const float s2 = v2 * inv;
    const uint32_t q0_2 = nm_mround_byte(s2, rf);
    const float r1_2 = (s2 - rf) * 128.0f;
    const uint32_t q1_2 = nm_mround_byte(r1_2, rf);
    const uint32_t q2_2 = nm_mround_byte((r1_2 - rf) * 128.0f, rf);

    const float s3 = v3 * inv;
    const uint32_t q0_3 = nm_mround_byte(s3, rf);
    const float r1_3 = (s3 - rf) * 128.0f;
    const uint32_t q1_3 = nm_mround_byte(r1_3, rf);
    const uint32_t q2_3 = nm_mround_byte((r1_3 - rf) * 128.0f, rf);

    p0 = q0_0 | (q0_1 << 8) | (q0_2 << 16) | (q0_3 << 24);
    p1 = q1_0 | (q1_1 << 8) | (q1_2 << 16) | (q1_3 << 24);
    p2 = q2_0 | (q2_1 << 8) | (q2_2 << 16) | (q2_3 << 24);
}

template <int GS>
__global__ void __launch_bounds__(128, 6) kernel_matmul_vq8_nm_down_m1(
    const uint32_t* __restrict__ W_cb,
    const uint32_t* __restrict__ W_codes_u32,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const float* __restrict__ X_act,
    const int32_t* __restrict__ d_idx,
    float* __restrict__ Y_out,
    int k_active,
    int D_out) {
    static_assert(GS == 256 || GS == 128, "GS 256 or 128");
    __shared__ uint2 s_cb[256];
    __shared__ float s_red[4][512];

    for (int i = threadIdx.x; i < 256; i += 128) {
        s_cb[i] = make_uint2(ld_global_nc_u32(W_cb + i), ld_global_nc_u32(W_cb + 256 + i));
    }
    __syncthreads();

    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int col_tile = static_cast<int>(blockIdx.y);
    const int col_base = col_tile * 512 + lane * 16;
    const int u32_per_row = D_out >> 4;
    const int qsc_per_row = D_out / GS;
    const int col_u32  = col_tile * 32 + lane;
    const int qsc_col  = col_base / GS;
    const bool valid_col = (col_base < D_out);

    const int sk   = static_cast<int>(gridDim.x);
    const int part = static_cast<int>(blockIdx.x);
    const int k0   = (part * k_active) / sk;
    const int k1   = ((part + 1) * k_active) / sk;
    if (k0 >= k1) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

    auto mac_pair = [&](uint32_t pair, float sc) {
        const uint32_t c0 = pair & 0xFFFFu;
        const uint32_t s0 = c0 >> 8;
        const uint2 cb0 = s_cb[c0 & 0xFFu];
        a0 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.x, 0u, (s0 >> 0) & 1u), a0);
        a1 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.x, 1u, (s0 >> 1) & 1u), a1);
        a2 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.x, 2u, (s0 >> 2) & 1u), a2);
        a3 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.x, 3u, (s0 >> 3) & 1u), a3);
        a4 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.y, 0u, (s0 >> 4) & 1u), a4);
        a5 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.y, 1u, (s0 >> 5) & 1u), a5);
        a6 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.y, 2u, (s0 >> 6) & 1u), a6);
        a7 = fmaf(sc, nm_u8_to_f32_no_i2f(cb0.y, 3u, (s0 >> 7) & 1u), a7);

        const uint32_t c1 = pair >> 16;
        const uint32_t s1 = c1 >> 8;
        const uint2 cb1 = s_cb[c1 & 0xFFu];
        b0 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.x, 0u, (s1 >> 0) & 1u), b0);
        b1 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.x, 1u, (s1 >> 1) & 1u), b1);
        b2 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.x, 2u, (s1 >> 2) & 1u), b2);
        b3 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.x, 3u, (s1 >> 3) & 1u), b3);
        b4 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.y, 0u, (s1 >> 4) & 1u), b4);
        b5 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.y, 1u, (s1 >> 5) & 1u), b5);
        b6 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.y, 2u, (s1 >> 6) & 1u), b6);
        b7 = fmaf(sc, nm_u8_to_f32_no_i2f(cb1.y, 3u, (s1 >> 7) & 1u), b7);
    };

    if (valid_col) {
        int k = k0 + wid;
        for (; k + 4 < k1; k += 8) {
            const int pk0 = d_idx ? __ldg(d_idx + k)     : k;
            const int pk1 = d_idx ? __ldg(d_idx + k + 4) : (k + 4);
            const uint32_t p0 = ld_global_cg_u32(W_codes_u32 + static_cast<size_t>(pk0) * static_cast<size_t>(u32_per_row) + col_u32);
            const uint32_t p1 = ld_global_cg_u32(W_codes_u32 + static_cast<size_t>(pk1) * static_cast<size_t>(u32_per_row) + col_u32);
            const float sc0 = __ldg(X_act + k)     * __ldg(W_rsc + pk0) * static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pk0) * static_cast<size_t>(qsc_per_row) + qsc_col));
            const float sc1 = __ldg(X_act + k + 4) * __ldg(W_rsc + pk1) * static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pk1) * static_cast<size_t>(qsc_per_row) + qsc_col));
            mac_pair(p0, sc0);
            mac_pair(p1, sc1);
        }
        for (; k < k1; k += 4) {
            const int pk0 = d_idx ? __ldg(d_idx + k) : k;
            const uint32_t p0 = ld_global_cg_u32(W_codes_u32 + static_cast<size_t>(pk0) * static_cast<size_t>(u32_per_row) + col_u32);
            const float sc0 = __ldg(X_act + k) * __ldg(W_rsc + pk0) * static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pk0) * static_cast<size_t>(qsc_per_row) + qsc_col));
            mac_pair(p0, sc0);
        }

        float* dst = &s_red[wid][lane * 16];
        dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
        dst[4] = a4; dst[5] = a5; dst[6] = a6; dst[7] = a7;
        dst[8] = b0; dst[9] = b1; dst[10] = b2; dst[11] = b3;
        dst[12] = b4; dst[13] = b5; dst[14] = b6; dst[15] = b7;
    }
    __syncthreads();

    float* y_slice = Y_out + static_cast<size_t>(part) * static_cast<size_t>(D_out);
    for (int c = threadIdx.x; c < 512; c += 128) {
        const int gcol = col_tile * 512 + c;
        if (gcol < D_out) {
            y_slice[gcol] = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c];
        }
    }
}

template <int BN, int GS>
__global__ void __launch_bounds__(256, 4) kernel_matmul_vq8_nm_down_tc(
    const uint32_t* __restrict__ W_cb,
    const uint2* __restrict__ W_codes_u2,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const float* __restrict__ X_act,
    const int32_t* __restrict__ d_idx,
    float* __restrict__ Y_out,
    int M_cur,
    int k_active,
    int D_out) {
    static_assert(BN == 1 || BN == 2, "BN 1 or 2");
    static_assert(GS == 256 || GS == 128, "GS 256 or 128");
    constexpr int TILE_C          = GS;
    constexpr int TILES_PER_WARP  = TILE_C / 128; // 2 (GS=256) or 1 (GS=128)
    constexpr int U4_PER_ROW_TILE = TILE_C / 16;  // 16 (GS=256) or 8 (GS=128)

    __shared__ uint2    s_cb[256];
    __shared__ uint4    s_w[32][U4_PER_ROW_TILE];
    __shared__ uint32_t s_x[3][BN][2][32];
    __shared__ float    s_xs[BN * 8];
    __shared__ float    s_ws[2][32];
    __shared__ int32_t  s_pk[2][32];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int col_tile    = static_cast<int>(blockIdx.x);
    const int col_base    = col_tile * TILE_C;
    const int u2_per_row  = D_out >> 5;
    const int qsc_per_row = D_out / GS;

    const int sk    = static_cast<int>(gridDim.y);
    const int part  = static_cast<int>(blockIdx.y);
    const int n_kt  = (k_active + 31) >> 5;
    const int kt0   = (part * n_kt) / sk;
    const int kt1   = ((part + 1) * n_kt) / sk;
    if (kt0 >= kt1) return;

    s_cb[tid] = make_uint2(ld_global_nc_u32(W_cb + tid), ld_global_nc_u32(W_cb + 256 + tid));
    if (wid == 7) {
        const int kk = kt0 * 32 + lane;
        if (kk < k_active) {
            const int pk = d_idx ? __ldg(d_idx + kk) : kk;
            s_pk[0][lane] = pk;
            s_ws[0][lane] = __ldg(W_rsc + pk) *
                static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pk) * static_cast<size_t>(qsc_per_row) + col_tile));
        } else {
            s_pk[0][lane] = -1;
            s_ws[0][lane] = 0.0f;
        }
    }
    __syncthreads();

    const int k_loc   = tid >> 3;
    const int c8      = tid & 7;
    const int swz0    = (c8 * 2 + 0) ^ (k_loc & 7);
    const int swz1    = (c8 * 2 + 1) ^ (k_loc & 7);
    const int swz_128 = c8 ^ (k_loc & 7);
    const int mat_id  = lane >> 3;
    const int li      = lane & 7;
    const int ldm_k   = ((mat_id & 2) << 3) | ((mat_id & 1) << 1) | ((li & 6) << 1) | (li & 1);
    const int ldm_swz = ldm_k & 7;

    constexpr int   kBiasI = 0x4B400000;
    constexpr float kBiasF = 12582912.0f;

    float acc[TILES_PER_WARP][BN][4];
    #pragma unroll
    for (int tw = 0; tw < TILES_PER_WARP; ++tw) {
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[tw][j][0] = 0.0f; acc[tw][j][1] = 0.0f; acc[tw][j][2] = 0.0f; acc[tw][j][3] = 0.0f;
        }
    }

    int cur = 0;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int k_base = kt * 32;

        // 1. Issue W_codes load FIRST across all 256 threads
        const int pk_w = s_pk[cur][k_loc];
        uint2 raw = make_uint2(0u, 0u);
        if constexpr (GS == 256) {
            if (pk_w >= 0 && (col_base + c8 * 32) < D_out) {
                raw = ld_global_cg_u2(W_codes_u2 + static_cast<size_t>(pk_w) * static_cast<size_t>(u2_per_row) + col_tile * 8 + c8);
            }
        } else {
            const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_codes_u2);
            if (pk_w >= 0 && (col_base + c8 * 16) < D_out) {
                raw.x = ld_global_cg_u32(W_u32 + static_cast<size_t>(pk_w) * static_cast<size_t>(D_out >> 4) + col_tile * 8 + c8);
            }
        }

        // 2. Warp 7 prefetches s_pk & s_ws for kt+1 while W_codes is in flight
        if (wid == 7 && kt + 1 < kt1) {
            const int kk = (kt + 1) * 32 + lane;
            if (kk < k_active) {
                const int pk = d_idx ? __ldg(d_idx + kk) : kk;
                s_pk[cur ^ 1][lane] = pk;
                s_ws[cur ^ 1][lane] = __ldg(W_rsc + pk) *
                    static_cast<float>(__ldg(W_qsc + static_cast<size_t>(pk) * static_cast<size_t>(qsc_per_row) + col_tile));
            } else {
                s_pk[cur ^ 1][lane] = -1;
                s_ws[cur ^ 1][lane] = 0.0f;
            }
        }

        // 3. ONLY warps wid < BN quantize X directly into SoA MMA B-layout (unconditional shfl_xor!)
        if (wid < BN) {
            const int tok = wid * 8 + g;
            const bool active_tok = (tok < M_cur);
            const int k_lo = k_base + t * 4;
            const int k_hi = k_lo + 16;
            const float* xr = active_tok ? (X_act + static_cast<size_t>(tok) * static_cast<size_t>(k_active)) : nullptr;
            const float4 ws_lo = reinterpret_cast<const float4*>(s_ws[cur])[t];
            const float4 ws_hi = reinterpret_cast<const float4*>(s_ws[cur])[4 + t];
            const float a0 = (active_tok && k_lo + 0 < k_active) ? (__ldg(xr + k_lo + 0) * ws_lo.x) : 0.0f;
            const float a1 = (active_tok && k_lo + 1 < k_active) ? (__ldg(xr + k_lo + 1) * ws_lo.y) : 0.0f;
            const float a2 = (active_tok && k_lo + 2 < k_active) ? (__ldg(xr + k_lo + 2) * ws_lo.z) : 0.0f;
            const float a3 = (active_tok && k_lo + 3 < k_active) ? (__ldg(xr + k_lo + 3) * ws_lo.w) : 0.0f;
            const float b0 = (active_tok && k_hi + 0 < k_active) ? (__ldg(xr + k_hi + 0) * ws_hi.x) : 0.0f;
            const float b1 = (active_tok && k_hi + 1 < k_active) ? (__ldg(xr + k_hi + 1) * ws_hi.y) : 0.0f;
            const float b2 = (active_tok && k_hi + 2 < k_active) ? (__ldg(xr + k_hi + 2) * ws_hi.z) : 0.0f;
            const float b3 = (active_tok && k_hi + 3 < k_active) ? (__ldg(xr + k_hi + 3) * ws_hi.w) : 0.0f;

            float amax = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                               fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            if (t == 0) s_xs[tok] = active_tok ? (amax * (1.0f / 127.0f)) : 0.0f;

            uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
            if (active_tok) nm_quant4_3limb(a0, a1, a2, a3, inv, p0, p1, p2);
            s_x[0][wid][0][lane] = p0; s_x[1][wid][0][lane] = p1; s_x[2][wid][0][lane] = p2;
            p0 = 0u; p1 = 0u; p2 = 0u;
            if (active_tok) nm_quant4_3limb(b0, b1, b2, b3, inv, p0, p1, p2);
            s_x[0][wid][1][lane] = p0; s_x[1][wid][1][lane] = p1; s_x[2][wid][1][lane] = p2;
        }

        // 4. Unpack W -> XOR-swizzled row-major s_w
        if constexpr (GS == 256) {
            if (pk_w >= 0) {
                const uint32_t c0 = raw.x & 0xFFFFu, c1 = raw.x >> 16, c2 = raw.y & 0xFFFFu, c3 = raw.y >> 16;
                const uint2 cb0 = s_cb[c0 & 0xFFu], cb1 = s_cb[c1 & 0xFFu], cb2 = s_cb[c2 & 0xFFu], cb3 = s_cb[c3 & 0xFFu];
                s_w[k_loc][swz0] = make_uint4(
                    ptx_vq8_apply_signs(cb0.x, vq8_sign_mask4((c0 >> 8) & 0xFu)),
                    ptx_vq8_apply_signs(cb0.y, vq8_sign_mask4(c0 >> 12)),
                    ptx_vq8_apply_signs(cb1.x, vq8_sign_mask4((c1 >> 8) & 0xFu)),
                    ptx_vq8_apply_signs(cb1.y, vq8_sign_mask4(c1 >> 12)));
                s_w[k_loc][swz1] = make_uint4(
                    ptx_vq8_apply_signs(cb2.x, vq8_sign_mask4((c2 >> 8) & 0xFu)),
                    ptx_vq8_apply_signs(cb2.y, vq8_sign_mask4(c2 >> 12)),
                    ptx_vq8_apply_signs(cb3.x, vq8_sign_mask4((c3 >> 8) & 0xFu)),
                    ptx_vq8_apply_signs(cb3.y, vq8_sign_mask4(c3 >> 12)));
            } else {
                s_w[k_loc][swz0] = make_uint4(0u, 0u, 0u, 0u);
                s_w[k_loc][swz1] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            if (pk_w >= 0) {
                const uint32_t c0 = raw.x & 0xFFFFu, c1 = raw.x >> 16;
                const uint2 cb0 = s_cb[c0 & 0xFFu], cb1 = s_cb[c1 & 0xFFu];
                s_w[k_loc][swz_128] = make_uint4(
                    ptx_vq8_apply_signs(cb0.x, vq8_sign_mask4((c0 >> 8) & 0xFu)),
                    ptx_vq8_apply_signs(cb0.y, vq8_sign_mask4(c0 >> 12)),
                    ptx_vq8_apply_signs(cb1.x, vq8_sign_mask4((c1 >> 8) & 0xFu)),
                    ptx_vq8_apply_signs(cb1.y, vq8_sign_mask4(c1 >> 12)));
            } else {
                s_w[k_loc][swz_128] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. Hardware ldmatrix.x4.trans + 4x prmt + Zero-I2F Bias-MMA (exact per-limb bias sub)
        uint32_t t0, t1, t2, t3;
        ptx_ldmatrix_x4_trans(t0, t1, t2, t3, &s_w[ldm_k][(wid * TILES_PER_WARP + 0) ^ ldm_swz]);
        const uint32_t a0_0 = ptx_prmt_b32(t0, t1, 0x6420u), a1_0 = ptx_prmt_b32(t0, t1, 0x7531u);
        const uint32_t a2_0 = ptx_prmt_b32(t2, t3, 0x6420u), a3_0 = ptx_prmt_b32(t2, t3, 0x7531u);
        uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
        if constexpr (TILES_PER_WARP == 2) {
            ptx_ldmatrix_x4_trans(t0, t1, t2, t3, &s_w[ldm_k][(wid * 2 + 1) ^ ldm_swz]);
            a0_1 = ptx_prmt_b32(t0, t1, 0x6420u); a1_1 = ptx_prmt_b32(t0, t1, 0x7531u);
            a2_1 = ptx_prmt_b32(t2, t3, 0x6420u); a3_1 = ptx_prmt_b32(t2, t3, 0x7531u);
        }

        const int bias = kBiasI;
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const float xs0 = s_xs[j * 8 + t * 2];
            const float xs1 = s_xs[j * 8 + t * 2 + 1];
            int r0, r1, r2, r3;
            if constexpr (TILES_PER_WARP == 2) {
                int s0, s1, s2, s3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%8,%9,%10,%11},{%16,%17},{%18,%18,%18,%18};\n"
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%4,%5,%6,%7},{%12,%13,%14,%15},{%16,%17},{%18,%18,%18,%18};\n"
                    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3)
                    : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),"r"(a0_1),"r"(a1_1),"r"(a2_1),"r"(a3_1),
                      "r"(s_x[0][j][0][lane]),"r"(s_x[0][j][1][lane]),"r"(bias));
                float u0 = __fsub_rn(__int_as_float(r0), kBiasF), u1 = __fsub_rn(__int_as_float(r1), kBiasF);
                float u2 = __fsub_rn(__int_as_float(r2), kBiasF), u3 = __fsub_rn(__int_as_float(r3), kBiasF);
                float v0 = __fsub_rn(__int_as_float(s0), kBiasF), v1 = __fsub_rn(__int_as_float(s1), kBiasF);
                float v2 = __fsub_rn(__int_as_float(s2), kBiasF), v3 = __fsub_rn(__int_as_float(s3), kBiasF);

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%8,%9,%10,%11},{%16,%17},{%18,%18,%18,%18};\n"
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%4,%5,%6,%7},{%12,%13,%14,%15},{%16,%17},{%18,%18,%18,%18};\n"
                    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3)
                    : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),"r"(a0_1),"r"(a1_1),"r"(a2_1),"r"(a3_1),
                      "r"(s_x[1][j][0][lane]),"r"(s_x[1][j][1][lane]),"r"(bias));
                u0 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r0), kBiasF), u0);
                u1 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r1), kBiasF), u1);
                u2 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r2), kBiasF), u2);
                u3 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r3), kBiasF), u3);
                v0 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(s0), kBiasF), v0);
                v1 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(s1), kBiasF), v1);
                v2 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(s2), kBiasF), v2);
                v3 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(s3), kBiasF), v3);

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%8,%9,%10,%11},{%16,%17},{%18,%18,%18,%18};\n"
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%4,%5,%6,%7},{%12,%13,%14,%15},{%16,%17},{%18,%18,%18,%18};\n"
                    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(s0),"=r"(s1),"=r"(s2),"=r"(s3)
                    : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),"r"(a0_1),"r"(a1_1),"r"(a2_1),"r"(a3_1),
                      "r"(s_x[2][j][0][lane]),"r"(s_x[2][j][1][lane]),"r"(bias));
                u0 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r0), kBiasF), u0);
                u1 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r1), kBiasF), u1);
                u2 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r2), kBiasF), u2);
                u3 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r3), kBiasF), u3);
                v0 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(s0), kBiasF), v0);
                v1 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(s1), kBiasF), v1);
                v2 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(s2), kBiasF), v2);
                v3 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(s3), kBiasF), v3);

                acc[0][j][0] = fmaf(xs0, u0, acc[0][j][0]); acc[0][j][1] = fmaf(xs1, u1, acc[0][j][1]);
                acc[0][j][2] = fmaf(xs0, u2, acc[0][j][2]); acc[0][j][3] = fmaf(xs1, u3, acc[0][j][3]);
                acc[1][j][0] = fmaf(xs0, v0, acc[1][j][0]); acc[1][j][1] = fmaf(xs1, v1, acc[1][j][1]);
                acc[1][j][2] = fmaf(xs0, v2, acc[1][j][2]); acc[1][j][3] = fmaf(xs1, v3, acc[1][j][3]);
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
                    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3)
                    : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),
                      "r"(s_x[0][j][0][lane]),"r"(s_x[0][j][1][lane]),"r"(bias));
                float u0 = __fsub_rn(__int_as_float(r0), kBiasF), u1 = __fsub_rn(__int_as_float(r1), kBiasF);
                float u2 = __fsub_rn(__int_as_float(r2), kBiasF), u3 = __fsub_rn(__int_as_float(r3), kBiasF);

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
                    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3)
                    : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),
                      "r"(s_x[1][j][0][lane]),"r"(s_x[1][j][1][lane]),"r"(bias));
                u0 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r0), kBiasF), u0);
                u1 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r1), kBiasF), u1);
                u2 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r2), kBiasF), u2);
                u3 = fmaf(1.0f / 128.0f, __fsub_rn(__int_as_float(r3), kBiasF), u3);

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
                    : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3)
                    : "r"(a0_0),"r"(a1_0),"r"(a2_0),"r"(a3_0),
                      "r"(s_x[2][j][0][lane]),"r"(s_x[2][j][1][lane]),"r"(bias));
                u0 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r0), kBiasF), u0);
                u1 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r1), kBiasF), u1);
                u2 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r2), kBiasF), u2);
                u3 = fmaf(1.0f / 16384.0f, __fsub_rn(__int_as_float(r3), kBiasF), u3);

                acc[0][j][0] = fmaf(xs0, u0, acc[0][j][0]); acc[0][j][1] = fmaf(xs1, u1, acc[0][j][1]);
                acc[0][j][2] = fmaf(xs0, u2, acc[0][j][2]); acc[0][j][3] = fmaf(xs1, u3, acc[0][j][3]);
            }
        }
        if (kt + 1 < kt1) __syncthreads();
        cur ^= 1;
    }

    float* y_slice = Y_out + static_cast<size_t>(part) * static_cast<size_t>(M_cur) * static_cast<size_t>(D_out);
    #pragma unroll
    for (int tw = 0; tw < TILES_PER_WARP; ++tw) {
        const int g_even = col_base + wid * (TILES_PER_WARP * 16) + tw * 16 + g * 2;
        const int g_odd  = g_even + 1;
        #pragma unroll
        for (int j = 0; j < BN; ++j) {
            const int tok0 = j * 8 + t * 2;
            const int tok1 = tok0 + 1;
            if (g_even < D_out) {
                if (tok0 < M_cur) y_slice[static_cast<size_t>(tok0) * static_cast<size_t>(D_out) + g_even] = acc[tw][j][0];
                if (tok1 < M_cur) y_slice[static_cast<size_t>(tok1) * static_cast<size_t>(D_out) + g_even] = acc[tw][j][1];
            }
            if (g_odd < D_out) {
                if (tok0 < M_cur) y_slice[static_cast<size_t>(tok0) * static_cast<size_t>(D_out) + g_odd] = acc[tw][j][2];
                if (tok1 < M_cur) y_slice[static_cast<size_t>(tok1) * static_cast<size_t>(D_out) + g_odd] = acc[tw][j][3];
            }
        }
    }
}

template <int GS>
void dispatch_vq8_nm_down_indexed(
    const void* W_down_nm,
    const float* X_act_f32,
    const int32_t* d_active_idx,
    int k_active,
    float* Y_out_f32,
    int M,
    int N_ff_total,
    int D_out,
    cudaStream_t stream) {
    constexpr MuseFmt MF = (GS == 256) ? MuseFmt::VQ8_256 : MuseFmt::VQ8_128;
    const MuseMatrixPtrs mat = unpack_muse_ptrs(W_down_nm, MF, N_ff_total, D_out);
    const auto* W_cb    = static_cast<const uint32_t*>(mat.p0);
    const auto* W_codes = mat.p1;
    const auto* W_qsc   = static_cast<const uint8_t*>(mat.p2);
    const auto* W_rsc   = static_cast<const float*>(mat.p3);

    size_t det_cap = 0;
    float* det_buf = det_splitk_workspace(det_cap);

    if (M == 1) {
        const int n_col_tiles = (D_out + 511) / 512;
        const int max_sk = std::max(1, k_active);
        const int desired_sk = std::clamp(286 / std::max(1, n_col_tiles), 1, std::max(1, (k_active + 3) / 4));
        const int sk = (det_buf != nullptr)
            ? clamp_det_splitk(desired_sk, max_sk, static_cast<size_t>(D_out), det_cap)
            : 1;
        float* y_dst = (sk > 1) ? det_buf : Y_out_f32;
        kernel_matmul_vq8_nm_down_m1<GS><<<dim3(sk, n_col_tiles), 128, 0, stream>>>(
            W_cb, static_cast<const uint32_t*>(W_codes), W_qsc, W_rsc,
            X_act_f32, d_active_idx, y_dst, k_active, D_out);
        if (sk > 1) {
            reduce_splitk_det_f32(det_buf, Y_out_f32, sk, static_cast<size_t>(D_out), stream);
        }
        return;
    }

    const int n_col_tiles = D_out / GS;
    const int n_kt = (k_active + 31) >> 5;
    const int desired_sk = std::clamp(286 / std::max(1, n_col_tiles), 1, std::max(1, n_kt));

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int chunk = std::min(rem, 16);
        const float* xc = X_act_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(k_active);
        float* yc = Y_out_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(D_out);
        const size_t out_elems = static_cast<size_t>(chunk) * static_cast<size_t>(D_out);
        const int sk = (det_buf != nullptr) ? clamp_det_splitk(desired_sk, n_kt, out_elems, det_cap) : 1;
        float* y_dst = (sk > 1) ? det_buf : yc;
        const dim3 grid(n_col_tiles, sk);
        if (chunk <= 8) {
            kernel_matmul_vq8_nm_down_tc<1, GS><<<grid, 256, 0, stream>>>(
                W_cb, static_cast<const uint2*>(W_codes), W_qsc, W_rsc,
                xc, d_active_idx, y_dst, chunk, k_active, D_out);
        } else {
            kernel_matmul_vq8_nm_down_tc<2, GS><<<grid, 256, 0, stream>>>(
                W_cb, static_cast<const uint2*>(W_codes), W_qsc, W_rsc,
                xc, d_active_idx, y_dst, chunk, k_active, D_out);
        }
        if (sk > 1) {
            reduce_splitk_det_f32(det_buf, yc, sk, out_elems, stream);
        }
        m_off += chunk;
    }
}

// ============================================================================
// Wave-8 Indexed Rank-1 LoRA over Compact Active Neurons [M, k_active]
// ============================================================================
__global__ void __launch_bounds__(256) kernel_apply_lora_rank1_indexed_f32(
    const int32_t* __restrict__ d_active_idx,
    const float* __restrict__ X_act_f32,
    int k_active,
    const float* __restrict__ d_a,
    const float* __restrict__ d_b,
    float* __restrict__ Y_out_f32,
    float scale,
    int M,
    int D_out) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const float* xrow = X_act_f32 + static_cast<size_t>(m) * static_cast<size_t>(k_active);
    float partial = 0.0f;
    for (int k = threadIdx.x; k < k_active; k += 256) {
        const int pk = d_active_idx ? __ldg(d_active_idx + k) : k;
        partial = fmaf(__ldg(xrow + k), __ldg(d_a + pk), partial);
    }

    partial = warp_sum_f32(partial);
    __shared__ float s_w[8];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = partial;
    __syncthreads();

    float dot = 0.0f;
    if (wid == 0) {
        dot = (lane < 8) ? s_w[lane] : 0.0f;
        dot = warp_sum_f32(dot);
        if (lane == 0) s_w[0] = dot * scale;
    }
    __syncthreads();

    const float s = s_w[0];
    float* yrow = Y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(D_out);
    if ((D_out & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(yrow) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(d_b) & 15u) == 0u) {
        const int d4 = D_out >> 2;
        auto* y4 = reinterpret_cast<float4*>(yrow);
        const auto* b4 = reinterpret_cast<const float4*>(d_b);
        for (int j = threadIdx.x; j < d4; j += 256) {
            float4 yv = y4[j];
            const float4 bv = __ldg(b4 + j);
            yv.x = fmaf(s, bv.x, yv.x);
            yv.y = fmaf(s, bv.y, yv.y);
            yv.z = fmaf(s, bv.z, yv.z);
            yv.w = fmaf(s, bv.w, yv.w);
            y4[j] = yv;
        }
    } else {
        for (int j = threadIdx.x; j < D_out; j += 256) {
            yrow[j] = fmaf(s, __ldg(d_b + j), yrow[j]);
        }
    }
}

} // namespace

void muse_griffin_accum_scores_gpu(const float* d_act,
                                   float* d_scores,
                                   int M,
                                   int n_ff,
                                   bool reset,
                                   cudaStream_t stream) {
    if (!d_act || !d_scores || M <= 0 || n_ff <= 0) return;
    const int grid = (n_ff + 255) / 256;
    kernel_muse_griffin_accum_scores<<<grid, 256, 0, stream>>>(d_act, d_scores, M, n_ff, reset);
}

void muse_cats_silu_scores_gpu(const float* d_gate,
                               float* d_scores,
                               int M,
                               int n_ff,
                               cudaStream_t stream) {
    if (!d_gate || !d_scores || M <= 0 || n_ff <= 0) return;
    const int grid = (n_ff + 255) / 256;
    kernel_muse_cats_silu_scores<<<grid, 256, 0, stream>>>(d_gate, d_scores, M, n_ff);
}

void muse_griffin_select_top_k_gpu(const float* d_scores,
                                   int n_ff,
                                   int k_keep,
                                   int32_t* d_out_idx,
                                   void* d_scratch,
                                   cudaStream_t stream) {
    (void)d_scratch;
    if (!d_out_idx || n_ff <= 0 || k_keep <= 0) return;
    const int k_eff = std::min(k_keep, n_ff);
    if (k_eff >= n_ff) {
        const int grid = (n_ff + 255) / 256;
        kernel_griffin_iota<<<grid, 256, 0, stream>>>(d_out_idx, n_ff);
        return;
    }
    if (!d_scores) return;
    kernel_griffin_select_top_k<<<1, 256, 0, stream>>>(d_scores, n_ff, k_eff, d_out_idx);
}

void matmul_sonic_vq8_gate_up_swiglu_indexed(const void* W_gate,
                                             SonicWeightFormat fmt_g,
                                             const void* W_up,
                                             SonicWeightFormat fmt_u,
                                             const BlockQ8_1* X_q8,
                                             const int32_t* d_active_idx,
                                             int k_active,
                                             float* Y_act_f32,
                                             int M,
                                             int N_ff_total,
                                             int K,
                                             cudaStream_t stream) {
    if (!W_gate || !W_up || !X_q8 || !Y_act_f32 || M <= 0 || N_ff_total <= 0 ||
        k_active <= 0 || K <= 0 || (K & 63) != 0) {
        return;
    }
    const bool g_256 = (fmt_g == SonicWeightFormat::SONIC_VQ8_256);
    const bool g_128 = (fmt_g == SonicWeightFormat::SONIC_VQ8_128);
    const bool u_256 = (fmt_u == SonicWeightFormat::SONIC_VQ8_256);
    const bool u_128 = (fmt_u == SonicWeightFormat::SONIC_VQ8_128);
    if (!(g_256 || g_128) || !(u_256 || u_128)) return;
    const int gs_g = g_256 ? 256 : 128;
    const int gs_u = u_256 ? 256 : 128;
    if ((K % gs_g) != 0 || (K % gs_u) != 0) return;

    if (g_256 && u_256) {
        dispatch_vq8_gate_up_swiglu_indexed<MuseFmt::VQ8_256, MuseFmt::VQ8_256>(
            W_gate, W_up, X_q8, d_active_idx, k_active, Y_act_f32, M, N_ff_total, K, stream);
    } else if (g_128 && u_128) {
        dispatch_vq8_gate_up_swiglu_indexed<MuseFmt::VQ8_128, MuseFmt::VQ8_128>(
            W_gate, W_up, X_q8, d_active_idx, k_active, Y_act_f32, M, N_ff_total, K, stream);
    } else if (g_256 && u_128) {
        dispatch_vq8_gate_up_swiglu_indexed<MuseFmt::VQ8_256, MuseFmt::VQ8_128>(
            W_gate, W_up, X_q8, d_active_idx, k_active, Y_act_f32, M, N_ff_total, K, stream);
    } else {
        dispatch_vq8_gate_up_swiglu_indexed<MuseFmt::VQ8_128, MuseFmt::VQ8_256>(
            W_gate, W_up, X_q8, d_active_idx, k_active, Y_act_f32, M, N_ff_total, K, stream);
    }
}

void matmul_sonic_vq8_indexed_q8_1(const void* W,
                                   SonicWeightFormat fmt,
                                   const BlockQ8_1* X_q8,
                                   const int32_t* d_active_idx,
                                   int k_active,
                                   float* Y_out_f32,
                                   int M,
                                   int N_total,
                                   int K,
                                   cudaStream_t stream) {
    if (!W || !X_q8 || !Y_out_f32 || M <= 0 || N_total <= 0 ||
        k_active <= 0 || K <= 0 || (K & 63) != 0) {
        return;
    }
    if (fmt == SonicWeightFormat::SONIC_VQ8_256) {
        if ((K & 255) != 0) return;
        dispatch_vq8_indexed_single<MuseFmt::VQ8_256>(
            W, X_q8, d_active_idx, k_active, Y_out_f32, M, N_total, K, stream);
    } else if (fmt == SonicWeightFormat::SONIC_VQ8_128) {
        if ((K & 127) != 0) return;
        dispatch_vq8_indexed_single<MuseFmt::VQ8_128>(
            W, X_q8, d_active_idx, k_active, Y_out_f32, M, N_total, K, stream);
    }
}

void muse_swiglu_indexed_gate_full_f32(const float* d_gate_full,
                                       const float* d_up_compact,
                                       const int32_t* d_active_idx,
                                       float* d_act_compact,
                                       int M,
                                       int N_ff_total,
                                       int k_active,
                                       cudaStream_t stream) {
    if (!d_gate_full || !d_up_compact || !d_act_compact || M <= 0 || N_ff_total <= 0 || k_active <= 0) return;
    const dim3 grid((k_active + 255) / 256, M);
    kernel_muse_swiglu_indexed_gate_full_f32<<<grid, 256, 0, stream>>>(
        d_gate_full, d_up_compact, d_active_idx, d_act_compact, M, N_ff_total, k_active);
}

void matmul_sonic_vq8_nm_down_indexed(const void* W_down_nm,
                                      SonicWeightFormat fmt_d,
                                      const float* X_act_f32,
                                      const int32_t* d_active_idx,
                                      int k_active,
                                      float* Y_out_f32,
                                      int M,
                                      int N_ff_total,
                                      int D_out,
                                      bool apply_out_wht64,
                                      cudaStream_t stream) {
    if (!W_down_nm || !X_act_f32 || !Y_out_f32 || M <= 0 || N_ff_total <= 0 ||
        k_active <= 0 || D_out <= 0 || (D_out & 63) != 0) {
        return;
    }
    if (fmt_d == SonicWeightFormat::SONIC_VQ8_256) {
        if ((D_out & 255) != 0) return;
        dispatch_vq8_nm_down_indexed<256>(
            W_down_nm, X_act_f32, d_active_idx, k_active, Y_out_f32, M, N_ff_total, D_out, stream);
    } else if (fmt_d == SonicWeightFormat::SONIC_VQ8_128) {
        if ((D_out & 127) != 0) return;
        dispatch_vq8_nm_down_indexed<128>(
            W_down_nm, X_act_f32, d_active_idx, k_active, Y_out_f32, M, N_ff_total, D_out, stream);
    } else {
        return;
    }

    if (apply_out_wht64) {
        fwht64_inplace_gpu(Y_out_f32, M, D_out, stream);
    }
}

void apply_lora_rank1_indexed_f32(const int32_t* d_active_idx,
                                  const float* X_act_f32,
                                  int k_active,
                                  const float* d_a,
                                  const float* d_b,
                                  float* Y_out_f32,
                                  float scale,
                                  int M,
                                  int D_out,
                                  cudaStream_t stream) {
    if (!X_act_f32 || !d_a || !d_b || !Y_out_f32 || scale == 0.0f ||
        M <= 0 || k_active <= 0 || D_out <= 0) {
        return;
    }
    kernel_apply_lora_rank1_indexed_f32<<<M, 256, 0, stream>>>(
        d_active_idx, X_act_f32, k_active, d_a, d_b, Y_out_f32, scale, M, D_out);
}

// ============================================================================
// Wave-9 Exact GPU Top-K (K <= 256) + Extra-Index Gather (Zero Scratch!)
// ============================================================================
namespace {

__device__ __forceinline__ uint32_t topk_float_to_ordered_u32(float v) {
    if (isnan(v)) return 0u;
    if (v == 0.0f) v = 0.0f; // normalize -0.0f -> +0.0f so equal zero logits tie-break by smaller id
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <int NBINS>
__device__ __forceinline__ void topk_parallel_hist_select_1024(
    const uint32_t* __restrict__ s_hist,
    uint32_t* __restrict__ s_warp_tot,
    uint32_t rem,
    int tid,
    int wid,
    int lane,
    uint32_t& out_chosen,
    uint32_t& out_gt_sum,
    uint32_t& out_c,
    bool& out_found) {
    constexpr int BPT = NBINS / 1024; // 2 (2048) or 1 (1024)
    const int base_bin = (1023 - tid) * BPT;
    uint32_t my_sum = 0u;
    #pragma unroll
    for (int i = 0; i < BPT; ++i) {
        my_sum += s_hist[base_bin + i];
    }

    uint32_t w_inc = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += v;
    }
    if (lane == 31) s_warp_tot[wid] = w_inc;
    __syncthreads();

    if (wid == 0) {
        uint32_t wt = s_warp_tot[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += v;
        }
        s_warp_tot[lane] = wt;
    }
    __syncthreads();

    const uint32_t w_off    = (wid > 0) ? s_warp_tot[wid - 1] : 0u;
    const uint32_t blk_inc  = w_off + w_inc;
    const uint32_t blk_excl = blk_inc - my_sum;

    out_found = (blk_excl < rem) && (blk_inc >= rem);
    if (out_found) {
        uint32_t acc = blk_excl;
        #pragma unroll
        for (int i = BPT - 1; i >= 0; --i) {
            const uint32_t c = s_hist[base_bin + i];
            if (acc + c >= rem) {
                out_chosen = static_cast<uint32_t>(base_bin + i);
                out_gt_sum = acc;
                out_c      = c;
                break;
            }
            acc += c;
        }
    }
}

__global__ void __launch_bounds__(1024, 1) kernel_muse_hot_logits_topk_gather(
    const float* __restrict__ d_logits,
    int M,
    int n_hot,
    int K_out,
    const int32_t* __restrict__ d_extra_ids,
    int n_extra,
    float* __restrict__ d_out_vals,
    int32_t* __restrict__ d_out_ids,
    float* __restrict__ d_out_extra_vals) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    __shared__ union {
        uint32_t hist[2048];
        struct {
            uint32_t keys[1024];
            float    vals[1024];
            int32_t  ids[1024];
        } top;
    } smem;
    __shared__ uint32_t s_warp_cnt[32];
    __shared__ uint32_t s_warp_eq[32];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_done_ge;
    __shared__ uint32_t s_out_cnt;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float* row = d_logits + static_cast<size_t>(m) * static_cast<size_t>(n_hot);
    const int k_eff = min(min(K_out, 256), n_hot);

    // 1. Gather explicit extra indices in the same launch
    if (n_extra > 0 && d_extra_ids && d_out_extra_vals) {
        float* extra_dst = d_out_extra_vals + static_cast<size_t>(m) * static_cast<size_t>(n_extra);
        for (int e = tid; e < n_extra; e += 1024) {
            const int id = __ldg(d_extra_ids + e);
            extra_dst[e] = (id >= 0 && id < n_hot) ? __ldg(row + id) : -INFINITY;
        }
    }

    if (n_hot <= 1024) {
        if (tid < n_hot) {
            const float v = __ldg(row + tid);
            smem.top.keys[tid] = topk_float_to_ordered_u32(v);
            smem.top.vals[tid] = v;
            smem.top.ids[tid]  = tid;
        } else {
            smem.top.keys[tid] = 0u;
            smem.top.vals[tid] = -INFINITY;
            smem.top.ids[tid]  = 0x7FFFFFFF;
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            s_prefix  = 0u;
            s_rem     = static_cast<uint32_t>(k_eff);
            s_done_ge = 0u;
            s_out_cnt = 0u;
        }

        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        const int n4       = vec4_ok ? (n_hot >> 2) : 0;
        const int tail0    = n4 << 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);

        // Pass 1: top 11 bits (shift = 21, 2048 bins) — exits directly to zero-barrier collect when <= 1024 candidates!
        smem.hist[tid]        = 0u;
        smem.hist[tid + 1024] = 0u;
        __syncthreads();

        for (int i = tid; i < n4; i += 1024) {
            const float4 v = __ldg(row4 + i);
            atomicAdd(&smem.hist[topk_float_to_ordered_u32(v.x) >> 21], 1u);
            atomicAdd(&smem.hist[topk_float_to_ordered_u32(v.y) >> 21], 1u);
            atomicAdd(&smem.hist[topk_float_to_ordered_u32(v.z) >> 21], 1u);
            atomicAdd(&smem.hist[topk_float_to_ordered_u32(v.w) >> 21], 1u);
        }
        for (int i = tail0 + tid; i < n_hot; i += 1024) {
            atomicAdd(&smem.hist[topk_float_to_ordered_u32(__ldg(row + i)) >> 21], 1u);
        }
        __syncthreads();

        {
            uint32_t chosen = 0u, gt_sum = 0u, c_bin = 0u;
            bool found = false;
            topk_parallel_hist_select_1024<2048>(
                smem.hist, s_warp_cnt, s_rem, tid, wid, lane, chosen, gt_sum, c_bin, found);
            if (found) {
                const uint32_t total_ge = (static_cast<uint32_t>(k_eff) - s_rem) + gt_sum + c_bin;
                s_rem    -= gt_sum;
                s_prefix  = chosen << 21;
                if (total_ge <= 1024u) s_done_ge = 1u;
            }
            __syncthreads();
        }

        // Pass 2: middle 11 bits (shift = 10, 2048 bins) — only if Pass-1 candidate set > 1024
        if (s_done_ge == 0u) {
            smem.hist[tid]        = 0u;
            smem.hist[tid + 1024] = 0u;
            __syncthreads();

            const uint32_t pref1 = s_prefix;
            for (int i = tid; i < n4; i += 1024) {
                const float4 v = __ldg(row4 + i);
                const uint32_t k0 = topk_float_to_ordered_u32(v.x);
                const uint32_t k1 = topk_float_to_ordered_u32(v.y);
                const uint32_t k2 = topk_float_to_ordered_u32(v.z);
                const uint32_t k3 = topk_float_to_ordered_u32(v.w);
                if ((k0 & 0xFFE00000u) == pref1) atomicAdd(&smem.hist[(k0 >> 10) & 0x7FFu], 1u);
                if ((k1 & 0xFFE00000u) == pref1) atomicAdd(&smem.hist[(k1 >> 10) & 0x7FFu], 1u);
                if ((k2 & 0xFFE00000u) == pref1) atomicAdd(&smem.hist[(k2 >> 10) & 0x7FFu], 1u);
                if ((k3 & 0xFFE00000u) == pref1) atomicAdd(&smem.hist[(k3 >> 10) & 0x7FFu], 1u);
            }
            for (int i = tail0 + tid; i < n_hot; i += 1024) {
                const uint32_t k0 = topk_float_to_ordered_u32(__ldg(row + i));
                if ((k0 & 0xFFE00000u) == pref1) atomicAdd(&smem.hist[(k0 >> 10) & 0x7FFu], 1u);
            }
            __syncthreads();

            uint32_t chosen = 0u, gt_sum = 0u, c_bin = 0u;
            bool found = false;
            topk_parallel_hist_select_1024<2048>(
                smem.hist, s_warp_cnt, s_rem, tid, wid, lane, chosen, gt_sum, c_bin, found);
            if (found) {
                const uint32_t total_ge = (static_cast<uint32_t>(k_eff) - s_rem) + gt_sum + c_bin;
                s_rem    -= gt_sum;
                s_prefix  = pref1 | (chosen << 10);
                if (total_ge <= 1024u) s_done_ge = 1u;
            }
            __syncthreads();
        }

        // Pass 3: low 10 bits (shift = 0, 1024 bins) — only under heavy low-mantissa ties (> 1024 candidates)
        if (s_done_ge == 0u) {
            smem.hist[tid] = 0u;
            __syncthreads();

            const uint32_t pref2 = s_prefix;
            for (int i = tid; i < n4; i += 1024) {
                const float4 v = __ldg(row4 + i);
                const uint32_t k0 = topk_float_to_ordered_u32(v.x);
                const uint32_t k1 = topk_float_to_ordered_u32(v.y);
                const uint32_t k2 = topk_float_to_ordered_u32(v.z);
                const uint32_t k3 = topk_float_to_ordered_u32(v.w);
                if ((k0 & 0xFFFFFC00u) == pref2) atomicAdd(&smem.hist[k0 & 0x3FFu], 1u);
                if ((k1 & 0xFFFFFC00u) == pref2) atomicAdd(&smem.hist[k1 & 0x3FFu], 1u);
                if ((k2 & 0xFFFFFC00u) == pref2) atomicAdd(&smem.hist[k2 & 0x3FFu], 1u);
                if ((k3 & 0xFFFFFC00u) == pref2) atomicAdd(&smem.hist[k3 & 0x3FFu], 1u);
            }
            for (int i = tail0 + tid; i < n_hot; i += 1024) {
                const uint32_t k0 = topk_float_to_ordered_u32(__ldg(row + i));
                if ((k0 & 0xFFFFFC00u) == pref2) atomicAdd(&smem.hist[k0 & 0x3FFu], 1u);
            }
            __syncthreads();

            uint32_t chosen = 0u, gt_sum = 0u, c_bin = 0u;
            bool found = false;
            topk_parallel_hist_select_1024<1024>(
                smem.hist, s_warp_cnt, s_rem, tid, wid, lane, chosen, gt_sum, c_bin, found);
            if (found) {
                const uint32_t total_ge = (static_cast<uint32_t>(k_eff) - s_rem) + gt_sum + c_bin;
                s_rem    -= gt_sum;
                s_prefix  = pref2 | chosen;
                if (total_ge <= 1024u) s_done_ge = 1u;
            }
            __syncthreads();
        }

        const uint32_t thresh    = s_prefix;
        const uint32_t n_eq_take = s_rem;
        const bool     fast_ge   = (s_done_ge != 0u);

        smem.top.keys[tid] = 0u;
        smem.top.vals[tid] = -INFINITY;
        smem.top.ids[tid]  = 0x7FFFFFFF;
        __syncthreads();

        if (fast_ge) {
            // Fast zero-barrier float4 L2-hot collection (<= 1024 candidates -> exact after bitonic sort!)
            auto push_item = [&](uint32_t k, float v, int id) {
                if (k >= thresh) {
                    const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < 1024u) {
                        smem.top.keys[pos] = k;
                        smem.top.vals[pos] = v;
                        smem.top.ids[pos]  = id;
                    }
                }
            };
            for (int i = tid; i < n4; i += 1024) {
                const float4 v = __ldg(row4 + i);
                const int b = i << 2;
                push_item(topk_float_to_ordered_u32(v.x), v.x, b + 0);
                push_item(topk_float_to_ordered_u32(v.y), v.y, b + 1);
                push_item(topk_float_to_ordered_u32(v.z), v.z, b + 2);
                push_item(topk_float_to_ordered_u32(v.w), v.w, b + 3);
            }
            for (int i = tail0 + tid; i < n_hot; i += 1024) {
                const float v = __ldg(row + i);
                push_item(topk_float_to_ordered_u32(v), v, i);
            }
            __syncthreads();
        } else {
            // Exact massive-tie collection (> 1024 elements tied at exact 32-bit K-th float):
            // strictly ascending id scan guarantees smaller id wins ALL ties!
            const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
            uint32_t eq_seen     = 0u;
            uint32_t out_written = 0u;
            for (int base = 0; base < n_hot; base += 1024) {
                const int id = base + tid;
                const bool valid = (id < n_hot);
                const float v = valid ? __ldg(row + id) : 0.0f;
                const uint32_t key = valid ? topk_float_to_ordered_u32(v) : 0u;
                const bool is_gt = valid && (key > thresh);
                const bool is_eq = valid && (key == thresh);

                bool take = is_gt;
                if (eq_seen < n_eq_take) {
                    const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
                    if (__syncthreads_or(eq_ballot != 0u)) {
                        if (lane == 0) s_warp_eq[wid] = __popc(eq_ballot);
                        __syncthreads();
                        if (wid == 0) {
                            uint32_t wt = s_warp_eq[lane];
                            #pragma unroll
                            for (int off = 1; off < 32; off <<= 1) {
                                const uint32_t vv = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                                if (lane >= off) wt += vv;
                            }
                            s_warp_eq[lane] = wt;
                        }
                        __syncthreads();
                        const uint32_t eq_w_off    = (wid > 0) ? s_warp_eq[wid - 1] : 0u;
                        const uint32_t eq_tile_tot = s_warp_eq[31];
                        const uint32_t eq_rank     = eq_seen + eq_w_off + __popc(eq_ballot & lane_mask);
                        if (is_eq && eq_rank < n_eq_take) take = true;
                        eq_seen += eq_tile_tot;
                        __syncthreads();
                    }
                }

                const uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFu, take);
                if (__syncthreads_or(tk_ballot != 0u)) {
                    if (lane == 0) s_warp_cnt[wid] = __popc(tk_ballot);
                    __syncthreads();
                    if (wid == 0) {
                        uint32_t wt = s_warp_cnt[lane];
                        #pragma unroll
                        for (int off = 1; off < 32; off <<= 1) {
                            const uint32_t vv = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                            if (lane >= off) wt += vv;
                        }
                        s_warp_cnt[lane] = wt;
                    }
                    __syncthreads();
                    const uint32_t tk_w_off    = (wid > 0) ? s_warp_cnt[wid - 1] : 0u;
                    const uint32_t tk_tile_tot = s_warp_cnt[31];
                    if (take) {
                        const uint32_t pos = out_written + tk_w_off + __popc(tk_ballot & lane_mask);
                        if (pos < 1024u) {
                            smem.top.keys[pos] = key;
                            smem.top.vals[pos] = v;
                            smem.top.ids[pos]  = id;
                        }
                    }
                    out_written += tk_tile_tot;
                    __syncthreads();
                    if (out_written >= static_cast<uint32_t>(k_eff)) break;
                }
            }
        }
    }

    // 1024-element in-smem bitonic sort: descending by ordered key, tie-broken ascending by id!
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t ka = smem.top.keys[tid];
                const uint32_t kb = smem.top.keys[ixj];
                const int32_t  ia = smem.top.ids[tid];
                const int32_t  ib = smem.top.ids[ixj];
                const bool asc_dir    = ((tid & k) != 0);
                const bool a_before_b = (ka != kb) ? (ka > kb) : (ia < ib);
                if (asc_dir ? a_before_b : (!a_before_b)) {
                    const float va = smem.top.vals[tid];
                    const float vb = smem.top.vals[ixj];
                    smem.top.keys[tid] = kb; smem.top.keys[ixj] = ka;
                    smem.top.vals[tid] = vb; smem.top.vals[ixj] = va;
                    smem.top.ids[tid]  = ib; smem.top.ids[ixj]  = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid < K_out) {
        const size_t out_off = static_cast<size_t>(m) * static_cast<size_t>(K_out) + static_cast<size_t>(tid);
        if (tid < k_eff) {
            d_out_vals[out_off] = smem.top.vals[tid];
            d_out_ids[out_off]  = smem.top.ids[tid];
        } else {
            d_out_vals[out_off] = -INFINITY;
            d_out_ids[out_off]  = -1;
        }
    }
}

} // namespace

void muse_hot_logits_topk_gather_gpu(const float* d_logits,
                                     int M,
                                     int n_hot,
                                     int K,
                                     const int32_t* d_extra_ids,
                                     int n_extra,
                                     float* d_out_vals,
                                     int32_t* d_out_ids,
                                     float* d_out_extra_vals,
                                     cudaStream_t stream) {
    if (!d_logits || !d_out_vals || !d_out_ids || M <= 0 || n_hot <= 0 || K <= 0) return;
    const int k_clamped = std::min(K, 256);
    kernel_muse_hot_logits_topk_gather<<<M, 1024, 0, stream>>>(
        d_logits, M, n_hot, k_clamped, d_extra_ids, n_extra, d_out_vals, d_out_ids, d_out_extra_vals);
}

// ============================================================================
// Wave-13 SONIC_VQ4_300 (3.036 bpw, 256x4 int8 1-KB codebook, 15.5-17.5 dB!)
// Planar 128B-aligned layout (exact match to sonic_vq4_300_layout contract):
//   [0              .. 1024          ): uint8_t codebook[256][4] (in [0, 127], uint32_t[256])
//   [1024           .. off_signs     ): uint8_t codes[N, K/4]    (16B/64w = uint4)
//   [off_signs      .. off_qscales   ): uint8_t signs[N, K/8]    (8B/64w  = uint2, cb==0 => sign==0)
//   [off_qscales    .. off_row_scales): uint8_t qscales[N, K/256]
//   [off_row_scales .. total_bytes   ): float   row_scales[N]
// ============================================================================
namespace {

struct Vq4300Ptrs {
    const uint32_t* cb;
    const uint8_t*  codes;
    const uint8_t*  signs;
    const uint8_t*  qsc;
    const float*    rsc;
};

inline Vq4300Ptrs unpack_vq4_300_ptrs(const void* W_vq4, int N, int K) {
    size_t off_c = 0, off_s = 0, off_q = 0, off_r = 0, tot = 0;
    sonic_vq4_300_layout(N, K, off_c, off_s, off_q, off_r, tot);
    const auto* base = static_cast<const uint8_t*>(W_vq4);
    Vq4300Ptrs p{};
    p.cb    = reinterpret_cast<const uint32_t*>(base);
    p.codes = base + off_c;
    p.signs = base + off_s;
    p.qsc   = base + off_q;
    p.rsc   = reinterpret_cast<const float*>(base + off_r);
    return p;
}

// Carry-free 2-op bytewise signed int8x4 negation using the cb==0 => sign==0 invariant:
// For mag in [1..127] and sign==1: (mag ^ 0xFF) + 1 = 256 - mag in [129..255] (zero carry into next byte!).
// For sign==0: (mag ^ 0x00) + 0 = mag (exact).
__device__ __forceinline__ uint32_t ptx_vq4_apply_signs(uint32_t mag4, uint32_t s4) {
    const uint32_t s1   = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask = s1 * 0xFFu;
    return (mag4 ^ mask) + s1;
}

__device__ __forceinline__ int dot_vq4_32_dp4a(
    uint2 c8,
    uint32_t sw,
    const int* __restrict__ xw,
    const uint32_t* __restrict__ s_cb) {
    int acc = 0;
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[ c8.x        & 0xFFu],  sw        & 0xFu), xw[0], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[(c8.x >>  8) & 0xFFu], (sw >>  4) & 0xFu), xw[1], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[(c8.x >> 16) & 0xFFu], (sw >>  8) & 0xFu), xw[2], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[ c8.x >> 24         ], (sw >> 12) & 0xFu), xw[3], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[ c8.y        & 0xFFu], (sw >> 16) & 0xFu), xw[4], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[(c8.y >>  8) & 0xFFu], (sw >> 20) & 0xFu), xw[5], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[(c8.y >> 16) & 0xFFu], (sw >> 24) & 0xFu), xw[6], acc);
    acc = ptx_dp4a_s32(ptx_vq4_apply_signs(s_cb[ c8.y >> 24         ],  sw >> 28        ), xw[7], acc);
    return acc;
}

// M=1 Warp-Cooperative DP4A GEMV (4 warps/CTA, 2 rows/warp = 8 rows/CTA, 1 KB SMEM codebook)
template <bool USE_SMEM>
__global__ void __launch_bounds__(128) kernel_matmul_sonic_vq4_300_m1(
    const uint32_t* __restrict__ W_cb,
    const uint2* __restrict__ W_codes_u2,
    const uint32_t* __restrict__ W_signs_u32,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int N,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint32_t s_cb[256];

    s_cb[threadIdx.x]       = ld_global_nc_u32(W_cb + threadIdx.x);
    s_cb[threadIdx.x + 128] = ld_global_nc_u32(W_cb + threadIdx.x + 128);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32       = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32     = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 128) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 8 + wid * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_r1 = (row1 < N);

    const int n_sb = K >> 8;
    const uint2*    r0_c = W_codes_u2  + static_cast<size_t>(row0) * static_cast<size_t>(n_q8);
    const uint32_t* r0_s = W_signs_u32 + static_cast<size_t>(row0) * static_cast<size_t>(n_q8);
    const uint8_t*  r0_q = W_qsc       + static_cast<size_t>(row0) * static_cast<size_t>(n_sb);
    const uint2*    r1_c = has_r1 ? (W_codes_u2  + static_cast<size_t>(row1) * static_cast<size_t>(n_q8)) : r0_c;
    const uint32_t* r1_s = has_r1 ? (W_signs_u32 + static_cast<size_t>(row1) * static_cast<size_t>(n_q8)) : r0_s;
    const uint8_t*  r1_q = has_r1 ? (W_qsc       + static_cast<size_t>(row1) * static_cast<size_t>(n_sb)) : r0_q;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = lane; b < n_q8; b += 32) {
        const BlockQ8_1& bx = x_base[b];
        const int* xw       = reinterpret_cast<const int*>(bx.qs);
        const float xd      = bx.d;
        const int sb        = b >> 3;

        const uint2    c0 = ld_global_cs_u2(r0_c + b);
        const uint32_t s0 = ld_global_cs_u32(r0_s + b);
        const float    q0 = static_cast<float>(__ldg(r0_q + sb));
        const int      d0 = dot_vq4_32_dp4a(c0, s0, xw, s_cb);
        acc0 = fmaf(q0 * xd, __int2float_rn(d0), acc0);

        if (has_r1) {
            const uint2    c1 = ld_global_cs_u2(r1_c + b);
            const uint32_t s1 = ld_global_cs_u32(r1_s + b);
            const float    q1 = static_cast<float>(__ldg(r1_q + sb));
            const int      d1 = dot_vq4_32_dp4a(c1, s1, xw, s_cb);
            acc1 = fmaf(q1 * xd, __int2float_rn(d1), acc1);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) Y[row0] = acc0 * __ldg(W_rsc + row0);
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) Y[row1] = acc1 * __ldg(W_rsc + row1);
    }
}

// M=2..256 Ultra-Compact 8-Warp (128-Row) Double-Buffered Zero-I2F INT8 Tensor Core GEMM for SONIC_VQ4_300:
// - 1.0 KB SMEM codebook + double-buffered XTileSoA2[2] (1 barrier/sb)
// - Coalesced uint4 (16B/64w codes) + uint2 (8B/64w signs) per lane -> exact 128B/64B warp transactions
// - Zero-I2F In-Place Sequential-MMA (0x4B400000) at occ=4 (<=64 regs @ BN=1,2) / occ=3 (<=80 regs @ BN=3), 0 spills!
template <int BN_TILES, bool USE_SPLIT_K>
__global__ void __launch_bounds__(256, (BN_TILES == 3) ? 3 : 4) kernel_matmul_vq4_300_8w_tc(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes_u4,
    const uint2* __restrict__ W_signs_u2,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K) {
    static_assert(BN_TILES == 1 || BN_TILES == 2 || BN_TILES == 3, "BN_TILES must be 1, 2, or 3");

    __shared__ uint32_t s_cb[256];
    __shared__ XTileSoA2<BN_TILES> s_x[2];

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = K >> 8;

    int sb0 = 0;
    int sb1 = n_sb;
    int tile_y = static_cast<int>(blockIdx.x);
    if constexpr (USE_SPLIT_K) {
        const int sk   = static_cast<int>(gridDim.x);
        const int part = static_cast<int>(blockIdx.x);
        sb0    = (part * n_sb) / sk;
        sb1    = ((part + 1) * n_sb) / sk;
        tile_y = static_cast<int>(blockIdx.y);
        if (sb0 >= sb1) return;
    }

    s_cb[threadIdx.x] = ld_global_nc_u32(W_cb + threadIdx.x);
    load_x_soa2_256<BN_TILES>(X_q8, s_x[0], sb0, M_cur, n_q8);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const uint32_t c_sh = static_cast<uint32_t>(t) << 3;
    const uint32_t s_sh = static_cast<uint32_t>(t) << 2;

    const int row_base = tile_y * 128 + wid * 16;
    const int r_lo     = row_base + g;
    const int r_hi     = row_base + g + 8;
    const bool vlo     = (r_lo < N);
    const bool vhi     = (r_hi < N);

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = sb0; sb < sb1; ++sb) {
        // Weight-first software overlap + streaming ld.global.cs so large VQ4 matrices never flush L2!
        const int g_ld = sb * 4 + t;
        uint4 c_lo_in = make_uint4(0u, 0u, 0u, 0u);
        uint4 c_hi_in = make_uint4(0u, 0u, 0u, 0u);
        uint2 s_lo_in = make_uint2(0u, 0u);
        uint2 s_hi_in = make_uint2(0u, 0u);
        if (row_base < N) {
            if (vlo) {
                const size_t off = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                c_lo_in = ld_global_cs_u4(W_codes_u4 + off);
                s_lo_in = ld_global_cs_u2(W_signs_u2 + off);
            }
            if (vhi) {
                const size_t off = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                c_hi_in = ld_global_cs_u4(W_codes_u4 + off);
                s_hi_in = ld_global_cs_u2(W_signs_u2 + off);
            }
        }

        if (sb + 1 < sb1) {
            load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if (row_base < N) {
            const float sc_lo = vlo ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const float sc_hi = vhi ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const XTileSoA2<BN_TILES>& sx = s_x[cur];

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src = g * 4 + s;
                {
                    const uint32_t clo0 = __shfl_sync(0xFFFFFFFFu, c_lo_in.x, src);
                    const uint32_t clo1 = __shfl_sync(0xFFFFFFFFu, c_lo_in.y, src);
                    const uint32_t chi0 = __shfl_sync(0xFFFFFFFFu, c_hi_in.x, src);
                    const uint32_t chi1 = __shfl_sync(0xFFFFFFFFu, c_hi_in.y, src);
                    const uint32_t slo  = __shfl_sync(0xFFFFFFFFu, s_lo_in.x, src);
                    const uint32_t shi  = __shfl_sync(0xFFFFFFFFu, s_hi_in.x, src);
                    const uint32_t a0 = ptx_vq4_apply_signs(s_cb[(clo0 >> c_sh) & 0xFFu], (slo >> s_sh) & 0xFu);
                    const uint32_t a1 = ptx_vq4_apply_signs(s_cb[(chi0 >> c_sh) & 0xFFu], (shi >> s_sh) & 0xFu);
                    const uint32_t a2 = ptx_vq4_apply_signs(s_cb[(clo1 >> c_sh) & 0xFFu], (slo >> (s_sh + 16u)) & 0xFu);
                    const uint32_t a3 = ptx_vq4_apply_signs(s_cb[(chi1 >> c_sh) & 0xFFu], (shi >> (s_sh + 16u)) & 0xFu);
                    warp_mma_step_soa2_scaled<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                }
                {
                    const uint32_t clo2 = __shfl_sync(0xFFFFFFFFu, c_lo_in.z, src);
                    const uint32_t clo3 = __shfl_sync(0xFFFFFFFFu, c_lo_in.w, src);
                    const uint32_t chi2 = __shfl_sync(0xFFFFFFFFu, c_hi_in.z, src);
                    const uint32_t chi3 = __shfl_sync(0xFFFFFFFFu, c_hi_in.w, src);
                    const uint32_t slo  = __shfl_sync(0xFFFFFFFFu, s_lo_in.y, src);
                    const uint32_t shi  = __shfl_sync(0xFFFFFFFFu, s_hi_in.y, src);
                    const uint32_t a0 = ptx_vq4_apply_signs(s_cb[(clo2 >> c_sh) & 0xFFu], (slo >> s_sh) & 0xFu);
                    const uint32_t a1 = ptx_vq4_apply_signs(s_cb[(chi2 >> c_sh) & 0xFFu], (shi >> s_sh) & 0xFu);
                    const uint32_t a2 = ptx_vq4_apply_signs(s_cb[(clo3 >> c_sh) & 0xFFu], (slo >> (s_sh + 16u)) & 0xFu);
                    const uint32_t a3 = ptx_vq4_apply_signs(s_cb[(chi3 >> c_sh) & 0xFFu], (shi >> (s_sh + 16u)) & 0xFu);
                    warp_mma_step_soa2_scaled<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                }
            }
        }
        if (sb + 1 < sb1) {
            __syncthreads();
        }
        cur ^= 1;
    }

    if (row_base >= N) return;
    const float rsc_lo = vlo ? __ldg(W_rsc + r_lo) : 0.0f;
    const float rsc_hi = vhi ? __ldg(W_rsc + r_hi) : 0.0f;

    float* y_base = USE_SPLIT_K
        ? (Y + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(M_cur) * static_cast<size_t>(N))
        : Y;
    auto emit_out = [&](int tok, int r, float v) {
        y_base[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(r)] = v;
    };

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (vlo) {
            if (tok0 < M_cur) emit_out(tok0, r_lo, acc[j][0] * rsc_lo);
            if (tok1 < M_cur) emit_out(tok1, r_lo, acc[j][1] * rsc_lo);
        }
        if (vhi) {
            if (tok0 < M_cur) emit_out(tok0, r_hi, acc[j][2] * rsc_hi);
            if (tok1 < M_cur) emit_out(tok1, r_hi, acc[j][3] * rsc_hi);
        }
    }
}

// Wave-13.6 SONIC_VQ4_300 Zero-Bank-Conflict XOR-Swizzled Cooperative-Burst INT8 TC Kernels:
// Solves dual-plane (W_codes + W_signs) DRAM row-buffer thrashing by loading 128B-256B contiguous
// codes + 64B-128B contiguous signs per row into XOR-swizzled SMEM (0 bank conflicts, 0 __shfl_sync,
// sk=1 ZERO global Split-K, ZERO det_buf, ZERO reduce_splitk_det_f32, 100% deterministic, 0 spills!).
template <int BN_TILES>
__device__ __forceinline__ void load_x_soa2_256_multi(
    const BlockQ8_1* __restrict__ X_q8,
    XTileSoA2<BN_TILES>* sx,
    int n_sbs,
    int sb_base,
    int M_cur,
    int n_q8) {
    const int total = n_sbs * BN_TILES * 128;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += 256) {
        const int sbi = idx / (BN_TILES * 128);
        const int loc = idx - sbi * (BN_TILES * 128);
        const int b   = loc >> 1;
        const int sub = loc & 1;
        const int tok = b >> 3;
        const int ks  = b & 7;
        const int j   = tok >> 3;
        const int gg  = tok & 7;
        const int sb  = sb_base + sbi;
        uint4* dst = reinterpret_cast<uint4*>(&sx[sbi].q[ks][j][gg * 4]) + sub;
        if (tok < M_cur && sb * 8 + ks < n_q8) {
            const BlockQ8_1& src = X_q8[static_cast<size_t>(tok) * static_cast<size_t>(n_q8) +
                                        static_cast<size_t>(sb * 8 + ks)];
            if (sub == 0) {
                const int d_idx = (BN_TILES == 2) ? (((gg & 6) << 1) | (j << 1) | (gg & 1)) : tok;
                sx[sbi].d[ks][d_idx] = __ldg(&src.d);
            }
            const uint2* sq2 = reinterpret_cast<const uint2*>(src.qs);
            const uint2 lo = __ldg(sq2 + sub);
            const uint2 hi = __ldg(sq2 + 2 + sub);
            *dst = make_uint4(lo.x, hi.x, lo.y, hi.y);
        } else {
            if (sub == 0) {
                const int d_idx = (BN_TILES == 2) ? (((gg & 6) << 1) | (j << 1) | (gg & 1)) : tok;
                sx[sbi].d[ks][d_idx] = 0.0f;
            }
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// 32 rows/CTA (2 row-tiles x 4 intra-CTA K-splits), K_STEP=4 sbs (256B codes + 128B signs bursts!):
// Measured on RTX 4060 FD_VQ4_300 (6656x19968): 0.249 ms (202.1 GB/s, +58%) @ M=8, 0.303 ms (166.1 GB/s, +39%) @ M=16!
template <int BN_TILES>
__global__ void __launch_bounds__(256, (BN_TILES == 1) ? 4 : 3) kernel_matmul_vq4_300_8w_sw256_32r(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes_u4,
    const uint2* __restrict__ W_signs_u2,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K) {
    static_assert(BN_TILES == 1 || BN_TILES == 2, "BN_TILES must be 1 or 2");
    __shared__ uint32_t s_cb[256];      // 1 KB
    __shared__ uint32_t s_wc[32][64];   // 8 KB (XOR-swizzled by rl & 7 -> 0 bank conflicts!)
    __shared__ uint32_t s_ws[32][32];   // 4 KB (XOR-swizzled by rl & 7 -> 0 bank conflicts!)
    __shared__ union {
        XTileSoA2<BN_TILES> x[4];
        float red[2][4][BN_TILES * 8][16];
    } smem;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = K >> 8;
    const int tid     = static_cast<int>(threadIdx.x);
    s_cb[tid]         = ld_global_nc_u32(W_cb + tid);

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int rt   = wid >> 2;
    const int ksp  = wid & 3;
    const uint32_t c_sh = static_cast<uint32_t>(t) << 3;
    const uint32_t s_sh = static_cast<uint32_t>(t) << 2;

    const int cta_r0 = static_cast<int>(blockIdx.x) * 32;
    const int r_loc0 = rt * 16 + g;
    const int r_loc1 = rt * 16 + g + 8;
    const int r_lo   = cta_r0 + r_loc0;
    const int r_hi   = cta_r0 + r_loc1;
    const bool vlo   = (r_lo < N);
    const bool vhi   = (r_hi < N);

    const int ld_r0  = tid >> 4;
    const int ld_g16 = tid & 15;
    const int sw16   = ld_g16 ^ (ld_r0 & 7);

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int g_col   = sb_base * 4 + ld_g16;
        const bool col_ok = (g_col < n_grp64);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rl = p * 16 + ld_r0;
            const int rg = cta_r0 + rl;
            if (rg < N && col_ok) {
                const size_t off = static_cast<size_t>(rg) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_col);
                reinterpret_cast<uint4*>(s_wc[rl])[sw16] = ld_global_cs_u4(W_codes_u4 + off);
                reinterpret_cast<uint2*>(s_ws[rl])[sw16] = ld_global_cs_u2(W_signs_u2 + off);
            } else {
                reinterpret_cast<uint4*>(s_wc[rl])[sw16] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint2*>(s_ws[rl])[sw16] = make_uint2(0u, 0u);
            }
        }
        load_x_soa2_256_multi<BN_TILES>(X_q8, smem.x, 4, sb_base, M_cur, n_q8);
        __syncthreads();

        const int sb = sb_base + ksp;
        if (sb < n_sb && cta_r0 + rt * 16 < N) {
            const float scl = vlo ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const float sch = vhi ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            float grp[BN_TILES][4];
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                grp[j][0] = 0.0f; grp[j][1] = 0.0f; grp[j][2] = 0.0f; grp[j][3] = 0.0f;
            }
            const XTileSoA2<BN_TILES>& sx = smem.x[ksp];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int blk16 = (ksp * 4 + s) ^ g;
                const uint4 cl = reinterpret_cast<const uint4*>(s_wc[r_loc0])[blk16];
                const uint4 ch = reinterpret_cast<const uint4*>(s_wc[r_loc1])[blk16];
                const uint2 sl = reinterpret_cast<const uint2*>(s_ws[r_loc0])[blk16];
                const uint2 sh = reinterpret_cast<const uint2*>(s_ws[r_loc1])[blk16];
                warp_mma_step_soa2_i2f<BN_TILES>(
                    ptx_vq4_apply_signs(s_cb[(cl.x >> c_sh) & 0xFFu], (sl.x >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.x >> c_sh) & 0xFFu], (sh.x >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(cl.y >> c_sh) & 0xFFu], (sl.x >> (s_sh + 16u)) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.y >> c_sh) & 0xFFu], (sh.x >> (s_sh + 16u)) & 0xFu),
                    sx, s * 2 + 0, lane, t, grp);
                warp_mma_step_soa2_i2f<BN_TILES>(
                    ptx_vq4_apply_signs(s_cb[(cl.z >> c_sh) & 0xFFu], (sl.y >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.z >> c_sh) & 0xFFu], (sh.y >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(cl.w >> c_sh) & 0xFFu], (sl.y >> (s_sh + 16u)) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.w >> c_sh) & 0xFFu], (sh.y >> (s_sh + 16u)) & 0xFu),
                    sx, s * 2 + 1, lane, t, grp);
            }
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                acc[j][0] = fmaf(scl, grp[j][0], acc[j][0]);
                acc[j][1] = fmaf(scl, grp[j][1], acc[j][1]);
                acc[j][2] = fmaf(sch, grp[j][2], acc[j][2]);
                acc[j][3] = fmaf(sch, grp[j][3], acc[j][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.red[rt][ksp][tok0    ][g    ] = acc[j][0];
        smem.red[rt][ksp][tok0 + 1][g    ] = acc[j][1];
        smem.red[rt][ksp][tok0    ][g + 8] = acc[j][2];
        smem.red[rt][ksp][tok0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();

    if (ksp == 0 && cta_r0 + rt * 16 < N) {
        const float rl = vlo ? __ldg(W_rsc + r_lo) : 0.0f;
        const float rh = vhi ? __ldg(W_rsc + r_hi) : 0.0f;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = j * 8 + t * 2;
            const int tok1 = tok0 + 1;
            auto sum4 = [&](int tok, int r16) -> float {
                return (smem.red[rt][0][tok][r16] + smem.red[rt][1][tok][r16]) +
                       (smem.red[rt][2][tok][r16] + smem.red[rt][3][tok][r16]);
            };
            if (vlo) {
                if (tok0 < M_cur) Y[static_cast<size_t>(tok0) * static_cast<size_t>(N) + r_lo] = sum4(tok0, g) * rl;
                if (tok1 < M_cur) Y[static_cast<size_t>(tok1) * static_cast<size_t>(N) + r_lo] = sum4(tok1, g) * rl;
            }
            if (vhi) {
                if (tok0 < M_cur) Y[static_cast<size_t>(tok0) * static_cast<size_t>(N) + r_hi] = sum4(tok0, g + 8) * rh;
                if (tok1 < M_cur) Y[static_cast<size_t>(tok1) * static_cast<size_t>(N) + r_hi] = sum4(tok1, g + 8) * rh;
            }
        }
    }
}

// 64 rows/CTA (4 row-tiles x 2 intra-CTA K-splits), K_STEP=2 sbs (128B codes + 64B signs bursts!):
// Fits occ=4 (60/63 regs, 0 spills!) at BOTH M<=8 and M=9..16 -> eliminates Split-K + reduce on O_VQ4 (46L) & Q/G_VQ4 (8L)!
template <int BN_TILES>
__global__ void __launch_bounds__(256, 4) kernel_matmul_vq4_300_8w_sw128_64r(
    const uint32_t* __restrict__ W_cb,
    const uint4* __restrict__ W_codes_u4,
    const uint2* __restrict__ W_signs_u2,
    const uint8_t* __restrict__ W_qsc,
    const float* __restrict__ W_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y,
    int M_cur,
    int N,
    int K) {
    static_assert(BN_TILES == 1 || BN_TILES == 2, "BN_TILES must be 1 or 2");
    __shared__ uint32_t s_cb[256];      // 1 KB
    __shared__ uint32_t s_wc[64][32];   // 8 KB (XOR-swizzled by rl & 7 -> 0 bank conflicts!)
    __shared__ uint32_t s_ws[64][16];   // 4 KB (XOR-swizzled by rl & 7 -> 0 bank conflicts!)
    __shared__ union {
        XTileSoA2<BN_TILES> x[2];
        float red[4][2][BN_TILES * 8][16];
    } smem;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = K >> 8;
    const int tid     = static_cast<int>(threadIdx.x);
    s_cb[tid]         = ld_global_nc_u32(W_cb + tid);

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int rt   = wid >> 1;
    const int ksp  = wid & 1;
    const uint32_t c_sh = static_cast<uint32_t>(t) << 3;
    const uint32_t s_sh = static_cast<uint32_t>(t) << 2;

    const int cta_r0 = static_cast<int>(blockIdx.x) * 64;
    const int r_loc0 = rt * 16 + g;
    const int r_loc1 = rt * 16 + g + 8;
    const int r_lo   = cta_r0 + r_loc0;
    const int r_hi   = cta_r0 + r_loc1;
    const bool vlo   = (r_lo < N);
    const bool vhi   = (r_hi < N);

    const int ld_r0 = tid >> 3;
    const int ld_g8 = tid & 7;
    const int sw8   = ld_g8 ^ (ld_r0 & 7);

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb_base = 0; sb_base < n_sb; sb_base += 2) {
        const int g_col   = sb_base * 4 + ld_g8;
        const bool col_ok = (g_col < n_grp64);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rl = p * 32 + ld_r0;
            const int rg = cta_r0 + rl;
            if (rg < N && col_ok) {
                const size_t off = static_cast<size_t>(rg) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_col);
                reinterpret_cast<uint4*>(s_wc[rl])[sw8] = ld_global_cs_u4(W_codes_u4 + off);
                reinterpret_cast<uint2*>(s_ws[rl])[sw8] = ld_global_cs_u2(W_signs_u2 + off);
            } else {
                reinterpret_cast<uint4*>(s_wc[rl])[sw8] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint2*>(s_ws[rl])[sw8] = make_uint2(0u, 0u);
            }
        }
        load_x_soa2_256_multi<BN_TILES>(X_q8, smem.x, 2, sb_base, M_cur, n_q8);
        __syncthreads();

        const int sb = sb_base + ksp;
        if (sb < n_sb && cta_r0 + rt * 16 < N) {
            const float scl = vlo ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const float sch = vhi ? static_cast<float>(__ldg(W_qsc + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const XTileSoA2<BN_TILES>& sx = smem.x[ksp];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int blk8 = (ksp * 4 + s) ^ g;
                const uint4 cl = reinterpret_cast<const uint4*>(s_wc[r_loc0])[blk8];
                const uint4 ch = reinterpret_cast<const uint4*>(s_wc[r_loc1])[blk8];
                const uint2 sl = reinterpret_cast<const uint2*>(s_ws[r_loc0])[blk8];
                const uint2 sh = reinterpret_cast<const uint2*>(s_ws[r_loc1])[blk8];
                warp_mma_step_soa2_scaled<BN_TILES>(
                    ptx_vq4_apply_signs(s_cb[(cl.x >> c_sh) & 0xFFu], (sl.x >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.x >> c_sh) & 0xFFu], (sh.x >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(cl.y >> c_sh) & 0xFFu], (sl.x >> (s_sh + 16u)) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.y >> c_sh) & 0xFFu], (sh.x >> (s_sh + 16u)) & 0xFu),
                    scl, sch, sx, s * 2 + 0, lane, t, acc);
                warp_mma_step_soa2_scaled<BN_TILES>(
                    ptx_vq4_apply_signs(s_cb[(cl.z >> c_sh) & 0xFFu], (sl.y >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.z >> c_sh) & 0xFFu], (sh.y >> s_sh) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(cl.w >> c_sh) & 0xFFu], (sl.y >> (s_sh + 16u)) & 0xFu),
                    ptx_vq4_apply_signs(s_cb[(ch.w >> c_sh) & 0xFFu], (sh.y >> (s_sh + 16u)) & 0xFu),
                    scl, sch, sx, s * 2 + 1, lane, t, acc);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.red[rt][ksp][tok0    ][g    ] = acc[j][0];
        smem.red[rt][ksp][tok0 + 1][g    ] = acc[j][1];
        smem.red[rt][ksp][tok0    ][g + 8] = acc[j][2];
        smem.red[rt][ksp][tok0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();

    if (ksp == 0 && cta_r0 + rt * 16 < N) {
        const float rl = vlo ? __ldg(W_rsc + r_lo) : 0.0f;
        const float rh = vhi ? __ldg(W_rsc + r_hi) : 0.0f;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = j * 8 + t * 2;
            const int tok1 = tok0 + 1;
            if (vlo) {
                if (tok0 < M_cur) Y[static_cast<size_t>(tok0) * static_cast<size_t>(N) + r_lo] = (smem.red[rt][0][tok0][g] + smem.red[rt][1][tok0][g]) * rl;
                if (tok1 < M_cur) Y[static_cast<size_t>(tok1) * static_cast<size_t>(N) + r_lo] = (smem.red[rt][0][tok1][g] + smem.red[rt][1][tok1][g]) * rl;
            }
            if (vhi) {
                if (tok0 < M_cur) Y[static_cast<size_t>(tok0) * static_cast<size_t>(N) + r_hi] = (smem.red[rt][0][tok0][g + 8] + smem.red[rt][1][tok0][g + 8]) * rh;
                if (tok1 < M_cur) Y[static_cast<size_t>(tok1) * static_cast<size_t>(N) + r_hi] = (smem.red[rt][0][tok1][g + 8] + smem.red[rt][1][tok1][g + 8]) * rh;
            }
        }
    }
}

void ensure_vq4_sw_carveout(cudaStream_t stream) {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire)) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }
    cudaFuncSetAttribute(kernel_matmul_vq4_300_8w_sw256_32r<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(kernel_matmul_vq4_300_8w_sw256_32r<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(kernel_matmul_vq4_300_8w_sw128_64r<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(kernel_matmul_vq4_300_8w_sw128_64r<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    configured.store(true, std::memory_order_release);
}

// Fused Dual-Matrix SONIC_VQ4_300 M=1 (8 warps: 4w W_a + 4w W_b sharing X_q8 in SMEM, 2 KB codebooks)
template <bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_matmul_vq4_300_dual_m1(
    const uint32_t* __restrict__ Wa_cb,
    const uint2* __restrict__ Wa_codes_u2,
    const uint32_t* __restrict__ Wa_signs_u32,
    const uint8_t* __restrict__ Wa_qsc,
    const float* __restrict__ Wa_rsc,
    const uint32_t* __restrict__ Wb_cb,
    const uint2* __restrict__ Wb_codes_u2,
    const uint32_t* __restrict__ Wb_signs_u32,
    const uint8_t* __restrict__ Wb_qsc,
    const float* __restrict__ Wb_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint32_t s_cb[512];

    s_cb[threadIdx.x]       = ld_global_nc_u32(Wa_cb + threadIdx.x);
    s_cb[threadIdx.x + 256] = ld_global_nc_u32(Wb_cb + threadIdx.x);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32       = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32     = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_b = wid >> 2;
    const int wloc = wid & 3;
    const int row0 = static_cast<int>(blockIdx.x) * 8 + wloc * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_r1 = (row1 < N);

    const uint32_t* my_cb = s_cb + (is_b ? 256 : 0);
    const uint2*    my_c  = is_b ? Wb_codes_u2  : Wa_codes_u2;
    const uint32_t* my_s  = is_b ? Wb_signs_u32 : Wa_signs_u32;
    const uint8_t*  my_q  = is_b ? Wb_qsc       : Wa_qsc;
    const float*    my_r  = is_b ? Wb_rsc       : Wa_rsc;
    float*          my_y  = is_b ? Y_b          : Y_a;

    const int n_sb = K >> 8;
    const uint2*    r0_c = my_c + static_cast<size_t>(row0) * static_cast<size_t>(n_q8);
    const uint32_t* r0_s = my_s + static_cast<size_t>(row0) * static_cast<size_t>(n_q8);
    const uint8_t*  r0_q = my_q + static_cast<size_t>(row0) * static_cast<size_t>(n_sb);
    const uint2*    r1_c = has_r1 ? (my_c + static_cast<size_t>(row1) * static_cast<size_t>(n_q8)) : r0_c;
    const uint32_t* r1_s = has_r1 ? (my_s + static_cast<size_t>(row1) * static_cast<size_t>(n_q8)) : r0_s;
    const uint8_t*  r1_q = has_r1 ? (my_q + static_cast<size_t>(row1) * static_cast<size_t>(n_sb)) : r0_q;

    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = lane; b < n_q8; b += 32) {
        const BlockQ8_1& bx = x_base[b];
        const int* xw       = reinterpret_cast<const int*>(bx.qs);
        const float xd      = bx.d;
        const int sb        = b >> 3;

        const uint2    c0 = ld_global_cs_u2(r0_c + b);
        const uint32_t s0 = ld_global_cs_u32(r0_s + b);
        const float    q0 = static_cast<float>(__ldg(r0_q + sb));
        acc0 = fmaf(q0 * xd, __int2float_rn(dot_vq4_32_dp4a(c0, s0, xw, my_cb)), acc0);

        if (has_r1) {
            const uint2    c1 = ld_global_cs_u2(r1_c + b);
            const uint32_t s1 = ld_global_cs_u32(r1_s + b);
            const float    q1 = static_cast<float>(__ldg(r1_q + sb));
            acc1 = fmaf(q1 * xd, __int2float_rn(dot_vq4_32_dp4a(c1, s1, xw, my_cb)), acc1);
        }
    }

    acc0 = warp_sum_f32(acc0);
    if (lane == 0) my_y[row0] = acc0 * __ldg(my_r + row0);
    if (has_r1) {
        acc1 = warp_sum_f32(acc1);
        if (lane == 0) my_y[row1] = acc1 * __ldg(my_r + row1);
    }
}

// Fused Dual-Matrix SONIC_VQ4_300 M=2..256 (8 warps: 4w W_a + 4w W_b = 64 rows each, sharing XTileSoA2[2]!)
// Keeps <= 64 regs (occ=4 @ BN=1,2), 0 spills, 2x X-load amortization!
template <int BN_TILES, bool USE_SPLIT_K>
__global__ void __launch_bounds__(256, (BN_TILES == 3) ? 3 : 4) kernel_matmul_vq4_300_dual_8w_tc(
    const uint32_t* __restrict__ Wa_cb,
    const uint4* __restrict__ Wa_codes_u4,
    const uint2* __restrict__ Wa_signs_u2,
    const uint8_t* __restrict__ Wa_qsc,
    const float* __restrict__ Wa_rsc,
    const uint32_t* __restrict__ Wb_cb,
    const uint4* __restrict__ Wb_codes_u4,
    const uint2* __restrict__ Wb_signs_u2,
    const uint8_t* __restrict__ Wb_qsc,
    const float* __restrict__ Wb_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int M_cur,
    int N,
    int K) {
    static_assert(BN_TILES == 1 || BN_TILES == 2 || BN_TILES == 3, "BN_TILES must be 1, 2, or 3");

    __shared__ uint32_t s_cb[512];
    __shared__ XTileSoA2<BN_TILES> s_x[2];

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = K >> 8;

    int sb0 = 0;
    int sb1 = n_sb;
    int tile_y = static_cast<int>(blockIdx.x);
    if constexpr (USE_SPLIT_K) {
        const int sk   = static_cast<int>(gridDim.x);
        const int part = static_cast<int>(blockIdx.x);
        sb0    = (part * n_sb) / sk;
        sb1    = ((part + 1) * n_sb) / sk;
        tile_y = static_cast<int>(blockIdx.y);
        if (sb0 >= sb1) return;
    }

    s_cb[threadIdx.x]       = ld_global_nc_u32(Wa_cb + threadIdx.x);
    s_cb[threadIdx.x + 256] = ld_global_nc_u32(Wb_cb + threadIdx.x);
    load_x_soa2_256<BN_TILES>(X_q8, s_x[0], sb0, M_cur, n_q8);
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int is_b = wid >> 2;
    const int tile = wid & 3;
    const uint32_t c_sh = static_cast<uint32_t>(t) << 3;
    const uint32_t s_sh = static_cast<uint32_t>(t) << 2;

    const uint32_t* my_cb = s_cb + (is_b ? 256 : 0);
    const uint4*    my_c  = is_b ? Wb_codes_u4 : Wa_codes_u4;
    const uint2*    my_s  = is_b ? Wb_signs_u2 : Wa_signs_u2;

    const int row_base = tile_y * 64 + tile * 16;
    const int r_lo     = row_base + g;
    const int r_hi     = row_base + g + 8;
    const bool vlo     = (r_lo < N);
    const bool vhi     = (r_hi < N);

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = sb0; sb < sb1; ++sb) {
        if (sb + 1 < sb1) {
            load_x_soa2_256<BN_TILES>(X_q8, s_x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if (row_base < N) {
            const int g_ld = sb * 4 + t;
            uint4 c_lo_in = make_uint4(0u, 0u, 0u, 0u);
            uint4 c_hi_in = make_uint4(0u, 0u, 0u, 0u);
            uint2 s_lo_in = make_uint2(0u, 0u);
            uint2 s_hi_in = make_uint2(0u, 0u);
            if (vlo) {
                const size_t off = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                if constexpr (USE_SPLIT_K) {
                    c_lo_in = ld_global_cg_u4(my_c + off);
                    s_lo_in = __ldg(my_s + off);
                } else {
                    c_lo_in = ld_global_cs_u4(my_c + off);
                    s_lo_in = ld_global_cs_u2(my_s + off);
                }
            }
            if (vhi) {
                const size_t off = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                if constexpr (USE_SPLIT_K) {
                    c_hi_in = ld_global_cg_u4(my_c + off);
                    s_hi_in = __ldg(my_s + off);
                } else {
                    c_hi_in = ld_global_cs_u4(my_c + off);
                    s_hi_in = ld_global_cs_u2(my_s + off);
                }
            }

            const uint8_t* my_q = is_b ? Wb_qsc : Wa_qsc;
            const float sc_lo = vlo ? static_cast<float>(__ldg(my_q + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const float sc_hi = vhi ? static_cast<float>(__ldg(my_q + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const XTileSoA2<BN_TILES>& sx = s_x[cur];

            auto run_s = [&](int s) {
                const int src = g * 4 + s;
                {
                    const uint32_t clo0 = __shfl_sync(0xFFFFFFFFu, c_lo_in.x, src);
                    const uint32_t clo1 = __shfl_sync(0xFFFFFFFFu, c_lo_in.y, src);
                    const uint32_t chi0 = __shfl_sync(0xFFFFFFFFu, c_hi_in.x, src);
                    const uint32_t chi1 = __shfl_sync(0xFFFFFFFFu, c_hi_in.y, src);
                    const uint32_t slo  = __shfl_sync(0xFFFFFFFFu, s_lo_in.x, src);
                    const uint32_t shi  = __shfl_sync(0xFFFFFFFFu, s_hi_in.x, src);
                    const uint32_t a0 = ptx_vq4_apply_signs(my_cb[(clo0 >> c_sh) & 0xFFu], (slo >> s_sh) & 0xFu);
                    const uint32_t a1 = ptx_vq4_apply_signs(my_cb[(chi0 >> c_sh) & 0xFFu], (shi >> s_sh) & 0xFu);
                    const uint32_t a2 = ptx_vq4_apply_signs(my_cb[(clo1 >> c_sh) & 0xFFu], (slo >> (s_sh + 16u)) & 0xFu);
                    const uint32_t a3 = ptx_vq4_apply_signs(my_cb[(chi1 >> c_sh) & 0xFFu], (shi >> (s_sh + 16u)) & 0xFu);
                    warp_mma_step_soa2_scaled<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                }
                {
                    const uint32_t clo2 = __shfl_sync(0xFFFFFFFFu, c_lo_in.z, src);
                    const uint32_t clo3 = __shfl_sync(0xFFFFFFFFu, c_lo_in.w, src);
                    const uint32_t chi2 = __shfl_sync(0xFFFFFFFFu, c_hi_in.z, src);
                    const uint32_t chi3 = __shfl_sync(0xFFFFFFFFu, c_hi_in.w, src);
                    const uint32_t slo  = __shfl_sync(0xFFFFFFFFu, s_lo_in.y, src);
                    const uint32_t shi  = __shfl_sync(0xFFFFFFFFu, s_hi_in.y, src);
                    const uint32_t a0 = ptx_vq4_apply_signs(my_cb[(clo2 >> c_sh) & 0xFFu], (slo >> s_sh) & 0xFu);
                    const uint32_t a1 = ptx_vq4_apply_signs(my_cb[(chi2 >> c_sh) & 0xFFu], (shi >> s_sh) & 0xFu);
                    const uint32_t a2 = ptx_vq4_apply_signs(my_cb[(clo3 >> c_sh) & 0xFFu], (slo >> (s_sh + 16u)) & 0xFu);
                    const uint32_t a3 = ptx_vq4_apply_signs(my_cb[(chi3 >> c_sh) & 0xFFu], (shi >> (s_sh + 16u)) & 0xFu);
                    warp_mma_step_soa2_scaled<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                }
            };
            if constexpr (BN_TILES == 1 && !USE_SPLIT_K) {
                #pragma unroll 1
                for (int s = 0; s < 4; ++s) run_s(s);
            } else {
                #pragma unroll
                for (int s = 0; s < 4; ++s) run_s(s);
            }
        }
        if (sb + 1 < sb1) {
            __syncthreads();
        }
        cur ^= 1;
    }

    if (row_base >= N) return;
    const float* my_r = is_b ? Wb_rsc : Wa_rsc;
    float*       my_y = is_b ? Y_b    : Y_a;
    const float rsc_lo = vlo ? __ldg(my_r + r_lo) : 0.0f;
    const float rsc_hi = vhi ? __ldg(my_r + r_hi) : 0.0f;

    float* my_y_base = USE_SPLIT_K
        ? (my_y + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(M_cur) * static_cast<size_t>(N))
        : my_y;
    auto emit_out = [&](int tok, int r, float v) {
        my_y_base[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(r)] = v;
    };

    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (vlo) {
            if (tok0 < M_cur) emit_out(tok0, r_lo, acc[j][0] * rsc_lo);
            if (tok1 < M_cur) emit_out(tok1, r_lo, acc[j][1] * rsc_lo);
        }
        if (vhi) {
            if (tok0 < M_cur) emit_out(tok0, r_hi, acc[j][2] * rsc_hi);
            if (tok1 < M_cur) emit_out(tok1, r_hi, acc[j][3] * rsc_hi);
        }
    }
}

// Fused Gate + Up + SwiGLU (+ optional WHT-64 -> BlockQ8_1 + optional Rank-1 LoRA scalar dot) for SONIC_VQ4_300:
// M=1: 8 warps/CTA = 64 rows/CTA (8 rows/warp, 1 BlockQ8_1 pair per CTA!) -> zero global gate/up roundtrip!
template <bool APPLY_WHT64, bool USE_SMEM>
__global__ void __launch_bounds__(256) kernel_gate_up_swiglu_vq4_300_m1(
    const uint32_t* __restrict__ Wg_cb,
    const uint2* __restrict__ Wg_codes_u2,
    const uint32_t* __restrict__ Wg_signs_u32,
    const uint8_t* __restrict__ Wg_qsc,
    const float* __restrict__ Wg_rsc,
    const uint32_t* __restrict__ Wu_cb,
    const uint2* __restrict__ Wu_codes_u2,
    const uint32_t* __restrict__ Wu_signs_u32,
    const uint8_t* __restrict__ Wu_qsc,
    const float* __restrict__ Wu_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint32_t s_cb[512];
    __shared__ float s_act[64];

    s_cb[threadIdx.x]       = ld_global_nc_u32(Wg_cb + threadIdx.x);
    s_cb[threadIdx.x + 256] = ld_global_nc_u32(Wu_cb + threadIdx.x);

    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const int n_q8 = K >> 5;
    if constexpr (USE_SMEM) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst_u32       = reinterpret_cast<uint32_t*>(s_x);
        const int total_u32     = n_q8 * 10;
        for (int i = threadIdx.x; i < total_u32; i += 256) {
            dst_u32[i] = ld_global_nc_u32(src_u32 + i);
        }
    }
    __syncthreads();

    const int wid      = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int blk_row0 = static_cast<int>(blockIdx.x) * 64;
    const int n_sb     = K >> 8;
    const BlockQ8_1* x_base = USE_SMEM ? s_x : X_q8;

    for (int r_loc = wid; r_loc < 64; r_loc += 8) {
        const int row = blk_row0 + r_loc;
        if (row >= N) {
            if (lane == 0) s_act[r_loc] = 0.0f;
            continue;
        }
        const size_t q8_off = static_cast<size_t>(row) * static_cast<size_t>(n_q8);
        const size_t sb_off = static_cast<size_t>(row) * static_cast<size_t>(n_sb);
        const uint2*    gc = Wg_codes_u2  + q8_off;
        const uint32_t* gs = Wg_signs_u32 + q8_off;
        const uint8_t*  gq = Wg_qsc       + sb_off;
        const uint2*    uc = Wu_codes_u2  + q8_off;
        const uint32_t* us = Wu_signs_u32 + q8_off;
        const uint8_t*  uq = Wu_qsc       + sb_off;

        float ag = 0.0f;
        float au = 0.0f;
        for (int b = lane; b < n_q8; b += 32) {
            const BlockQ8_1& bx = x_base[b];
            const int* xw       = reinterpret_cast<const int*>(bx.qs);
            const float xd      = bx.d;
            const int sb        = b >> 3;

            const uint2    cg = ld_global_cs_u2(gc + b);
            const uint32_t sg = ld_global_cs_u32(gs + b);
            const float    qg = static_cast<float>(__ldg(gq + sb));
            ag = fmaf(qg * xd, __int2float_rn(dot_vq4_32_dp4a(cg, sg, xw, s_cb)), ag);

            const uint2    cu = ld_global_cs_u2(uc + b);
            const uint32_t su = ld_global_cs_u32(us + b);
            const float    qu = static_cast<float>(__ldg(uq + sb));
            au = fmaf(qu * xd, __int2float_rn(dot_vq4_32_dp4a(cu, su, xw, s_cb + 256)), au);
        }
        ag = warp_sum_f32(ag) * __ldg(Wg_rsc + row);
        au = warp_sum_f32(au) * __ldg(Wu_rsc + row);
        if (lane == 0) s_act[r_loc] = silu_dev(ag) * au;
    }
    __syncthreads();

    if (wid == 0) {
        const int r0 = blk_row0 + lane;
        const int r1 = r0 + 32;
        float a = (r0 < N) ? s_act[lane]      : 0.0f;
        float b = (r1 < N) ? s_act[lane + 32] : 0.0f;

        if (lora_a && d_lora_scalar_out) {
            float ld = 0.0f;
            if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
            if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
            ld = warp_sum_f32(ld);
            if (lane == 0) d_lora_scalar_out[blockIdx.x] = ld * lora_scale;
        }
        if (Y_f32) {
            if (r0 < N) Y_f32[r0] = a;
            if (r1 < N) Y_f32[r1] = b;
        }
        if (Y_q8) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            const int n_out_blk = (N + 31) >> 5;
            const int blk0 = static_cast<int>(blockIdx.x) * 2;
            if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[blk0],     lane);
            if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[blk0 + 1], lane);
        }
    }
}

// M=2..256 Fused Gate + Up + SwiGLU Zero-I2F INT8 Tensor Core for SONIC_VQ4_300 (64 rows/CTA, occ=4 @ BN=1,2, 0 spills!)
template <int BN_TILES, bool APPLY_WHT64>
__global__ void __launch_bounds__(256, (BN_TILES == 3) ? 3 : 4) kernel_gate_up_swiglu_vq4_300_tc(
    const uint32_t* __restrict__ Wg_cb,
    const uint4* __restrict__ Wg_codes_u4,
    const uint2* __restrict__ Wg_signs_u2,
    const uint8_t* __restrict__ Wg_qsc,
    const float* __restrict__ Wg_rsc,
    const uint32_t* __restrict__ Wu_cb,
    const uint4* __restrict__ Wu_codes_u4,
    const uint2* __restrict__ Wu_signs_u2,
    const uint8_t* __restrict__ Wu_qsc,
    const float* __restrict__ Wu_rsc,
    const BlockQ8_1* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int M_cur,
    int N,
    int K,
    const float* __restrict__ lora_a,
    float lora_scale,
    float* __restrict__ d_lora_scalar_out) {
    static_assert(BN_TILES == 1 || BN_TILES == 2 || BN_TILES == 3, "BN_TILES must be 1, 2, or 3");

    __shared__ uint32_t s_cb[512];
    __shared__ union {
        XTileSoA2<BN_TILES> x[2];
        float s_gu[2][BN_TILES * 8][64];
    } smem;

    const int n_q8    = K >> 5;
    const int n_grp64 = K >> 6;
    const int n_sb    = K >> 8;

    s_cb[threadIdx.x]       = ld_global_nc_u32(Wg_cb + threadIdx.x);
    s_cb[threadIdx.x + 256] = ld_global_nc_u32(Wu_cb + threadIdx.x);
    load_x_soa2_256<BN_TILES>(X_q8, smem.x[0], 0, M_cur, n_q8);
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int is_up = wid >> 2;
    const int tile  = wid & 3;
    const uint32_t c_sh = static_cast<uint32_t>(t) << 3;
    const uint32_t s_sh = static_cast<uint32_t>(t) << 2;

    const int blk_row_base = static_cast<int>(blockIdx.x) * 64;
    const int row_base     = blk_row_base + tile * 16;
    const int r_lo         = row_base + g;
    const int r_hi         = row_base + g + 8;
    const bool vlo         = (r_lo < N);
    const bool vhi         = (r_hi < N);

    const uint32_t* my_cb = s_cb + (is_up ? 256 : 0);
    const uint4*    my_c  = is_up ? Wu_codes_u4 : Wg_codes_u4;
    const uint2*    my_s  = is_up ? Wu_signs_u2 : Wg_signs_u2;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int cur = 0;
    for (int sb = 0; sb < n_sb; ++sb) {
        if (sb + 1 < n_sb) {
            load_x_soa2_256<BN_TILES>(X_q8, smem.x[cur ^ 1], sb + 1, M_cur, n_q8);
        }

        if (row_base < N) {
            const int g_ld = sb * 4 + t;
            uint4 c_lo_in = make_uint4(0u, 0u, 0u, 0u);
            uint4 c_hi_in = make_uint4(0u, 0u, 0u, 0u);
            uint2 s_lo_in = make_uint2(0u, 0u);
            uint2 s_hi_in = make_uint2(0u, 0u);
            if (vlo) {
                const size_t off = static_cast<size_t>(r_lo) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                c_lo_in = ld_global_cs_u4(my_c + off);
                s_lo_in = ld_global_cs_u2(my_s + off);
            }
            if (vhi) {
                const size_t off = static_cast<size_t>(r_hi) * static_cast<size_t>(n_grp64) + static_cast<size_t>(g_ld);
                c_hi_in = ld_global_cs_u4(my_c + off);
                s_hi_in = ld_global_cs_u2(my_s + off);
            }

            const uint8_t* my_q = is_up ? Wu_qsc : Wg_qsc;
            const float sc_lo = vlo ? static_cast<float>(__ldg(my_q + static_cast<size_t>(r_lo) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const float sc_hi = vhi ? static_cast<float>(__ldg(my_q + static_cast<size_t>(r_hi) * static_cast<size_t>(n_sb) + sb)) : 0.0f;
            const XTileSoA2<BN_TILES>& sx = smem.x[cur];

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src = g * 4 + s;
                {
                    const uint32_t clo0 = __shfl_sync(0xFFFFFFFFu, c_lo_in.x, src);
                    const uint32_t clo1 = __shfl_sync(0xFFFFFFFFu, c_lo_in.y, src);
                    const uint32_t chi0 = __shfl_sync(0xFFFFFFFFu, c_hi_in.x, src);
                    const uint32_t chi1 = __shfl_sync(0xFFFFFFFFu, c_hi_in.y, src);
                    const uint32_t slo  = __shfl_sync(0xFFFFFFFFu, s_lo_in.x, src);
                    const uint32_t shi  = __shfl_sync(0xFFFFFFFFu, s_hi_in.x, src);
                    const uint32_t a0 = ptx_vq4_apply_signs(my_cb[(clo0 >> c_sh) & 0xFFu], (slo >> s_sh) & 0xFu);
                    const uint32_t a1 = ptx_vq4_apply_signs(my_cb[(chi0 >> c_sh) & 0xFFu], (shi >> s_sh) & 0xFu);
                    const uint32_t a2 = ptx_vq4_apply_signs(my_cb[(clo1 >> c_sh) & 0xFFu], (slo >> (s_sh + 16u)) & 0xFu);
                    const uint32_t a3 = ptx_vq4_apply_signs(my_cb[(chi1 >> c_sh) & 0xFFu], (shi >> (s_sh + 16u)) & 0xFu);
                    warp_mma_step_soa2_scaled<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, sx, s * 2 + 0, lane, t, acc);
                }
                {
                    const uint32_t clo2 = __shfl_sync(0xFFFFFFFFu, c_lo_in.z, src);
                    const uint32_t clo3 = __shfl_sync(0xFFFFFFFFu, c_lo_in.w, src);
                    const uint32_t chi2 = __shfl_sync(0xFFFFFFFFu, c_hi_in.z, src);
                    const uint32_t chi3 = __shfl_sync(0xFFFFFFFFu, c_hi_in.w, src);
                    const uint32_t slo  = __shfl_sync(0xFFFFFFFFu, s_lo_in.y, src);
                    const uint32_t shi  = __shfl_sync(0xFFFFFFFFu, s_hi_in.y, src);
                    const uint32_t a0 = ptx_vq4_apply_signs(my_cb[(clo2 >> c_sh) & 0xFFu], (slo >> s_sh) & 0xFu);
                    const uint32_t a1 = ptx_vq4_apply_signs(my_cb[(chi2 >> c_sh) & 0xFFu], (shi >> s_sh) & 0xFu);
                    const uint32_t a2 = ptx_vq4_apply_signs(my_cb[(clo3 >> c_sh) & 0xFFu], (slo >> (s_sh + 16u)) & 0xFu);
                    const uint32_t a3 = ptx_vq4_apply_signs(my_cb[(chi3 >> c_sh) & 0xFFu], (shi >> (s_sh + 16u)) & 0xFu);
                    warp_mma_step_soa2_scaled<BN_TILES>(a0, a1, a2, a3, sc_lo, sc_hi, sx, s * 2 + 1, lane, t, acc);
                }
            }
        }
        __syncthreads();
        cur ^= 1;
    }

    const float* my_r = is_up ? Wu_rsc : Wg_rsc;
    const float rsc_lo = vlo ? __ldg(my_r + r_lo) : 0.0f;
    const float rsc_hi = vhi ? __ldg(my_r + r_hi) : 0.0f;
    const int r_off = tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int tok0 = j * 8 + t * 2;
        smem.s_gu[is_up][tok0][r_off + g]         = acc[j][0] * rsc_lo;
        smem.s_gu[is_up][tok0 + 1][r_off + g]     = acc[j][1] * rsc_lo;
        smem.s_gu[is_up][tok0][r_off + g + 8]     = acc[j][2] * rsc_hi;
        smem.s_gu[is_up][tok0 + 1][r_off + g + 8] = acc[j][3] * rsc_hi;
    }
    __syncthreads();

    const int n_out_blk = (N + 31) >> 5;
    const int blk0 = static_cast<int>(blockIdx.x) * 2;
    for (int tok = wid; tok < M_cur; tok += 8) {
        const int r0 = blk_row_base + lane;
        const int r1 = r0 + 32;
        float a = (r0 < N) ? (silu_dev(smem.s_gu[0][tok][lane])      * smem.s_gu[1][tok][lane])      : 0.0f;
        float b = (r1 < N) ? (silu_dev(smem.s_gu[0][tok][lane + 32]) * smem.s_gu[1][tok][lane + 32]) : 0.0f;

        if (lora_a && d_lora_scalar_out) {
            float ld = 0.0f;
            if (r0 < N) ld = fmaf(a, __ldg(lora_a + r0), ld);
            if (r1 < N) ld = fmaf(b, __ldg(lora_a + r1), ld);
            ld = warp_sum_f32(ld);
            if (lane == 0) {
                d_lora_scalar_out[static_cast<size_t>(tok) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)] = ld * lora_scale;
            }
        }
        if (Y_f32) {
            const size_t ybase = static_cast<size_t>(tok) * static_cast<size_t>(N);
            if (r0 < N) Y_f32[ybase + static_cast<size_t>(r0)] = a;
            if (r1 < N) Y_f32[ybase + static_cast<size_t>(r1)] = b;
        }
        if (Y_q8) {
            if constexpr (APPLY_WHT64) {
                warp_wht64(a, b, lane);
            }
            const size_t qbase = static_cast<size_t>(tok) * static_cast<size_t>(n_out_blk);
            if (blk0 < n_out_blk)     warp_quant_to_q8_1(a, Y_q8[qbase + static_cast<size_t>(blk0)],     lane);
            if (blk0 + 1 < n_out_blk) warp_quant_to_q8_1(b, Y_q8[qbase + static_cast<size_t>(blk0 + 1)], lane);
        }
    }
}

} // namespace

void dequant_sonic_vq4_300_to_f32_cpu(const void* W_vq4,
                                      float* out_f32,
                                      int N,
                                      int K,
                                      bool inv_wht64) {
    if (!W_vq4 || !out_f32 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const Vq4300Ptrs p = unpack_vq4_300_ptrs(W_vq4, N, K);
    const auto* cb_u8  = reinterpret_cast<const uint8_t*>(p.cb);
    const int n_v4 = K >> 2;
    const int n_s8 = K >> 3;
    const int n_sb = K >> 8;

    for (int r = 0; r < N; ++r) {
        const uint8_t* rc = p.codes + static_cast<size_t>(r) * static_cast<size_t>(n_v4);
        const uint8_t* rs = p.signs + static_cast<size_t>(r) * static_cast<size_t>(n_s8);
        const uint8_t* rq = p.qsc   + static_cast<size_t>(r) * static_cast<size_t>(n_sb);
        const float row_s = p.rsc[r];
        float* dst = out_f32 + static_cast<size_t>(r) * static_cast<size_t>(K);

        for (int sb = 0; sb < n_sb; ++sb) {
            const float d_eff = static_cast<float>(rq[sb]) * row_s;
            const int k0 = sb << 8;
            for (int u = 0; u < 32; ++u) {
                const uint8_t sbyte = rs[(sb << 5) + u];
                const uint8_t idx0  = rc[(sb << 6) + (u << 1) + 0];
                const uint8_t idx1  = rc[(sb << 6) + (u << 1) + 1];
                const uint8_t* m0   = cb_u8 + static_cast<size_t>(idx0) * 4u;
                const uint8_t* m1   = cb_u8 + static_cast<size_t>(idx1) * 4u;
                const int ku = k0 + (u << 3);
                for (int j = 0; j < 4; ++j) {
                    const float mag = static_cast<float>(m0[j]);
                    const bool neg  = ((sbyte >> j) & 1u) != 0u;
                    dst[ku + j] = (neg ? -mag : mag) * d_eff;
                }
                for (int j = 0; j < 4; ++j) {
                    const float mag = static_cast<float>(m1[j]);
                    const bool neg  = ((sbyte >> (j + 4)) & 1u) != 0u;
                    dst[ku + 4 + j] = (neg ? -mag : mag) * d_eff;
                }
            }
        }
        if (inv_wht64) {
            fwht64_inplace_cpu(dst, 1, K);
        }
    }
}

void matmul_sonic_vq4_300_q8_1(const void* W_vq4,
                               const BlockQ8_1* X_q8,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               cudaStream_t stream) {
    if (!W_vq4 || !X_q8 || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const Vq4300Ptrs p = unpack_vq4_300_ptrs(W_vq4, N, K);
    const int n_q8 = K >> 5;
    const int n_sb = K >> 8;

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(n_q8) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 16u * 1024u);
        if (use_smem) {
            kernel_matmul_sonic_vq4_300_m1<true><<<grid, 128, smem_x, stream>>>(
                p.cb,
                reinterpret_cast<const uint2*>(p.codes),
                reinterpret_cast<const uint32_t*>(p.signs),
                p.qsc, p.rsc, X_q8, Y, N, K);
        } else {
            kernel_matmul_sonic_vq4_300_m1<false><<<grid, 128, 0, stream>>>(
                p.cb,
                reinterpret_cast<const uint2*>(p.codes),
                reinterpret_cast<const uint32_t*>(p.signs),
                p.qsc, p.rsc, X_q8, Y, N, K);
        }
        return;
    }

    ensure_vq4_sw_carveout(stream);

    const int grid128 = (N + 127) / 128;
    const bool use_sw256 = (N >= 2048) && (N <= 8192) && (K >= 8192);
    const bool use_sw128 = (N >= 2048) && (N <= 8192) && (K < 8192) && (n_sb >= 8);
    const bool use_splitk = (N <= 8192) && (n_sb >= 12);
    int sk_lo = 1;
    int sk_hi = 1;
    if (use_splitk) {
        if (n_sb >= 48) {
            sk_lo = 12;
            sk_hi = 11;
        } else if (N <= 4096) {
            sk_lo = 3;
            sk_hi = 3;
        } else {
            sk_lo = 4;
            sk_hi = 4;
        }
        sk_lo = std::min(sk_lo, n_sb);
        sk_hi = std::min(sk_hi, n_sb);
    }
    size_t det_cap = 0;
    float* det_buf = (use_splitk && (!use_sw256 && !use_sw128 || M > 16)) ? det_splitk_workspace(det_cap) : nullptr;

    const auto* c_u4 = reinterpret_cast<const uint4*>(p.codes);
    const auto* s_u2 = reinterpret_cast<const uint2*>(p.signs);

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int max_c = (rem > 16) ? 24 : 16;
        const int chunk = std::min(rem, max_c);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yc           = Y    + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        const size_t out_elems = static_cast<size_t>(chunk) * static_cast<size_t>(N);

        if (chunk <= 8) {
            if (use_sw256) {
                const int grid32 = (N + 31) / 32;
                kernel_matmul_vq4_300_8w_sw256_32r<1><<<grid32, 256, 0, stream>>>(
                    p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
            } else if (use_sw128) {
                const int grid64 = (N + 63) / 64;
                kernel_matmul_vq4_300_8w_sw128_64r<1><<<grid64, 256, 0, stream>>>(
                    p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
            } else {
                const int sk_c = (use_splitk && det_buf != nullptr)
                    ? clamp_det_splitk(sk_lo, n_sb, out_elems, det_cap) : 1;
                if (sk_c > 1) {
                    kernel_matmul_vq4_300_8w_tc<1, true><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                        p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, det_buf, chunk, N, K);
                    reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
                } else {
                    kernel_matmul_vq4_300_8w_tc<1, false><<<grid128, 256, 0, stream>>>(
                        p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
                }
            }
        } else if (chunk <= 16) {
            if (use_sw256) {
                const int grid32 = (N + 31) / 32;
                kernel_matmul_vq4_300_8w_sw256_32r<2><<<grid32, 256, 0, stream>>>(
                    p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
            } else if (use_sw128) {
                const int grid64 = (N + 63) / 64;
                kernel_matmul_vq4_300_8w_sw128_64r<2><<<grid64, 256, 0, stream>>>(
                    p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
            } else {
                const int sk_c = (use_splitk && det_buf != nullptr)
                    ? clamp_det_splitk(sk_hi, n_sb, out_elems, det_cap) : 1;
                if (sk_c > 1) {
                    kernel_matmul_vq4_300_8w_tc<2, true><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                        p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, det_buf, chunk, N, K);
                    reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
                } else {
                    kernel_matmul_vq4_300_8w_tc<2, false><<<grid128, 256, 0, stream>>>(
                        p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
                }
            }
        } else {
            const int sk_c = (use_splitk && det_buf != nullptr)
                ? clamp_det_splitk(sk_hi, n_sb, out_elems, det_cap) : 1;
            if (sk_c > 1) {
                kernel_matmul_vq4_300_8w_tc<3, true><<<dim3(sk_c, grid128), 256, 0, stream>>>(
                    p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, det_buf, chunk, N, K);
                reduce_splitk_det_f32(det_buf, yc, sk_c, out_elems, stream);
            } else {
                kernel_matmul_vq4_300_8w_tc<3, false><<<grid128, 256, 0, stream>>>(
                    p.cb, c_u4, s_u2, p.qsc, p.rsc, xc, yc, chunk, N, K);
            }
        }
        m_off += chunk;
    }
}

void matmul_sonic_vq4_300_dual_q8_1(const void* W_a,
                                    const void* W_b,
                                    const BlockQ8_1* X_q8,
                                    float* Y_a,
                                    float* Y_b,
                                    int M,
                                    int N,
                                    int K,
                                    cudaStream_t stream) {
    if (!W_a || !W_b || !X_q8 || !Y_a || !Y_b || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const Vq4300Ptrs pa = unpack_vq4_300_ptrs(W_a, N, K);
    const Vq4300Ptrs pb = unpack_vq4_300_ptrs(W_b, N, K);
    const int n_q8 = K >> 5;
    const int n_sb = K >> 8;

    if (M == 1) {
        const int grid = (N + 7) / 8;
        const size_t smem_x = static_cast<size_t>(n_q8) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 16u * 1024u);
        if (use_smem) {
            kernel_matmul_vq4_300_dual_m1<true><<<grid, 256, smem_x, stream>>>(
                pa.cb, reinterpret_cast<const uint2*>(pa.codes), reinterpret_cast<const uint32_t*>(pa.signs), pa.qsc, pa.rsc,
                pb.cb, reinterpret_cast<const uint2*>(pb.codes), reinterpret_cast<const uint32_t*>(pb.signs), pb.qsc, pb.rsc,
                X_q8, Y_a, Y_b, N, K);
        } else {
            kernel_matmul_vq4_300_dual_m1<false><<<grid, 256, 0, stream>>>(
                pa.cb, reinterpret_cast<const uint2*>(pa.codes), reinterpret_cast<const uint32_t*>(pa.signs), pa.qsc, pa.rsc,
                pb.cb, reinterpret_cast<const uint2*>(pb.codes), reinterpret_cast<const uint32_t*>(pb.signs), pb.qsc, pb.rsc,
                X_q8, Y_a, Y_b, N, K);
        }
        return;
    }

    const int grid64 = (N + 63) / 64;
    const bool use_splitk = (N <= 4096) && (n_sb >= 12);
    const int sk = use_splitk ? std::min(n_sb, (n_sb >= 48) ? 8 : 3) : 1;
    size_t det_cap = 0;
    float* det_buf = use_splitk ? det_splitk_workspace(det_cap) : nullptr;

    const auto* ca_u4 = reinterpret_cast<const uint4*>(pa.codes);
    const auto* sa_u2 = reinterpret_cast<const uint2*>(pa.signs);
    const auto* cb_u4 = reinterpret_cast<const uint4*>(pb.codes);
    const auto* sb_u2 = reinterpret_cast<const uint2*>(pb.signs);

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int max_c = (rem > 16) ? 24 : 16;
        const int chunk = std::min(rem, max_c);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yac = Y_a + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        float* ybc = Y_b + static_cast<size_t>(m_off) * static_cast<size_t>(N);
        const size_t out_elems = static_cast<size_t>(chunk) * static_cast<size_t>(N);
        const int sk_c = (use_splitk && det_buf != nullptr)
            ? clamp_det_splitk(sk, n_sb, out_elems, det_cap >> 1)
            : 1;
        float* det_a = (sk_c > 1) ? det_buf : yac;
        float* det_b = (sk_c > 1) ? (det_buf + static_cast<size_t>(sk_c) * out_elems) : ybc;

        if (chunk <= 8) {
            if (sk_c > 1) {
                kernel_matmul_vq4_300_dual_8w_tc<1, true><<<dim3(sk_c, grid64), 256, 0, stream>>>(
                    pa.cb, ca_u4, sa_u2, pa.qsc, pa.rsc, pb.cb, cb_u4, sb_u2, pb.qsc, pb.rsc, xc, det_a, det_b, chunk, N, K);
            } else {
                kernel_matmul_vq4_300_dual_8w_tc<1, false><<<grid64, 256, 0, stream>>>(
                    pa.cb, ca_u4, sa_u2, pa.qsc, pa.rsc, pb.cb, cb_u4, sb_u2, pb.qsc, pb.rsc, xc, yac, ybc, chunk, N, K);
            }
        } else if (chunk <= 16) {
            if (sk_c > 1) {
                kernel_matmul_vq4_300_dual_8w_tc<2, true><<<dim3(sk_c, grid64), 256, 0, stream>>>(
                    pa.cb, ca_u4, sa_u2, pa.qsc, pa.rsc, pb.cb, cb_u4, sb_u2, pb.qsc, pb.rsc, xc, det_a, det_b, chunk, N, K);
            } else {
                kernel_matmul_vq4_300_dual_8w_tc<2, false><<<grid64, 256, 0, stream>>>(
                    pa.cb, ca_u4, sa_u2, pa.qsc, pa.rsc, pb.cb, cb_u4, sb_u2, pb.qsc, pb.rsc, xc, yac, ybc, chunk, N, K);
            }
        } else {
            if (sk_c > 1) {
                kernel_matmul_vq4_300_dual_8w_tc<3, true><<<dim3(sk_c, grid64), 256, 0, stream>>>(
                    pa.cb, ca_u4, sa_u2, pa.qsc, pa.rsc, pb.cb, cb_u4, sb_u2, pb.qsc, pb.rsc, xc, det_a, det_b, chunk, N, K);
            } else {
                kernel_matmul_vq4_300_dual_8w_tc<3, false><<<grid64, 256, 0, stream>>>(
                    pa.cb, ca_u4, sa_u2, pa.qsc, pa.rsc, pb.cb, cb_u4, sb_u2, pb.qsc, pb.rsc, xc, yac, ybc, chunk, N, K);
            }
        }
        if (sk_c > 1) {
            reduce_splitk_det_f32(det_a, yac, sk_c, out_elems, stream);
            reduce_splitk_det_f32(det_b, ybc, sk_c, out_elems, stream);
        }
        m_off += chunk;
    }
}

void matmul_sonic_vq4_300_gate_up_swiglu(const void* W_gate,
                                         const void* W_up,
                                         const BlockQ8_1* X_q8,
                                         float* Y_f32,
                                         BlockQ8_1* Y_q8,
                                         int M,
                                         int N,
                                         int K,
                                         bool apply_wht64,
                                         cudaStream_t stream,
                                         const float* lora_a,
                                         float lora_scale,
                                         float* d_lora_scalar_out) {
    if (!W_gate || !W_up || !X_q8 || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const bool do_lora = (lora_a != nullptr) && (d_lora_scalar_out != nullptr);
    if (do_lora && lora_scale == 0.0f) {
        SONIC_CUDA_CHECK(cudaMemsetAsync(d_lora_scalar_out, 0, static_cast<size_t>(M) * sizeof(float), stream));
    }
    const int grid64 = (N + 63) / 64;
    const bool det_lora = do_lora && (lora_scale != 0.0f) && (grid64 <= kDetLoraMaxGrid);
    const float* lora_a_eff = det_lora ? lora_a : nullptr;
    float* lora_part        = det_lora ? det_lora_partial_ptr() : nullptr;

    const Vq4300Ptrs pg = unpack_vq4_300_ptrs(W_gate, N, K);
    const Vq4300Ptrs pu = unpack_vq4_300_ptrs(W_up,   N, K);
    const int n_q8      = K >> 5;
    const int n_out_blk = (N + 31) >> 5;

    if (M == 1) {
        const size_t smem_x = static_cast<size_t>(n_q8) * sizeof(BlockQ8_1);
        const bool use_smem = (smem_x <= 16u * 1024u);
        auto launch_m1 = [&](auto wht_tag, auto smem_tag) {
            constexpr bool WHT  = decltype(wht_tag)::value;
            constexpr bool SMEM = decltype(smem_tag)::value;
            kernel_gate_up_swiglu_vq4_300_m1<WHT, SMEM><<<grid64, 256, SMEM ? smem_x : 0u, stream>>>(
                pg.cb, reinterpret_cast<const uint2*>(pg.codes), reinterpret_cast<const uint32_t*>(pg.signs), pg.qsc, pg.rsc,
                pu.cb, reinterpret_cast<const uint2*>(pu.codes), reinterpret_cast<const uint32_t*>(pu.signs), pu.qsc, pu.rsc,
                X_q8, Y_f32, Y_q8, N, K, lora_a_eff, lora_scale, lora_part);
        };
        if (apply_wht64) {
            if (use_smem) launch_m1(std::true_type{}, std::true_type{});
            else          launch_m1(std::true_type{}, std::false_type{});
        } else {
            if (use_smem) launch_m1(std::false_type{}, std::true_type{});
            else          launch_m1(std::false_type{}, std::false_type{});
        }
        if (det_lora) {
            kernel_reduce_lora_scalar_det<<<1, 256, 0, stream>>>(lora_part, d_lora_scalar_out, grid64, 1);
        }
        return;
    }

    const auto* cg_u4 = reinterpret_cast<const uint4*>(pg.codes);
    const auto* sg_u2 = reinterpret_cast<const uint2*>(pg.signs);
    const auto* cu_u4 = reinterpret_cast<const uint4*>(pu.codes);
    const auto* su_u2 = reinterpret_cast<const uint2*>(pu.signs);

    int m_off = 0;
    while (m_off < M) {
        const int rem   = M - m_off;
        const int max_c = (rem > 16) ? 24 : 16;
        const int chunk = std::min(rem, max_c);
        const BlockQ8_1* xc = X_q8 + static_cast<size_t>(m_off) * static_cast<size_t>(n_q8);
        float* yfc          = Y_f32 ? (Y_f32 + static_cast<size_t>(m_off) * static_cast<size_t>(N)) : nullptr;
        BlockQ8_1* yqc      = Y_q8  ? (Y_q8  + static_cast<size_t>(m_off) * static_cast<size_t>(n_out_blk)) : nullptr;
        float* d_ls         = det_lora ? (d_lora_scalar_out + m_off) : nullptr;

        auto launch_tc = [&](auto bn_tag, auto wht_tag) {
            constexpr int  BN  = decltype(bn_tag)::value;
            constexpr bool WHT = decltype(wht_tag)::value;
            kernel_gate_up_swiglu_vq4_300_tc<BN, WHT><<<grid64, 256, 0, stream>>>(
                pg.cb, cg_u4, sg_u2, pg.qsc, pg.rsc,
                pu.cb, cu_u4, su_u2, pu.qsc, pu.rsc,
                xc, yfc, yqc, chunk, N, K, lora_a_eff, lora_scale, lora_part);
        };
        if (chunk <= 8) {
            if (apply_wht64) launch_tc(std::integral_constant<int, 1>{}, std::true_type{});
            else             launch_tc(std::integral_constant<int, 1>{}, std::false_type{});
        } else if (chunk <= 16) {
            if (apply_wht64) launch_tc(std::integral_constant<int, 2>{}, std::true_type{});
            else             launch_tc(std::integral_constant<int, 2>{}, std::false_type{});
        } else {
            if (apply_wht64) launch_tc(std::integral_constant<int, 3>{}, std::true_type{});
            else             launch_tc(std::integral_constant<int, 3>{}, std::false_type{});
        }
        if (det_lora && d_ls != nullptr) {
            kernel_reduce_lora_scalar_det<<<chunk, 256, 0, stream>>>(lora_part, d_ls, grid64, chunk);
        }
        m_off += chunk;
    }
}

float* det_splitk_workspace(size_t& out_cap_floats) {
    static float* cached = nullptr;
    if (!cached) {
        void* p = nullptr;
        SONIC_CUDA_CHECK(cudaGetSymbolAddress(&p, g_det_splitk_buf));
        cached = static_cast<float*>(p);
    }
    out_cap_floats = kDetSplitKCapFloats;
    return cached;
}

void reduce_splitk_det_f32(const float* d_partial,
                           float* d_out,
                           int split_k,
                           size_t n_elems,
                           cudaStream_t stream) {
    if (!d_partial || !d_out || split_k <= 1 || n_elems == 0u) return;
    const bool vec4 = ((n_elems & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(d_partial) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u);
    const size_t work = vec4 ? (n_elems >> 2) : n_elems;
    const unsigned int grid = static_cast<unsigned int>((work + 255u) / 256u);
    kernel_reduce_splitk_det_f32<<<grid, 256, 0, stream>>>(d_partial, d_out, split_k, n_elems);
}

void muse_add_tok_lora_f32(const float* d_tmp,
                           const float* d_b_T,
                           float* d_hidden,
                           int M,
                           int n_embd,
                           int rank,
                           cudaStream_t stream) {
    if (!d_tmp || !d_b_T || !d_hidden || M <= 0 || n_embd <= 0 || rank <= 0) return;
    const dim3 grid(static_cast<unsigned int>((n_embd + 255) / 256), static_cast<unsigned int>(M));
    kernel_muse_add_tok_lora_f32<<<grid, 256, 0, stream>>>(d_tmp, d_b_T, d_hidden, M, n_embd, rank);
}

} // namespace sonic::kernels
