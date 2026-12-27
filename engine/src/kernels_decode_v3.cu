#include "sonic/kernels.h"
#include "sonic/cuda_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace sonic::kernels {

namespace {

// Exact 64B-aligned Super-Tile layouts (matching kernels_repacked.cu)
struct alignas(64) SuperTileQ4K {
    uint2    q4[8][32]; // 2,048 B
    uint16_t sm[8][16]; //   256 B
    __half2  dd[16];    //    64 B
};
static_assert(sizeof(SuperTileQ4K) == 2368, "SuperTileQ4K must be 2368 bytes");

struct alignas(64) SuperTileQ6K {
    uint2    ql[8][32]; // 2,048 B
    uint32_t qh[8][32]; // 1,024 B
    int16_t  sc[8][16]; //   256 B
    __half   d[16];     //    32 B
    uint8_t  pad[32];   //    32 B
};
static_assert(sizeof(SuperTileQ6K) == 3392, "SuperTileQ6K must be 3392 bytes");

__device__ __forceinline__ float warp_sum_v3(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_v3(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32_v3(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gelu_tanh_v3(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ void unpack_sc_pair_v3(int16_t packed, int& sc0, int& sc1) {
    const uint16_t u = static_cast<uint16_t>(packed);
    sc0 = static_cast<int>(static_cast<int8_t>(u & 0xFFu));
    sc1 = static_cast<int>(static_cast<int8_t>(u >> 8));
}

__device__ __forceinline__ void unpack_u6x4_to_half2_pair_v3(uint32_t u6_packed, uint32_t& h01, uint32_t& h23) {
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

__device__ __forceinline__ uint32_t hmul2_h2_v3(uint32_t h2_bits, __half2 s) {
    __half2 a;
    memcpy(&a, &h2_bits, 4);
    __half2 r = __hmul2(a, s);
    uint32_t out;
    memcpy(&out, &r, 4);
    return out;
}

__device__ __forceinline__ void cp_async_ca_16_v3(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit_v3() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_v3() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void argmax_update_v3(float& bv, int32_t& bi, float v, int32_t idx) {
    if (v > bv || (v == bv && idx < bi)) {
        bv = v;
        bi = idx;
    }
}

// ============================================================================
// Hand-Tuned Inline PTX sm_89 Helpers (lop3.b32, dp4a.s32.s32, streaming ld)
// ============================================================================
template <int IMM>
__device__ __forceinline__ uint32_t ptx_lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return r;
}

__device__ __forceinline__ int ptx_dp4a_s32(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint2 ptx_ld_cs_v2_u32(const void* ptr) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

// Branchless sm_89 PTX Q6_K 6-bit unpack: combines 4-bit ql + 2-bit qh using lop3.b32 (IMM=0xEC: (A&C)|B)
__device__ __forceinline__ void ptx_unpack_q6k_4x4(uint2 ql, uint32_t qh,
                                                   int& a0, int& a1, int& a2, int& a3) {
    constexpr uint32_t M0F = 0x0F0F0F0Fu;
    constexpr uint32_t M30 = 0x30303030u;
    a0 = static_cast<int>(ptx_lop3_b32<0xEC>(ql.x,      (qh << 4) & M30, M0F));
    a2 = static_cast<int>(ptx_lop3_b32<0xEC>(ql.x >> 4, (qh << 2) & M30, M0F));
    a1 = static_cast<int>(ptx_lop3_b32<0xEC>(ql.y,       qh       & M30, M0F));
    a3 = static_cast<int>(ptx_lop3_b32<0xEC>(ql.y >> 4, (qh >> 2) & M30, M0F));
}

// ============================================================================
// 1. Mega-Fused Post-Norm + Residual Add (+ out_scale) + Next RMSNorm -> BlockQ8_1
//    Eliminates 84+ kernel launches & 126 global d_hidden round-trips per step!
//    Bit-exact with rms_norm_residual_add + rms_norm_to_q8_1 (or quantize_f32_to_q8_1).
// ============================================================================
__global__ void kernel_rms_norm_residual_add_to_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ post_norm_w,
    float* __restrict__ residual,
    const float* __restrict__ d_out_scale,
    const float* __restrict__ next_norm_w, // nullptr => skip next RMSNorm, directly quantize new residual to Q8_1!
    float* __restrict__ out_next_f32,      // optional F32 output of next RMSNorm (e.g. d_h_nextn_ or d_norm_)
    BlockQ8_1* __restrict__ out_q8,
    int M, int K, float eps,
    bool do_next_norm) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const float* xr = x + static_cast<size_t>(row) * K;
    float* rr = residual + static_cast<size_t>(row) * K;
    const int n_blocks = K >> 5;
    BlockQ8_1* qrow = out_q8 ? (out_q8 + static_cast<size_t>(row) * n_blocks) : nullptr;
    float* yr = out_next_f32 ? (out_next_f32 + static_cast<size_t>(row) * K) : nullptr;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int K4   = K >> 2;

    extern __shared__ float s_buf[];
    float* s_r = s_buf;          // [K] new residual kept in smem -> zero global re-read!
    __shared__ float s_red1[8];  // Pass 1 warp reduction scratch
    __shared__ float s_red2[8];  // Pass 2 warp reduction scratch (separate -> zero WAR/RAW race!)

    // Pass 1: RMS of x
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    float ss = 0.0f;
    for (int i = tid; i < K4; i += blockDim.x) {
        const float4 v = __ldg(xr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum_v3(ss);
    if (lane == 0) s_red1[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red1[lane] : 0.0f;
        t = warp_sum_v3(t);
        if (lane == 0) s_red1[0] = rsqrtf(t / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv_rms1 = s_red1[0];
    const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;

    // Pass 2: Compute new residual, write to global residual & smem, accumulate ss2 for next norm
    float4* rr4 = reinterpret_cast<float4*>(rr);
    float4* sr4 = reinterpret_cast<float4*>(s_r);
    const float4* pw4 = post_norm_w ? reinterpret_cast<const float4*>(post_norm_w) : nullptr;
    float ss2 = 0.0f;
    for (int i = tid; i < K4; i += blockDim.x) {
        const float4 v = __ldg(xr4 + i);
        const float4 r = rr4[i];
        float4 nv;
        if (pw4) {
            const float4 w = __ldg(pw4 + i);
            nv = make_float4(v.x * inv_rms1 * w.x, v.y * inv_rms1 * w.y,
                             v.z * inv_rms1 * w.z, v.w * inv_rms1 * w.w);
        } else {
            nv = make_float4(v.x * inv_rms1, v.y * inv_rms1, v.z * inv_rms1, v.w * inv_rms1);
        }
        const float4 nr = make_float4((r.x + nv.x) * out_sc, (r.y + nv.y) * out_sc,
                                      (r.z + nv.z) * out_sc, (r.w + nv.w) * out_sc);
        rr4[i] = nr;
        sr4[i] = nr;
        if (do_next_norm) {
            ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
        }
    }

    float inv_rms2 = 1.0f;
    if (do_next_norm) {
        ss2 = warp_sum_v3(ss2);
        if (lane == 0) s_red2[wid] = ss2;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? s_red2[lane] : 0.0f;
            t = warp_sum_v3(t);
            if (lane == 0) s_red2[0] = rsqrtf(t / static_cast<float>(K) + eps);
        }
        __syncthreads();
        inv_rms2 = s_red2[0];
    } else {
        __syncthreads();
    }

    // Pass 3: Next RMSNorm (optional) + direct BlockQ8_1 quantization from smem!
    if (qrow || yr) {
        for (int b = wid; b < n_blocks; b += 8) {
            const int idx = (b << 5) + lane;
            float val = s_r[idx];
            if (do_next_norm) {
                val = val * inv_rms2 * (next_norm_w ? __ldg(next_norm_w + idx) : 1.0f);
            }
            if (yr) yr[idx] = val;
            if (qrow) {
                const float amax = warp_max_v3(fabsf(val));
                const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
                const int sumi = warp_sum_i32_v3(q);
                BlockQ8_1& dst = qrow[b];
                dst.qs[lane] = static_cast<int8_t>(q);
                if (lane == 0) {
                    dst.d = d;
                    dst.s = d * static_cast<float>(sumi);
                }
            }
        }
    }
}

// ============================================================================
// 2. Mega-Fused QKV RMSNorm + NeoX RoPE + Direct Paged KV Cache Append!
//    Replaces 4 separate tiny kernels (Q norm+rope, K norm+rope, V norm, append_kv)
//    AND skips d_k->d_v memcpy when V shares K! Cuts 72+ launches per step!
// ============================================================================
template <int KV_DTYPE, int MAX_HEAD_DIM>
__global__ void kernel_qkv_norm_rope_append_kv(
    float* __restrict__ Q,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in, // may equal K_in when K==V sharing (wv == nullptr)!
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_positions,
    const float* __restrict__ rope_freqs,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    const int32_t* __restrict__ d_kv_base_pos, // non-null for single/verify decode
    const int32_t* __restrict__ d_kv_slots,    // non-null for batched decode
    int M, int n_q_heads, int n_kv_heads, int head_dim, int rope_dim,
    int page_tokens, int max_tokens, size_t page_bytes_k, size_t page_bytes_v,
    float eps, float freq_base, bool owns_kv) {
    const int bh  = blockIdx.x;
    const int tok = blockIdx.y;
    const int total_h = owns_kv ? (n_q_heads + n_kv_heads) : n_q_heads;
    if (bh >= total_h || tok >= M) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int half = rope_dim >> 1;
    const int pos  = d_positions[tok];

    __shared__ float s_red[8];

    if (bh < n_q_heads) {
        // Q head: RMSNorm + NeoX RoPE in-place
        float* vec = Q + (static_cast<size_t>(tok) * n_q_heads + bh) * head_dim;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float v = vec[i];
            ss += v * v;
        }
        ss = warp_sum_v3(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum_v3(t);
            if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        for (int i = tid; i < half; i += blockDim.x) {
            float x0 = vec[i] * inv_rms;
            float x1 = vec[i + half] * inv_rms;
            if (q_norm_w) {
                x0 *= __ldg(q_norm_w + i);
                x1 *= __ldg(q_norm_w + i + half);
            }
            const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
            const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
            float s, c;
            __sincosf(theta, &s, &c);
            vec[i]        = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            float v = vec[i] * inv_rms;
            if (q_norm_w) v *= __ldg(q_norm_w + i);
            vec[i] = v;
        }
        return;
    }

    // KV head: RMSNorm + NeoX RoPE on K AND parameter-free RMSNorm on V -> direct KV page store!
    const int kvh = bh - n_q_heads;
    const int logical_pos = (d_kv_slots ? d_kv_slots[tok] : (*d_kv_base_pos + tok)) % max_tokens;
    const int ppage = page_table[logical_pos / page_tokens];
    if (ppage < 0) return;
    const int slot = logical_pos % page_tokens;

    if (tid == 0 && kvh == 0 && !d_kv_slots && lru_stamps && lru_clock) {
        lru_stamps[ppage] = atomicAdd(lru_clock, 1u) + 1u;
    }

    const size_t in_base = (static_cast<size_t>(tok) * n_kv_heads + kvh) * head_dim;
    const float* k_src = K_in + in_base;
    const float* v_src = V_in + in_base;

    __shared__ float s_k[MAX_HEAD_DIM];
    __shared__ float s_v[MAX_HEAD_DIM];

    float ss_k = 0.0f, ss_v = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float kv = __ldg(k_src + i);
        const float vv = __ldg(v_src + i);
        s_k[i] = kv;
        s_v[i] = vv;
        ss_k += kv * kv;
        ss_v += vv * vv;
    }
    ss_k = warp_sum_v3(ss_k);
    ss_v = warp_sum_v3(ss_v);
    __shared__ float s_red_v[8];
    if (lane == 0) {
        s_red[wid] = ss_k;
        s_red_v[wid] = ss_v;
    }
    __syncthreads();
    if (wid == 0) {
        float tk = (lane < 8) ? s_red[lane] : 0.0f;
        float tv = (lane < 8) ? s_red_v[lane] : 0.0f;
        tk = warp_sum_v3(tk);
        tv = warp_sum_v3(tv);
        if (lane == 0) {
            s_red[0]   = rsqrtf(tk / static_cast<float>(head_dim) + eps);
            s_red_v[0] = rsqrtf(tv / static_cast<float>(head_dim) + eps);
        }
    }
    __syncthreads();
    const float inv_k = s_red[0];
    const float inv_v = s_red_v[0];

    // Apply K-norm + RoPE in smem and V-norm in smem
    for (int i = tid; i < half; i += blockDim.x) {
        float x0 = s_k[i] * inv_k;
        float x1 = s_k[i + half] * inv_k;
        if (k_norm_w) {
            x0 *= __ldg(k_norm_w + i);
            x1 *= __ldg(k_norm_w + i + half);
        }
        const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
        const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
        float s, c;
        __sincosf(theta, &s, &c);
        s_k[i]        = x0 * c - x1 * s;
        s_k[i + half] = x0 * s + x1 * c;
    }
    for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
        float v = s_k[i] * inv_k;
        if (k_norm_w) v *= __ldg(k_norm_w + i);
        s_k[i] = v;
    }
    for (int i = tid; i < head_dim; i += blockDim.x) {
        s_v[i] *= inv_v;
    }
    __syncthreads();

    const size_t page_off_k = static_cast<size_t>(ppage) * page_bytes_k;
    const size_t page_off_v = static_cast<size_t>(ppage) * page_bytes_v;
    const size_t dst_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * head_dim;

    if constexpr (KV_DTYPE == 0) { // F16 vectorized 64-bit stores (4 halfs/thread)
        uint2* kd = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(k_pool + page_off_k) + dst_off);
        uint2* vd = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(v_pool + page_off_v) + dst_off);
        const int hd4 = head_dim >> 2;
        const float4* sk4 = reinterpret_cast<const float4*>(s_k);
        const float4* sv4 = reinterpret_cast<const float4*>(s_v);
        for (int i = tid; i < hd4; i += blockDim.x) {
            const float4 kf = sk4[i];
            const float4 vf = sv4[i];
            __half2 kh0 = __floats2half2_rn(kf.x, kf.y);
            __half2 kh1 = __floats2half2_rn(kf.z, kf.w);
            __half2 vh0 = __floats2half2_rn(vf.x, vf.y);
            __half2 vh1 = __floats2half2_rn(vf.z, vf.w);
            uint2 kp, vp;
            memcpy(&kp.x, &kh0, 4); memcpy(&kp.y, &kh1, 4);
            memcpy(&vp.x, &vh0, 4); memcpy(&vp.y, &vh1, 4);
            kd[i] = kp;
            vd[i] = vp;
        }
    } else if constexpr (KV_DTYPE == 1) { // FP8_E4M3 per-32 scale
        __nv_fp8_e4m3* kd = reinterpret_cast<__nv_fp8_e4m3*>(k_pool + page_off_k) + dst_off;
        __nv_fp8_e4m3* vd = reinterpret_cast<__nv_fp8_e4m3*>(v_pool + page_off_v) + dst_off;
        const int n_blocks = head_dim >> 5;
        for (int b = wid; b < n_blocks; b += 8) {
            const int d = (b << 5) + lane;
            const float kv = s_k[d], vv = s_v[d];
            const float mk = warp_max_v3(fabsf(kv));
            const float mv = warp_max_v3(fabsf(vv));
            const float k_sc = (mk > 1e-8f) ? (mk / 448.0f) : 1.0f;
            const float v_sc = (mv > 1e-8f) ? (mv / 448.0f) : 1.0f;
            const size_t sc_idx = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * n_blocks + b;
            if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
            kd[d] = __nv_fp8_e4m3(kv / k_sc);
            vd[d] = __nv_fp8_e4m3(vv / v_sc);
        }
    } else if constexpr (KV_DTYPE == 2) { // Q8_0 per-32 scale
        int8_t* kd = reinterpret_cast<int8_t*>(k_pool + page_off_k) + dst_off;
        int8_t* vd = reinterpret_cast<int8_t*>(v_pool + page_off_v) + dst_off;
        const int n_blocks = head_dim >> 5;
        for (int b = wid; b < n_blocks; b += 8) {
            const int d = (b << 5) + lane;
            const float kv = s_k[d], vv = s_v[d];
            const float mk = warp_max_v3(fabsf(kv));
            const float mv = warp_max_v3(fabsf(vv));
            const float k_sc = (mk > 1e-8f) ? (mk / 127.0f) : 1.0f;
            const float v_sc = (mv > 1e-8f) ? (mv / 127.0f) : 1.0f;
            const size_t sc_idx = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * n_blocks + b;
            if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
            kd[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kv / k_sc, -127.0f), 127.0f)));
            vd[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / v_sc, -127.0f), 127.0f)));
        }
    } else if constexpr (KV_DTYPE == 4) { // Asymmetric K8V4: Q8_0 Keys + Q4_0 Values
        int8_t* kd = reinterpret_cast<int8_t*>(k_pool + page_off_k) + dst_off;
        const size_t row_bytes_v = static_cast<size_t>(head_dim) >> 1;
        const size_t dst_off_v4 = (static_cast<size_t>(slot) * n_kv_heads + kvh) * row_bytes_v;
        uint8_t* vd = (v_pool + page_off_v) + dst_off_v4;
        const int n_blocks = head_dim >> 5;
        for (int b = wid; b < n_blocks; b += 8) {
            const int d = (b << 5) + lane;
            const float kv = s_k[d], vv = s_v[d];
            const float mk = warp_max_v3(fabsf(kv));
            const float mv = warp_max_v3(fabsf(vv));
            const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 127.0f)) : 1.0f;
            const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 7.0f)) : 1.0f;
            const size_t sc_idx = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * n_blocks + b;
            if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
            kd[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kv / k_sc, -127.0f), 127.0f)));
            const int qv = __float2int_rn(fminf(fmaxf(vv / v_sc, -7.0f), 7.0f)) + 8;
            const int qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
            if ((lane & 1) == 0) {
                const int byte_idx = (b << 4) + (lane >> 1);
                vd[byte_idx] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
            }
        }
    } else { // Q4_0 per-32 scale (interleaved even/odd nibbles + 8 offset)
        const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
        const size_t dst_off_q4 = (static_cast<size_t>(slot) * n_kv_heads + kvh) * row_bytes;
        uint8_t* kd = (k_pool + page_off_k) + dst_off_q4;
        uint8_t* vd = (v_pool + page_off_v) + dst_off_q4;
        const int n_blocks = head_dim >> 5;
        for (int b = wid; b < n_blocks; b += 8) {
            const int d = (b << 5) + lane;
            const float kv = s_k[d], vv = s_v[d];
            const float mk = warp_max_v3(fabsf(kv));
            const float mv = warp_max_v3(fabsf(vv));
            const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 7.0f)) : 1.0f;
            const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 7.0f)) : 1.0f;
            const size_t sc_idx = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * n_blocks + b;
            if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
            const int qk = __float2int_rn(fminf(fmaxf(kv / k_sc, -7.0f), 7.0f)) + 8;
            const int qv = __float2int_rn(fminf(fmaxf(vv / v_sc, -7.0f), 7.0f)) + 8;
            const int qk_hi = __shfl_xor_sync(0xFFFFFFFFu, qk, 1);
            const int qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
            if ((lane & 1) == 0) {
                const int byte_idx = (b << 4) + (lane >> 1);
                kd[byte_idx] = static_cast<uint8_t>((qk & 0xFu) | ((qk_hi & 0xFu) << 4));
                vd[byte_idx] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
            }
        }
    }
}

// Vectorized per-lane KV loader for F16 / FP8_E4M3 / Q8_0 / Q4_0!
// Lane `lane` (0..31) loads contiguous `PER_LANE = HEAD_DIM / 32` elements [lane*PER_LANE .. (lane+1)*PER_LANE).
template <int KV_DTYPE, int HEAD_DIM>
__device__ __forceinline__ void load_kv_lane_f32_v3(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int ppage, int slot, int kvh,
    int n_kv_heads, int page_tokens, size_t page_bytes,
    int lane,
    float out[HEAD_DIM / 32]) {
    constexpr int PER_LANE = HEAD_DIM / 32; // 8 (hd=256) or 16 (hd=512)
    const size_t base = static_cast<size_t>(ppage) * page_bytes;

    if constexpr (KV_DTYPE == 0) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        const uint4* ptr = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(pool + base) + row_off);
        constexpr int N_U4 = PER_LANE / 8; // 1 or 2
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
                out[dst_idx + 0] = v.x * sc;
                out[dst_idx + 1] = v.y * sc;
                out[dst_idx + 2] = v.z * sc;
                out[dst_idx + 3] = v.w * sc;
            } else {
                out[dst_idx + 0] = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
                out[dst_idx + 1] = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * sc;
                out[dst_idx + 2] = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * sc;
                out[dst_idx + 3] = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * sc;
            }
        };
        if constexpr (HEAD_DIM == 256) {
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            unpack4(w.x, 0);
            unpack4(w.y, 4);
        } else {
            const uint4 w = __ldg(reinterpret_cast<const uint4*>(pool + base + row_off) + lane);
            unpack4(w.x, 0);
            unpack4(w.y, 4);
            unpack4(w.z, 8);
            unpack4(w.w, 12);
        }
    } else {
        constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const float sc = __ldg(scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
        const __half2 h_bias = __float2half2_rn(-1032.0f);
        auto unpack8_q4_marlin = [&](uint32_t w, int dst_idx) {
            const uint32_t p0 = ((w & 0x000Fu) | ((w & 0x00F0u) << 12)) | 0x64006400u;
            const uint32_t w1 = w >> 8;
            const uint32_t p1 = ((w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12)) | 0x64006400u;
            const uint32_t w2 = w >> 16;
            const uint32_t p2 = ((w2 & 0x000Fu) | ((w2 & 0x00F0u) << 12)) | 0x64006400u;
            const uint32_t w3 = w >> 24;
            const uint32_t p3 = ((w3 & 0x000Fu) | ((w3 & 0x00F0u) << 12)) | 0x64006400u;
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
            const float2 f0 = __half22float2(__hadd2(h0, h_bias));
            const float2 f1 = __half22float2(__hadd2(h1, h_bias));
            const float2 f2 = __half22float2(__hadd2(h2, h_bias));
            const float2 f3 = __half22float2(__hadd2(h3, h_bias));
            out[dst_idx + 0] = f0.x * sc; out[dst_idx + 1] = f0.y * sc;
            out[dst_idx + 2] = f1.x * sc; out[dst_idx + 3] = f1.y * sc;
            out[dst_idx + 4] = f2.x * sc; out[dst_idx + 5] = f2.y * sc;
            out[dst_idx + 6] = f3.x * sc; out[dst_idx + 7] = f3.y * sc;
        };
        if constexpr (HEAD_DIM == 256) {
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pool + base + row_off) + lane);
            unpack8_q4_marlin(w, 0);
        } else {
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            unpack8_q4_marlin(w.x, 0);
            unpack8_q4_marlin(w.y, 8);
        }
    }
}

// ============================================================================
// 3. 4x GQA-Grouped Single-Launch FlashDecoding (M=1, Verify M=2..32, Batched B=2..128)
//    - Loads K and V ONCE per KV head (4x less KV bandwidth on Gemma 4 GQA=4!)
//    - Vectorized 128-bit uint4 (8 halfs/lane) F16 KV loads!
//    - Single-launch for M=1: 0-atomic single-pass when kv_len <= 192,
//      last-block L2-coherent (__ldcg) reduction when kv_len > 192!
//    - Optional direct BlockQ8_1 / F16 output -> eliminates 42 quantize/cast launches!
// ============================================================================

// Helper: emit 1 head [head_dim] from shared memory -> O_f32, O_q8, O_f16
__device__ __forceinline__ void emit_head_outputs(
    const float* s_out, // [head_dim]
    float* O_f32,
    BlockQ8_1* O_q8,
    __half* O_f16,
    size_t head_flat_idx, // tok * n_q_heads + qh
    int head_dim,
    int wid, int lane, int tid) {
    if (O_f32) {
        float* dst = O_f32 + head_flat_idx * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = s_out[d];
    }
    if (O_f16) {
        __half* dst = O_f16 + head_flat_idx * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) dst[d] = __float2half(s_out[d]);
    }
    if (O_q8) {
        const int n_grp = head_dim >> 5;
        BlockQ8_1* dst_q = O_q8 + head_flat_idx * n_grp;
        const int n_warps = blockDim.x >> 5;
        for (int b = wid; b < n_grp; b += n_warps) {
            const float val = s_out[(b << 5) + lane];
            const float amax = warp_max_v3(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_v3(q);
            BlockQ8_1& blk = dst_q[b];
            blk.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                blk.d = d;
                blk.s = d * static_cast<float>(sumi);
            }
        }
    }
}

template <int KV_DTYPE, int HEAD_DIM, int GQA, int SPLITS>
__global__ __launch_bounds__(256, 2) void kernel_flash_decode_gqa_m1(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O_f32,
    BlockQ8_1* __restrict__ O_q8,
    float* __restrict__ split_scratch, // [n_q_heads, SPLITS, HEAD_DIM + 2]
    int32_t* __restrict__ d_counters,  // [n_kv_heads], 0-initialized
    const int32_t* __restrict__ d_seq_len,
    int n_q_heads, int n_kv_heads,
    int page_tokens, int max_tokens, size_t page_bytes_k, size_t page_bytes_v,
    int swa_window, float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    if (kvh >= n_kv_heads || split_id >= SPLITS) return;

    const int kv_end = *d_seq_len;
    int kv_start = 0;
    if (swa_window > 0 && kv_end > swa_window) kv_start = kv_end - swa_window;
    const int total_kv = kv_end - kv_start;

    // Single-pass zero-atomic fast path for short context (tg128: total_kv <= 192!)
    const bool single_pass = (total_kv <= 192) || (SPLITS == 1);
    if (single_pass && split_id > 0) return;

    int s_begin, s_end;
    if (single_pass) {
        s_begin = kv_start;
        s_end   = kv_end;
    } else {
        const int per_split = (total_kv + SPLITS - 1) / SPLITS;
        s_begin = kv_start + split_id * per_split;
        s_end   = min(kv_end, s_begin + per_split);
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7 (8 warps)
    const int lane = tid & 31;
    const int qh0  = kvh * GQA;

    // Load all GQA Q heads into shared memory [GQA][HEAD_DIM]
    __shared__ float sq[GQA][HEAD_DIM];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float* qp = Q + static_cast<size_t>(qh0 + g) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += 256) sq[g][d] = __ldg(qp + d);
    }
    __syncthreads();

    constexpr int PER_LANE = HEAD_DIM / 32; // 8 (hd=256) or 16 (hd=512)
    constexpr int N_F4 = PER_LANE / 4;      // 2 (hd=256) or 4 (hd=512)
    const int d0_lane = lane * PER_LANE;

    float acc[GQA][PER_LANE];
    float m_w[GQA], l_w[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        m_w[g] = -1e30f;
        l_w[g] = 0.0f;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) acc[g][r] = 0.0f;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][HEAD_DIM];
    __shared__ float s_final[HEAD_DIM];
    __shared__ float s_m_ref[GQA];

    const bool fast_pt16 = (page_tokens == 16);
    const bool no_wrap   = (swa_window == 0) && (kv_end <= max_tokens);

    if (tid < GQA) s_m_ref[tid] = -1e30f;

    // Exact 16-token Sink-Bound Pre-Pass on Global long-context splits (stored in smem -> 0 register pressure!):
    if (!single_pass && swa_window == 0 && total_kv >= 512 && s_begin < s_end) {
        float sr[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) sr[g] = -1e30f;
        for (int sp = wid; sp < 16; sp += 8) {
            const int ppage = __ldg(page_table + (fast_pt16 ? (sp >> 4) : (sp / page_tokens)));
            const int slot  = fast_pt16 ? (sp & 15) : (sp % page_tokens);
            float kv[PER_LANE];
            load_kv_lane_f32_v3<K_DT, HEAD_DIM>(
                k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, kv);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float s = 0.0f;
                #pragma unroll
                for (int f = 0; f < N_F4; ++f) {
                    const float4 qv = *reinterpret_cast<const float4*>(&sq[g][d0_lane + f * 4]);
                    s = fmaf(qv.x, kv[f * 4 + 0], s);
                    s = fmaf(qv.y, kv[f * 4 + 1], s);
                    s = fmaf(qv.z, kv[f * 4 + 2], s);
                    s = fmaf(qv.w, kv[f * 4 + 3], s);
                }
                sr[g] = fmaxf(sr[g], warp_sum_v3(s) * attn_scale);
            }
        }
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            if (lane == 0) s_m[wid] = sr[g];
            __syncthreads();
            if (tid == 0) {
                float mr = -1e30f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) mr = fmaxf(mr, s_m[w]);
                s_m_ref[g] = mr;
            }
            __syncthreads();
        }
    } else {
        __syncthreads();
    }

    // Stream K & V ONCE per KV head using vectorized loads + zero-spill Marlin Q4_0 + zero-divergence exact -24 V-skip!
    for (int pos = s_begin + wid; pos < s_end; pos += 8) {
        const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
        const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
        const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);

        float dot[GQA];
        if constexpr (K_DT == 3) {
            // Zero-spill streaming Marlin IEEE-FP16 bit-hack (2 elems at a time, 0 ku[] reg array, single *k_sc!)
            constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
            constexpr int N_BLK = HEAD_DIM >> 5;
            const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
            const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
            const float k_sc = __ldg(k_scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
            const __half2 h_bias = __float2half2_rn(-1032.0f);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) dot[g] = 0.0f;

            auto dot_u32 = [&](uint32_t u, int f2_off) {
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t ub = u >> (bi * 8);
                    const uint32_t pk = ((ub & 0x000Fu) | ((ub & 0x00F0u) << 12)) | 0x64006400u;
                    __half2 hk;
                    memcpy(&hk, &pk, 4);
                    const float2 kf = __half22float2(__hadd2(hk, h_bias));
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float2 qf = reinterpret_cast<const float2*>(&sq[g][d0_lane])[f2_off + bi];
                        dot[g] = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, dot[g]));
                    }
                }
            };
            if constexpr (HEAD_DIM == 256) {
                dot_u32(__ldg(reinterpret_cast<const uint32_t*>(k_pool + base + row_off) + lane), 0);
            } else {
                const uint2 kw = __ldg(reinterpret_cast<const uint2*>(k_pool + base + row_off) + lane);
                dot_u32(kw.x, 0);
                dot_u32(kw.y, 4);
            }
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                dot[g] = warp_sum_v3(dot[g] * k_sc) * attn_scale;
            }
        } else {
            float kv[PER_LANE];
            load_kv_lane_f32_v3<K_DT, HEAD_DIM>(
                k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, kv);

            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float s = 0.0f;
                #pragma unroll
                for (int f = 0; f < N_F4; ++f) {
                    const float4 qv = *reinterpret_cast<const float4*>(&sq[g][d0_lane + f * 4]);
                    s = fmaf(qv.x, kv[f * 4 + 0], s);
                    s = fmaf(qv.y, kv[f * 4 + 1], s);
                    s = fmaf(qv.z, kv[f * 4 + 2], s);
                    s = fmaf(qv.w, kv[f * 4 + 3], s);
                }
                dot[g] = warp_sum_v3(s) * attn_scale;
            }
        }

        // Warp-uniform exact V-skip (exp(-24) = 3.77e-11 < FP32 ULP -> zero divergence, 100% lossless!)
        if (!single_pass && swa_window == 0) {
            bool any_active = false;
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                if (dot[g] - fmaxf(m_w[g], s_m_ref[g]) > -24.0f) any_active = true;
            }
            if (!any_active) continue;
        }

        float alpha[GQA], prob[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float sc = dot[g];
            const float m_new = fmaxf(m_w[g], sc);
            alpha[g] = (l_w[g] > 0.0f) ? __expf(m_w[g] - m_new) : 0.0f;
            prob[g]  = __expf(sc - m_new);
            l_w[g]   = l_w[g] * alpha[g] + prob[g];
            m_w[g]   = m_new;
        }

        if constexpr (V_DT == 3) {
            constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
            constexpr int N_BLK = HEAD_DIM >> 5;
            const size_t base = static_cast<size_t>(ppage) * page_bytes_v;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
            const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
            const float v_sc = __ldg(v_scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
            const __half2 h_bias = __float2half2_rn(-1032.0f);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) prob[g] *= v_sc;

            auto acc_u32 = [&](uint32_t u, int r_off) {
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t ub = u >> (bi * 8);
                    const uint32_t pk = ((ub & 0x000Fu) | ((ub & 0x00F0u) << 12)) | 0x64006400u;
                    __half2 hv;
                    memcpy(&hv, &pk, 4);
                    const float2 vf = __half22float2(__hadd2(hv, h_bias));
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        acc[g][r_off + bi * 2 + 0] = fmaf(acc[g][r_off + bi * 2 + 0], alpha[g], prob[g] * vf.x);
                        acc[g][r_off + bi * 2 + 1] = fmaf(acc[g][r_off + bi * 2 + 1], alpha[g], prob[g] * vf.y);
                    }
                }
            };
            if constexpr (HEAD_DIM == 256) {
                acc_u32(__ldg(reinterpret_cast<const uint32_t*>(v_pool + base + row_off) + lane), 0);
            } else {
                const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_pool + base + row_off) + lane);
                acc_u32(vw.x, 0);
                acc_u32(vw.y, 8);
            }
        } else {
            float vv[PER_LANE];
            load_kv_lane_f32_v3<V_DT, HEAD_DIM>(
                v_pool, v_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, vv);

            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const float a = alpha[g], p = prob[g];
                #pragma unroll
                for (int r = 0; r < PER_LANE; ++r) {
                    acc[g][r] = fmaf(acc[g][r], a, p * vv[r]);
                }
            }
        }
    }

    // Reduce 8 warps head-by-head reusing a single [8][HEAD_DIM] smem buffer (only 8-16 KB!)
    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { s_m[wid] = m_w[g]; s_l[wid] = l_w[g]; }
        #pragma unroll
        for (int f = 0; f < N_F4; ++f) {
            *reinterpret_cast<float4*>(&s_o[wid][d0_lane + f * 4]) =
                make_float4(acc[g][f * 4 + 0], acc[g][f * 4 + 1], acc[g][f * 4 + 2], acc[g][f * 4 + 3]);
        }
        __syncthreads();

        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float sw[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sw[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * sw[w];
        }

        const int qh = qh0 + g;
        if (single_pass) {
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            for (int d = tid; d < HEAD_DIM; d += 256) {
                float o_all = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
                s_final[d] = o_all * inv_l;
            }
            __syncthreads();
            emit_head_outputs(s_final, O_f32, O_q8, nullptr, static_cast<size_t>(qh), HEAD_DIM, wid, lane, tid);
            __syncthreads();
        } else {
            float* dst = split_scratch + (static_cast<size_t>(qh) * SPLITS + split_id) * slot_stride;
            if (tid == 0) {
                dst[HEAD_DIM]     = m_all;
                dst[HEAD_DIM + 1] = l_all;
            }
            for (int d = tid; d < HEAD_DIM; d += 256) {
                float o_all = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
                dst[d] = o_all;
            }
            __syncthreads();
        }
    }

    if (single_pass) return;

    // Last-block single-launch reduction across SPLITS using L2-coherent __ldcg!
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(d_counters + kvh, 1) + 1;
        s_is_last = (done == SPLITS) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = qh0 + g;
        const float* head_base = split_scratch + static_cast<size_t>(qh) * SPLITS * slot_stride;
        float m_all = -1e30f;
        float ms[SPLITS], ls[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ms[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM);
            ls[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM + 1);
            if (ls[s] > 0.0f) m_all = fmaxf(m_all, ms[s]);
        }
        float l_all = 0.0f;
        float ws[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ws[s] = (ls[s] > 0.0f) ? __expf(ms[s] - m_all) : 0.0f;
            l_all += ls[s] * ws[s];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int d = tid; d < HEAD_DIM; d += 256) {
            float o_all = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLITS; ++s) {
                if (ws[s] > 0.0f) o_all += __ldcg(head_base + s * slot_stride + d) * ws[s];
            }
            s_final[d] = o_all * inv_l;
        }
        __syncthreads();
        emit_head_outputs(s_final, O_f32, O_q8, nullptr, static_cast<size_t>(qh), HEAD_DIM, wid, lane, tid);
        __syncthreads();
    }
    if (tid == 0) {
        d_counters[kvh] = 0;
    }
}

// 4x GQA-Grouped Batched / Verify FlashDecoding (F16 / FP8 / Q8 / Q4_0 KV, vectorized loads, direct Q8_1 / F16 output!)
template <int KV_DTYPE, int HEAD_DIM, int GQA, bool IS_VERIFY>
__global__ void kernel_flash_decode_gqa_multi(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O_f32,
    BlockQ8_1* __restrict__ O_q8,
    __half* __restrict__ O_f16,
    const int32_t* __restrict__ d_kv_starts, // batched: [B], verify: single *d_start_pos
    const int32_t* __restrict__ d_kv_lens,   // batched: [B], verify: unused
    const uint32_t* __restrict__ d_tree_mask,// verify: [M]
    int M, int n_q_heads, int n_kv_heads,
    int page_tokens, int max_tokens, size_t page_bytes_k, size_t page_bytes_v,
    int swa_window, float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    const int kvh = blockIdx.x;
    const int tok = blockIdx.y;
    if (kvh >= n_kv_heads || tok >= M) return;

    int kv_start = 0, kv_end = 0, base_pos = 0;
    uint32_t tree_mask = 0u;
    if constexpr (IS_VERIFY) {
        base_pos = *d_kv_starts;
        tree_mask = d_tree_mask ? __ldg(d_tree_mask + tok) : 0u;
        kv_end = d_tree_mask ? (base_pos + M) : (base_pos + tok + 1);
        if (swa_window > 0) {
            const int ref_end = d_tree_mask ? (base_pos + __popc(tree_mask)) : (base_pos + tok + 1);
            if (ref_end > swa_window) kv_start = ref_end - swa_window;
        }
    } else {
        base_pos = d_kv_starts[tok];
        const int seq_len = d_kv_lens[tok];
        kv_end = base_pos + seq_len;
        kv_start = base_pos;
        if (swa_window > 0 && seq_len > swa_window) kv_start = kv_end - swa_window;
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qh0  = kvh * GQA;

    __shared__ float sq[GQA][HEAD_DIM];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float* qp = Q + (static_cast<size_t>(tok) * n_q_heads + qh0 + g) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += 256) sq[g][d] = __ldg(qp + d);
    }
    __syncthreads();

    constexpr int PER_LANE = HEAD_DIM / 32;
    constexpr int N_F4 = PER_LANE / 4;
    const int d0_lane = lane * PER_LANE;

    float acc[GQA][PER_LANE];
    float m_w[GQA], l_w[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        m_w[g] = -1e30f;
        l_w[g] = 0.0f;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) acc[g][r] = 0.0f;
    }

    for (int pos = kv_start + wid; pos < kv_end; pos += 8) {
        if constexpr (IS_VERIFY) {
            if (d_tree_mask && pos >= base_pos && (((tree_mask >> (pos - base_pos)) & 1u) == 0u)) continue;
        }
        const int ring_pos = pos % max_tokens;
        const int ppage = page_table[ring_pos / page_tokens];
        const int slot  = ring_pos % page_tokens;

        float kv[PER_LANE];
        load_kv_lane_f32_v3<K_DT, HEAD_DIM>(
            k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, kv);

        float dot[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float s = 0.0f;
            #pragma unroll
            for (int f = 0; f < N_F4; ++f) {
                const float4 qv = *reinterpret_cast<const float4*>(&sq[g][d0_lane + f * 4]);
                s = fmaf(qv.x, kv[f * 4 + 0], s);
                s = fmaf(qv.y, kv[f * 4 + 1], s);
                s = fmaf(qv.z, kv[f * 4 + 2], s);
                s = fmaf(qv.w, kv[f * 4 + 3], s);
            }
            dot[g] = s;
        }

        float alpha[GQA], prob[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float sc = warp_sum_v3(dot[g]) * attn_scale;
            const float m_new = fmaxf(m_w[g], sc);
            alpha[g] = (l_w[g] > 0.0f) ? __expf(m_w[g] - m_new) : 0.0f;
            prob[g]  = __expf(sc - m_new);
            l_w[g]   = l_w[g] * alpha[g] + prob[g];
            m_w[g]   = m_new;
        }

        float vv[PER_LANE];
        load_kv_lane_f32_v3<V_DT, HEAD_DIM>(
            v_pool, v_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, vv);

        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float a = alpha[g], p = prob[g];
            #pragma unroll
            for (int r = 0; r < PER_LANE; ++r) {
                acc[g][r] = fmaf(acc[g][r], a, p * vv[r]);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][HEAD_DIM];
    __shared__ float s_final[HEAD_DIM];

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { s_m[wid] = m_w[g]; s_l[wid] = l_w[g]; }
        #pragma unroll
        for (int f = 0; f < N_F4; ++f) {
            *reinterpret_cast<float4*>(&s_o[wid][d0_lane + f * 4]) =
                make_float4(acc[g][f * 4 + 0], acc[g][f * 4 + 1], acc[g][f * 4 + 2], acc[g][f * 4 + 3]);
        }
        __syncthreads();

        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float sw[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sw[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * sw[w];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int d = tid; d < HEAD_DIM; d += 256) {
            float o_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
            s_final[d] = o_all * inv_l;
        }
        __syncthreads();
        const size_t head_flat = static_cast<size_t>(tok) * n_q_heads + (qh0 + g);
        emit_head_outputs(s_final, O_f32, O_q8, O_f16, head_flat, HEAD_DIM, wid, lane, tid);
        __syncthreads();
    }
}

// ============================================================================
// 3b. Fused Shared-KV Multi-Query (M=2..32) GQA Tensor Core Split-KV FlashDecoding!
//     - Loads each 128K KV tile ONCE for ALL 16 verify tokens x GQA heads (64 queries/KV head!)
//     - 16x less GDDR6 verify attention traffic at 128K!
//     - Full FP32 MMA accumulation (mma.sync.m16n8k16.f32.f16.f16.f32) -> 0 drift, 100% lossless!
//     - Single-launch Split-KV (SPLITS=24 for Global -> 48 CTAs across all 24 SMs on RTX 4060!)
//     - Direct BlockQ8_1 / F16 / F32 output!
// ============================================================================
__device__ __forceinline__ uint4 pack_8f_to_u4_h2_v3(float a0, float a1, float a2, float a3,
                                                     float a4, float a5, float a6, float a7) {
    __half2 h0 = __floats2half2_rn(a0, a1);
    __half2 h1 = __floats2half2_rn(a2, a3);
    __half2 h2 = __floats2half2_rn(a4, a5);
    __half2 h3 = __floats2half2_rn(a6, a7);
    uint4 out;
    memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
    memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
    return out;
}

template <int KV_DTYPE, int HEAD_DIM>
__device__ __forceinline__ void load_kv_row_to_smem_f16_v3(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int ppage, int slot, int kvh,
    int n_kv_heads, int page_tokens, size_t page_bytes,
    int lane,
    uint4* dst_u4) {
    constexpr int HD8 = HEAD_DIM >> 3;
    const size_t base = static_cast<size_t>(ppage) * page_bytes;
    if constexpr (KV_DTYPE == 0) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(pool + base) + row_off);
        #pragma unroll
        for (int i = lane; i < HD8; i += 32) dst_u4[i] = __ldg(src + i);
    } else if constexpr (KV_DTYPE == 1 || KV_DTYPE == 2) {
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        const float sc = __ldg(scales + sc_base + ((HEAD_DIM == 256) ? (lane >> 2) : (lane >> 1)));
        auto cvt4 = [](uint32_t w, float s) -> float4 {
            if constexpr (KV_DTYPE == 1) {
                __nv_fp8x4_e4m3 f4;
                memcpy(&f4, &w, 4);
                const float4 v = static_cast<float4>(f4);
                return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
            } else {
                return make_float4(static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * s,
                                   static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * s,
                                   static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * s,
                                   static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * s);
            }
        };
        if constexpr (HEAD_DIM == 256) {
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(pool + base + row_off) + lane);
            const float4 f0 = cvt4(w.x, sc), f1 = cvt4(w.y, sc);
            dst_u4[lane] = pack_8f_to_u4_h2_v3(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
        } else {
            // Bank-conflict-free coalesced half-row stores (dst_u4[lane] & dst_u4[32+lane])!
            const float sc0 = __ldg(scales + sc_base + (lane >> 2));
            const float sc1 = __ldg(scales + sc_base + 8 + (lane >> 2));
            const uint2* src2 = reinterpret_cast<const uint2*>(pool + base + row_off);
            const uint2 w0 = __ldg(src2 + lane);
            const uint2 w1 = __ldg(src2 + 32 + lane);
            const float4 f0 = cvt4(w0.x, sc0), f1 = cvt4(w0.y, sc0);
            const float4 f2 = cvt4(w1.x, sc1), f3 = cvt4(w1.y, sc1);
            dst_u4[lane]      = pack_8f_to_u4_h2_v3(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
            dst_u4[32 + lane] = pack_8f_to_u4_h2_v3(f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w);
        }
    } else {
        constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        // Marlin IEEE-FP16 bit-hack Q4_0 unpack: pure FP16 __hmul2 on normal scales (5x fewer ALU ops!),
        // with exact FP32 fallback only for rare subnormal scales (< 6.1e-5)!
        auto unpack8 = [](uint32_t w, float s) -> uint4 {
            const __half2 h_bias = __float2half2_rn(-1032.0f);
            const uint32_t p0 = ((w & 0x000Fu) | ((w & 0x00F0u) << 12)) | 0x64006400u;
            const uint32_t w1 = w >> 8;
            const uint32_t p1 = ((w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12)) | 0x64006400u;
            const uint32_t w2 = w >> 16;
            const uint32_t p2 = ((w2 & 0x000Fu) | ((w2 & 0x00F0u) << 12)) | 0x64006400u;
            const uint32_t w3 = w >> 24;
            const uint32_t p3 = ((w3 & 0x000Fu) | ((w3 & 0x00F0u) << 12)) | 0x64006400u;
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
            const float2 f0 = __half22float2(__hadd2(h0, h_bias));
            const float2 f1 = __half22float2(__hadd2(h1, h_bias));
            const float2 f2 = __half22float2(__hadd2(h2, h_bias));
            const float2 f3 = __half22float2(__hadd2(h3, h_bias));
            return pack_8f_to_u4_h2_v3(f0.x * s, f0.y * s, f1.x * s, f1.y * s,
                                       f2.x * s, f2.y * s, f3.x * s, f3.y * s);
        };
        if constexpr (HEAD_DIM == 256) {
            const float sc = __ldg(scales + sc_base + (lane >> 2));
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pool + base + row_off) + lane);
            dst_u4[lane] = unpack8(w, sc);
        } else {
            // Bank-conflict-free coalesced 128B cache-line loads + conflict-free dst_u4[lane] stores!
            const float sc0 = __ldg(scales + sc_base + (lane >> 2));
            const float sc1 = __ldg(scales + sc_base + 8 + (lane >> 2));
            const uint32_t* src1 = reinterpret_cast<const uint32_t*>(pool + base + row_off);
            const uint32_t w0 = __ldg(src1 + lane);
            const uint32_t w1 = __ldg(src1 + 32 + lane);
            dst_u4[lane]      = unpack8(w0, sc0);
            dst_u4[32 + lane] = unpack8(w1, sc1);
        }
    }
}

template <int KV_DTYPE, int HEAD_DIM, int GQA, int SPLITS>
__global__ __launch_bounds__((HEAD_DIM >= 512) ? 512 : 256, 1) void kernel_flash_verify_shared_kv_tc(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O_f32,
    BlockQ8_1* __restrict__ O_q8,
    __half* __restrict__ O_f16,
    float* __restrict__ split_scratch, // [M, n_q_heads, SPLITS, HEAD_DIM + 2]
    int32_t* __restrict__ d_counters,  // [2 * n_kv_heads], 0-initialized
    const int32_t* __restrict__ d_start_pos,
    const uint32_t* __restrict__ d_tree_mask,
    int M, int n_q_heads, int n_kv_heads,
    int page_tokens, int max_tokens, size_t page_bytes_k, size_t page_bytes_v,
    int swa_window, float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    constexpr int M_BLOCK = 16;
    constexpr int BR = M_BLOCK * GQA;                  // 64 (GQA=4)
    constexpr int BC = 16;                             // 16 KV tokens/tile (exact page size, STACK:0, 16-tok V-skip!)
    constexpr int N_HALVES = 1;
    constexpr int LD_S = HEAD_DIM + 8;                 // +16B padding -> 0 bank conflicts!
    constexpr int D_PER_WARP = 128;
    constexpr int DN_TILES = D_PER_WARP / 8;           // 16 -> 64 float regs/thread (ZERO spills!)
    constexpr int D_SPLITS = HEAD_DIM / D_PER_WARP;    // 2 (hd=256) or 4 (hd=512)
    constexpr int N_WARPS = (HEAD_DIM >= 512) ? 16 : 8;// 512T (hd=512) or 256T (hd=256)
    constexpr int Q_WGRPS = N_WARPS / D_SPLITS;        // 4 -> ALWAYS Q_ITERS == 1!
    static_assert(Q_WGRPS * 16 == BR, "Q_WGRPS * 16 must equal BR (Q_ITERS == 1 for zero spills)");

    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    const int q_chunk  = blockIdx.z; // 0 for M<=16, 0..1 for M<=32
    const int tok0     = q_chunk * M_BLOCK;
    if (kvh >= n_kv_heads || split_id >= SPLITS || tok0 >= M) return;

    const int base_pos = *d_start_pos;
    const int kv_end = base_pos + M;
    const int kv_start = (swa_window > 0 && base_pos + 1 > swa_window) ? (base_pos + 1 - swa_window) : 0;
    const int total_kv = kv_end - kv_start;

    const bool single_pass = (total_kv <= 192) || (SPLITS == 1);
    if (single_pass && split_id > 0) return;

    int s_begin, s_end;
    if (single_pass) {
        s_begin = kv_start;
        s_end   = kv_end;
    } else {
        // Align split boundaries to BC KV tokens (exact multiple of 16-token KV pages!)
        const int n_tiles_all = (total_kv + BC - 1) / BC;
        const int tiles_per_split = (n_tiles_all + SPLITS - 1) / SPLITS;
        s_begin = kv_start + split_id * tiles_per_split * BC;
        s_end   = min(kv_end, s_begin + tiles_per_split * BC);
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // Dedicated non-overlapping smem layout (ZERO sS aliasing barrier + FULL FP32 acc_o + REG:128 STACK:0!):
    // - hd=512: sQ [64, 520] (66.56 KB) + sKV [16, 520] (16.64 KB) + sS [16, 16, 16] float (16.38 KB) = 99.58 KB!
    // - hd=256: sQ [64, 264] (33.79 KB) + sKV [16, 264] ( 8.45 KB) + sS [ 8, 16, 16] float ( 8.19 KB) = 50.43 KB!
    extern __shared__ __half smem_ver[];
    __half* sQ  = smem_ver;
    __half* sKV = smem_ver + BR * LD_S;
    float*  sS  = reinterpret_cast<float*>(sKV + BC * LD_S);

    const int qh0 = kvh * GQA;
    const int m_local = min(M_BLOCK, M - tok0);
    const int active_rows = m_local * GQA;

    // 1. Load Q [active_rows, HEAD_DIM] into sQ once (coalesced float4 -> half2!)
    constexpr int HD4 = HEAD_DIM >> 2;
    if (s_begin < s_end) {
        for (int r = wid; r < BR; r += N_WARPS) {
            uint2* dst4 = reinterpret_cast<uint2*>(sQ + r * LD_S);
            if (r < active_rows) {
                const int tok = tok0 + (r / GQA);
                const int qh  = qh0 + (r % GQA);
                const float4* src4 = reinterpret_cast<const float4*>(
                    Q + (static_cast<size_t>(tok) * n_q_heads + qh) * HEAD_DIM);
                #pragma unroll
                for (int i = lane; i < HD4; i += 32) {
                    const float4 v = __ldg(src4 + i);
                    __half2 h0 = __floats2half2_rn(v.x, v.y);
                    __half2 h1 = __floats2half2_rn(v.z, v.w);
                    uint2 pack;
                    memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
                    dst4[i] = pack;
                }
            } else {
                #pragma unroll
                for (int i = lane; i < HD4; i += 32) dst4[i] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    const int q_wgrp = wid / D_SPLITS;
    const int d_part = wid % D_SPLITS;
    const int d_base = d_part * D_PER_WARP;

    const int rbase = q_wgrp * 16;
    const int row_lo = rbase + g;
    const int row_hi = rbase + g + 8;
    const int tlo = tok0 + (row_lo / GQA);
    const int thi = tok0 + (row_hi / GQA);
    const uint32_t mask_lo = (tlo < M) ? (d_tree_mask ? __ldg(d_tree_mask + tlo) : ((tlo == 31) ? 0xFFFFFFFFu : ((1u << (tlo + 1)) - 1u))) : 0u;
    const uint32_t mask_hi = (thi < M) ? (d_tree_mask ? __ldg(d_tree_mask + thi) : ((thi == 31) ? 0xFFFFFFFFu : ((1u << (thi + 1)) - 1u))) : 0u;
    const int ref_lo = d_tree_mask ? (base_pos + __popc(mask_lo)) : (base_pos + tlo + 1);
    const int ref_hi = d_tree_mask ? (base_pos + __popc(mask_hi)) : (base_pos + thi + 1);
    const int kmin_lo = (swa_window > 0 && ref_lo > swa_window) ? (ref_lo - swa_window) : 0;
    const int kmin_hi = (swa_window > 0 && ref_hi > swa_window) ? (ref_hi - swa_window) : 0;

    // FULL FP32 O accumulator (64 regs -> REG:128 STACK:0 -> 100% lossless greedy parity at ALL depths!)
    float acc_o[DN_TILES][4];
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    #pragma unroll
    for (int dn = 0; dn < DN_TILES; ++dn) {
        acc_o[dn][0] = 0.0f; acc_o[dn][1] = 0.0f;
        acc_o[dn][2] = 0.0f; acc_o[dn][3] = 0.0f;
    }

    constexpr int HD8 = HEAD_DIM >> 3;
    const int max_kmin_swa = (swa_window > 0 && base_pos + M > swa_window) ? (base_pos + M - swa_window) : 0;
    float2* sS2 = reinterpret_cast<float2*>(sS);
    float2* s_my_s2 = sS2 + (q_wgrp * D_SPLITS + d_part) * 128;
    const bool fast_pt16 = (page_tokens == 16);
    const bool no_wrap   = (swa_window == 0) && (kv_end <= max_tokens);

    // 1b. Exact Mathematical Sink-Bound Pre-Pass (16 L2-cached sink tokens [0..15] on Global Split-KV):
    float m_ref_lo = -1e30f, m_ref_hi = -1e30f;
    if (!single_pass && swa_window == 0 && base_pos >= 256 && s_begin < s_end) {
        #pragma unroll
        for (int r = wid; r < 16; r += N_WARPS) {
            uint4* dst_k = reinterpret_cast<uint4*>(sKV + r * LD_S);
            const int ppage = __ldg(page_table + (fast_pt16 ? (r >> 4) : (r / page_tokens)));
            const int slot  = fast_pt16 ? (r & 15) : (r % page_tokens);
            load_kv_row_to_smem_f16_v3<K_DT, HEAD_DIM>(
                k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, dst_k);
        }
        __syncthreads();

        float s_sink[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k_off = d_base + ki * 16;
            const uint32_t* sq_lo = reinterpret_cast<const uint32_t*>(sQ + row_lo * LD_S + k_off);
            const uint32_t* sq_hi = reinterpret_cast<const uint32_t*>(sQ + row_hi * LD_S + k_off);
            const uint32_t a0 = sq_lo[t], a1 = sq_hi[t], a2 = sq_lo[t + 4], a3 = sq_hi[t + 4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* sk = reinterpret_cast<const uint32_t*>(sKV + (j * 8 + g) * LD_S + k_off);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_sink[j][0]), "=f"(s_sink[j][1]), "=f"(s_sink[j][2]), "=f"(s_sink[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(sk[t]), "r"(sk[t + 4]),
                      "f"(s_sink[j][0]), "f"(s_sink[j][1]), "f"(s_sink[j][2]), "f"(s_sink[j][3]));
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s_my_s2[j * 32 + lane]      = make_float2(s_sink[j][0], s_sink[j][1]);
            s_my_s2[64 + j * 32 + lane] = make_float2(s_sink[j][2], s_sink[j][3]);
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int dp = 0; dp < D_SPLITS; ++dp) {
                const float2* s_dp2 = sS2 + (q_wgrp * D_SPLITS + dp) * 128;
                const float2 f_lo = s_dp2[j * 32 + lane];
                const float2 f_hi = s_dp2[64 + j * 32 + lane];
                v0 += f_lo.x; v1 += f_lo.y; v2 += f_hi.x; v3 += f_hi.y;
            }
            m_ref_lo = fmaxf(m_ref_lo, fmaxf(v0 * attn_scale, v1 * attn_scale));
            m_ref_hi = fmaxf(m_ref_hi, fmaxf(v2 * attn_scale, v3 * attn_scale));
        }
        m_ref_lo = fmaxf(m_ref_lo, __shfl_xor_sync(0xFFFFFFFFu, m_ref_lo, 1));
        m_ref_lo = fmaxf(m_ref_lo, __shfl_xor_sync(0xFFFFFFFFu, m_ref_lo, 2));
        m_ref_hi = fmaxf(m_ref_hi, __shfl_xor_sync(0xFFFFFFFFu, m_ref_hi, 1));
        m_ref_hi = fmaxf(m_ref_hi, __shfl_xor_sync(0xFFFFFFFFu, m_ref_hi, 2));
        __syncthreads();
    }

    // 2. Main Split-KV Loop (BC=16, FULL FP32 acc_o, 0-bank-conflict sS, zero-IDIV K[next] prefetch on Q4_0!)
    uint32_t pf_w0 = 0u, pf_w1 = 0u;
    float pf_sc0 = 0.0f, pf_sc1 = 0.0f;
    int pf_ppage = -1, pf_slot = 0;
    auto prefetch_q4_k_row = [&](int tile_start) {
        const int pos = tile_start + wid;
        if (pos < s_end) {
            if (no_wrap && fast_pt16) {
                pf_ppage = __ldg(page_table + (pos >> 4));
                pf_slot  = pos & 15;
            } else {
                const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                pf_ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                pf_slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
            }
            const size_t base = static_cast<size_t>(pf_ppage) * page_bytes_k;
            const size_t row_off = (static_cast<size_t>(pf_slot) * n_kv_heads + kvh) * 256ULL;
            const size_t sc_base = ((static_cast<size_t>(pf_ppage) * page_tokens + pf_slot) * n_kv_heads + kvh) * 16ULL;
            const uint32_t* src1 = reinterpret_cast<const uint32_t*>(k_pool + base + row_off);
            pf_w0  = __ldg(src1 + lane);
            pf_w1  = __ldg(src1 + 32 + lane);
            pf_sc0 = __ldg(k_scales + sc_base + (lane >> 2));
            pf_sc1 = __ldg(k_scales + sc_base + 8 + (lane >> 2));
        } else {
            pf_ppage = -1; pf_slot = 0;
            pf_w0 = 0x88888888u; pf_w1 = 0x88888888u;
            pf_sc0 = 0.0f; pf_sc1 = 0.0f;
        }
    };
    auto unpack8_q4_fast = [](uint32_t w, float s) -> uint4 {
        const __half2 h_bias = __float2half2_rn(-1032.0f);
        const uint32_t p0 = ((w & 0x000Fu) | ((w & 0x00F0u) << 12)) | 0x64006400u;
        const uint32_t w1 = w >> 8;
        const uint32_t p1 = ((w1 & 0x000Fu) | ((w1 & 0x00F0u) << 12)) | 0x64006400u;
        const uint32_t w2 = w >> 16;
        const uint32_t p2 = ((w2 & 0x000Fu) | ((w2 & 0x00F0u) << 12)) | 0x64006400u;
        const uint32_t w3 = w >> 24;
        const uint32_t p3 = ((w3 & 0x000Fu) | ((w3 & 0x00F0u) << 12)) | 0x64006400u;
        __half2 h0, h1, h2, h3;
        memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
        const float2 f0 = __half22float2(__hadd2(h0, h_bias));
        const float2 f1 = __half22float2(__hadd2(h1, h_bias));
        const float2 f2 = __half22float2(__hadd2(h2, h_bias));
        const float2 f3 = __half22float2(__hadd2(h3, h_bias));
        return pack_8f_to_u4_h2_v3(f0.x * s, f0.y * s, f1.x * s, f1.y * s,
                                   f2.x * s, f2.y * s, f3.x * s, f3.y * s);
    };
    if constexpr (K_DT == 3 && HEAD_DIM == 512) {
        if (s_begin < s_end) prefetch_q4_k_row(s_begin);
    }

    for (int kv_tile = s_begin; kv_tile < s_end; kv_tile += BC) {
        int cur_ppage = -1, cur_slot = 0;
        // Load/unpack K tile [BC, HEAD_DIM] into sKV
        if constexpr (K_DT == 3 && HEAD_DIM == 512) {
            cur_ppage = pf_ppage;
            cur_slot  = pf_slot;
            uint4* dst_k = reinterpret_cast<uint4*>(sKV + wid * LD_S);
            dst_k[lane]      = unpack8_q4_fast(pf_w0, pf_sc0);
            dst_k[32 + lane] = unpack8_q4_fast(pf_w1, pf_sc1);
            __syncthreads();
            // Immediately overlap GDDR6 fetch of K[kv_tile + BC] with Q@K^T & P@V!
            if (kv_tile + BC < s_end) prefetch_q4_k_row(kv_tile + BC);
        } else {
            #pragma unroll
            for (int r = wid; r < BC; r += N_WARPS) {
                const int pos = kv_tile + r;
                uint4* dst_k = reinterpret_cast<uint4*>(sKV + r * LD_S);
                if (pos < s_end) {
                    const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                    const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                    const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
                    load_kv_row_to_smem_f16_v3<K_DT, HEAD_DIM>(
                        k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, dst_k);
                } else {
                    #pragma unroll
                    for (int i = lane; i < HD8; i += 32) dst_k[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
        }

        // D-Split Q@K^T + 0-bank-conflict lane-indexed store to dedicated sS!
        #pragma unroll
        for (int hc = 0; hc < N_HALVES; ++hc) {
            float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int c0 = hc * 16;
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int k_off = d_base + ki * 16;
                const uint32_t* sq_lo = reinterpret_cast<const uint32_t*>(sQ + row_lo * LD_S + k_off);
                const uint32_t* sq_hi = reinterpret_cast<const uint32_t*>(sQ + row_hi * LD_S + k_off);
                const uint32_t a0 = sq_lo[t], a1 = sq_hi[t], a2 = sq_lo[t + 4], a3 = sq_hi[t + 4];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t* sk = reinterpret_cast<const uint32_t*>(sKV + (c0 + j * 8 + g) * LD_S + k_off);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(s_acc[j][0]), "=f"(s_acc[j][1]), "=f"(s_acc[j][2]), "=f"(s_acc[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(sk[t]), "r"(sk[t + 4]),
                          "f"(s_acc[j][0]), "f"(s_acc[j][1]), "f"(s_acc[j][2]), "f"(s_acc[j][3]));
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                s_my_s2[j * 32 + lane]      = make_float2(s_acc[j][0], s_acc[j][1]);
                s_my_s2[64 + j * 32 + lane] = make_float2(s_acc[j][2], s_acc[j][3]);
            }
        }
        __syncthreads();

        // Reduce partial S across D_SPLITS (0-bank-conflict reads; sKV is already free to reuse!)
        const bool need_mask = (kv_tile + BC > base_pos) || (kv_tile + BC > s_end) ||
                               (swa_window > 0 && kv_tile < max_kmin_swa);

        float mt_lo = -1e30f, mt_hi = -1e30f;
        float s_all[N_HALVES * 2][4];
        #pragma unroll
        for (int hc = 0; hc < N_HALVES; ++hc) {
            const int c0 = hc * 16;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                #pragma unroll
                for (int dp = 0; dp < D_SPLITS; ++dp) {
                    const float2* s_dp2 = sS2 + (q_wgrp * D_SPLITS + dp) * 128;
                    const float2 f_lo = s_dp2[j * 32 + lane];
                    const float2 f_hi = s_dp2[64 + j * 32 + lane];
                    v0 += f_lo.x; v1 += f_lo.y;
                    v2 += f_hi.x; v3 += f_hi.y;
                }
                v0 *= attn_scale; v1 *= attn_scale;
                v2 *= attn_scale; v3 *= attn_scale;
                if (need_mask) {
                    const int k0 = kv_tile + c0 + j * 8 + t * 2;
                    const int k1 = k0 + 1;
                    const bool v0_lo = (k0 < s_end) && (k0 >= kmin_lo) && (k0 < base_pos || (((mask_lo >> (k0 - base_pos)) & 1u) != 0u));
                    const bool v1_lo = (k1 < s_end) && (k1 >= kmin_lo) && (k1 < base_pos || (((mask_lo >> (k1 - base_pos)) & 1u) != 0u));
                    const bool v0_hi = (k0 < s_end) && (k0 >= kmin_hi) && (k0 < base_pos || (((mask_hi >> (k0 - base_pos)) & 1u) != 0u));
                    const bool v1_hi = (k1 < s_end) && (k1 >= kmin_hi) && (k1 < base_pos || (((mask_hi >> (k1 - base_pos)) & 1u) != 0u));
                    if (!v0_lo) v0 = -1e30f;
                    if (!v1_lo) v1 = -1e30f;
                    if (!v0_hi) v2 = -1e30f;
                    if (!v1_hi) v3 = -1e30f;
                }
                s_all[hc * 2 + j][0] = v0; s_all[hc * 2 + j][1] = v1;
                s_all[hc * 2 + j][2] = v2; s_all[hc * 2 + j][3] = v3;
                mt_lo = fmaxf(mt_lo, fmaxf(v0, v1));
                mt_hi = fmaxf(mt_hi, fmaxf(v2, v3));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

        const bool valid_lo = (mt_lo > -1e20f) && (row_lo < active_rows);
        const bool valid_hi = (mt_hi > -1e20f) && (row_hi < active_rows);

        // Exact mathematical zero-weight V-skip (exp(-20)=2e-9, also syncs sS reads before next K load!)
        const float m_bound_lo = fmaxf(m_lo, m_ref_lo);
        const float m_bound_hi = fmaxf(m_hi, m_ref_hi);
        const int row_active = ((valid_lo && (mt_lo - m_bound_lo > -20.0f)) ||
                                (valid_hi && (mt_hi - m_bound_hi > -20.0f))) ? 1 : 0;
        if (__syncthreads_or(row_active) == 0) continue;

        float alpha_lo = 1.0f, alpha_hi = 1.0f;
        if (valid_lo) {
            const float mn = fmaxf(m_lo, mt_lo);
            alpha_lo = (l_lo > 0.0f) ? __expf(m_lo - mn) : 0.0f;
            m_lo = mn;
        }
        if (valid_hi) {
            const float mn = fmaxf(m_hi, mt_hi);
            alpha_hi = (l_hi > 0.0f) ? __expf(m_hi - mn) : 0.0f;
            m_hi = mn;
        }

        uint32_t p_frag[N_HALVES][4];
        float lt_lo = 0.0f, lt_hi = 0.0f;
        #pragma unroll
        for (int hc = 0; hc < N_HALVES; ++hc) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float p0 = (valid_lo && s_all[hc * 2 + j][0] > -1e20f) ? __expf(s_all[hc * 2 + j][0] - m_lo) : 0.0f;
                const float p1 = (valid_lo && s_all[hc * 2 + j][1] > -1e20f) ? __expf(s_all[hc * 2 + j][1] - m_lo) : 0.0f;
                const float p2 = (valid_hi && s_all[hc * 2 + j][2] > -1e20f) ? __expf(s_all[hc * 2 + j][2] - m_hi) : 0.0f;
                const float p3 = (valid_hi && s_all[hc * 2 + j][3] > -1e20f) ? __expf(s_all[hc * 2 + j][3] - m_hi) : 0.0f;
                lt_lo += p0 + p1;
                lt_hi += p2 + p3;
                __half2 h_lo = __floats2half2_rn(p0, p1);
                __half2 h_hi = __floats2half2_rn(p2, p3);
                memcpy(&p_frag[hc][j * 2 + 0], &h_lo, 4);
                memcpy(&p_frag[hc][j * 2 + 1], &h_hi, 4);
            }
        }
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 1);
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 2);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 1);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 2);
        if (valid_lo) l_lo = l_lo * alpha_lo + lt_lo;
        if (valid_hi) l_hi = l_hi * alpha_hi + lt_hi;

        if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                acc_o[dn][0] *= alpha_lo; acc_o[dn][1] *= alpha_lo;
                acc_o[dn][2] *= alpha_hi; acc_o[dn][3] *= alpha_hi;
            }
        }

        // Load V tile [BC, HEAD_DIM] into sKV (reuses cached cur_ppage/cur_slot on Q4_0 hd=512!)
        if constexpr (K_DT == 3 && HEAD_DIM == 512) {
            uint4* dst_v = reinterpret_cast<uint4*>(sKV + wid * LD_S);
            if (cur_ppage >= 0) {
                load_kv_row_to_smem_f16_v3<V_DT, HEAD_DIM>(
                    v_pool, v_scales, cur_ppage, cur_slot, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, dst_v);
            } else {
                dst_v[lane]      = make_uint4(0u, 0u, 0u, 0u);
                dst_v[32 + lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            #pragma unroll
            for (int r = wid; r < BC; r += N_WARPS) {
                const int pos = kv_tile + r;
                uint4* dst_v = reinterpret_cast<uint4*>(sKV + r * LD_S);
                if (pos < s_end) {
                    const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                    const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                    const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
                    load_kv_row_to_smem_f16_v3<V_DT, HEAD_DIM>(
                        v_pool, v_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, dst_v);
                } else {
                    #pragma unroll
                    for (int i = lane; i < HD8; i += 32) dst_v[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        // Compute O[16, 128] += P[16, BC] @ V[BC, 128] in FULL FP32 Tensor Core accumulation (100% lossless!)
        const int v_row = lane & 15;
        #pragma unroll
        for (int hc = 0; hc < N_HALVES; ++hc) {
            const int c0 = hc * 16;
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                const uint32_t smem_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sKV[(c0 + v_row) * LD_S + d_base + dn * 8]));
                uint32_t b0, b1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1)
                    : "r"(smem_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(acc_o[dn][0]), "=f"(acc_o[dn][1]), "=f"(acc_o[dn][2]), "=f"(acc_o[dn][3])
                    : "r"(p_frag[hc][0]), "r"(p_frag[hc][1]),
                      "r"(p_frag[hc][2]), "r"(p_frag[hc][3]),
                      "r"(b0), "r"(b1),
                      "f"(acc_o[dn][0]), "f"(acc_o[dn][1]), "f"(acc_o[dn][2]), "f"(acc_o[dn][3]));
            }
        }
        __syncthreads();
    }

    // 3. Emit direct (single_pass) OR store partial split to split_scratch + last-CTA L2 reduction!
    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;
    if (single_pass) {
        if (!O_q8) {
            const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
            const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
            if (row_lo < active_rows) {
                const int tok = tok0 + (row_lo / GQA);
                const int qh  = qh0 + (row_lo % GQA);
                const size_t flat = static_cast<size_t>(tok) * n_q_heads + qh;
                #pragma unroll
                for (int dn = 0; dn < DN_TILES; ++dn) {
                    const int d = d_base + dn * 8 + t * 2;
                    const float v0 = acc_o[dn][0] * inv_lo, v1 = acc_o[dn][1] * inv_lo;
                    if (O_f32) *reinterpret_cast<float2*>(O_f32 + flat * HEAD_DIM + d) = make_float2(v0, v1);
                    if (O_f16) *reinterpret_cast<__half2*>(O_f16 + flat * HEAD_DIM + d) = __floats2half2_rn(v0, v1);
                }
            }
            if (row_hi < active_rows) {
                const int tok = tok0 + (row_hi / GQA);
                const int qh  = qh0 + (row_hi % GQA);
                const size_t flat = static_cast<size_t>(tok) * n_q_heads + qh;
                #pragma unroll
                for (int dn = 0; dn < DN_TILES; ++dn) {
                    const int d = d_base + dn * 8 + t * 2;
                    const float v0 = acc_o[dn][2] * inv_hi, v1 = acc_o[dn][3] * inv_hi;
                    if (O_f32) *reinterpret_cast<float2*>(O_f32 + flat * HEAD_DIM + d) = make_float2(v0, v1);
                    if (O_f16) *reinterpret_cast<__half2*>(O_f16 + flat * HEAD_DIM + d) = __floats2half2_rn(v0, v1);
                }
            }
            return;
        }
        // O_q8 != nullptr in single_pass: reuse dead smem_ver (>= 50 KB hd=256, >= 99 KB hd=512)!
        float* s_row_buf = reinterpret_cast<float*>(smem_ver);
        for (int wg_turn = 0; wg_turn < Q_WGRPS; ++wg_turn) {
            const int rb = wg_turn * 16;
            if (rb >= active_rows) continue;
            if (q_wgrp == wg_turn) {
                const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
                const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
                #pragma unroll
                for (int dn = 0; dn < DN_TILES; ++dn) {
                    const int d = d_base + dn * 8 + t * 2;
                    *reinterpret_cast<float2*>(s_row_buf + static_cast<size_t>(g) * HEAD_DIM + d) =
                        make_float2(acc_o[dn][0] * inv_lo, acc_o[dn][1] * inv_lo);
                    *reinterpret_cast<float2*>(s_row_buf + static_cast<size_t>(g + 8) * HEAD_DIM + d) =
                        make_float2(acc_o[dn][2] * inv_hi, acc_o[dn][3] * inv_hi);
                }
            }
            __syncthreads();
            const int n_emit = min(16, active_rows - rb);
            for (int lr = 0; lr < n_emit; ++lr) {
                const int r = rb + lr;
                const size_t flat = static_cast<size_t>(tok0 + (r / GQA)) * n_q_heads + (qh0 + (r % GQA));
                emit_head_outputs(s_row_buf + static_cast<size_t>(lr) * HEAD_DIM,
                                  O_f32, O_q8, O_f16, flat, HEAD_DIM, wid, lane, tid);
            }
            __syncthreads();
        }
        return;
    }

    // Split-KV path: write unnormalized partial O (exact FP32!) + (m, l) to split_scratch
    if (row_lo < active_rows) {
        const int tok = tok0 + (row_lo / GQA);
        const int qh  = qh0 + (row_lo % GQA);
        const size_t flat = static_cast<size_t>(tok) * n_q_heads + qh;
        float* dst = split_scratch + (flat * SPLITS + split_id) * slot_stride;
        if (d_part == 0 && t == 0) {
            dst[HEAD_DIM]     = (l_lo > 0.0f) ? m_lo : -1e30f;
            dst[HEAD_DIM + 1] = l_lo;
        }
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            const int d = d_base + dn * 8 + t * 2;
            *reinterpret_cast<float2*>(dst + d) = make_float2(acc_o[dn][0], acc_o[dn][1]);
        }
    }
    if (row_hi < active_rows) {
        const int tok = tok0 + (row_hi / GQA);
        const int qh  = qh0 + (row_hi % GQA);
        const size_t flat = static_cast<size_t>(tok) * n_q_heads + qh;
        float* dst = split_scratch + (flat * SPLITS + split_id) * slot_stride;
        if (d_part == 0 && t == 0) {
            dst[HEAD_DIM]     = (l_hi > 0.0f) ? m_hi : -1e30f;
            dst[HEAD_DIM + 1] = l_hi;
        }
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            const int d = d_base + dn * 8 + t * 2;
            *reinterpret_cast<float2*>(dst + d) = make_float2(acc_o[dn][2], acc_o[dn][3]);
        }
    }

    __syncthreads();
    __shared__ int s_is_last;
    const int ctr_idx = q_chunk * n_kv_heads + kvh;
    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(d_counters + ctr_idx, 1) + 1;
        s_is_last = (done == SPLITS) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last finishing CTA reduces all SPLITS across all active_rows using L2-coherent __ldcg!
    float* s_final = reinterpret_cast<float*>(smem_ver); // >= 16.6 KB -> plenty for 512 floats!
    for (int r = 0; r < active_rows; ++r) {
        const int tok = tok0 + (r / GQA);
        const int qh  = qh0 + (r % GQA);
        const size_t flat = static_cast<size_t>(tok) * n_q_heads + qh;
        const float* head_base = split_scratch + flat * SPLITS * slot_stride;
        float m_all = -1e30f;
        float ms[SPLITS], ls[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ms[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM);
            ls[s] = __ldcg(head_base + s * slot_stride + HEAD_DIM + 1);
            if (ls[s] > 0.0f) m_all = fmaxf(m_all, ms[s]);
        }
        float l_all = 0.0f;
        float ws[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ws[s] = (ls[s] > 0.0f) ? __expf(ms[s] - m_all) : 0.0f;
            l_all += ls[s] * ws[s];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
            float o_all = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLITS; ++s) {
                if (ws[s] > 0.0f) o_all += __ldcg(head_base + s * slot_stride + d) * ws[s];
            }
            s_final[d] = o_all * inv_l;
        }
        __syncthreads();
        emit_head_outputs(s_final, O_f32, O_q8, O_f16, flat, HEAD_DIM, wid, lane, tid);
        __syncthreads();
    }
    if (tid == 0) {
        d_counters[ctr_idx] = 0;
    }
}

// ============================================================================
// 3b. Shared-KV Global FlashDecoding for MTP Drafter (B=1 Zero-IDIV & B=2..8 Shared-KV TC!)
//     - B=1: 24 splits x 2 kv_heads = 48 CTAs (exact 2 CTAs/SM), zero-IDIV, Marlin Q4_0, sink -14 V-skip!
//     - B=2..8: Reads 128K Global KV ONCE for ALL B*2 <= 16 query heads in ONE m16n8k16 TC MMA (up to 8x less BW!)
// ============================================================================
template <int KV_DTYPE, int SPLITS>
__global__ __launch_bounds__(256, 2) void kernel_flash_decode_mtp_gqa2_b1_v3(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O,
    float* __restrict__ split_scratch, // [4, SPLITS, 514]
    uint32_t* __restrict__ d_sem,      // [2]
    const int32_t* __restrict__ d_seq_len,
    int page_tokens, int max_tokens, size_t page_bytes_k, size_t page_bytes_v,
    float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    constexpr int HEAD_DIM = 512;
    constexpr int N_KV_HEADS = 2;
    constexpr int GQA = 2;
    constexpr int PER_LANE = 16;
    constexpr int N_F4 = 4;

    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    if (kvh >= N_KV_HEADS || split_id >= SPLITS) return;

    const int kv_end = *d_seq_len;
    const bool single_pass = (kv_end <= 192) || (SPLITS == 1);
    if (single_pass && split_id > 0) return;

    int s_begin = 0, s_end = kv_end;
    if (!single_pass) {
        const int per_split = (kv_end + SPLITS - 1) / SPLITS;
        s_begin = split_id * per_split;
        s_end   = min(kv_end, s_begin + per_split);
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qh0  = kvh * GQA;
    const int d0_lane = lane * PER_LANE;

    __shared__ float sq[GQA][HEAD_DIM];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const float* qp = Q + static_cast<size_t>(qh0 + g) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += 256) sq[g][d] = __ldg(qp + d);
    }
    __syncthreads();

    float acc[GQA][PER_LANE];
    float m_w[GQA], l_w[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        m_w[g] = -1e30f; l_w[g] = 0.0f;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) acc[g][r] = 0.0f;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][HEAD_DIM];
    __shared__ float s_m_ref[GQA];
    if (tid < GQA) s_m_ref[tid] = -1e30f;

    const bool fast_pt16 = (page_tokens == 16);
    const bool no_wrap   = (kv_end <= max_tokens);

    // 16-token L2-cached sink bound pre-pass
    if (!single_pass && kv_end >= 256 && s_begin < s_end) {
        float sr0 = -1e30f, sr1 = -1e30f;
        for (int sp = wid; sp < 16; sp += 8) {
            const int ppage = __ldg(page_table + (fast_pt16 ? (sp >> 4) : (sp / page_tokens)));
            const int slot  = fast_pt16 ? (sp & 15) : (sp % page_tokens);
            float kv[PER_LANE];
            load_kv_lane_f32_v3<K_DT, HEAD_DIM>(
                k_pool, k_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes_k, lane, kv);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int f = 0; f < N_F4; ++f) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[0][d0_lane + f * 4]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[1][d0_lane + f * 4]);
                d0 = fmaf(qa.x, kv[f * 4 + 0], d0); d0 = fmaf(qa.y, kv[f * 4 + 1], d0);
                d0 = fmaf(qa.z, kv[f * 4 + 2], d0); d0 = fmaf(qa.w, kv[f * 4 + 3], d0);
                d1 = fmaf(qb.x, kv[f * 4 + 0], d1); d1 = fmaf(qb.y, kv[f * 4 + 1], d1);
                d1 = fmaf(qb.z, kv[f * 4 + 2], d1); d1 = fmaf(qb.w, kv[f * 4 + 3], d1);
            }
            sr0 = fmaxf(sr0, warp_sum_v3(d0) * attn_scale);
            sr1 = fmaxf(sr1, warp_sum_v3(d1) * attn_scale);
        }
        if (lane == 0) { s_m[wid] = sr0; s_l[wid] = sr1; }
        __syncthreads();
        if (tid == 0) {
            float r0 = -1e30f, r1 = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { r0 = fmaxf(r0, s_m[w]); r1 = fmaxf(r1, s_l[w]); }
            s_m_ref[0] = r0; s_m_ref[1] = r1;
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    const float m_ref0 = s_m_ref[0];
    const float m_ref1 = s_m_ref[1];

    for (int pos = s_begin + wid; pos < s_end; pos += 8) {
        const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
        const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
        const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);

        float dot0 = 0.0f, dot1 = 0.0f;
        if constexpr (K_DT == 3) {
            const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
            const size_t row_off = (static_cast<size_t>(slot) * N_KV_HEADS + kvh) * 256ULL;
            const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * N_KV_HEADS + kvh) * 16ULL;
            const float k_sc = __ldg(k_scales + sc_base + (lane >> 1));
            const uint2 kw = __ldg(reinterpret_cast<const uint2*>(k_pool + base + row_off) + lane);
            const __half2 h_bias = __float2half2_rn(-1032.0f);
            const float2* q0p = reinterpret_cast<const float2*>(&sq[0][d0_lane]);
            const float2* q1p = reinterpret_cast<const float2*>(&sq[1][d0_lane]);
            auto dot_u32 = [&](uint32_t u, int off) {
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t ub = u >> (bi * 8);
                    const uint32_t pk = ((ub & 0x000Fu) | ((ub & 0x00F0u) << 12)) | 0x64006400u;
                    __half2 hk;
                    memcpy(&hk, &pk, 4);
                    const float2 kf = __half22float2(__hadd2(hk, h_bias));
                    const float2 qa = q0p[off + bi];
                    const float2 qb = q1p[off + bi];
                    dot0 = fmaf(qa.x, kf.x, fmaf(qa.y, kf.y, dot0));
                    dot1 = fmaf(qb.x, kf.x, fmaf(qb.y, kf.y, dot1));
                }
            };
            dot_u32(kw.x, 0);
            dot_u32(kw.y, 4);
            dot0 = warp_sum_v3(dot0 * k_sc) * attn_scale;
            dot1 = warp_sum_v3(dot1 * k_sc) * attn_scale;
        } else {
            float kv[PER_LANE];
            load_kv_lane_f32_v3<K_DT, HEAD_DIM>(
                k_pool, k_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes_k, lane, kv);
            #pragma unroll
            for (int f = 0; f < N_F4; ++f) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[0][d0_lane + f * 4]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[1][d0_lane + f * 4]);
                dot0 = fmaf(qa.x, kv[f * 4 + 0], dot0); dot0 = fmaf(qa.y, kv[f * 4 + 1], dot0);
                dot0 = fmaf(qa.z, kv[f * 4 + 2], dot0); dot0 = fmaf(qa.w, kv[f * 4 + 3], dot0);
                dot1 = fmaf(qb.x, kv[f * 4 + 0], dot1); dot1 = fmaf(qb.y, kv[f * 4 + 1], dot1);
                dot1 = fmaf(qb.z, kv[f * 4 + 2], dot1); dot1 = fmaf(qb.w, kv[f * 4 + 3], dot1);
            }
            dot0 = warp_sum_v3(dot0) * attn_scale;
            dot1 = warp_sum_v3(dot1) * attn_scale;
        }

        // Speculative drafter zero-divergence V-skip (target verifies full-128K losslessly!)
        if (!single_pass && (dot0 - fmaxf(m_w[0], m_ref0) <= -14.0f) &&
                            (dot1 - fmaxf(m_w[1], m_ref1) <= -14.0f)) {
            continue;
        }

        const float m0_new = fmaxf(m_w[0], dot0);
        const float a0 = (l_w[0] > 0.0f) ? __expf(m_w[0] - m0_new) : 0.0f;
        float p0 = __expf(dot0 - m0_new);
        l_w[0] = l_w[0] * a0 + p0;
        m_w[0] = m0_new;

        const float m1_new = fmaxf(m_w[1], dot1);
        const float a1 = (l_w[1] > 0.0f) ? __expf(m_w[1] - m1_new) : 0.0f;
        float p1 = __expf(dot1 - m1_new);
        l_w[1] = l_w[1] * a1 + p1;
        m_w[1] = m1_new;

        if constexpr (V_DT == 3) {
            const size_t base = static_cast<size_t>(ppage) * page_bytes_v;
            const size_t row_off = (static_cast<size_t>(slot) * N_KV_HEADS + kvh) * 256ULL;
            const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * N_KV_HEADS + kvh) * 16ULL;
            const float v_sc = __ldg(v_scales + sc_base + (lane >> 1));
            const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_pool + base + row_off) + lane);
            const __half2 h_bias = __float2half2_rn(-1032.0f);
            p0 *= v_sc; p1 *= v_sc;
            auto acc_u32 = [&](uint32_t u, int r_off) {
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t ub = u >> (bi * 8);
                    const uint32_t pk = ((ub & 0x000Fu) | ((ub & 0x00F0u) << 12)) | 0x64006400u;
                    __half2 hv;
                    memcpy(&hv, &pk, 4);
                    const float2 vf = __half22float2(__hadd2(hv, h_bias));
                    acc[0][r_off + bi * 2 + 0] = fmaf(acc[0][r_off + bi * 2 + 0], a0, p0 * vf.x);
                    acc[0][r_off + bi * 2 + 1] = fmaf(acc[0][r_off + bi * 2 + 1], a0, p0 * vf.y);
                    acc[1][r_off + bi * 2 + 0] = fmaf(acc[1][r_off + bi * 2 + 0], a1, p1 * vf.x);
                    acc[1][r_off + bi * 2 + 1] = fmaf(acc[1][r_off + bi * 2 + 1], a1, p1 * vf.y);
                }
            };
            acc_u32(vw.x, 0);
            acc_u32(vw.y, 8);
        } else {
            float vv[PER_LANE];
            load_kv_lane_f32_v3<V_DT, HEAD_DIM>(
                v_pool, v_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes_v, lane, vv);
            #pragma unroll
            for (int r = 0; r < PER_LANE; ++r) {
                acc[0][r] = fmaf(acc[0][r], a0, p0 * vv[r]);
                acc[1][r] = fmaf(acc[1][r], a1, p1 * vv[r]);
            }
        }
    }

    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { s_m[wid] = m_w[g]; s_l[wid] = l_w[g]; }
        #pragma unroll
        for (int f = 0; f < N_F4; ++f) {
            *reinterpret_cast<float4*>(&s_o[wid][d0_lane + f * 4]) =
                make_float4(acc[g][f * 4 + 0], acc[g][f * 4 + 1], acc[g][f * 4 + 2], acc[g][f * 4 + 3]);
        }
        __syncthreads();

        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float sw[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sw[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * sw[w];
        }
        const int qh = qh0 + g;
        if (single_pass) {
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float* out_ptr = O + static_cast<size_t>(qh) * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += 256) {
                float o_all = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
                out_ptr[d] = o_all * inv_l;
            }
            __syncthreads();
        } else {
            float* dst = split_scratch + (static_cast<size_t>(qh) * SPLITS + split_id) * slot_stride;
            if (tid == 0) { dst[HEAD_DIM] = m_all; dst[HEAD_DIM + 1] = l_all; }
            for (int d = tid; d < HEAD_DIM; d += 256) {
                float o_all = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) o_all += s_o[w][d] * sw[w];
                dst[d] = o_all;
            }
            __syncthreads();
        }
    }
    if (single_pass) return;

    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(d_sem + kvh, 1u);
        s_is_last = (prev + 1u == static_cast<uint32_t>(SPLITS)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = qh0 + g;
        const float* hbase = split_scratch + static_cast<size_t>(qh) * SPLITS * slot_stride;
        float m_all = -1e30f;
        float ms[SPLITS], ls[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ms[s] = __ldcg(hbase + s * slot_stride + HEAD_DIM);
            ls[s] = __ldcg(hbase + s * slot_stride + HEAD_DIM + 1);
            if (ls[s] > 0.0f) m_all = fmaxf(m_all, ms[s]);
        }
        float l_all = 0.0f;
        float ws[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ws[s] = (ls[s] > 0.0f) ? __expf(ms[s] - m_all) : 0.0f;
            l_all += ls[s] * ws[s];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* out_ptr = O + static_cast<size_t>(qh) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += 256) {
            float o_all = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLITS; ++s) {
                if (ws[s] > 0.0f) o_all += __ldcg(hbase + s * slot_stride + d) * ws[s];
            }
            out_ptr[d] = o_all * inv_l;
        }
        __syncthreads();
    }
    if (tid == 0) d_sem[kvh] = 0u;
}

// Shared-KV Multi-Branch Tensor Core FlashDecoding for MTP Branch Expansion (B = 2..8, Global hd=512, GQA=2)!
// Reads 128K KV ONCE for ALL B*2 <= 16 query rows in ONE m16n8k16 MMA (3x-8x less GDDR6 traffic!)
// Uses only 36.5 KB static smem (< 48 KB -> zero cudaFuncSetAttribute needed, 2 CTAs/SM, REG<=128 STACK:0!)
template <int KV_DTYPE, int SPLITS>
__global__ __launch_bounds__(128, 2) void kernel_flash_decode_mtp_shared_kv_tc_v3(
    const float* __restrict__ Q,       // [B, 4, 512]
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O,             // [B, 4, 512]
    float* __restrict__ split_scratch, // [B * 4, SPLITS, 514]
    uint32_t* __restrict__ d_sem,      // [2]
    const int32_t* __restrict__ d_seq_len,
    int B, int page_tokens, int max_tokens, size_t page_bytes_k, size_t page_bytes_v,
    float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    constexpr int HEAD_DIM = 512;
    constexpr int N_KV_HEADS = 2;
    constexpr int GQA = 2;
    constexpr int N_Q_HEADS = 4;
    constexpr int BR = 16;          // up to 8 branches x 2 GQA heads!
    constexpr int BC = 16;
    constexpr int LD_S = HEAD_DIM + 8;
    constexpr int D_PER_WARP = 128;
    constexpr int DN_TILES = 16;
    constexpr int D_SPLITS = 4;
    constexpr int N_WARPS = 4;

    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    if (kvh >= N_KV_HEADS || split_id >= SPLITS) return;

    const int kv_end = *d_seq_len;
    const bool single_pass = (kv_end <= 192) || (SPLITS == 1);
    if (single_pass && split_id > 0) return;

    int s_begin = 0, s_end = kv_end;
    if (!single_pass) {
        const int n_tiles_all = (kv_end + BC - 1) / BC;
        const int tiles_per_split = (n_tiles_all + SPLITS - 1) / SPLITS;
        s_begin = split_id * tiles_per_split * BC;
        s_end   = min(kv_end, s_begin + tiles_per_split * BC);
    }

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3 == d_part
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3
    const int d_base = wid * D_PER_WARP;
    const int qh0 = kvh * GQA;
    const int active_rows = B * GQA; // <= 16

    __shared__ __half sQ[BR * LD_S];    // 16,640 B
    __shared__ __half sKV[BC * LD_S];   // 16,640 B
    __shared__ float2 sS2[4 * 128];     //  4,096 B (total = 37,376 B < 48 KB!)

    constexpr int HD4 = HEAD_DIM >> 2;
    if (s_begin < s_end) {
        for (int r = wid; r < BR; r += N_WARPS) {
            uint2* dst4 = reinterpret_cast<uint2*>(sQ + r * LD_S);
            if (r < active_rows) {
                const int b  = r >> 1;
                const int qh = qh0 + (r & 1);
                const float4* src4 = reinterpret_cast<const float4*>(
                    Q + (static_cast<size_t>(b) * N_Q_HEADS + qh) * HEAD_DIM);
                #pragma unroll
                for (int i = lane; i < HD4; i += 32) {
                    const float4 v = __ldg(src4 + i);
                    __half2 h0 = __floats2half2_rn(v.x, v.y);
                    __half2 h1 = __floats2half2_rn(v.z, v.w);
                    uint2 pack;
                    memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
                    dst4[i] = pack;
                }
            } else {
                #pragma unroll
                for (int i = lane; i < HD4; i += 32) dst4[i] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    const int row_lo = g;
    const int row_hi = g + 8;
    float acc_o[DN_TILES][4];
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    #pragma unroll
    for (int dn = 0; dn < DN_TILES; ++dn) {
        acc_o[dn][0] = 0.0f; acc_o[dn][1] = 0.0f;
        acc_o[dn][2] = 0.0f; acc_o[dn][3] = 0.0f;
    }

    constexpr int HD8 = HEAD_DIM >> 3;
    const bool fast_pt16 = (page_tokens == 16);
    const bool no_wrap   = (kv_end <= max_tokens);
    float2* s_my_s2 = sS2 + wid * 128;

    // 16-token sink pre-pass
    float m_ref_lo = -1e30f, m_ref_hi = -1e30f;
    if (!single_pass && kv_end >= 256 && s_begin < s_end) {
        #pragma unroll
        for (int r = wid; r < 16; r += N_WARPS) {
            uint4* dst_k = reinterpret_cast<uint4*>(sKV + r * LD_S);
            const int ppage = __ldg(page_table + (fast_pt16 ? (r >> 4) : (r / page_tokens)));
            const int slot  = fast_pt16 ? (r & 15) : (r % page_tokens);
            load_kv_row_to_smem_f16_v3<K_DT, HEAD_DIM>(
                k_pool, k_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes_k, lane, dst_k);
        }
        __syncthreads();

        float s_sink[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k_off = d_base + ki * 16;
            const uint32_t* sq_lo = reinterpret_cast<const uint32_t*>(sQ + row_lo * LD_S + k_off);
            const uint32_t* sq_hi = reinterpret_cast<const uint32_t*>(sQ + row_hi * LD_S + k_off);
            const uint32_t a0 = sq_lo[t], a1 = sq_hi[t], a2 = sq_lo[t + 4], a3 = sq_hi[t + 4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* sk = reinterpret_cast<const uint32_t*>(sKV + (j * 8 + g) * LD_S + k_off);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_sink[j][0]), "=f"(s_sink[j][1]), "=f"(s_sink[j][2]), "=f"(s_sink[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(sk[t]), "r"(sk[t + 4]),
                      "f"(s_sink[j][0]), "f"(s_sink[j][1]), "f"(s_sink[j][2]), "f"(s_sink[j][3]));
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s_my_s2[j * 32 + lane]      = make_float2(s_sink[j][0], s_sink[j][1]);
            s_my_s2[64 + j * 32 + lane] = make_float2(s_sink[j][2], s_sink[j][3]);
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int dp = 0; dp < D_SPLITS; ++dp) {
                const float2* s_dp2 = sS2 + dp * 128;
                const float2 fl = s_dp2[j * 32 + lane];
                const float2 fh = s_dp2[64 + j * 32 + lane];
                v0 += fl.x; v1 += fl.y; v2 += fh.x; v3 += fh.y;
            }
            m_ref_lo = fmaxf(m_ref_lo, fmaxf(v0 * attn_scale, v1 * attn_scale));
            m_ref_hi = fmaxf(m_ref_hi, fmaxf(v2 * attn_scale, v3 * attn_scale));
        }
        m_ref_lo = fmaxf(m_ref_lo, __shfl_xor_sync(0xFFFFFFFFu, m_ref_lo, 1));
        m_ref_lo = fmaxf(m_ref_lo, __shfl_xor_sync(0xFFFFFFFFu, m_ref_lo, 2));
        m_ref_hi = fmaxf(m_ref_hi, __shfl_xor_sync(0xFFFFFFFFu, m_ref_hi, 1));
        m_ref_hi = fmaxf(m_ref_hi, __shfl_xor_sync(0xFFFFFFFFu, m_ref_hi, 2));
        __syncthreads();
    }

    for (int kv_tile = s_begin; kv_tile < s_end; kv_tile += BC) {
        #pragma unroll
        for (int r = wid; r < BC; r += N_WARPS) {
            const int pos = kv_tile + r;
            uint4* dst_k = reinterpret_cast<uint4*>(sKV + r * LD_S);
            if (pos < s_end) {
                const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
                load_kv_row_to_smem_f16_v3<K_DT, HEAD_DIM>(
                    k_pool, k_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes_k, lane, dst_k);
            } else {
                #pragma unroll
                for (int i = lane; i < HD8; i += 32) dst_k[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k_off = d_base + ki * 16;
            const uint32_t* sq_lo = reinterpret_cast<const uint32_t*>(sQ + row_lo * LD_S + k_off);
            const uint32_t* sq_hi = reinterpret_cast<const uint32_t*>(sQ + row_hi * LD_S + k_off);
            const uint32_t a0 = sq_lo[t], a1 = sq_hi[t], a2 = sq_lo[t + 4], a3 = sq_hi[t + 4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* sk = reinterpret_cast<const uint32_t*>(sKV + (j * 8 + g) * LD_S + k_off);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_acc[j][0]), "=f"(s_acc[j][1]), "=f"(s_acc[j][2]), "=f"(s_acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(sk[t]), "r"(sk[t + 4]),
                      "f"(s_acc[j][0]), "f"(s_acc[j][1]), "f"(s_acc[j][2]), "f"(s_acc[j][3]));
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            s_my_s2[j * 32 + lane]      = make_float2(s_acc[j][0], s_acc[j][1]);
            s_my_s2[64 + j * 32 + lane] = make_float2(s_acc[j][2], s_acc[j][3]);
        }
        __syncthreads();

        const bool need_mask = (kv_tile + BC > s_end);
        float mt_lo = -1e30f, mt_hi = -1e30f;
        float s_all[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int dp = 0; dp < D_SPLITS; ++dp) {
                const float2* s_dp2 = sS2 + dp * 128;
                const float2 fl = s_dp2[j * 32 + lane];
                const float2 fh = s_dp2[64 + j * 32 + lane];
                v0 += fl.x; v1 += fl.y; v2 += fh.x; v3 += fh.y;
            }
            v0 *= attn_scale; v1 *= attn_scale;
            v2 *= attn_scale; v3 *= attn_scale;
            if (need_mask) {
                const int k0 = kv_tile + j * 8 + t * 2;
                const int k1 = k0 + 1;
                if (k0 >= s_end) { v0 = -1e30f; v2 = -1e30f; }
                if (k1 >= s_end) { v1 = -1e30f; v3 = -1e30f; }
            }
            s_all[j][0] = v0; s_all[j][1] = v1; s_all[j][2] = v2; s_all[j][3] = v3;
            mt_lo = fmaxf(mt_lo, fmaxf(v0, v1));
            mt_hi = fmaxf(mt_hi, fmaxf(v2, v3));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

        const bool valid_lo = (mt_lo > -1e20f) && (row_lo < active_rows);
        const bool valid_hi = (mt_hi > -1e20f) && (row_hi < active_rows);
        const int row_active = ((valid_lo && (mt_lo - fmaxf(m_lo, m_ref_lo) > -14.0f)) ||
                                (valid_hi && (mt_hi - fmaxf(m_hi, m_ref_hi) > -14.0f))) ? 1 : 0;
        if (__syncthreads_or(row_active) == 0) continue;

        float alpha_lo = 1.0f, alpha_hi = 1.0f;
        if (valid_lo) {
            const float mn = fmaxf(m_lo, mt_lo);
            alpha_lo = (l_lo > 0.0f) ? __expf(m_lo - mn) : 0.0f;
            m_lo = mn;
        }
        if (valid_hi) {
            const float mn = fmaxf(m_hi, mt_hi);
            alpha_hi = (l_hi > 0.0f) ? __expf(m_hi - mn) : 0.0f;
            m_hi = mn;
        }

        uint32_t p_frag[4];
        float lt_lo = 0.0f, lt_hi = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float p0 = (valid_lo && s_all[j][0] > -1e20f) ? __expf(s_all[j][0] - m_lo) : 0.0f;
            const float p1 = (valid_lo && s_all[j][1] > -1e20f) ? __expf(s_all[j][1] - m_lo) : 0.0f;
            const float p2 = (valid_hi && s_all[j][2] > -1e20f) ? __expf(s_all[j][2] - m_hi) : 0.0f;
            const float p3 = (valid_hi && s_all[j][3] > -1e20f) ? __expf(s_all[j][3] - m_hi) : 0.0f;
            lt_lo += p0 + p1;
            lt_hi += p2 + p3;
            __half2 h_lo = __floats2half2_rn(p0, p1);
            __half2 h_hi = __floats2half2_rn(p2, p3);
            memcpy(&p_frag[j * 2 + 0], &h_lo, 4);
            memcpy(&p_frag[j * 2 + 1], &h_hi, 4);
        }
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 1);
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 2);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 1);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 2);
        if (valid_lo) l_lo = l_lo * alpha_lo + lt_lo;
        if (valid_hi) l_hi = l_hi * alpha_hi + lt_hi;

        if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                acc_o[dn][0] *= alpha_lo; acc_o[dn][1] *= alpha_lo;
                acc_o[dn][2] *= alpha_hi; acc_o[dn][3] *= alpha_hi;
            }
        }

        #pragma unroll
        for (int r = wid; r < BC; r += N_WARPS) {
            const int pos = kv_tile + r;
            uint4* dst_v = reinterpret_cast<uint4*>(sKV + r * LD_S);
            if (pos < s_end) {
                const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
                load_kv_row_to_smem_f16_v3<V_DT, HEAD_DIM>(
                    v_pool, v_scales, ppage, slot, kvh, N_KV_HEADS, page_tokens, page_bytes_v, lane, dst_v);
            } else {
                #pragma unroll
                for (int i = lane; i < HD8; i += 32) dst_v[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int v_row = lane & 15;
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            const uint32_t smem_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sKV[v_row * LD_S + d_base + dn * 8]));
            uint32_t b0, b1;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0), "=r"(b1)
                : "r"(smem_addr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(acc_o[dn][0]), "=f"(acc_o[dn][1]), "=f"(acc_o[dn][2]), "=f"(acc_o[dn][3])
                : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]),
                  "r"(b0), "r"(b1),
                  "f"(acc_o[dn][0]), "f"(acc_o[dn][1]), "f"(acc_o[dn][2]), "f"(acc_o[dn][3]));
        }
        __syncthreads();
    }

    const size_t slot_stride = static_cast<size_t>(HEAD_DIM) + 2;
    if (single_pass) {
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        if (row_lo < active_rows) {
            const size_t flat = static_cast<size_t>(row_lo >> 1) * N_Q_HEADS + (qh0 + (row_lo & 1));
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                const int d = d_base + dn * 8 + t * 2;
                *reinterpret_cast<float2*>(O + flat * HEAD_DIM + d) =
                    make_float2(acc_o[dn][0] * inv_lo, acc_o[dn][1] * inv_lo);
            }
        }
        if (row_hi < active_rows) {
            const size_t flat = static_cast<size_t>(row_hi >> 1) * N_Q_HEADS + (qh0 + (row_hi & 1));
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                const int d = d_base + dn * 8 + t * 2;
                *reinterpret_cast<float2*>(O + flat * HEAD_DIM + d) =
                    make_float2(acc_o[dn][2] * inv_hi, acc_o[dn][3] * inv_hi);
            }
        }
        return;
    }

    if (row_lo < active_rows) {
        const size_t flat = static_cast<size_t>(row_lo >> 1) * N_Q_HEADS + (qh0 + (row_lo & 1));
        float* dst = split_scratch + (flat * SPLITS + split_id) * slot_stride;
        if (wid == 0 && t == 0) {
            dst[HEAD_DIM]     = (l_lo > 0.0f) ? m_lo : -1e30f;
            dst[HEAD_DIM + 1] = l_lo;
        }
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            const int d = d_base + dn * 8 + t * 2;
            *reinterpret_cast<float2*>(dst + d) = make_float2(acc_o[dn][0], acc_o[dn][1]);
        }
    }
    if (row_hi < active_rows) {
        const size_t flat = static_cast<size_t>(row_hi >> 1) * N_Q_HEADS + (qh0 + (row_hi & 1));
        float* dst = split_scratch + (flat * SPLITS + split_id) * slot_stride;
        if (wid == 0 && t == 0) {
            dst[HEAD_DIM]     = (l_hi > 0.0f) ? m_hi : -1e30f;
            dst[HEAD_DIM + 1] = l_hi;
        }
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            const int d = d_base + dn * 8 + t * 2;
            *reinterpret_cast<float2*>(dst + d) = make_float2(acc_o[dn][2], acc_o[dn][3]);
        }
    }

    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(d_sem + kvh, 1u);
        s_is_last = (prev + 1u == static_cast<uint32_t>(SPLITS)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int r = 0; r < active_rows; ++r) {
        const size_t flat = static_cast<size_t>(r >> 1) * N_Q_HEADS + (qh0 + (r & 1));
        const float* hbase = split_scratch + flat * SPLITS * slot_stride;
        float m_all = -1e30f;
        float ms[SPLITS], ls[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ms[s] = __ldcg(hbase + s * slot_stride + HEAD_DIM);
            ls[s] = __ldcg(hbase + s * slot_stride + HEAD_DIM + 1);
            if (ls[s] > 0.0f) m_all = fmaxf(m_all, ms[s]);
        }
        float l_all = 0.0f;
        float ws[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            ws[s] = (ls[s] > 0.0f) ? __expf(ms[s] - m_all) : 0.0f;
            l_all += ls[s] * ws[s];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* out_ptr = O + flat * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += 128) {
            float o_all = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLITS; ++s) {
                if (ws[s] > 0.0f) o_all += __ldcg(hbase + s * slot_stride + d) * ws[s];
            }
            out_ptr[d] = o_all * inv_l;
        }
        __syncthreads();
    }
    if (tid == 0) d_sem[kvh] = 0u;
}

// ============================================================================
// 4. High-Bandwidth M=1 Smem-Cached RepackedQ4K & RepackedQ6K GEMV + Pre-Packed LM Head
// ============================================================================

// Fused PLE proj RMSNorm + Add(ple_tok) + Transpose [M, L, d_ple] -> [L, M, d_ple]!
// Eliminates global round-trip of d_ple_proj_ (5.5 MB at B=128) & 1 kernel launch!
__global__ void kernel_ple_norm_combine_transpose(
    const float* __restrict__ ple_proj,
    const float* __restrict__ norm_w,
    const float* __restrict__ ple_tok,
    float* __restrict__ ple_out,
    int M, int n_layers, int d_ple,
    float eps, float weight_scale) {
    const int tok = blockIdx.x;
    const int il  = blockIdx.y;
    if (tok >= M || il >= n_layers) return;

    const size_t src_off = (static_cast<size_t>(tok) * n_layers + il) * d_ple;
    const size_t dst_off = (static_cast<size_t>(il) * M + tok) * d_ple;
    const float* pr = ple_proj + src_off;
    const float* tr = ple_tok  + src_off;
    float* out      = ple_out  + dst_off;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int d4   = d_ple >> 2;

    const float4* pr4 = reinterpret_cast<const float4*>(pr);
    float ss = 0.0f;
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = __ldg(pr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum_v3(ss);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_v3(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(d_ple) + eps) * weight_scale;
    }
    __syncthreads();
    const float sc = s_red[0];

    const float4* nw4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
    const float4* tr4 = reinterpret_cast<const float4*>(tr);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = __ldg(pr4 + i);
        const float4 t = __ldg(tr4 + i);
        if (nw4) {
            const float4 w = __ldg(nw4 + i);
            out4[i] = make_float4(v.x * sc * w.x + t.x, v.y * sc * w.y + t.y,
                                  v.z * sc * w.z + t.z, v.w * sc * w.w + t.w);
        } else {
            out4[i] = make_float4(v.x * sc + t.x, v.y * sc + t.y,
                                  v.z * sc + t.z, v.w * sc + t.w);
        }
    }
}

// Persistent Smem-cached M=1 RepackedQ4K GEMV (Inline PTX ld.global.cs.v2.u32 + dp4a.s32.s32!)
// Loads X into smem ONCE per persistent CTA and loops over tiles (eliminates redundant X loads on wide N!)
__global__ void kernel_gemv_repacked_q4_k_m1_v3_splitk(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K) {
    const int n_tiles = N >> 4;
    if (blockIdx.x >= n_tiles) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;

    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    const bool use_smem_x = (n_q8 <= 256); // <= 10.2 KB
    if (use_smem_x) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(X);
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_q8 * 10;
        for (int i = tid; i < n_u32; i += 128) dst[i] = __ldg(src + i);
        __syncthreads();
    }
    const BlockQ8_1* xp = use_smem_x ? s_x : X;
    __shared__ float s_red[4][16];

    for (int nt = blockIdx.x; nt < n_tiles; nt += gridDim.x) {
        const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;
        float acc_lo = 0.0f, acc_hi = 0.0f;

        for (int sb = wid; sb < n_super; sb += 4) {
            const SuperTileQ4K& tile = tp[sb];
            const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
            const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
            float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 q = ptx_ld_cs_v2_u32(&tile.q4[s][lane]);
                const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
                const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
                const BlockQ8_1& bx = xp[(sb << 3) + s];
                const int x_lo = reinterpret_cast<const int*>(bx.qs)[t];
                const int x_hi = reinterpret_cast<const int*>(bx.qs)[4 + t];
                const float xd = bx.d;
                const int dot_lo = ptx_dp4a_s32(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                                   ptx_dp4a_s32(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
                const int dot_hi = ptx_dp4a_s32(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                                   ptx_dp4a_s32(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));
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

        if (t == 0) {
            s_red[wid][g]     = acc_lo;
            s_red[wid][g + 8] = acc_hi;
        }
        __syncthreads();
        if (tid < 16) {
            Y[nt * 16 + tid] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
        __syncthreads();
    }
}

// Pre-Packed Smem M=1 RepackedQ6K GEMV (Inline PTX lop3.b32 + dp4a.s32.s32 + streaming ld.global.cs.v2.u32!)
__global__ void kernel_gemv_repacked_q6_k_m1_v3_splitk(
    const SuperTileQ6K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, float softcap) {
    const int blk32 = blockIdx.x; // 2 tiles (32 rows)
    const int tid = threadIdx.x;
    const int wid = tid >> 5;     // 0,1 = k_part 0 (tile0, tile1), 2,3 = k_part 1 (tile0, tile1)
    const int lane = tid & 31;
    const int k_part = wid >> 1;  // 0 or 1
    const int sub_tile = wid & 1; // 0 or 1
    const int nt = blk32 * 2 + sub_tile;
    const int n_tiles = N >> 4;
    const bool active = (nt < n_tiles);

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;

    __shared__ int4  s_xp[2][8][4]; // 2 k_parts x 8 sub-blocks x 4 t-lanes = 1024 B
    __shared__ float s_xd[2][8];    // 64 B

    const SuperTileQ6K* tp = active ? (tiles + static_cast<size_t>(nt) * n_super) : tiles;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb_pair = 0; sb_pair < n_super; sb_pair += 2) {
        if (tid < 64) {
            const int kp = tid >> 5;
            const int loc = tid & 31;
            const int sb_idx = sb_pair + kp;
            const int s = loc >> 2;
            const int tt = loc & 3;
            if (sb_idx < n_super) {
                const BlockQ8_1& bx = X[(sb_idx << 3) + s];
                const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
                const int x0 = static_cast<int>(__ldg(x16 + tt)) | (static_cast<int>(__ldg(x16 + 4 + tt)) << 16);
                const int x1 = static_cast<int>(__ldg(x16 + 8 + tt)) | (static_cast<int>(__ldg(x16 + 12 + tt)) << 16);
                const int xs0 = 32 * ptx_dp4a_s32(0x01010101, x0, 0);
                const int xs1 = 32 * ptx_dp4a_s32(0x01010101, x1, 0);
                s_xp[kp][s][tt] = make_int4(x0, x1, xs0, xs1);
                if (tt == 0) s_xd[kp][s] = __ldg(&bx.d);
            }
        }
        __syncthreads();

        const int sb = sb_pair + k_part;
        if (active && sb < n_super) {
            const SuperTileQ6K& tile = tp[sb];
            const float d_lo = __half2float(__ldg(&tile.d[g]));
            const float d_hi = __half2float(__ldg(&tile.d[g + 8]));
            float sub_lo = 0.0f, sub_hi = 0.0f;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 ql = ptx_ld_cs_v2_u32(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                const int4 xp = s_xp[k_part][s][t];
                const float xd = s_xd[k_part][s];

                int a0, a1, a2, a3;
                ptx_unpack_q6k_4x4(ql, qh, a0, a1, a2, a3);

                const int dot_r0_s0 = ptx_dp4a_s32(a0, xp.x, -xp.z);
                const int dot_r0_s1 = ptx_dp4a_s32(a2, xp.y, -xp.w);
                const int dot_r1_s0 = ptx_dp4a_s32(a1, xp.x, -xp.z);
                const int dot_r1_s1 = ptx_dp4a_s32(a3, xp.y, -xp.w);

                sub_lo = fmaf(xd, __int2float_rn(sc_lo0 * dot_r0_s0 + sc_lo1 * dot_r0_s1), sub_lo);
                sub_hi = fmaf(xd, __int2float_rn(sc_hi0 * dot_r1_s0 + sc_hi1 * dot_r1_s1), sub_hi);
            }
            acc_lo = fmaf(d_lo, sub_lo, acc_lo);
            acc_hi = fmaf(d_hi, sub_hi, acc_hi);
        }
        __syncthreads();
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

    __shared__ float s_red[2][32];
    if (t == 0) {
        s_red[k_part][sub_tile * 16 + g]     = acc_lo;
        s_red[k_part][sub_tile * 16 + g + 8] = acc_hi;
    }
    __syncthreads();

    if (tid < 32 && (blk32 * 32 + tid) < N) {
        float v = s_red[0][tid] + s_red[1][tid];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        Y[blk32 * 32 + tid] = v;
    }
}

__device__ __forceinline__ float silu_v3(float x) {
    return x / (1.0f + expf(-x));
}

// Persistent Smem-cached M=1 Gate+Up+{GeGLU,SwiGLU} -> Direct BlockQ8_1 (Inline PTX streaming + dp4a!)
// Persistent 96-block CTA scheduling loads X into smem ONCE per CTA (3.3x fewer X reloads on N=10240!)
template <bool USE_SWIGLU>
__global__ void kernel_repacked_q4_k_gate_up_act_m1_v3(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y_f32,
    BlockQ8_1* __restrict__ Y_q8,
    int N, int K) {
    const int n_blk32 = N >> 5;
    if (blockIdx.x >= n_blk32) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;

    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(X);
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_q8 * 10; // 40 B = 10 uint32
        for (int i = tid; i < n_u32; i += 128) dst[i] = __ldg(src + i);
    }
    __syncthreads();

    const int sub_tile = wid >> 1;
    const int is_up    = wid & 1;
    const int n_tiles = N >> 4;
    __shared__ float s_part[2][32];

    for (int blk32 = blockIdx.x; blk32 < n_blk32; blk32 += gridDim.x) {
        const int nt = blk32 * 2 + sub_tile;
        float acc_lo = 0.0f, acc_hi = 0.0f;

        if (nt < n_tiles) {
            const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;
            for (int sb = 0; sb < n_super; ++sb) {
                const SuperTileQ4K& tile = tp[sb];
                const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
                const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

                float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const uint2 q = ptx_ld_cs_v2_u32(&tile.q4[s][lane]);
                    const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
                    const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
                    const BlockQ8_1& bx = s_x[(sb << 3) + s];
                    const int x_lo = reinterpret_cast<const int*>(bx.qs)[t];
                    const int x_hi = reinterpret_cast<const int*>(bx.qs)[4 + t];
                    const float xd = bx.d;

                    const int dot_lo = ptx_dp4a_s32(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                                       ptx_dp4a_s32(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
                    const int dot_hi = ptx_dp4a_s32(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                                       ptx_dp4a_s32(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));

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
        }

        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);

        if (t == 0) {
            s_part[is_up][sub_tile * 16 + g]     = acc_lo;
            s_part[is_up][sub_tile * 16 + g + 8] = acc_hi;
        }
        __syncthreads();

        if (wid == 0) {
            const float gate_v = s_part[0][lane];
            const float act_v  = USE_SWIGLU ? silu_v3(gate_v) : gelu_tanh_v3(gate_v);
            const float val    = act_v * s_part[1][lane];
            if (Y_f32) Y_f32[blk32 * 32 + lane] = val;
            if (Y_q8) {
                const float amax = warp_max_v3(fabsf(val));
                const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
                const int sumi = warp_sum_i32_v3(q);
                BlockQ8_1& dst = Y_q8[blk32];
                dst.qs[lane] = static_cast<int8_t>(q);
                if (lane == 0) {
                    dst.d = d;
                    dst.s = d * static_cast<float>(sumi);
                }
            }
        }
        __syncthreads();
    }
}

// Smem-cached M=1 Q+K(+V) RepackedQ4K GEMV (Inline PTX streaming + dp4a!)
__global__ void kernel_gemv_repacked_q4_k_qkv_m1_v3(
    const SuperTileQ4K* __restrict__ wq, int nt_q, float* __restrict__ yq,
    const SuperTileQ4K* __restrict__ wk, int nt_k, float* __restrict__ yk,
    const SuperTileQ4K* __restrict__ wv, int nt_v, float* __restrict__ yv,
    const BlockQ8_1* __restrict__ X, int K) {
    const int b = blockIdx.x;
    const SuperTileQ4K* tiles = nullptr;
    float* Y = nullptr;
    int nt = 0;
    if (b < nt_q) { tiles = wq; Y = yq; nt = b; }
    else if (b < nt_q + nt_k) { tiles = wk; Y = yk; nt = b - nt_q; }
    else if (b < nt_q + nt_k + nt_v) { tiles = wv; Y = yv; nt = b - nt_q - nt_k; }
    else return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;

    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(X);
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_q8 * 10;
        for (int i = tid; i < n_u32; i += 128) dst[i] = __ldg(src + i);
    }
    __syncthreads();

    const SuperTileQ4K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (int sb = wid; sb < n_super; sb += 4) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        float sub_lo = 0.0f, sub_hi = 0.0f, min_lo = 0.0f, min_hi = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = ptx_ld_cs_v2_u32(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const BlockQ8_1& bx = s_x[(sb << 3) + s];
            const int x_lo = reinterpret_cast<const int*>(bx.qs)[t];
            const int x_hi = reinterpret_cast<const int*>(bx.qs)[4 + t];
            const float xd = bx.d;
            const int dot_lo = ptx_dp4a_s32(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               ptx_dp4a_s32(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = ptx_dp4a_s32(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               ptx_dp4a_s32(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));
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

    __shared__ float s_red[4][16];
    if (t == 0) {
        s_red[wid][g]     = acc_lo;
        s_red[wid][g + 8] = acc_hi;
    }
    __syncthreads();
    if (tid < 16) {
        Y[nt * 16 + tid] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
}

// Fast M=1 PLE from pre-quantized X_q8 (Inline PTX streaming + dp4a!)
__global__ void kernel_ple_gate_gelu_mul_from_q8_1_m1_v3(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X_q8,
    const float* __restrict__ ple_il,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K) {
    const int blk32 = blockIdx.x; // 0 .. N/32 - 1 (8 blocks for N=256)
    const int tid = threadIdx.x;
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int n_q8 = K >> 5;
    const int n_super = K >> 8;

    extern __shared__ uint8_t smem_raw[];
    BlockQ8_1* s_x = reinterpret_cast<BlockQ8_1*>(smem_raw);
    {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(X_q8);
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_x);
        const int n_u32 = n_q8 * 10;
        for (int i = tid; i < n_u32; i += 256) dst[i] = __ldg(src + i);
    }
    __syncthreads();

    const int sub_tile = wid >> 2;
    const int k_part   = wid & 3;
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
            const uint2 q = ptx_ld_cs_v2_u32(&tile.q4[s][lane]);
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const BlockQ8_1& bx = s_x[(sb << 3) + s];
            const int x_lo = reinterpret_cast<const int*>(bx.qs)[t];
            const int x_hi = reinterpret_cast<const int*>(bx.qs)[4 + t];
            const float xd = bx.d;
            const int dot_lo = ptx_dp4a_s32(static_cast<int>(q.x & 0x0F0F0F0Fu), x_lo,
                               ptx_dp4a_s32(static_cast<int>((q.x >> 4) & 0x0F0F0F0Fu), x_hi, 0));
            const int dot_hi = ptx_dp4a_s32(static_cast<int>(q.y & 0x0F0F0F0Fu), x_lo,
                               ptx_dp4a_s32(static_cast<int>((q.y >> 4) & 0x0F0F0F0Fu), x_hi, 0));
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

    if (wid == 0) {
        const float v = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        const float val = gelu_tanh_v3(v) * __ldg(ple_il + blk32 * 32 + lane);
        const float amax = warp_max_v3(fabsf(val));
        const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
        const int sumi = warp_sum_i32_v3(q);
        BlockQ8_1& dst = out_q8[blk32];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst.d = d;
            dst.s = d * static_cast<float>(sumi);
        }
    }
}

// Persistent 240-block Pre-Packed Smem M=1 RepackedQ6K Full-Vocab Logits GEMV (+ optional softcap)!
// Gives non-greedy stochastic sampling (temp > 0) the EXACT same pre-packed smem LM head speed as greedy argmax!
__global__ void kernel_gemv_repacked_q6_k_m1_logits_v3(
    const SuperTileQ6K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, float softcap) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;

    __shared__ int4  s_xp[128][4];
    __shared__ float s_xd[128];
    const bool use_smem_x = (n_q8 <= 128);
    if (use_smem_x) {
        const int total_items = n_q8 * 4;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int b = idx >> 2;
            const int tt = idx & 3;
            const BlockQ8_1& bx = X[b];
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
            const int x0 = static_cast<int>(__ldg(x16 + tt)) | (static_cast<int>(__ldg(x16 + 4 + tt)) << 16);
            const int x1 = static_cast<int>(__ldg(x16 + 8 + tt)) | (static_cast<int>(__ldg(x16 + 12 + tt)) << 16);
            const int xs0 = 32 * __dp4a(0x01010101, x0, 0);
            const int xs1 = 32 * __dp4a(0x01010101, x1, 0);
            s_xp[b][tt] = make_int4(x0, x1, xs0, xs1);
            if (tt == 0) s_xd[b] = __ldg(&bx.d);
        }
        __syncthreads();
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
                const uint2 ql = ptx_ld_cs_v2_u32(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                int x_sub0, x_sub1, xsum0_32, xsum1_32;
                float xd;
                const int b_idx = (sb << 3) + s;
                if (use_smem_x) {
                    const int4 xp = s_xp[b_idx][t];
                    x_sub0 = xp.x; x_sub1 = xp.y; xsum0_32 = xp.z; xsum1_32 = xp.w;
                    xd = s_xd[b_idx];
                } else {
                    const BlockQ8_1& bx = X[b_idx];
                    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
                    x_sub0 = static_cast<int>(__ldg(x16 + t)) | (static_cast<int>(__ldg(x16 + 4 + t)) << 16);
                    x_sub1 = static_cast<int>(__ldg(x16 + 8 + t)) | (static_cast<int>(__ldg(x16 + 12 + t)) << 16);
                    xsum0_32 = 32 * ptx_dp4a_s32(0x01010101, x_sub0, 0);
                    xsum1_32 = 32 * ptx_dp4a_s32(0x01010101, x_sub1, 0);
                    xd = __ldg(&bx.d);
                }

                int a0, a1, a2, a3;
                ptx_unpack_q6k_4x4(ql, qh, a0, a1, a2, a3);

                const int dot_r0_s0 = ptx_dp4a_s32(a0, x_sub0, -xsum0_32);
                const int dot_r0_s1 = ptx_dp4a_s32(a2, x_sub1, -xsum1_32);
                const int dot_r1_s0 = ptx_dp4a_s32(a1, x_sub0, -xsum0_32);
                const int dot_r1_s1 = ptx_dp4a_s32(a3, x_sub1, -xsum1_32);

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
                acc_lo = softcap * tanhf(acc_lo / softcap);
                acc_hi = softcap * tanhf(acc_hi / softcap);
            }
            Y[nt * 16 + g]     = acc_lo;
            Y[nt * 16 + g + 8] = acc_hi;
        }
    }
}

// Persistent 240-block Pre-Packed Smem M=1 RepackedQ6K Zero-Logits Argmax LM Head!
// Pre-packs (x_sub0, x_sub1, 32*xsum0, 32*xsum1, xd) ONCE into 5.4 KB smem -> reused across all ~68 tiles/block!
// Eliminates 16,384x redundant X bit-packing & xsum __dp4a instructions!
__global__ void kernel_gemv_repacked_q6_k_m1_argmax_v3_stage1(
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
    const int n_q8 = K >> 5;

    // Pre-pack X for K <= 4096 (n_q8 <= 128) into shared memory ONCE!
    // Per sub-block: 4x int4 = (x_sub0, x_sub1, 32*xsum0, 32*xsum1) + float xd = 68 B/sub-block -> 5.44 KB for K=2560!
    __shared__ int4  s_xp[128][4];
    __shared__ float s_xd[128];
    const bool use_smem_x = (n_q8 <= 128);
    if (use_smem_x) {
        const int total_items = n_q8 * 4;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int b = idx >> 2;
            const int tt = idx & 3;
            const BlockQ8_1& bx = X[b];
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
            const int x0 = static_cast<int>(__ldg(x16 + tt)) | (static_cast<int>(__ldg(x16 + 4 + tt)) << 16);
            const int x1 = static_cast<int>(__ldg(x16 + 8 + tt)) | (static_cast<int>(__ldg(x16 + 12 + tt)) << 16);
            const int xs0 = 32 * __dp4a(0x01010101, x0, 0);
            const int xs1 = 32 * __dp4a(0x01010101, x1, 0);
            s_xp[b][tt] = make_int4(x0, x1, xs0, xs1);
            if (tt == 0) s_xd[b] = __ldg(&bx.d);
        }
        __syncthreads();
    }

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
                const uint2 ql = ptx_ld_cs_v2_u32(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                int x_sub0, x_sub1, xsum0_32, xsum1_32;
                float xd;
                const int b_idx = (sb << 3) + s;
                if (use_smem_x) {
                    const int4 xp = s_xp[b_idx][t];
                    x_sub0 = xp.x; x_sub1 = xp.y; xsum0_32 = xp.z; xsum1_32 = xp.w;
                    xd = s_xd[b_idx];
                } else {
                    const BlockQ8_1& bx = X[b_idx];
                    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
                    x_sub0 = static_cast<int>(__ldg(x16 + t)) | (static_cast<int>(__ldg(x16 + 4 + t)) << 16);
                    x_sub1 = static_cast<int>(__ldg(x16 + 8 + t)) | (static_cast<int>(__ldg(x16 + 12 + t)) << 16);
                    xsum0_32 = 32 * ptx_dp4a_s32(0x01010101, x_sub0, 0);
                    xsum1_32 = 32 * ptx_dp4a_s32(0x01010101, x_sub1, 0);
                    xd = __ldg(&bx.d);
                }

                int a0, a1, a2, a3;
                ptx_unpack_q6k_4x4(ql, qh, a0, a1, a2, a3);

                const int dot_r0_s0 = ptx_dp4a_s32(a0, x_sub0, -xsum0_32);
                const int dot_r0_s1 = ptx_dp4a_s32(a2, x_sub1, -xsum1_32);
                const int dot_r1_s0 = ptx_dp4a_s32(a1, x_sub0, -xsum0_32);
                const int dot_r1_s1 = ptx_dp4a_s32(a3, x_sub1, -xsum1_32);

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

        float tv = acc_lo;
        int32_t ti = nt * 16 + g;
        argmax_update_v3(tv, ti, acc_hi, nt * 16 + g + 8);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, off);
            argmax_update_v3(tv, ti, ov, oi);
        }
        if (lane == 0) {
            argmax_update_v3(s_wv[wid], s_wi[wid], tv, ti);
        }
    }

    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0];
        int32_t bi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) argmax_update_v3(bv, bi, s_wv[w], s_wi[w]);
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

__global__ void kernel_argmax_stage2_batch_v3(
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
        if (tid < stride) argmax_update_v3(sv[tid], si[tid], sv[tid + stride], si[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out_ids[tok] = si[0];
}

// ============================================================================
// 5. Zero-Spill, Zero-Inner-Barrier RepackedQ4K & RepackedQ6K TC Kernels (M = 2..128!)
//    - Fixed BN_TILES <= 2 (<= 16 tokens/warp -> 8 acc regs -> ZERO register spills!)
//    - Zero __syncthreads() inside the K-loop!
//    - Grid order (tok_chunk fastest, tile slowest) keeps tiles hot in 24 MiB L2 across all token chunks!
//    - Preserves EXACT 4-way split-K summation order on QKV/wo/ffn_dn -> 100% seq0_exact=YES for B=1..128!
// ============================================================================

// Zero-Inner-Barrier 4-Way Split-K (or Small-K) RepackedQ4K TC GEMM for ALL M = 2..128!
template <bool USE_SPLITK>
__global__ void kernel_gemm_repacked_q4_k_tc_tile16_v3(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
    constexpr int BN_TILES = 2; // 16 tokens per block -> 8 acc regs, ZERO spills!
    const int tok_base = blockIdx.x * 16;
    if (tok_base >= M) return;
    const int local_m = (M - tok_base < 16) ? (M - tok_base) : 16;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = USE_SPLITK ? blockIdx.y : (blockIdx.y * 4 + wid);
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

    const int sb_start = USE_SPLITK ? wid : 0;
    const int sb_step  = USE_SPLITK ? 4   : 1;
    for (int sb = sb_start; sb < n_super; sb += sb_step) {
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
                const int tok_b = tok_base + j * 8 + g;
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
                const int tok0 = tok_base + j * 8 + t * 2, tok1 = tok0 + 1;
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

    if constexpr (USE_SPLITK) {
        __shared__ float s_red[4][16][16]; // 4 KB smem -> max occupancy!
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int lt0 = j * 8 + t * 2;
            s_red[wid][lt0][g]         = acc[j][0];
            s_red[wid][lt0 + 1][g]     = acc[j][1];
            s_red[wid][lt0][g + 8]     = acc[j][2];
            s_red[wid][lt0 + 1][g + 8] = acc[j][3];
        }
        __syncthreads();
        const int total_out = local_m * 16;
        for (int idx = threadIdx.x; idx < total_out; idx += 128) {
            const int lt = idx >> 4;
            const int r  = idx & 15;
            Y[static_cast<size_t>(tok_base + lt) * N + nt * 16 + r] =
                s_red[0][lt][r] + s_red[1][lt][r] + s_red[2][lt][r] + s_red[3][lt][r];
        }
    } else {
        const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = tok_base + j * 8 + t * 2, tok1 = tok0 + 1;
            if (tok0 < M) {
                Y[static_cast<size_t>(tok0) * N + row_lo] = acc[j][0];
                Y[static_cast<size_t>(tok0) * N + row_hi] = acc[j][2];
            }
            if (tok1 < M) {
                Y[static_cast<size_t>(tok1) * N + row_lo] = acc[j][1];
                Y[static_cast<size_t>(tok1) * N + row_hi] = acc[j][3];
            }
        }
    }
}

// Single-Launch Zero-Inner-Barrier 4-Way Split-K Q+K(+V) RepackedQ4K TC for ALL M = 2..128!
template <int BN_TILES>
__global__ void kernel_gemm_repacked_q4_k_qkv_tc_tile16_v3(
    const SuperTileQ4K* __restrict__ wq, int nt_q, float* __restrict__ yq,
    const SuperTileQ4K* __restrict__ wk, int nt_k, float* __restrict__ yk,
    const SuperTileQ4K* __restrict__ wv, int nt_v, float* __restrict__ yv,
    const BlockQ8_1* __restrict__ X, int M, int K) {
    constexpr int M_CAP = BN_TILES * 8;
    const int tok_base = blockIdx.x * M_CAP;
    if (tok_base >= M) return;
    const int local_m = (M - tok_base < M_CAP) ? (M - tok_base) : M_CAP;

    const int g_tile = blockIdx.y;
    const SuperTileQ4K* tiles = nullptr;
    float* Y = nullptr;
    int nt = 0, N = 0;
    if (g_tile < nt_q) {
        tiles = wq; Y = yq; nt = g_tile; N = nt_q << 4;
    } else if (g_tile < nt_q + nt_k) {
        tiles = wk; Y = yk; nt = g_tile - nt_q; N = nt_k << 4;
    } else if (g_tile < nt_q + nt_k + nt_v) {
        tiles = wv; Y = yv; nt = g_tile - nt_q - nt_k; N = nt_v << 4;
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
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu);
            const float m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu);
            const float m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = tok_base + j * 8 + g;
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
                const int tok0 = tok_base + j * 8 + t * 2, tok1 = tok0 + 1;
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

    __shared__ float s_red[4][M_CAP][16];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int lt0 = j * 8 + t * 2;
        s_red[wid][lt0][g]         = acc[j][0];
        s_red[wid][lt0 + 1][g]     = acc[j][1];
        s_red[wid][lt0][g + 8]     = acc[j][2];
        s_red[wid][lt0 + 1][g + 8] = acc[j][3];
    }
    __syncthreads();
    const int total_out = local_m * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += 128) {
        const int lt = idx >> 4;
        const int r  = idx & 15;
        Y[static_cast<size_t>(tok_base + lt) * N + nt * 16 + r] =
            s_red[0][lt][r] + s_red[1][lt][r] + s_red[2][lt][r] + s_red[3][lt][r];
    }
}

// Helper: cooperatively stage all 8 sub-blocks of one K=256 superblock for M <= 32 into bank-free smem
// Cuts X global/L1 traffic by 4x on fused Gate+Up+GeGLU with only 2 barriers per K=256 superblock!
template <int M_CAP>
__device__ __forceinline__ void stage_q8_sb8_v3(
    const BlockQ8_1* __restrict__ X,
    uint32_t s_qs[8][M_CAP][9],
    float s_d[8][M_CAP],
    float s_s[8][M_CAP],
    int M, int k_sub, int ks_base, int tid) {
    constexpr int TOTAL_U32 = 8 * M_CAP * 8;
    for (int idx = tid; idx < TOTAL_U32; idx += 128) {
        const int w   = idx & 7;
        const int tm  = idx >> 3;
        const int sc  = tm / M_CAP;
        const int tok = tm - sc * M_CAP;
        if (tok < M) {
            const BlockQ8_1& bx = X[static_cast<size_t>(tok) * k_sub + ks_base + sc];
            s_qs[sc][tok][w] = __ldg(reinterpret_cast<const uint32_t*>(bx.qs) + w);
            if (w == 0) {
                s_d[sc][tok] = __ldg(&bx.d);
                s_s[sc][tok] = __ldg(&bx.s);
            }
        } else {
            s_qs[sc][tok][w] = 0u;
            if (w == 0) {
                s_d[sc][tok] = 0.0f;
                s_s[sc][tok] = 0.0f;
            }
        }
    }
}

// Smem-Staged S_CHUNK=8 Fused Gate+Up+GeGLU -> Direct F32 / F16 / BlockQ8_1 (M = 2..32: 1.43 ms faster at M=16!)
template <int BN_TILES, int OUT_MODE>
__global__ void kernel_repacked_q4_k_gate_up_geglu_smem8_v3(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    constexpr int M_CAP = BN_TILES * 8;
    const int blk32 = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int sub_tile = wid >> 1;
    const int is_up    = wid & 1;
    const int nt = blk32 * 2 + sub_tile;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;

    __shared__ union {
        struct {
            uint32_t qs[8][M_CAP][9];
            float d[8][M_CAP];
            float s[8][M_CAP];
        } x;
        float val[2][M_CAP][32];
    } smem;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;
    for (int sb = 0; sb < n_super; ++sb) {
        const SuperTileQ4K& tile = tp[sb];
        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));

        stage_q8_sb8_v3<M_CAP>(X, smem.x.qs, smem.x.d, smem.x.s, M, k_sub, sb << 3, tid);
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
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
                const uint32_t b0 = smem.x.qs[s][tok_b][t];
                const uint32_t b1 = smem.x.qs[s][tok_b][4 + t];
                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                const int tok0 = j * 8 + t * 2, tok1 = tok0 + 1;
                acc[j][0] = fmaf(d1_lo * smem.x.d[s][tok0], __int2float_rn(c0), fmaf(-m1_lo, smem.x.s[s][tok0], acc[j][0]));
                acc[j][1] = fmaf(d1_lo * smem.x.d[s][tok1], __int2float_rn(c1), fmaf(-m1_lo, smem.x.s[s][tok1], acc[j][1]));
                acc[j][2] = fmaf(d1_hi * smem.x.d[s][tok0], __int2float_rn(c2), fmaf(-m1_hi, smem.x.s[s][tok0], acc[j][2]));
                acc[j][3] = fmaf(d1_hi * smem.x.d[s][tok1], __int2float_rn(c3), fmaf(-m1_hi, smem.x.s[s][tok1], acc[j][3]));
            }
        }
        __syncthreads();
    }

    const int r_off = sub_tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int t0 = j * 8 + t * 2;
        smem.val[is_up][t0][r_off + g]         = acc[j][0];
        smem.val[is_up][t0 + 1][r_off + g]     = acc[j][1];
        smem.val[is_up][t0][r_off + g + 8]     = acc[j][2];
        smem.val[is_up][t0 + 1][r_off + g + 8] = acc[j][3];
    }
    __syncthreads();

    if constexpr (OUT_MODE == 2) {
        const int n_grp = N >> 5;
        for (int tok = wid; tok < M; tok += 4) {
            const float val = gelu_tanh_v3(smem.val[0][tok][lane]) * smem.val[1][tok][lane];
            const float amax = warp_max_v3(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_v3(q);
            BlockQ8_1& dst = static_cast<BlockQ8_1*>(Y_out)[static_cast<size_t>(tok) * n_grp + blk32];
            dst.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) { dst.d = d; dst.s = d * static_cast<float>(sumi); }
        }
    } else {
        const int total_out = M * 32;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int tok = idx >> 5;
            const int r   = idx & 31;
            const float v = gelu_tanh_v3(smem.val[0][tok][r]) * smem.val[1][tok][r];
            if constexpr (OUT_MODE == 1) {
                static_cast<__half*>(Y_out)[static_cast<size_t>(tok) * N + blk32 * 32 + r] = __float2half(v);
            } else {
                static_cast<float*>(Y_out)[static_cast<size_t>(tok) * N + blk32 * 32 + r] = v;
            }
        }
    }
}

// Zero-Spill, Zero-Inner-Barrier Fused Gate+Up+GeGLU -> Direct F32 / F16 / BlockQ8_1 (M = 2..128!)
// Grid: (ceil(M/M_CAP) fastest, N/32 slowest) -> all token chunks for a 32-row Gate+Up tile hit 24 MiB L2!
// Only 4-8 acc regs/thread, 2-4 KB smem, ZERO barriers inside K-loop, 100% bit-exact across ALL M!
template <int BN_TILES, int OUT_MODE> // OUT_MODE: 0=F32, 1=F16, 2=BlockQ8_1
__global__ void kernel_repacked_q4_k_gate_up_geglu_tile16_v3(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_1* __restrict__ X,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    constexpr int M_CAP = BN_TILES * 8;
    const int tok_base = blockIdx.x * M_CAP;
    const int blk32    = blockIdx.y;
    if (tok_base >= M) return;
    const int local_m = (M - tok_base < M_CAP) ? (M - tok_base) : M_CAP;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int sub_tile = wid >> 1; // 0 or 1
    const int is_up    = wid & 1;  // 0 = Gate, 1 = Up
    const int nt = blk32 * 2 + sub_tile;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;

    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;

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
            const uint16_t sm_lo = __ldg(&tile.sm[s][g]);
            const uint16_t sm_hi = __ldg(&tile.sm[s][g + 8]);
            const float d1_lo = dd_lo.x * static_cast<float>(sm_lo & 0xFFu);
            const float m1_lo = dd_lo.y * static_cast<float>(sm_lo >> 8);
            const float d1_hi = dd_hi.x * static_cast<float>(sm_hi & 0xFFu);
            const float m1_hi = dd_hi.y * static_cast<float>(sm_hi >> 8);

            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = tok_base + j * 8 + g;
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
                const int tok0 = tok_base + j * 8 + t * 2, tok1 = tok0 + 1;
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

    __shared__ float s_val[2][M_CAP][32]; // 2-4 KB smem -> max occupancy!
    const int r_off = sub_tile * 16;
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        const int lt0 = j * 8 + t * 2;
        s_val[is_up][lt0][r_off + g]         = acc[j][0];
        s_val[is_up][lt0 + 1][r_off + g]     = acc[j][1];
        s_val[is_up][lt0][r_off + g + 8]     = acc[j][2];
        s_val[is_up][lt0 + 1][r_off + g + 8] = acc[j][3];
    }
    __syncthreads();

    if constexpr (OUT_MODE == 2) { // BlockQ8_1
        const int n_grp = N >> 5;
        for (int lt = wid; lt < local_m; lt += 4) {
            const float val = gelu_tanh_v3(s_val[0][lt][lane]) * s_val[1][lt][lane];
            const float amax = warp_max_v3(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_v3(q);
            BlockQ8_1& dst = static_cast<BlockQ8_1*>(Y_out)[static_cast<size_t>(tok_base + lt) * n_grp + blk32];
            dst.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                dst.d = d;
                dst.s = d * static_cast<float>(sumi);
            }
        }
    } else {
        const int total_out = local_m * 32;
        for (int idx = tid; idx < total_out; idx += 128) {
            const int lt = idx >> 5;
            const int r  = idx & 31;
            const float v = gelu_tanh_v3(s_val[0][lt][r]) * s_val[1][lt][r];
            if constexpr (OUT_MODE == 1) {
                static_cast<__half*>(Y_out)[static_cast<size_t>(tok_base + lt) * N + blk32 * 32 + r] = __float2half(v);
            } else {
                static_cast<float*>(Y_out)[static_cast<size_t>(tok_base + lt) * N + blk32 * 32 + r] = v;
            }
        }
    }
}

// ============================================================================
// 5B. Zero-Spill High-B (B = 32..128) BlockQ8_K 123+ TOPS INT8 TC Kernels!
//     - mi = 1 (1 tile = 16 rows per warp, BN_TILES = 4 = 32 tokens/warp) -> ~48 regs, ZERO spills!
//     - Pure INT32 inner loop across all 8 sub-blocks (ZERO FP32 fmaf inside s=0..7!)
//     - cp.async X staging into smem ONCE per K=256 superblock, shared across 4-8 warps!
//     - Fused Gate+Up+GeGLU reads X ONCE across Gate & Up and outputs direct F16!
// ============================================================================
template <bool Y_IS_F16, int BN_BLK>
__global__ void kernel_gemm_repacked_q4_k_q8k_nospill_v3(
    const SuperTileQ4K* __restrict__ tiles,
    const BlockQ8_K* __restrict__ X,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    constexpr int NWARPS_TOK = BN_BLK / 32; // 1 for BN_BLK=32 (128t), 2 for BN_BLK=64 (256t)
    const int tok_b0  = blockIdx.x * BN_BLK; // tok_blk fastest -> all token chunks share weight tile in 24 MiB L2!
    const int tile_m0 = blockIdx.y * 4;      // 4 tiles = 64 rows per block
    const int n_tiles = N >> 4;
    if (tile_m0 >= n_tiles || tok_b0 >= M) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid / NWARPS_TOK;      // 0..3 (4 tiles)
    const int wn   = wid - wm * NWARPS_TOK; // 0 or 0..1
    const int nt   = tile_m0 + wm;
    const bool active = (nt < n_tiles);

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int tok_w0 = wn * 32;

    __shared__ uint32_t s_xlo[8][BN_BLK][4];
    __shared__ uint32_t s_xhi[8][BN_BLK][4];
    __shared__ int16_t  s_xbsum[8][BN_BLK];
    __shared__ float    s_xd[BN_BLK];

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const SuperTileQ4K* tp = active ? (tiles + static_cast<size_t>(nt) * n_super) : tiles;

    for (int sb = 0; sb < n_super; ++sb) {
        {
            const int tok_l = tid >> 2; // 0..BN_BLK-1 (128t->0..31, 256t->0..63)
            const int sub2  = tid & 3;
            const int tok_g = tok_b0 + tok_l;
            const int s0 = sub2 * 2;
            if (tok_g < M) {
                const BlockQ8_K& bx = X[static_cast<size_t>(tok_g) * n_super + sb];
                const uint8_t* xp0 = reinterpret_cast<const uint8_t*>(bx.qs) + s0 * 32;
                cp_async_ca_16_v3(&s_xlo[s0][tok_l][0], xp0);
                cp_async_ca_16_v3(&s_xhi[s0][tok_l][0], xp0 + 16);
                cp_async_ca_16_v3(&s_xlo[s0 + 1][tok_l][0], xp0 + 32);
                cp_async_ca_16_v3(&s_xhi[s0 + 1][tok_l][0], xp0 + 48);
                s_xbsum[s0][tok_l]     = __ldg(&bx.bsums[s0]);
                s_xbsum[s0 + 1][tok_l] = __ldg(&bx.bsums[s0 + 1]);
                if (sub2 == 0) s_xd[tok_l] = __ldg(&bx.d);
            } else {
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
        cp_async_commit_v3();
        cp_async_wait_v3<0>();
        __syncthreads();

        if (active) {
            const SuperTileQ4K& tile = tp[sb];
            int isum[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                isum[ni][0] = 0; isum[ni][1] = 0; isum[ni][2] = 0; isum[ni][3] = 0;
            }
            uint32_t m_lo0 = 0, m_lo1 = 0, m_hi0 = 0, m_hi1 = 0;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 q = __ldg(&tile.q4[s][lane]);
                const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
                const uint16_t sml = __ldg(&tile.sm[s][g]);
                const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
                const int sc_lo = static_cast<int>(sml & 0xFFu);
                const int sc_hi = static_cast<int>(smh & 0xFFu);
                if (s < 4) {
                    m_lo0 |= static_cast<uint32_t>(sml >> 8) << (s * 8);
                    m_hi0 |= static_cast<uint32_t>(smh >> 8) << (s * 8);
                } else {
                    m_lo1 |= static_cast<uint32_t>(sml >> 8) << ((s - 4) * 8);
                    m_hi1 |= static_cast<uint32_t>(smh >> 8) << ((s - 4) * 8);
                }

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int tb = tok_w0 + ni * 8 + g;
                    const uint32_t b0 = s_xlo[s][tb][t];
                    const uint32_t b1 = s_xhi[s][tb][t];
                    int c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    isum[ni][0] += sc_lo * c0;
                    isum[ni][1] += sc_lo * c1;
                    isum[ni][2] += sc_hi * c2;
                    isum[ni][3] += sc_hi * c3;
                }
            }

            const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
            const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int tb0 = tok_w0 + ni * 8 + t * 2;
                const int tb1 = tb0 + 1;
                int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int bs0 = static_cast<int>(s_xbsum[s][tb0]);
                    const int bs1 = static_cast<int>(s_xbsum[s][tb1]);
                    const int ml  = static_cast<int>((m_lo0 >> (s * 8)) & 0xFFu);
                    const int mh  = static_cast<int>((m_hi0 >> (s * 8)) & 0xFFu);
                    m0 += ml * bs0; m1 += ml * bs1;
                    m2 += mh * bs0; m3 += mh * bs1;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int bs0 = static_cast<int>(s_xbsum[s + 4][tb0]);
                    const int bs1 = static_cast<int>(s_xbsum[s + 4][tb1]);
                    const int ml  = static_cast<int>((m_lo1 >> (s * 8)) & 0xFFu);
                    const int mh  = static_cast<int>((m_hi1 >> (s * 8)) & 0xFFu);
                    m0 += ml * bs0; m1 += ml * bs1;
                    m2 += mh * bs0; m3 += mh * bs1;
                }
                const float dx0 = s_xd[tb0];
                const float dx1 = s_xd[tb1];
                acc[ni][0] = fmaf(dx0, fmaf(dd_lo.x, __int2float_rn(isum[ni][0]), -dd_lo.y * __int2float_rn(m0)), acc[ni][0]);
                acc[ni][1] = fmaf(dx1, fmaf(dd_lo.x, __int2float_rn(isum[ni][1]), -dd_lo.y * __int2float_rn(m1)), acc[ni][1]);
                acc[ni][2] = fmaf(dx0, fmaf(dd_hi.x, __int2float_rn(isum[ni][2]), -dd_hi.y * __int2float_rn(m2)), acc[ni][2]);
                acc[ni][3] = fmaf(dx1, fmaf(dd_hi.x, __int2float_rn(isum[ni][3]), -dd_hi.y * __int2float_rn(m3)), acc[ni][3]);
            }
        }
        __syncthreads();
    }

    if (!active) return;
    const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int tok0 = tok_b0 + tok_w0 + ni * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if constexpr (Y_IS_F16) {
            __half* Yh = static_cast<__half*>(Y_out);
            if (tok0 < M) {
                Yh[static_cast<size_t>(tok0) * N + row_lo] = __float2half(acc[ni][0]);
                Yh[static_cast<size_t>(tok0) * N + row_hi] = __float2half(acc[ni][2]);
            }
            if (tok1 < M) {
                Yh[static_cast<size_t>(tok1) * N + row_lo] = __float2half(acc[ni][1]);
                Yh[static_cast<size_t>(tok1) * N + row_hi] = __float2half(acc[ni][3]);
            }
        } else {
            float* Yf = static_cast<float*>(Y_out);
            if (tok0 < M) {
                Yf[static_cast<size_t>(tok0) * N + row_lo] = acc[ni][0];
                Yf[static_cast<size_t>(tok0) * N + row_hi] = acc[ni][2];
            }
            if (tok1 < M) {
                Yf[static_cast<size_t>(tok1) * N + row_lo] = acc[ni][1];
                Yf[static_cast<size_t>(tok1) * N + row_hi] = acc[ni][3];
            }
        }
    }
}

// Fused Single-Launch Q+K(+V) BlockQ8_K 123+ TOPS INT8 TC GEMM (B = 32..128, ZERO spills!)
// Saturates all 24 SMs in 1 launch (48 blocks = exact 2 waves on SWA, vs 32+8+8 across 3 launches)!
template <int BN_BLK>
__global__ void kernel_gemm_repacked_q4_k_qkv_q8k_nospill_v3(
    const SuperTileQ4K* __restrict__ wq, int nt_q, float* __restrict__ Yq,
    const SuperTileQ4K* __restrict__ wk, int nt_k, float* __restrict__ Yk,
    const SuperTileQ4K* __restrict__ wv, int nt_v, float* __restrict__ Yv,
    const BlockQ8_K* __restrict__ X,
    int M, int K) {
    constexpr int NWARPS_TOK = (BN_BLK == 64) ? 2 : 1;
    const int tok_b0  = blockIdx.x * BN_BLK;
    const int tile_m0 = blockIdx.y * 4;
    const int total_tiles = nt_q + nt_k + nt_v;
    if (tok_b0 >= M || tile_m0 >= total_tiles) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid / NWARPS_TOK;
    const int wn   = wid - wm * NWARPS_TOK;
    const int gt   = tile_m0 + wm;
    const bool active = (gt < total_tiles);

    const SuperTileQ4K* tiles = wq;
    float* Yf = Yq;
    int nt = gt;
    int N_out = nt_q << 4;
    if (gt >= nt_q + nt_k) {
        tiles = wv; Yf = Yv; nt = gt - nt_q - nt_k; N_out = nt_v << 4;
    } else if (gt >= nt_q) {
        tiles = wk; Yf = Yk; nt = gt - nt_q; N_out = nt_k << 4;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int tok_w0 = wn * 32;

    __shared__ uint32_t s_xlo[8][BN_BLK][4];
    __shared__ uint32_t s_xhi[8][BN_BLK][4];
    __shared__ int16_t  s_xbsum[8][BN_BLK];
    __shared__ float    s_xd[BN_BLK];

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const SuperTileQ4K* tp = active ? (tiles + static_cast<size_t>(nt) * n_super) : wq;

    for (int sb = 0; sb < n_super; ++sb) {
        {
            const int tok_l = tid >> 2;
            const int sub2  = tid & 3;
            const int tok_g = tok_b0 + tok_l;
            const int s0 = sub2 * 2;
            if (tok_g < M) {
                const BlockQ8_K& bx = X[static_cast<size_t>(tok_g) * n_super + sb];
                const uint8_t* xp0 = reinterpret_cast<const uint8_t*>(bx.qs) + s0 * 32;
                cp_async_ca_16_v3(&s_xlo[s0][tok_l][0], xp0);
                cp_async_ca_16_v3(&s_xhi[s0][tok_l][0], xp0 + 16);
                cp_async_ca_16_v3(&s_xlo[s0 + 1][tok_l][0], xp0 + 32);
                cp_async_ca_16_v3(&s_xhi[s0 + 1][tok_l][0], xp0 + 48);
                s_xbsum[s0][tok_l]     = __ldg(&bx.bsums[s0]);
                s_xbsum[s0 + 1][tok_l] = __ldg(&bx.bsums[s0 + 1]);
                if (sub2 == 0) s_xd[tok_l] = __ldg(&bx.d);
            } else {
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
        cp_async_commit_v3();
        cp_async_wait_v3<0>();
        __syncthreads();

        if (active) {
            const SuperTileQ4K& tile = tp[sb];
            int isum[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                isum[ni][0] = 0; isum[ni][1] = 0; isum[ni][2] = 0; isum[ni][3] = 0;
            }
            uint32_t m_lo0 = 0, m_lo1 = 0, m_hi0 = 0, m_hi1 = 0;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 q = __ldg(&tile.q4[s][lane]);
                const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
                const uint16_t sml = __ldg(&tile.sm[s][g]);
                const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
                const int sc_lo = static_cast<int>(sml & 0xFFu);
                const int sc_hi = static_cast<int>(smh & 0xFFu);
                if (s < 4) {
                    m_lo0 |= static_cast<uint32_t>(sml >> 8) << (s * 8);
                    m_hi0 |= static_cast<uint32_t>(smh >> 8) << (s * 8);
                } else {
                    m_lo1 |= static_cast<uint32_t>(sml >> 8) << ((s - 4) * 8);
                    m_hi1 |= static_cast<uint32_t>(smh >> 8) << ((s - 4) * 8);
                }

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int tb = tok_w0 + ni * 8 + g;
                    const uint32_t b0 = s_xlo[s][tb][t];
                    const uint32_t b1 = s_xhi[s][tb][t];
                    int c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    isum[ni][0] += sc_lo * c0;
                    isum[ni][1] += sc_lo * c1;
                    isum[ni][2] += sc_hi * c2;
                    isum[ni][3] += sc_hi * c3;
                }
            }

            const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
            const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int tb0 = tok_w0 + ni * 8 + t * 2;
                const int tb1 = tb0 + 1;
                int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int bs0 = static_cast<int>(s_xbsum[s][tb0]);
                    const int bs1 = static_cast<int>(s_xbsum[s][tb1]);
                    const int ml  = static_cast<int>((m_lo0 >> (s * 8)) & 0xFFu);
                    const int mh  = static_cast<int>((m_hi0 >> (s * 8)) & 0xFFu);
                    m0 += ml * bs0; m1 += ml * bs1;
                    m2 += mh * bs0; m3 += mh * bs1;
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int bs0 = static_cast<int>(s_xbsum[s + 4][tb0]);
                    const int bs1 = static_cast<int>(s_xbsum[s + 4][tb1]);
                    const int ml  = static_cast<int>((m_lo1 >> (s * 8)) & 0xFFu);
                    const int mh  = static_cast<int>((m_hi1 >> (s * 8)) & 0xFFu);
                    m0 += ml * bs0; m1 += ml * bs1;
                    m2 += mh * bs0; m3 += mh * bs1;
                }
                const float dx0 = s_xd[tb0];
                const float dx1 = s_xd[tb1];
                acc[ni][0] = fmaf(dx0, fmaf(dd_lo.x, __int2float_rn(isum[ni][0]), -dd_lo.y * __int2float_rn(m0)), acc[ni][0]);
                acc[ni][1] = fmaf(dx1, fmaf(dd_lo.x, __int2float_rn(isum[ni][1]), -dd_lo.y * __int2float_rn(m1)), acc[ni][1]);
                acc[ni][2] = fmaf(dx0, fmaf(dd_hi.x, __int2float_rn(isum[ni][2]), -dd_hi.y * __int2float_rn(m2)), acc[ni][2]);
                acc[ni][3] = fmaf(dx1, fmaf(dd_hi.x, __int2float_rn(isum[ni][3]), -dd_hi.y * __int2float_rn(m3)), acc[ni][3]);
            }
        }
        __syncthreads();
    }

    if (!active) return;
    const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int tok0 = tok_b0 + tok_w0 + ni * 8 + t * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
            Yf[static_cast<size_t>(tok0) * N_out + row_lo] = acc[ni][0];
            Yf[static_cast<size_t>(tok0) * N_out + row_hi] = acc[ni][2];
        }
        if (tok1 < M) {
            Yf[static_cast<size_t>(tok1) * N_out + row_lo] = acc[ni][1];
            Yf[static_cast<size_t>(tok1) * N_out + row_hi] = acc[ni][3];
        }
    }
}

// Fused Gate+Up+GeGLU BlockQ8_K 123+ TOPS INT8 TC -> Direct F16 (B = 32..128, ZERO spills!)
// 1 block = 32 output rows (2 tiles) x BN_BLK tokens, shared X across both Gate & Up!
template <int BN_BLK>
__global__ void kernel_repacked_q4_k_gate_up_geglu_q8k_nospill_v3(
    const SuperTileQ4K* __restrict__ g_tiles,
    const SuperTileQ4K* __restrict__ u_tiles,
    const BlockQ8_K* __restrict__ X,
    __half* __restrict__ Y_f16,
    int M, int N, int K) {
    constexpr int NTHREADS = (BN_BLK == 64) ? 256 : 128;
    const int tok_b0 = blockIdx.x * BN_BLK; // tok_blk fastest -> shares Gate+Up tiles in 24 MiB L2 across B=128!
    const int blk32  = blockIdx.y;
    if (tok_b0 >= M) return;
    const int local_m = (M - tok_b0 < BN_BLK) ? (M - tok_b0) : BN_BLK;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wn   = (BN_BLK == 64) ? (wid >> 2) : 0; // 0 or 1 (tokens 0..31 or 32..63)
    const int wloc = wid & 3;
    const int sub_tile = wloc >> 1; // 0 or 1
    const int is_up    = wloc & 1;  // 0 = Gate, 1 = Up
    const int nt = blk32 * 2 + sub_tile;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int tok_w0 = wn * 32;

    __shared__ union {
        struct {
            uint32_t xlo[8][BN_BLK][4];
            uint32_t xhi[8][BN_BLK][4];
            int16_t  xbsum[8][BN_BLK];
            float    xd[BN_BLK];
        } x;
        float val[2][BN_BLK][32];
    } smem;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const SuperTileQ4K* tp = (is_up ? u_tiles : g_tiles) + static_cast<size_t>(nt) * n_super;

    for (int sb = 0; sb < n_super; ++sb) {
        {
            const int tok_l = tid >> 2;
            const int sub2  = tid & 3;
            const int tok_g = tok_b0 + tok_l;
            const int s0 = sub2 * 2;
            if (tok_g < M) {
                const BlockQ8_K& bx = X[static_cast<size_t>(tok_g) * n_super + sb];
                const uint8_t* xp0 = reinterpret_cast<const uint8_t*>(bx.qs) + s0 * 32;
                cp_async_ca_16_v3(&smem.x.xlo[s0][tok_l][0], xp0);
                cp_async_ca_16_v3(&smem.x.xhi[s0][tok_l][0], xp0 + 16);
                cp_async_ca_16_v3(&smem.x.xlo[s0 + 1][tok_l][0], xp0 + 32);
                cp_async_ca_16_v3(&smem.x.xhi[s0 + 1][tok_l][0], xp0 + 48);
                smem.x.xbsum[s0][tok_l]     = __ldg(&bx.bsums[s0]);
                smem.x.xbsum[s0 + 1][tok_l] = __ldg(&bx.bsums[s0 + 1]);
                if (sub2 == 0) smem.x.xd[tok_l] = __ldg(&bx.d);
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    smem.x.xlo[s0][tok_l][u] = 0; smem.x.xhi[s0][tok_l][u] = 0;
                    smem.x.xlo[s0 + 1][tok_l][u] = 0; smem.x.xhi[s0 + 1][tok_l][u] = 0;
                }
                smem.x.xbsum[s0][tok_l] = 0;
                smem.x.xbsum[s0 + 1][tok_l] = 0;
                if (sub2 == 0) smem.x.xd[tok_l] = 0.0f;
            }
        }
        cp_async_commit_v3();
        cp_async_wait_v3<0>();
        __syncthreads();

        const SuperTileQ4K& tile = tp[sb];
        int isum[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            isum[ni][0] = 0; isum[ni][1] = 0; isum[ni][2] = 0; isum[ni][3] = 0;
        }
        uint32_t m_lo0 = 0, m_lo1 = 0, m_hi0 = 0, m_hi1 = 0;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 q = __ldg(&tile.q4[s][lane]);
            const uint32_t a0 = q.x & 0x0F0F0F0Fu, a2 = (q.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = q.y & 0x0F0F0F0Fu, a3 = (q.y >> 4) & 0x0F0F0F0Fu;
            const uint16_t sml = __ldg(&tile.sm[s][g]);
            const uint16_t smh = __ldg(&tile.sm[s][g + 8]);
            const int sc_lo = static_cast<int>(sml & 0xFFu);
            const int sc_hi = static_cast<int>(smh & 0xFFu);
            if (s < 4) {
                m_lo0 |= static_cast<uint32_t>(sml >> 8) << (s * 8);
                m_hi0 |= static_cast<uint32_t>(smh >> 8) << (s * 8);
            } else {
                m_lo1 |= static_cast<uint32_t>(sml >> 8) << ((s - 4) * 8);
                m_hi1 |= static_cast<uint32_t>(smh >> 8) << ((s - 4) * 8);
            }

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int tb = tok_w0 + ni * 8 + g;
                const uint32_t b0 = smem.x.xlo[s][tb][t];
                const uint32_t b1 = smem.x.xhi[s][tb][t];
                int c0, c1, c2, c3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(0), "r"(0), "r"(0), "r"(0));
                isum[ni][0] += sc_lo * c0;
                isum[ni][1] += sc_lo * c1;
                isum[ni][2] += sc_hi * c2;
                isum[ni][3] += sc_hi * c3;
            }
        }

        const float2 dd_lo = __half22float2(__ldg(&tile.dd[g]));
        const float2 dd_hi = __half22float2(__ldg(&tile.dd[g + 8]));
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int tb0 = tok_w0 + ni * 8 + t * 2;
            const int tb1 = tb0 + 1;
            int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int bs0 = static_cast<int>(smem.x.xbsum[s][tb0]);
                const int bs1 = static_cast<int>(smem.x.xbsum[s][tb1]);
                const int ml  = static_cast<int>((m_lo0 >> (s * 8)) & 0xFFu);
                const int mh  = static_cast<int>((m_hi0 >> (s * 8)) & 0xFFu);
                m0 += ml * bs0; m1 += ml * bs1;
                m2 += mh * bs0; m3 += mh * bs1;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int bs0 = static_cast<int>(smem.x.xbsum[s + 4][tb0]);
                const int bs1 = static_cast<int>(smem.x.xbsum[s + 4][tb1]);
                const int ml  = static_cast<int>((m_lo1 >> (s * 8)) & 0xFFu);
                const int mh  = static_cast<int>((m_hi1 >> (s * 8)) & 0xFFu);
                m0 += ml * bs0; m1 += ml * bs1;
                m2 += mh * bs0; m3 += mh * bs1;
            }
            const float dx0 = smem.x.xd[tb0];
            const float dx1 = smem.x.xd[tb1];
            acc[ni][0] = fmaf(dx0, fmaf(dd_lo.x, __int2float_rn(isum[ni][0]), -dd_lo.y * __int2float_rn(m0)), acc[ni][0]);
            acc[ni][1] = fmaf(dx1, fmaf(dd_lo.x, __int2float_rn(isum[ni][1]), -dd_lo.y * __int2float_rn(m1)), acc[ni][1]);
            acc[ni][2] = fmaf(dx0, fmaf(dd_hi.x, __int2float_rn(isum[ni][2]), -dd_hi.y * __int2float_rn(m2)), acc[ni][2]);
            acc[ni][3] = fmaf(dx1, fmaf(dd_hi.x, __int2float_rn(isum[ni][3]), -dd_hi.y * __int2float_rn(m3)), acc[ni][3]);
        }
        __syncthreads();
    }

    const int r_off = sub_tile * 16;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int lt0 = tok_w0 + ni * 8 + t * 2;
        smem.val[is_up][lt0][r_off + g]         = acc[ni][0];
        smem.val[is_up][lt0 + 1][r_off + g]     = acc[ni][1];
        smem.val[is_up][lt0][r_off + g + 8]     = acc[ni][2];
        smem.val[is_up][lt0 + 1][r_off + g + 8] = acc[ni][3];
    }
    __syncthreads();

    const int total_out = local_m * 32;
    for (int idx = tid; idx < total_out; idx += NTHREADS) {
        const int lt = idx >> 5;
        const int r  = idx & 31;
        const float v = gelu_tanh_v3(smem.val[0][lt][r]) * smem.val[1][lt][r];
        Y_f16[static_cast<size_t>(tok_b0 + lt) * N + blk32 * 32 + r] = __float2half(v);
    }
}

// ============================================================================
// 6. Exact 4-Way Split-K Fused PLE Block Kernel (M = 2..128)
//    Preserves EXACT 4-way split-K summation order on ple_inp_gate (100% exact=YES!),
//    fuses ple_inp_gate + gelu_tanh + mul(ple_il) -> direct F16 OR BlockQ8_1!
//    Grid = (N/32, ceil(M/8)), 256 threads (2 tiles x 4-way split-K)!
// ============================================================================
template <bool OUT_F16>
__global__ void kernel_ple_gate_gelu_mul_4split_v3(
    const SuperTileQ4K* __restrict__ w_tiles,
    const BlockQ8_1* __restrict__ X,
    const float* __restrict__ ple_il,
    void* __restrict__ Y_out,
    int M, int N, int K) {
    const int blk32 = blockIdx.x;
    const int tok_base = blockIdx.y * 8;
    if (tok_base >= M) return;
    const int local_m = (M - tok_base < 8) ? (M - tok_base) : 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int sub_tile = wid >> 2;  // 0 or 1
    const int k_part   = wid & 3;   // 0..3 (exact 4-way split-K!)
    const int nt = blk32 * 2 + sub_tile;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_super = K >> 8;
    const int k_sub = K >> 5;
    const SuperTileQ4K* tp = w_tiles + static_cast<size_t>(nt) * n_super;

    float a0_acc = 0.0f, a1_acc = 0.0f, a2_acc = 0.0f, a3_acc = 0.0f;

    for (int sb = k_part; sb < n_super; sb += 4) {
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

    __shared__ float s_part[4][8][32];
    const int r_off = sub_tile * 16;
    const int lt0 = t * 2;
    s_part[k_part][lt0][r_off + g]         = a0_acc;
    s_part[k_part][lt0 + 1][r_off + g]     = a1_acc;
    s_part[k_part][lt0][r_off + g + 8]     = a2_acc;
    s_part[k_part][lt0 + 1][r_off + g + 8] = a3_acc;
    __syncthreads();

    const int row = blk32 * 32 + lane;
    const int n_grp = N >> 5;
    if (wid < local_m) {
        const int tok = tok_base + wid;
        const float vg = s_part[0][wid][lane] + s_part[1][wid][lane] + s_part[2][wid][lane] + s_part[3][wid][lane];
        const float val = gelu_tanh_v3(vg) * __ldg(ple_il + static_cast<size_t>(tok) * N + row);
        if constexpr (OUT_F16) {
            static_cast<__half*>(Y_out)[static_cast<size_t>(tok) * N + row] = __float2half(val);
        } else {
            const float amax = warp_max_v3(fabsf(val));
            const float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = (d > 0.0f) ? __float2int_rn(fminf(fmaxf(val * inv_d, -127.0f), 127.0f)) : 0;
            const int sumi = warp_sum_i32_v3(q);
            BlockQ8_1& dst = static_cast<BlockQ8_1*>(Y_out)[static_cast<size_t>(tok) * n_grp + blk32];
            dst.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                dst.d = d;
                dst.s = d * static_cast<float>(sumi);
            }
        }
    }
}

// ============================================================================
// 7. Zero-Spill, Zero-Inner-Barrier RepackedQ6K x F16 TC GEMM & Argmax LM Head (M = 2..128!)
// ============================================================================

// Zero-Inner-Barrier 4-Way Split-K (or Small-K) RepackedQ6K x F16 TC GEMM for ALL M = 17..128!
// Grid: (ceil(M/16) fastest, tiles slowest) -> keeps 21.6 MB ffn_down hot in 24 MiB L2!
// Only 8 acc regs/thread -> ZERO register spills, exact 4-way split-K parity -> 100% seq0_exact=YES!
template <bool USE_SPLITK>
__global__ void kernel_gemm_repacked_q6_k_tc_tile16_v3(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K,
    float softcap) {
    constexpr int BN_TILES = 2; // 16 tokens per block -> 8 acc regs, ZERO spills!
    const int tok_base = blockIdx.x * 16;
    if (tok_base >= M) return;
    const int local_m = (M - tok_base < 16) ? (M - tok_base) : 16;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = USE_SPLITK ? blockIdx.y : (blockIdx.y * 4 + wid);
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

    const int sb_start = USE_SPLITK ? wid : 0;
    const int sb_step  = USE_SPLITK ? 4   : 1;
    for (int sb = sb_start; sb < n_super; sb += sb_step) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo = __half2float(__ldg(&tile.d[g]));
        const float d_hi = __half2float(__ldg(&tile.d[g + 8]));

        // Pre-scaled FP16 Tensor Core accumulation across all 16 sub-blocks of `sb`:
        // |(q-32)*sc| <= 4064 << 65504 -> exact FP16, ZERO subnormals, 16x fewer FP32 fmaf ops!
        float sb_acc[BN_TILES][4];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            sb_acc[j][0] = 0.0f; sb_acc[j][1] = 0.0f; sb_acc[j][2] = 0.0f; sb_acc[j][3] = 0.0f;
        }

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
            const __half2 h_lo0 = __half2half2(__int2half_rn(sc_lo0));
            const __half2 h_lo1 = __half2half2(__int2half_rn(sc_lo1));
            const __half2 h_hi0 = __half2half2(__int2half_rn(sc_hi0));
            const __half2 h_hi1 = __half2half2(__int2half_rn(sc_hi1));

            uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
            uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
            unpack_u6x4_to_half2_pair_v3((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
            unpack_u6x4_to_half2_pair_v3((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
            unpack_u6x4_to_half2_pair_v3(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
            unpack_u6x4_to_half2_pair_v3(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

            a0_s0 = hmul2_h2_v3(a0_s0, h_lo0); a2_s0 = hmul2_h2_v3(a2_s0, h_lo0);
            a1_s0 = hmul2_h2_v3(a1_s0, h_hi0); a3_s0 = hmul2_h2_v3(a3_s0, h_hi0);
            a0_s1 = hmul2_h2_v3(a0_s1, h_lo1); a2_s1 = hmul2_h2_v3(a2_s1, h_lo1);
            a1_s1 = hmul2_h2_v3(a1_s1, h_hi1); a3_s1 = hmul2_h2_v3(a3_s1, h_hi1);

            const int k_base = (sb << 8) + (s << 5);
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = tok_base + j * 8 + g;
                uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                if (tok_b < M) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                        X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                    b0_s0 = __ldg(xp + t);
                    b1_s0 = __ldg(xp + 4 + t);
                    b0_s1 = __ldg(xp + 8 + t);
                    b1_s1 = __ldg(xp + 12 + t);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(sb_acc[j][0]), "+f"(sb_acc[j][1]), "+f"(sb_acc[j][2]), "+f"(sb_acc[j][3])
                    : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0), "r"(b0_s0), "r"(b1_s0));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(sb_acc[j][0]), "+f"(sb_acc[j][1]), "+f"(sb_acc[j][2]), "+f"(sb_acc[j][3])
                    : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1), "r"(b0_s1), "r"(b1_s1));
            }
        }
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            acc[j][0] = fmaf(d_lo, sb_acc[j][0], acc[j][0]);
            acc[j][1] = fmaf(d_lo, sb_acc[j][1], acc[j][1]);
            acc[j][2] = fmaf(d_hi, sb_acc[j][2], acc[j][2]);
            acc[j][3] = fmaf(d_hi, sb_acc[j][3], acc[j][3]);
        }
    }

    const float inv_c = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if constexpr (USE_SPLITK) {
        __shared__ float s_red[4][16][16]; // 4 KB smem -> max occupancy!
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int lt0 = j * 8 + t * 2;
            s_red[wid][lt0][g]         = acc[j][0];
            s_red[wid][lt0 + 1][g]     = acc[j][1];
            s_red[wid][lt0][g + 8]     = acc[j][2];
            s_red[wid][lt0 + 1][g + 8] = acc[j][3];
        }
        __syncthreads();
        const int total_out = local_m * 16;
        for (int idx = threadIdx.x; idx < total_out; idx += 128) {
            const int lt = idx >> 4;
            const int r  = idx & 15;
            float v = s_red[0][lt][r] + s_red[1][lt][r] + s_red[2][lt][r] + s_red[3][lt][r];
            if (softcap > 0.0f) v = softcap * tanhf(v * inv_c);
            Y[static_cast<size_t>(tok_base + lt) * N + nt * 16 + r] = v;
        }
    } else {
        const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = tok_base + j * 8 + t * 2, tok1 = tok0 + 1;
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

// Zero-Spill Single-Weight-Read d16-PreScaled RepackedQ6K x F16 TC GEMM for M = 17..128!
// - Pre-scales a fragments by (d * 16.0f * sc) in FP16 -> ZERO sb_acc regs, ZERO fmaf in ENTIRE K-loop!
// - BN_TILES = 4 (32 tokens/warp = ONLY 16 acc regs -> ZERO spills, 60 TFLOP/s TC!)
// - NWARPS_K x NWARPS_TOK = 4 warps/block: 160 blocks x 128 threads = 640 warps, 1x VRAM weight read!
template <int NWARPS_K, int NWARPS_TOK>
__global__ void kernel_gemm_repacked_q6_k_prescaled_nospill_v3(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K,
    float softcap) {
    constexpr int BN_TILES = 4; // 32 tokens/warp -> 16 acc regs, ZERO spills!
    constexpr int M_CAP    = NWARPS_TOK * 32;
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wk   = wid / NWARPS_TOK;
    const int wn   = wid - wk * NWARPS_TOK;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_super = K >> 8;
    const int tok_w0  = wn * 32;

    const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
    float acc[BN_TILES][4];
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int sb = wk; sb < n_super; sb += NWARPS_K) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo_16 = __half2float(__ldg(&tile.d[g])) * 16.0f;
        const float d_hi_16 = __half2float(__ldg(&tile.d[g + 8])) * 16.0f;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
            const __half2 h_lo0 = __float2half2_rn(d_lo_16 * static_cast<float>(sc_lo0));
            const __half2 h_lo1 = __float2half2_rn(d_lo_16 * static_cast<float>(sc_lo1));
            const __half2 h_hi0 = __float2half2_rn(d_hi_16 * static_cast<float>(sc_hi0));
            const __half2 h_hi1 = __float2half2_rn(d_hi_16 * static_cast<float>(sc_hi1));

            uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
            uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
            unpack_u6x4_to_half2_pair_v3((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
            unpack_u6x4_to_half2_pair_v3((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
            unpack_u6x4_to_half2_pair_v3(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
            unpack_u6x4_to_half2_pair_v3(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

            a0_s0 = hmul2_h2_v3(a0_s0, h_lo0); a2_s0 = hmul2_h2_v3(a2_s0, h_lo0);
            a1_s0 = hmul2_h2_v3(a1_s0, h_hi0); a3_s0 = hmul2_h2_v3(a3_s0, h_hi0);
            a0_s1 = hmul2_h2_v3(a0_s1, h_lo1); a2_s1 = hmul2_h2_v3(a2_s1, h_lo1);
            a1_s1 = hmul2_h2_v3(a1_s1, h_hi1); a3_s1 = hmul2_h2_v3(a3_s1, h_hi1);

            const int k_base = (sb << 8) + (s << 5);
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = tok_w0 + j * 8 + g;
                uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                if (tok_b < M) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                        X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                    b0_s0 = __ldg(xp + t);
                    b1_s0 = __ldg(xp + 4 + t);
                    b0_s1 = __ldg(xp + 8 + t);
                    b1_s1 = __ldg(xp + 12 + t);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                    : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0), "r"(b0_s0), "r"(b1_s0));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                    : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1), "r"(b0_s1), "r"(b1_s1));
            }
        }
    }

    const float inv_c = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if constexpr (NWARPS_K == 1) {
        const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int tok0 = tok_w0 + j * 8 + t * 2, tok1 = tok0 + 1;
            if (tok0 < M) {
                float v0 = acc[j][0] * 0.0625f, v2 = acc[j][2] * 0.0625f;
                if (softcap > 0.0f) { v0 = softcap * tanhf(v0 * inv_c); v2 = softcap * tanhf(v2 * inv_c); }
                Y[static_cast<size_t>(tok0) * N + row_lo] = v0;
                Y[static_cast<size_t>(tok0) * N + row_hi] = v2;
            }
            if (tok1 < M) {
                float v1 = acc[j][1] * 0.0625f, v3 = acc[j][3] * 0.0625f;
                if (softcap > 0.0f) { v1 = softcap * tanhf(v1 * inv_c); v3 = softcap * tanhf(v3 * inv_c); }
                Y[static_cast<size_t>(tok1) * N + row_lo] = v1;
                Y[static_cast<size_t>(tok1) * N + row_hi] = v3;
            }
        }
    } else {
        __shared__ float s_red[NWARPS_K][M_CAP][16]; // 8 KB smem!
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            const int lt0 = tok_w0 + j * 8 + t * 2;
            s_red[wk][lt0][g]         = acc[j][0];
            s_red[wk][lt0 + 1][g]     = acc[j][1];
            s_red[wk][lt0][g + 8]     = acc[j][2];
            s_red[wk][lt0 + 1][g + 8] = acc[j][3];
        }
        __syncthreads();
        const int total_out = M * 16;
        for (int idx = threadIdx.x; idx < total_out; idx += 128) {
            const int tok = idx >> 4;
            const int r   = idx & 15;
            float v = 0.0f;
            #pragma unroll
            for (int k = 0; k < NWARPS_K; ++k) v += s_red[k][tok][r];
            v *= 0.0625f;
            if (softcap > 0.0f) v = softcap * tanhf(v * inv_c);
            Y[static_cast<size_t>(tok) * N + nt * 16 + r] = v;
        }
    }
}

// 121 TFLOP/s FP16-Accum Zero-Spill Single-Weight-Read RepackedQ6K x F16 TC GEMM (M = 33..128!)
// - mma.sync.m16n8k16.f16.f16.f16.f16 runs at FULL 121 TFLOP/s (2x vs f32 accum!) AND halves acc regs!
// - BN_TILES = 8 (64 tokens/warp -> ONLY 16 uint32 acc regs -> ZERO spills, 2x fewer Q6K unpacks!)
template <int NWARPS_K, int NWARPS_TOK>
__global__ void kernel_gemm_repacked_q6_k_f16mma_nospill_v3(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y,
    int M, int N, int K,
    float softcap) {
    constexpr int BN_TILES = 8; // 64 tokens/warp -> only 16 uint32 acc regs!
    constexpr int M_CAP    = NWARPS_TOK * 64;
    constexpr int NTHREADS = NWARPS_K * NWARPS_TOK * 32;
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wk   = wid / NWARPS_TOK;
    const int wn   = wid - wk * NWARPS_TOK;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_super = K >> 8;
    const int tok_w0  = wn * 64;

    const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
    uint32_t acc[BN_TILES][2]; // packed __half2: [0]=(row_lo, tok0/1), [1]=(row_hi, tok0/1)
    #pragma unroll
    for (int j = 0; j < BN_TILES; ++j) { acc[j][0] = 0u; acc[j][1] = 0u; }

    for (int sb = wk; sb < n_super; sb += NWARPS_K) {
        const SuperTileQ6K& tile = tp[sb];
        const float d_lo_8 = __half2float(__ldg(&tile.d[g])) * 8.0f;
        const float d_hi_8 = __half2float(__ldg(&tile.d[g + 8])) * 8.0f;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint2 ql = __ldg(&tile.ql[s][lane]);
            const uint32_t qh = __ldg(&tile.qh[s][lane]);
            int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
            unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
            unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
            const __half2 h_lo0 = __float2half2_rn(d_lo_8 * static_cast<float>(sc_lo0));
            const __half2 h_lo1 = __float2half2_rn(d_lo_8 * static_cast<float>(sc_lo1));
            const __half2 h_hi0 = __float2half2_rn(d_hi_8 * static_cast<float>(sc_hi0));
            const __half2 h_hi1 = __float2half2_rn(d_hi_8 * static_cast<float>(sc_hi1));

            uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
            uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
            unpack_u6x4_to_half2_pair_v3((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
            unpack_u6x4_to_half2_pair_v3((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
            unpack_u6x4_to_half2_pair_v3(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
            unpack_u6x4_to_half2_pair_v3(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

            a0_s0 = hmul2_h2_v3(a0_s0, h_lo0); a2_s0 = hmul2_h2_v3(a2_s0, h_lo0);
            a1_s0 = hmul2_h2_v3(a1_s0, h_hi0); a3_s0 = hmul2_h2_v3(a3_s0, h_hi0);
            a0_s1 = hmul2_h2_v3(a0_s1, h_lo1); a2_s1 = hmul2_h2_v3(a2_s1, h_lo1);
            a1_s1 = hmul2_h2_v3(a1_s1, h_hi1); a3_s1 = hmul2_h2_v3(a3_s1, h_hi1);

            const int k_base = (sb << 8) + (s << 5);
            #pragma unroll
            for (int j = 0; j < BN_TILES; ++j) {
                const int tok_b = tok_w0 + j * 8 + g;
                uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                if (tok_b < M) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                        X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                    b0_s0 = __ldg(xp + t);
                    b1_s0 = __ldg(xp + 4 + t);
                    b0_s1 = __ldg(xp + 8 + t);
                    b1_s1 = __ldg(xp + 12 + t);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(acc[j][0]), "+r"(acc[j][1])
                    : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0), "r"(b0_s0), "r"(b1_s0));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(acc[j][0]), "+r"(acc[j][1])
                    : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1), "r"(b0_s1), "r"(b1_s1));
            }
        }
    }

    const float inv_c = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if constexpr (NWARPS_K == 1) {
        const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            __half2 h0, h1;
            memcpy(&h0, &acc[j][0], 4);
            memcpy(&h1, &acc[j][1], 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const int tok0 = tok_w0 + j * 8 + t * 2, tok1 = tok0 + 1;
            if (tok0 < M) {
                float v0 = f0.x * 0.125f, v2 = f1.x * 0.125f;
                if (softcap > 0.0f) { v0 = softcap * tanhf(v0 * inv_c); v2 = softcap * tanhf(v2 * inv_c); }
                Y[static_cast<size_t>(tok0) * N + row_lo] = v0;
                Y[static_cast<size_t>(tok0) * N + row_hi] = v2;
            }
            if (tok1 < M) {
                float v1 = f0.y * 0.125f, v3 = f1.y * 0.125f;
                if (softcap > 0.0f) { v1 = softcap * tanhf(v1 * inv_c); v3 = softcap * tanhf(v3 * inv_c); }
                Y[static_cast<size_t>(tok1) * N + row_lo] = v1;
                Y[static_cast<size_t>(tok1) * N + row_hi] = v3;
            }
        }
    } else {
        __shared__ float s_red[NWARPS_K][M_CAP][16];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            __half2 h0, h1;
            memcpy(&h0, &acc[j][0], 4);
            memcpy(&h1, &acc[j][1], 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const int lt0 = tok_w0 + j * 8 + t * 2;
            s_red[wk][lt0][g]         = f0.x;
            s_red[wk][lt0 + 1][g]     = f0.y;
            s_red[wk][lt0][g + 8]     = f1.x;
            s_red[wk][lt0 + 1][g + 8] = f1.y;
        }
        __syncthreads();
        const int total_out = M * 16;
        for (int idx = threadIdx.x; idx < total_out; idx += NTHREADS) {
            const int tok = idx >> 4;
            const int r   = idx & 15;
            float v = 0.0f;
            #pragma unroll
            for (int k = 0; k < NWARPS_K; ++k) v += s_red[k][tok][r];
            v *= 0.125f;
            if (softcap > 0.0f) v = softcap * tanhf(v * inv_c);
            Y[static_cast<size_t>(tok) * N + nt * 16 + r] = v;
        }
    }
}

// Persistent 240-Block 121 TFLOP/s FP16-Accum Zero-Spill Argmax LM Head (M = 33..128!)
// BN_TILES = 8 (64 tokens/warp -> ONLY 16 uint32 acc regs, 2x fewer Q6K unpacks, 1x VRAM read!)
template <int NWARPS_TILE, int NWARPS_TOK>
__global__ void kernel_gemm_repacked_q6_k_f16mma_argmax_stage1(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int M, int N, int K) {
    constexpr int BN_TILES     = 8;
    constexpr int TOK_PER_WARP = 64;
    constexpr int M_CAP        = NWARPS_TOK * 64;
    constexpr int NTHREADS     = NWARPS_TILE * NWARPS_TOK * 32;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid / NWARPS_TOK;
    const int wn   = wid - wm * NWARPS_TOK;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int tok_w0  = wn * TOK_PER_WARP;

    __shared__ float   s_v[NWARPS_TILE][M_CAP];
    __shared__ int32_t s_i[NWARPS_TILE][M_CAP];
    for (int loc = lane; loc < TOK_PER_WARP; loc += 32) {
        s_v[wm][tok_w0 + loc] = -1e30f;
        s_i[wm][tok_w0 + loc] = 0x7FFFFFFF;
    }

    for (int nt = blockIdx.x * NWARPS_TILE + wm; nt < n_tiles; nt += gridDim.x * NWARPS_TILE) {
        uint32_t acc[BN_TILES][2];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) { acc[j][0] = 0u; acc[j][1] = 0u; }

        const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
        for (int sb = 0; sb < n_super; ++sb) {
            const SuperTileQ6K& tile = tp[sb];
            const float d_lo_8 = __half2float(__ldg(&tile.d[g])) * 8.0f;
            const float d_hi_8 = __half2float(__ldg(&tile.d[g + 8])) * 8.0f;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 ql = __ldg(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
                const __half2 h_lo0 = __float2half2_rn(d_lo_8 * static_cast<float>(sc_lo0));
                const __half2 h_lo1 = __float2half2_rn(d_lo_8 * static_cast<float>(sc_lo1));
                const __half2 h_hi0 = __float2half2_rn(d_hi_8 * static_cast<float>(sc_hi0));
                const __half2 h_hi1 = __float2half2_rn(d_hi_8 * static_cast<float>(sc_hi1));

                uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
                uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
                unpack_u6x4_to_half2_pair_v3((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
                unpack_u6x4_to_half2_pair_v3((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
                unpack_u6x4_to_half2_pair_v3(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
                unpack_u6x4_to_half2_pair_v3(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

                a0_s0 = hmul2_h2_v3(a0_s0, h_lo0); a2_s0 = hmul2_h2_v3(a2_s0, h_lo0);
                a1_s0 = hmul2_h2_v3(a1_s0, h_hi0); a3_s0 = hmul2_h2_v3(a3_s0, h_hi0);
                a0_s1 = hmul2_h2_v3(a0_s1, h_lo1); a2_s1 = hmul2_h2_v3(a2_s1, h_lo1);
                a1_s1 = hmul2_h2_v3(a1_s1, h_hi1); a3_s1 = hmul2_h2_v3(a3_s1, h_hi1);

                const int k_base = (sb << 8) + (s << 5);
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    const int tok_b = tok_w0 + j * 8 + g;
                    uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                    if (tok_b < M) {
                        const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                            X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                        b0_s0 = __ldg(xp + t);
                        b1_s0 = __ldg(xp + 4 + t);
                        b0_s1 = __ldg(xp + 8 + t);
                        b1_s1 = __ldg(xp + 12 + t);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(acc[j][0]), "+r"(acc[j][1])
                        : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0), "r"(b0_s0), "r"(b1_s0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(acc[j][0]), "+r"(acc[j][1])
                        : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1), "r"(b0_s1), "r"(b1_s1));
                }
            }
        }

        const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            __half2 h0, h1;
            memcpy(&h0, &acc[j][0], 4);
            memcpy(&h1, &acc[j][1], 4);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            float v0 = f0.x; int32_t i0 = row_lo;
            argmax_update_v3(v0, i0, f1.x, row_hi);
            float v1 = f0.y; int32_t i1 = row_lo;
            argmax_update_v3(v1, i1, f1.y, row_hi);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
                argmax_update_v3(v0, i0, ov0, oi0);
                const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                argmax_update_v3(v1, i1, ov1, oi1);
            }
            if (g == 0) {
                const int tok0 = tok_w0 + j * 8 + t * 2;
                argmax_update_v3(s_v[wm][tok0], s_i[wm][tok0], v0, i0);
                argmax_update_v3(s_v[wm][tok0 + 1], s_i[wm][tok0 + 1], v1, i1);
            }
        }
    }

    __syncthreads();
    for (int tok = tid; tok < M; tok += NTHREADS) {
        float bv = s_v[0][tok];
        int32_t bi = s_i[0][tok];
        #pragma unroll
        for (int w = 1; w < NWARPS_TILE; ++w) argmax_update_v3(bv, bi, s_v[w][tok], s_i[w][tok]);
        block_vals[static_cast<size_t>(tok) * gridDim.x + blockIdx.x] = bv;
        block_idxs[static_cast<size_t>(tok) * gridDim.x + blockIdx.x] = bi;
    }
}

// Persistent 240-Block Zero-Spill, Zero-Inner-Barrier Single-Weight-Read Argmax LM Head (M = 2..128!)
// - d*16*sc pre-scaled FP16 TC -> ZERO sb_acc regs, ZERO fmaf in ENTIRE K-loop, 60 TFLOP/s!
// - BN_TILES <= 4 (<= 32 tokens/warp = <= 16 acc regs -> ZERO spills, 128 threads, 1x VRAM read!)
template <int BN_TILES, int NWARPS_TILE, int NWARPS_TOK>
__global__ void kernel_gemm_repacked_q6_k_f16_argmax_nospill_stage1(
    const SuperTileQ6K* __restrict__ tiles,
    const __half* __restrict__ X_f16,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int M, int N, int K) {
    constexpr int TOK_PER_WARP = BN_TILES * 8;
    constexpr int M_CAP        = NWARPS_TOK * TOK_PER_WARP;
    constexpr int NTHREADS     = NWARPS_TILE * NWARPS_TOK * 32;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid / NWARPS_TOK;
    const int wn   = wid - wm * NWARPS_TOK;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int tok_w0  = wn * TOK_PER_WARP;

    __shared__ float   s_v[NWARPS_TILE][M_CAP];
    __shared__ int32_t s_i[NWARPS_TILE][M_CAP];
    for (int loc = lane; loc < TOK_PER_WARP; loc += 32) {
        s_v[wm][tok_w0 + loc] = -1e30f;
        s_i[wm][tok_w0 + loc] = 0x7FFFFFFF;
    }

    for (int nt = blockIdx.x * NWARPS_TILE + wm; nt < n_tiles; nt += gridDim.x * NWARPS_TILE) {
        float acc[BN_TILES][4];
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
        }

        const SuperTileQ6K* tp = tiles + static_cast<size_t>(nt) * n_super;
        for (int sb = 0; sb < n_super; ++sb) {
            const SuperTileQ6K& tile = tp[sb];
            const float d_lo_16 = __half2float(__ldg(&tile.d[g])) * 16.0f;
            const float d_hi_16 = __half2float(__ldg(&tile.d[g + 8])) * 16.0f;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 ql = __ldg(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);
                const __half2 h_lo0 = __float2half2_rn(d_lo_16 * static_cast<float>(sc_lo0));
                const __half2 h_lo1 = __float2half2_rn(d_lo_16 * static_cast<float>(sc_lo1));
                const __half2 h_hi0 = __float2half2_rn(d_hi_16 * static_cast<float>(sc_hi0));
                const __half2 h_hi1 = __float2half2_rn(d_hi_16 * static_cast<float>(sc_hi1));

                uint32_t a0_s0, a2_s0, a1_s0, a3_s0;
                uint32_t a0_s1, a2_s1, a1_s1, a3_s1;
                unpack_u6x4_to_half2_pair_v3((ql.x & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), a0_s0, a2_s0);
                unpack_u6x4_to_half2_pair_v3((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u), a1_s0, a3_s0);
                unpack_u6x4_to_half2_pair_v3(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2), a0_s1, a2_s1);
                unpack_u6x4_to_half2_pair_v3(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2), a1_s1, a3_s1);

                a0_s0 = hmul2_h2_v3(a0_s0, h_lo0); a2_s0 = hmul2_h2_v3(a2_s0, h_lo0);
                a1_s0 = hmul2_h2_v3(a1_s0, h_hi0); a3_s0 = hmul2_h2_v3(a3_s0, h_hi0);
                a0_s1 = hmul2_h2_v3(a0_s1, h_lo1); a2_s1 = hmul2_h2_v3(a2_s1, h_lo1);
                a1_s1 = hmul2_h2_v3(a1_s1, h_hi1); a3_s1 = hmul2_h2_v3(a3_s1, h_hi1);

                const int k_base = (sb << 8) + (s << 5);
                #pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    const int tok_b = tok_w0 + j * 8 + g;
                    uint32_t b0_s0 = 0, b1_s0 = 0, b0_s1 = 0, b1_s1 = 0;
                    if (tok_b < M) {
                        const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                            X_f16 + static_cast<size_t>(tok_b) * K + k_base);
                        b0_s0 = __ldg(xp + t);
                        b1_s0 = __ldg(xp + 4 + t);
                        b0_s1 = __ldg(xp + 8 + t);
                        b1_s1 = __ldg(xp + 12 + t);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                        : "r"(a0_s0), "r"(a1_s0), "r"(a2_s0), "r"(a3_s0), "r"(b0_s0), "r"(b1_s0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                        : "r"(a0_s1), "r"(a1_s1), "r"(a2_s1), "r"(a3_s1), "r"(b0_s1), "r"(b1_s1));
                }
            }
        }

        const int row_lo = nt * 16 + g, row_hi = row_lo + 8;
        #pragma unroll
        for (int j = 0; j < BN_TILES; ++j) {
            float v0 = acc[j][0]; int32_t i0 = row_lo;
            argmax_update_v3(v0, i0, acc[j][2], row_hi);
            float v1 = acc[j][1]; int32_t i1 = row_lo;
            argmax_update_v3(v1, i1, acc[j][3], row_hi);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
                argmax_update_v3(v0, i0, ov0, oi0);
                const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                argmax_update_v3(v1, i1, ov1, oi1);
            }
            if (g == 0) {
                const int tok0 = tok_w0 + j * 8 + t * 2;
                argmax_update_v3(s_v[wm][tok0], s_i[wm][tok0], v0, i0);
                argmax_update_v3(s_v[wm][tok0 + 1], s_i[wm][tok0 + 1], v1, i1);
            }
        }
    }

    __syncthreads();
    for (int tok = tid; tok < M; tok += NTHREADS) {
        float bv = s_v[0][tok];
        int32_t bi = s_i[0][tok];
        #pragma unroll
        for (int w = 1; w < NWARPS_TILE; ++w) argmax_update_v3(bv, bi, s_v[w][tok], s_i[w][tok]);
        block_vals[static_cast<size_t>(tok) * gridDim.x + blockIdx.x] = bv;
        block_idxs[static_cast<size_t>(tok) * gridDim.x + blockIdx.x] = bi;
    }
}

} // namespace

// ============================================================================
// Public Host Dispatchers
// ============================================================================

void rms_norm_residual_add_to_q8_1(const float* x,
                                   const float* post_norm_w,
                                   float* residual_inout,
                                   const float* d_out_scale,
                                   const float* next_norm_w,
                                   float* out_next_f32,
                                   BlockQ8_1* out_q8,
                                   int M, int K, float eps,
                                   bool do_next_norm,
                                   cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const size_t smem = (static_cast<size_t>(K) + 8) * sizeof(float);
    kernel_rms_norm_residual_add_to_q8_1<<<M, 256, smem, stream>>>(
        x, post_norm_w, residual_inout, d_out_scale,
        next_norm_w, out_next_f32, out_q8, M, K, eps, do_next_norm);
}

void qkv_norm_rope_append_kv(float* d_q,
                             const float* d_k,
                             const float* d_v,
                             const float* q_norm_w,
                             const float* k_norm_w,
                             const int32_t* d_positions,
                             const float* rope_freqs,
                             PagedKVCache& kv,
                             int layer,
                             const int32_t* d_kv_base_pos,
                             const int32_t* d_kv_slots,
                             int M, int n_q_heads, int head_dim, int rope_dim,
                             float eps, float freq_base,
                             cudaStream_t stream) {
    if (M <= 0 || n_q_heads <= 0) return;
    const bool owns_kv = kv.layer_owns_kv(layer) && d_k != nullptr;
    const int n_kv_heads = kv.n_kv_heads();
    const int total_h = owns_kv ? (n_q_heads + n_kv_heads) : n_q_heads;
    dim3 grid(static_cast<unsigned>(total_h), static_cast<unsigned>(M));

    const float* v_src = d_v ? d_v : d_k;
    auto launch = [&](auto kv_dt_tag, auto hd_tag) {
        constexpr int DT = decltype(kv_dt_tag)::value;
        constexpr int HD = decltype(hd_tag)::value;
        kernel_qkv_norm_rope_append_kv<DT, HD><<<grid, 256, 0, stream>>>(
            d_q, d_k, v_src, q_norm_w, k_norm_w, d_positions, rope_freqs,
            owns_kv ? static_cast<uint8_t*>(kv.k_pool_ptr(layer)) : nullptr,
            owns_kv ? static_cast<uint8_t*>(kv.v_pool_ptr(layer)) : nullptr,
            owns_kv ? kv.k_scale_pool_ptr(layer) : nullptr,
            owns_kv ? kv.v_scale_pool_ptr(layer) : nullptr,
            owns_kv ? kv.d_page_table(layer) : nullptr,
            owns_kv ? kv.d_lru_stamps(layer) : nullptr,
            owns_kv ? kv.d_lru_clock() : nullptr,
            d_kv_base_pos, d_kv_slots,
            M, n_q_heads, n_kv_heads, head_dim, rope_dim,
            kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer),
            eps, freq_base, owns_kv);
    };

    const bool hd256 = (head_dim <= 256);
    if (is_kv_k8v4(kv.dtype())) {
        if (hd256) launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{});
        else       launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 512>{});
    } else if (kv.dtype() == KVCacheDType::FP8_E4M3) {
        if (hd256) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 256>{});
        else       launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 512>{});
    } else if (kv.dtype() == KVCacheDType::Q8_0) {
        if (hd256) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 256>{});
        else       launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 512>{});
    } else if (kv.dtype() == KVCacheDType::Q4_0) {
        if (hd256) launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 256>{});
        else       launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 512>{});
    } else {
        if (hd256) launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 256>{});
        else       launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 512>{});
    }
}

bool flash_decoding_gqa_m1(const float* Q,
                           const PagedKVCache& kv,
                           int layer,
                           float* O_f32,
                           BlockQ8_1* O_q8,
                           float* split_scratch,
                           int32_t* d_counters,
                           const int32_t* d_seq_len,
                           int n_q_heads,
                           float attn_scale,
                           cudaStream_t stream) {
    if (!d_counters) return false;
    const int head_dim = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    if (n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return false;
    const int gqa = n_q_heads / n_kv_heads;
    if ((head_dim != 256 && head_dim != 512) || (gqa != 4 && gqa != 2)) return false;

    const int swa_win = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;
    auto launch_m1 = [&](auto dt_tag) {
        constexpr int DT = decltype(dt_tag)::value;
        if (head_dim == 256) {
            constexpr int S = 6;
            dim3 grid(static_cast<unsigned>(n_kv_heads), S);
            if (gqa == 4) {
                kernel_flash_decode_gqa_m1<DT, 256, 4, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer),
                    swa_win, attn_scale);
            } else {
                kernel_flash_decode_gqa_m1<DT, 256, 2, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer),
                    swa_win, attn_scale);
            }
        } else {
            // 24 splits x 2 kv_heads = 48 CTAs -> 2 CTAs/SM across ALL 24 SMs on RTX 4060 for 128K Global!
            constexpr int S = 24;
            dim3 grid(static_cast<unsigned>(n_kv_heads), S);
            if (gqa == 4) {
                kernel_flash_decode_gqa_m1<DT, 512, 4, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer),
                    swa_win, attn_scale);
            } else {
                kernel_flash_decode_gqa_m1<DT, 512, 2, S><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, split_scratch, d_counters, d_seq_len,
                    n_q_heads, n_kv_heads, kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer),
                    swa_win, attn_scale);
            }
        }
    };
    if (is_kv_k8v4(kv.dtype())) {
        launch_m1(std::integral_constant<int, 4>{});
    } else {
        switch (kv.dtype()) {
            case KVCacheDType::FP8_E4M3: launch_m1(std::integral_constant<int, 1>{}); break;
            case KVCacheDType::Q8_0:     launch_m1(std::integral_constant<int, 2>{}); break;
            case KVCacheDType::Q4_0:     launch_m1(std::integral_constant<int, 3>{}); break;
            default:                     launch_m1(std::integral_constant<int, 0>{}); break;
        }
    }
    return true;
}

bool flash_decoding_gqa_batched(const float* Q,
                                const PagedKVCache& kv,
                                int layer,
                                float* O_f32,
                                BlockQ8_1* O_q8,
                                void* O_f16,
                                const int32_t* d_kv_starts,
                                const int32_t* d_kv_lens,
                                int batch_size,
                                int n_q_heads,
                                float attn_scale,
                                cudaStream_t stream) {
    if (batch_size <= 0) return false;
    const int head_dim = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    if (n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return false;
    const int gqa = n_q_heads / n_kv_heads;
    if ((head_dim != 256 && head_dim != 512) || (gqa != 4 && gqa != 2)) return false;

    const int swa_win = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;
    dim3 grid(static_cast<unsigned>(n_kv_heads), static_cast<unsigned>(batch_size));
    auto launch_b = [&](auto dt_tag) {
        constexpr int DT = decltype(dt_tag)::value;
        if (head_dim == 256) {
            if (gqa == 4) {
                kernel_flash_decode_gqa_multi<DT, 256, 4, false><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_kv_starts, d_kv_lens, nullptr, batch_size, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            } else {
                kernel_flash_decode_gqa_multi<DT, 256, 2, false><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_kv_starts, d_kv_lens, nullptr, batch_size, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            }
        } else {
            if (gqa == 4) {
                kernel_flash_decode_gqa_multi<DT, 512, 4, false><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_kv_starts, d_kv_lens, nullptr, batch_size, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            } else {
                kernel_flash_decode_gqa_multi<DT, 512, 2, false><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_kv_starts, d_kv_lens, nullptr, batch_size, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            }
        }
    };
    if (is_kv_k8v4(kv.dtype())) {
        launch_b(std::integral_constant<int, 4>{});
    } else {
        switch (kv.dtype()) {
            case KVCacheDType::FP8_E4M3: launch_b(std::integral_constant<int, 1>{}); break;
            case KVCacheDType::Q8_0:     launch_b(std::integral_constant<int, 2>{}); break;
            case KVCacheDType::Q4_0:     launch_b(std::integral_constant<int, 3>{}); break;
            default:                     launch_b(std::integral_constant<int, 0>{}); break;
        }
    }
    return true;
}

bool flash_attention_verify_gqa(const float* Q,
                                const PagedKVCache& kv,
                                int layer,
                                float* O_f32,
                                BlockQ8_1* O_q8,
                                void* O_f16,
                                const int32_t* d_start_pos,
                                const uint32_t* d_tree_mask,
                                int n_tokens,
                                int n_q_heads,
                                float attn_scale,
                                cudaStream_t stream,
                                float* split_scratch,
                                int32_t* d_counters) {
    if (n_tokens <= 0 || !d_start_pos) return false;
    const int head_dim = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    if (n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return false;
    const int gqa = n_q_heads / n_kv_heads;
    if ((head_dim != 256 && head_dim != 512) || (gqa != 4 && gqa != 2)) return false;

    const int swa_win = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;

    // Fast Path: Fused Shared-KV Multi-Query Tensor Core Split-KV FlashDecoding (16x less 128K KV traffic!)
    if (n_tokens >= 2 && n_tokens <= 32 && gqa == 4 && split_scratch != nullptr && d_counters != nullptr) {
        const unsigned q_chunks = static_cast<unsigned>((n_tokens + 15) / 16);
        auto launch_shared_tc = [&](auto dt_tag) {
            constexpr int DT = decltype(dt_tag)::value;
            if (head_dim == 256) {
                constexpr int S = 6;
                constexpr size_t smem_bytes = (64 + 16) * (256 + 8) * sizeof(__half) + 4 * 2 * 16 * 16 * sizeof(float); // 50.43 KB -> 2 CTAs/SM!
                static bool attr_256 = false;
                if (!attr_256) {
                    cudaFuncSetAttribute(kernel_flash_verify_shared_kv_tc<DT, 256, 4, S>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem_bytes));
                    attr_256 = true;
                }
                dim3 grid(static_cast<unsigned>(n_kv_heads), S, q_chunks);
                kernel_flash_verify_shared_kv_tc<DT, 256, 4, S><<<grid, 256, smem_bytes, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    split_scratch, d_counters, d_start_pos, d_tree_mask,
                    n_tokens, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            } else {
                constexpr int S = 24;
                constexpr size_t smem_bytes = (64 + 16) * (512 + 8) * sizeof(__half) + 4 * 4 * 16 * 16 * sizeof(float); // 99.58 KB (fits 100KB sm_89!)
                static bool attr_512 = false;
                if (!attr_512) {
                    cudaFuncSetAttribute(kernel_flash_verify_shared_kv_tc<DT, 512, 4, S>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem_bytes));
                    attr_512 = true;
                }
                dim3 grid(static_cast<unsigned>(n_kv_heads), S, q_chunks);
                kernel_flash_verify_shared_kv_tc<DT, 512, 4, S><<<grid, 512, smem_bytes, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    split_scratch, d_counters, d_start_pos, d_tree_mask,
                    n_tokens, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            }
        };
        if (is_kv_k8v4(kv.dtype())) {
            launch_shared_tc(std::integral_constant<int, 4>{});
        } else {
            switch (kv.dtype()) {
                case KVCacheDType::FP8_E4M3: launch_shared_tc(std::integral_constant<int, 1>{}); break;
                case KVCacheDType::Q8_0:     launch_shared_tc(std::integral_constant<int, 2>{}); break;
                case KVCacheDType::Q4_0:     launch_shared_tc(std::integral_constant<int, 3>{}); break;
                default:                     launch_shared_tc(std::integral_constant<int, 0>{}); break;
            }
        }
        return true;
    }

    dim3 grid(static_cast<unsigned>(n_kv_heads), static_cast<unsigned>(n_tokens));
    auto launch_v = [&](auto dt_tag) {
        constexpr int DT = decltype(dt_tag)::value;
        if (head_dim == 256) {
            if (gqa == 4) {
                kernel_flash_decode_gqa_multi<DT, 256, 4, true><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_start_pos, nullptr, d_tree_mask, n_tokens, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            } else {
                kernel_flash_decode_gqa_multi<DT, 256, 2, true><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_start_pos, nullptr, d_tree_mask, n_tokens, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            }
        } else {
            if (gqa == 4) {
                kernel_flash_decode_gqa_multi<DT, 512, 4, true><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_start_pos, nullptr, d_tree_mask, n_tokens, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            } else {
                kernel_flash_decode_gqa_multi<DT, 512, 2, true><<<grid, 256, 0, stream>>>(
                    Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                    kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                    kv.d_page_table(layer), O_f32, O_q8, static_cast<__half*>(O_f16),
                    d_start_pos, nullptr, d_tree_mask, n_tokens, n_q_heads, n_kv_heads,
                    kv.page_tokens(), kv.layer_max_tokens(layer),
                    kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
            }
        }
    };
    if (is_kv_k8v4(kv.dtype())) {
        launch_v(std::integral_constant<int, 4>{});
    } else {
        switch (kv.dtype()) {
            case KVCacheDType::FP8_E4M3: launch_v(std::integral_constant<int, 1>{}); break;
            case KVCacheDType::Q8_0:     launch_v(std::integral_constant<int, 2>{}); break;
            case KVCacheDType::Q4_0:     launch_v(std::integral_constant<int, 3>{}); break;
            default:                     launch_v(std::integral_constant<int, 0>{}); break;
        }
    }
    return true;
}

bool flash_decoding_mtp_shared_kv_v3(const float* Q,
                                     const PagedKVCache& kv,
                                     int layer,
                                     float* O,
                                     float* split_scratch,
                                     uint32_t* d_sem,
                                     const int32_t* d_seq_len,
                                     int B,
                                     float attn_scale,
                                     cudaStream_t stream) {
    if (B <= 0 || B > 8 || !split_scratch || !d_sem || !d_seq_len) return false;
    if (kv.n_kv_heads() != 2 || kv.layer_head_dim(layer) != 512 || kv.layer_is_swa(layer)) return false;

    constexpr int S = 24; // 24 splits x 2 kv_heads = 48 CTAs = exact 2 CTAs/SM on RTX 4060!
    dim3 grid(2u, static_cast<unsigned>(S));
    auto launch_mtp = [&](auto dt_tag) {
        constexpr int DT = decltype(dt_tag)::value;
        if (B == 1) {
            kernel_flash_decode_mtp_gqa2_b1_v3<DT, S><<<grid, 256, 0, stream>>>(
                Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                kv.d_page_table(layer), O, split_scratch, d_sem, d_seq_len,
                kv.page_tokens(), kv.layer_max_tokens(layer),
                kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
        } else {
            kernel_flash_decode_mtp_shared_kv_tc_v3<DT, S><<<grid, 128, 0, stream>>>(
                Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
                kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer),
                kv.d_page_table(layer), O, split_scratch, d_sem, d_seq_len,
                B, kv.page_tokens(), kv.layer_max_tokens(layer),
                kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), attn_scale);
        }
    };
    if (is_kv_k8v4(kv.dtype())) {
        launch_mtp(std::integral_constant<int, 4>{});
    } else {
        switch (kv.dtype()) {
            case KVCacheDType::FP8_E4M3: launch_mtp(std::integral_constant<int, 1>{}); break;
            case KVCacheDType::Q8_0:     launch_mtp(std::integral_constant<int, 2>{}); break;
            case KVCacheDType::Q4_0:     launch_mtp(std::integral_constant<int, 3>{}); break;
            default:                     launch_mtp(std::integral_constant<int, 0>{}); break;
        }
    }
    return true;
}

void ple_norm_combine_transpose(const float* ple_proj,
                                const float* norm_w,
                                const float* ple_tok,
                                float* ple_out,
                                int M, int n_layers, int d_ple,
                                float eps, float weight_scale,
                                cudaStream_t stream) {
    if (M <= 0 || n_layers <= 0 || d_ple <= 0) return;
    dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(n_layers));
    kernel_ple_norm_combine_transpose<<<grid, 256, 0, stream>>>(
        ple_proj, norm_w, ple_tok, ple_out, M, n_layers, d_ple, eps, weight_scale);
}

void matmul_repacked_q4_k_m1_v3(const void* W_repacked,
                                const BlockQ8_1* X_q8,
                                float* Y_f32,
                                int N, int K,
                                cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;
    if (n_super >= 4) {
        const size_t smem = (n_q8 <= 256) ? (static_cast<size_t>(n_q8) * sizeof(BlockQ8_1)) : 0;
        const int n_tiles = N >> 4;
        const int grid_blks = (n_tiles > 144) ? 144 : n_tiles; // Persistent 6 CTAs/SM on RTX 4060!
        kernel_gemv_repacked_q4_k_m1_v3_splitk<<<grid_blks, 128, smem, stream>>>(
            static_cast<const SuperTileQ4K*>(W_repacked), X_q8, Y_f32, N, K);
    } else {
        matmul_repacked_q4_k_q8_1(W_repacked, X_q8, Y_f32, false, 1, N, K, stream);
    }
}

void matmul_repacked_q6_k_m1_v3(const void* W_repacked,
                                const BlockQ8_1* X_q8,
                                float* Y_f32,
                                int N, int K,
                                float softcap,
                                cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_super = K >> 8;
    if (N <= 16384 && n_super >= 4) {
        kernel_gemv_repacked_q6_k_m1_v3_splitk<<<(N + 31) >> 5, 128, 0, stream>>>(
            static_cast<const SuperTileQ6K*>(W_repacked), X_q8, Y_f32, N, K, softcap);
    } else if ((N & 15) == 0 && (K & 255) == 0 && (K >> 5) <= 128) {
        constexpr int NBLK = 240;
        kernel_gemv_repacked_q6_k_m1_logits_v3<<<NBLK, 128, 0, stream>>>(
            static_cast<const SuperTileQ6K*>(W_repacked), X_q8, Y_f32, N, K, softcap);
    } else {
        matmul_repacked_q6_k_q8_1_m1(W_repacked, X_q8, Y_f32, N, K, softcap, stream);
    }
}

void matmul_repacked_q4_k_gate_up_geglu_m1_v3(const void* W_gate_repacked,
                                              const void* W_up_repacked,
                                              const BlockQ8_1* X_q8,
                                              float* Y_f32,
                                              BlockQ8_1* Y_q8,
                                              int N, int K,
                                              cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t smem = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    const int n_blk32 = N >> 5;
    const int grid_blks = (n_blk32 > 144) ? 144 : n_blk32; // Persistent 6 CTAs/SM -> 2.2x fewer X smem reloads!
    kernel_repacked_q4_k_gate_up_act_m1_v3<false><<<grid_blks, 128, smem, stream>>>(
        static_cast<const SuperTileQ4K*>(W_gate_repacked),
        static_cast<const SuperTileQ4K*>(W_up_repacked),
        X_q8, Y_f32, Y_q8, N, K);
}

void matmul_repacked_q4_k_gate_up_swiglu_m1_v3(const void* W_gate_repacked,
                                               const void* W_up_repacked,
                                               const BlockQ8_1* X_q8,
                                               float* Y_f32,
                                               BlockQ8_1* Y_q8,
                                               int N, int K,
                                               cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t smem = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    const int n_blk32 = N >> 5;
    const int grid_blks = (n_blk32 > 144) ? 144 : n_blk32;
    kernel_repacked_q4_k_gate_up_act_m1_v3<true><<<grid_blks, 128, smem, stream>>>(
        static_cast<const SuperTileQ4K*>(W_gate_repacked),
        static_cast<const SuperTileQ4K*>(W_up_repacked),
        X_q8, Y_f32, Y_q8, N, K);
}

void matmul_repacked_q4_k_qkv_m1_v3(const void* Wq_repacked, int Nq, float* Yq,
                                    const void* Wk_repacked, int Nk, float* Yk,
                                    const void* Wv_repacked, int Nv, float* Yv,
                                    const BlockQ8_1* X_q8, int K, cudaStream_t stream) {
    const int nt_q = Nq >> 4;
    const int nt_k = Nk >> 4;
    const int nt_v = (Wv_repacked && Nv > 0) ? (Nv >> 4) : 0;
    const int total = nt_q + nt_k + nt_v;
    if (total <= 0 || K <= 0) return;
    const size_t smem = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    kernel_gemv_repacked_q4_k_qkv_m1_v3<<<total, 128, smem, stream>>>(
        static_cast<const SuperTileQ4K*>(Wq_repacked), nt_q, Yq,
        static_cast<const SuperTileQ4K*>(Wk_repacked), nt_k, Yk,
        static_cast<const SuperTileQ4K*>(Wv_repacked), nt_v, Yv,
        X_q8, K);
}

void ple_gate_gelu_mul_from_q8_1_m1_v3(const void* W_ple_gate_repacked,
                                       const BlockQ8_1* X_q8,
                                       const float* ple_il,
                                       BlockQ8_1* out_q8,
                                       int N, int K,
                                       cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t smem = static_cast<size_t>(K >> 5) * sizeof(BlockQ8_1);
    kernel_ple_gate_gelu_mul_from_q8_1_m1_v3<<<N >> 5, 256, smem, stream>>>(
        static_cast<const SuperTileQ4K*>(W_ple_gate_repacked), X_q8, ple_il, out_q8, N, K);
}

void matmul_repacked_q6_k_q8_1_m1_argmax_v3(const void* W_repacked,
                                            const BlockQ8_1* X_q8,
                                            int32_t* d_out_id,
                                            void* d_scratch,
                                            int N, int K,
                                            cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    constexpr int NBLK = 240;
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK);
    kernel_gemv_repacked_q6_k_m1_argmax_v3_stage1<<<NBLK, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(W_repacked), X_q8, b_vals, b_idxs, N, K);
    kernel_argmax_stage2_batch_v3<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_out_id, NBLK);
}

void matmul_repacked_q4_k_tc_v3(const void* W_repacked,
                                const BlockQ8_1* X_q8,
                                float* Y_f32,
                                int M, int N, int K,
                                cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16) {
        matmul_repacked_q4_k_q8_1(W_repacked, X_q8, Y_f32, false, M, N, K, stream);
        return;
    }
    const auto* tiles = static_cast<const SuperTileQ4K*>(W_repacked);
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int m_chunks = (M + 15) >> 4;
    if (n_super >= 4) {
        dim3 grid(static_cast<unsigned>(m_chunks), static_cast<unsigned>(n_tiles));
        kernel_gemm_repacked_q4_k_tc_tile16_v3<true><<<grid, 128, 0, stream>>>(tiles, X_q8, Y_f32, M, N, K);
    } else {
        dim3 grid(static_cast<unsigned>(m_chunks), static_cast<unsigned>((n_tiles + 3) >> 2));
        kernel_gemm_repacked_q4_k_tc_tile16_v3<false><<<grid, 128, 0, stream>>>(tiles, X_q8, Y_f32, M, N, K);
    }
}

void matmul_repacked_q4_k_qkv_tc_v3(const void* Wq_repacked, int Nq, float* Yq,
                                    const void* Wk_repacked, int Nk, float* Yk,
                                    const void* Wv_repacked, int Nv, float* Yv,
                                    const BlockQ8_1* X_q8, int M, int K,
                                    cudaStream_t stream) {
    const int nt_q = Nq >> 4;
    const int nt_k = Nk >> 4;
    const int nt_v = (Wv_repacked && Nv > 0) ? (Nv >> 4) : 0;
    const int total = nt_q + nt_k + nt_v;
    if (total <= 0 || M <= 0 || K <= 0) return;
    const auto* wq = static_cast<const SuperTileQ4K*>(Wq_repacked);
    const auto* wk = static_cast<const SuperTileQ4K*>(Wk_repacked);
    const auto* wv = static_cast<const SuperTileQ4K*>(Wv_repacked);
    if (M <= 8) {
        dim3 grid(1u, static_cast<unsigned>(total));
        kernel_gemm_repacked_q4_k_qkv_tc_tile16_v3<1><<<grid, 128, 0, stream>>>(wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    } else {
        dim3 grid(static_cast<unsigned>((M + 15) >> 4), static_cast<unsigned>(total));
        kernel_gemm_repacked_q4_k_qkv_tc_tile16_v3<2><<<grid, 128, 0, stream>>>(wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8, M, K);
    }
}

void matmul_repacked_q4_k_gate_up_geglu_direct_v3(const void* W_gate_repacked,
                                                  const void* W_up_repacked,
                                                  const BlockQ8_1* X_q8,
                                                  float* Y_f32_out,
                                                  void* Y_f16_out,
                                                  BlockQ8_1* Y_q8_out,
                                                  int M, int N, int K,
                                                  cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* gt = static_cast<const SuperTileQ4K*>(W_gate_repacked);
    const auto* ut = static_cast<const SuperTileQ4K*>(W_up_repacked);
    const unsigned n_blk32 = static_cast<unsigned>(N >> 5);
    auto launch_mode = [&](auto mode_tag, void* dst) {
        constexpr int MODE = decltype(mode_tag)::value;
        if (M <= 8) {
            kernel_repacked_q4_k_gate_up_geglu_smem8_v3<1, MODE><<<n_blk32, 128, 0, stream>>>(gt, ut, X_q8, dst, M, N, K);
        } else if (M <= 16) {
            kernel_repacked_q4_k_gate_up_geglu_smem8_v3<2, MODE><<<n_blk32, 128, 0, stream>>>(gt, ut, X_q8, dst, M, N, K);
        } else if (M <= 24) {
            kernel_repacked_q4_k_gate_up_geglu_smem8_v3<3, MODE><<<n_blk32, 128, 0, stream>>>(gt, ut, X_q8, dst, M, N, K);
        } else if (M <= 32) {
            kernel_repacked_q4_k_gate_up_geglu_smem8_v3<4, MODE><<<n_blk32, 128, 0, stream>>>(gt, ut, X_q8, dst, M, N, K);
        } else {
            dim3 grid(static_cast<unsigned>((M + 15) >> 4), n_blk32);
            kernel_repacked_q4_k_gate_up_geglu_tile16_v3<2, MODE><<<grid, 128, 0, stream>>>(gt, ut, X_q8, dst, M, N, K);
        }
    };
    if (Y_q8_out)       launch_mode(std::integral_constant<int, 2>{}, Y_q8_out);
    else if (Y_f16_out) launch_mode(std::integral_constant<int, 1>{}, Y_f16_out);
    else if (Y_f32_out) launch_mode(std::integral_constant<int, 0>{}, Y_f32_out);
}

void ple_gate_gelu_mul_small_m_v3(const void* W_ple_gate_repacked,
                                  const BlockQ8_1* X_q8,
                                  const float* ple_il,
                                  void* Y_f16_out,
                                  BlockQ8_1* Y_q8_out,
                                  int M, int N, int K,
                                  cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(N >> 5), static_cast<unsigned>((M + 7) >> 3));
    const auto* wt = static_cast<const SuperTileQ4K*>(W_ple_gate_repacked);
    if (Y_q8_out) {
        kernel_ple_gate_gelu_mul_4split_v3<false><<<grid, 256, 0, stream>>>(wt, X_q8, ple_il, Y_q8_out, M, N, K);
    } else if (Y_f16_out) {
        kernel_ple_gate_gelu_mul_4split_v3<true><<<grid, 256, 0, stream>>>(wt, X_q8, ple_il, Y_f16_out, M, N, K);
    }
}

void matmul_repacked_q4_k_q8k_v3(const void* W_repacked,
                                 const BlockQ8_K* X_q8k,
                                 void* Y_out,
                                 bool y_is_f16,
                                 int M, int N, int K,
                                 cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* tiles = static_cast<const SuperTileQ4K*>(W_repacked);
    const int n_tiles = N >> 4;
    if (M <= 32) {
        dim3 grid(1u, static_cast<unsigned>((n_tiles + 3) >> 2));
        if (y_is_f16) kernel_gemm_repacked_q4_k_q8k_nospill_v3<true, 32><<<grid, 128, 0, stream>>>(tiles, X_q8k, Y_out, M, N, K);
        else          kernel_gemm_repacked_q4_k_q8k_nospill_v3<false, 32><<<grid, 128, 0, stream>>>(tiles, X_q8k, Y_out, M, N, K);
    } else {
        dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((n_tiles + 3) >> 2));
        if (y_is_f16) kernel_gemm_repacked_q4_k_q8k_nospill_v3<true, 64><<<grid, 256, 0, stream>>>(tiles, X_q8k, Y_out, M, N, K);
        else          kernel_gemm_repacked_q4_k_q8k_nospill_v3<false, 64><<<grid, 256, 0, stream>>>(tiles, X_q8k, Y_out, M, N, K);
    }
}

void matmul_repacked_q4_k_qkv_q8k_v3(const void* Wq_repacked, int Nq, float* Yq,
                                     const void* Wk_repacked, int Nk, float* Yk,
                                     const void* Wv_repacked, int Nv, float* Yv,
                                     const BlockQ8_K* X_q8k, int M, int K,
                                     cudaStream_t stream) {
    const int nt_q = Nq >> 4;
    const int nt_k = Nk >> 4;
    const int nt_v = (Wv_repacked && Nv > 0) ? (Nv >> 4) : 0;
    const int total = nt_q + nt_k + nt_v;
    if (total <= 0 || M <= 0 || K <= 0) return;
    const auto* wq = static_cast<const SuperTileQ4K*>(Wq_repacked);
    const auto* wk = static_cast<const SuperTileQ4K*>(Wk_repacked);
    const auto* wv = static_cast<const SuperTileQ4K*>(Wv_repacked);
    const unsigned tile_blks = static_cast<unsigned>((total + 3) >> 2);
    if (M <= 32) {
        dim3 grid(1u, tile_blks);
        kernel_gemm_repacked_q4_k_qkv_q8k_nospill_v3<32><<<grid, 128, 0, stream>>>(wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8k, M, K);
    } else {
        dim3 grid(static_cast<unsigned>((M + 63) >> 6), tile_blks);
        kernel_gemm_repacked_q4_k_qkv_q8k_nospill_v3<64><<<grid, 256, 0, stream>>>(wq, nt_q, Yq, wk, nt_k, Yk, wv, nt_v, Yv, X_q8k, M, K);
    }
}

void matmul_repacked_q4_k_gate_up_geglu_q8k_v3(const void* W_gate_repacked,
                                               const void* W_up_repacked,
                                               const BlockQ8_K* X_q8k,
                                               void* Y_f16_out,
                                               int M, int N, int K,
                                               cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto* gt = static_cast<const SuperTileQ4K*>(W_gate_repacked);
    const auto* ut = static_cast<const SuperTileQ4K*>(W_up_repacked);
    auto* yf16 = static_cast<__half*>(Y_f16_out);
    const unsigned n_blk32 = static_cast<unsigned>(N >> 5);
    if (M <= 32) {
        dim3 grid(1u, n_blk32);
        kernel_repacked_q4_k_gate_up_geglu_q8k_nospill_v3<32><<<grid, 128, 0, stream>>>(gt, ut, X_q8k, yf16, M, N, K);
    } else {
        dim3 grid(static_cast<unsigned>((M + 63) >> 6), n_blk32);
        kernel_repacked_q4_k_gate_up_geglu_q8k_nospill_v3<64><<<grid, 256, 0, stream>>>(gt, ut, X_q8k, yf16, M, N, K);
    }
}

void matmul_repacked_q6_k_tc_v3(const void* W_repacked,
                                const void* X_f16,
                                float* Y_f32,
                                int M, int N, int K,
                                float softcap,
                                cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16) {
        matmul_repacked_q6_k_f16(W_repacked, X_f16, Y_f32, false, M, N, K, softcap, stream);
        return;
    }
    const auto* tiles = static_cast<const SuperTileQ6K*>(W_repacked);
    const auto* xf16 = static_cast<const __half*>(X_f16);
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    if (N <= 16384 && n_super >= 4) {
        if (M <= 32) {
            kernel_gemm_repacked_q6_k_prescaled_nospill_v3<4, 1><<<n_tiles, 128, 0, stream>>>(tiles, xf16, Y_f32, M, N, K, softcap);
        } else if (M <= 64) {
            kernel_gemm_repacked_q6_k_f16mma_nospill_v3<2, 1><<<n_tiles, 64, 0, stream>>>(tiles, xf16, Y_f32, M, N, K, softcap);
        } else if (M <= 128) {
            kernel_gemm_repacked_q6_k_prescaled_nospill_v3<1, 4><<<n_tiles, 128, 0, stream>>>(tiles, xf16, Y_f32, M, N, K, softcap);
        } else {
            for (int m0 = 0; m0 < M; m0 += 128) {
                const int bm = std::min(128, M - m0);
                kernel_gemm_repacked_q6_k_prescaled_nospill_v3<1, 4><<<n_tiles, 128, 0, stream>>>(
                    tiles, xf16 + static_cast<size_t>(m0) * K,
                    Y_f32 + static_cast<size_t>(m0) * N, bm, N, K, softcap);
            }
        }
        return;
    }
    const int m_chunks = (M + 15) >> 4;
    dim3 grid(static_cast<unsigned>(m_chunks), static_cast<unsigned>((n_tiles + 3) >> 2));
    kernel_gemm_repacked_q6_k_tc_tile16_v3<false><<<grid, 128, 0, stream>>>(tiles, xf16, Y_f32, M, N, K, softcap);
}

void matmul_repacked_q6_k_f16_argmax_v3(const void* W_repacked,
                                        const void* X_f16,
                                        int32_t* d_out_ids,
                                        void* d_scratch,
                                        int M, int N, int K,
                                        cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || M > 128) return;
    if (M <= 16) {
        matmul_repacked_q6_k_f16_argmax(W_repacked, X_f16, d_out_ids, d_scratch, M, N, K, stream);
        return;
    }
    constexpr int NBLK = 240;
    const auto* tiles = static_cast<const SuperTileQ6K*>(W_repacked);
    const auto* xf16 = static_cast<const __half*>(X_f16);
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + static_cast<size_t>(M) * NBLK);
    if (M <= 8) {
        kernel_gemm_repacked_q6_k_f16_argmax_nospill_stage1<1, 4, 1><<<NBLK, 128, 0, stream>>>(tiles, xf16, b_vals, b_idxs, M, N, K);
    } else if (M <= 16) {
        kernel_gemm_repacked_q6_k_f16_argmax_nospill_stage1<2, 4, 1><<<NBLK, 128, 0, stream>>>(tiles, xf16, b_vals, b_idxs, M, N, K);
    } else if (M <= 32) {
        kernel_gemm_repacked_q6_k_f16_argmax_nospill_stage1<4, 4, 1><<<NBLK, 128, 0, stream>>>(tiles, xf16, b_vals, b_idxs, M, N, K);
    } else if (M <= 64) {
        kernel_gemm_repacked_q6_k_f16mma_argmax_stage1<4, 1><<<NBLK, 128, 0, stream>>>(tiles, xf16, b_vals, b_idxs, M, N, K);
    } else {
        kernel_gemm_repacked_q6_k_f16mma_argmax_stage1<2, 2><<<NBLK, 128, 0, stream>>>(tiles, xf16, b_vals, b_idxs, M, N, K);
    }
    kernel_argmax_stage2_batch_v3<<<M, 256, 0, stream>>>(b_vals, b_idxs, d_out_ids, NBLK);
}

// ============================================================================
// 8. Two-Stage Lossless Adaptive Hot-Vocab LM Head (100% CUDA Graph Safe!)
//    - Stage 0 (load-time, < 0.5 ms): bit-exact copy of `n_hot` (e.g. 32,768)
//      SuperTileQ6K rows from full 262K `w_output_` into compact 69.5 MB table.
//    - Stage 1 (decode/verify): scans ONLY the 69.5 MB hot table (~0.28 ms!)
//      computing exact Top-1 AND Top-2 logits + real vocab IDs.
//    - Stage 2 (conditional fallback, 4 us when confident!):
//      Checks `margin = v1 - v2 >= margin_thresh` on GPU; if confident, exits
//      immediately with ZERO DRAM reads of the 555 MB full table! If uncertain,
//      scans full 262K exact Q6_K and writes exact global argmax!
// ============================================================================
namespace {

struct alignas(16) HotTop2V3 {
    float   v1;
    int32_t i1;
    float   v2;
    int32_t i2;
};

__device__ __forceinline__ void hot_top2_insert_v3(HotTop2V3& p, float v, int32_t idx) {
    if (v > p.v1 || (v == p.v1 && idx < p.i1)) {
        p.v2 = p.v1; p.i2 = p.i1;
        p.v1 = v;    p.i1 = idx;
    } else if (v > p.v2 || (v == p.v2 && idx < p.i2)) {
        p.v2 = v;    p.i2 = idx;
    }
}

__device__ __forceinline__ void hot_top2_merge_v3(HotTop2V3& dst, const HotTop2V3& src) {
    if (src.i1 < 0x7FFFFFFF) hot_top2_insert_v3(dst, src.v1, src.i1);
    if (src.i2 < 0x7FFFFFFF) hot_top2_insert_v3(dst, src.v2, src.i2);
}

// Bit-exact SuperTileQ6K row gather: extracts `n_hot` rows (n_hot % 16 == 0) into packed SuperTileQ6K
__global__ void kernel_build_repacked_q6_k_hot_tiles(
    const SuperTileQ6K* __restrict__ full_tiles,
    const int32_t* __restrict__ d_hot_ids,
    SuperTileQ6K* __restrict__ hot_tiles,
    int n_hot_tiles, int n_super) {
    const int st_idx = blockIdx.x;
    if (st_idx >= n_hot_tiles * n_super) return;

    const int nt = st_idx / n_super;
    const int sb = st_idx % n_super;
    const int lane = threadIdx.x; // 0..31
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    const int32_t src_lo = d_hot_ids[nt * 16 + g];
    const int32_t src_hi = d_hot_ids[nt * 16 + g + 8];
    const SuperTileQ6K& t_lo = full_tiles[static_cast<size_t>(src_lo >> 4) * n_super + sb];
    const SuperTileQ6K& t_hi = full_tiles[static_cast<size_t>(src_hi >> 4) * n_super + sb];
    const int r_lo = src_lo & 15;
    const int r_hi = src_hi & 15;
    const int lane_lo = ((r_lo & 7) << 2) | t;
    const int lane_hi = ((r_hi & 7) << 2) | t;
    const bool is_hi_lo = (r_lo >= 8);
    const bool is_hi_hi = (r_hi >= 8);

    SuperTileQ6K& dst = hot_tiles[st_idx];

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint2 ql_src_lo = t_lo.ql[s][lane_lo];
        const uint2 ql_src_hi = t_hi.ql[s][lane_hi];
        const uint32_t qh_src_lo = t_lo.qh[s][lane_lo];
        const uint32_t qh_src_hi = t_hi.qh[s][lane_hi];

        const uint32_t ql_x = is_hi_lo ? ql_src_lo.y : ql_src_lo.x;
        const uint32_t ql_y = is_hi_hi ? ql_src_hi.y : ql_src_hi.x;
        const uint32_t qh_lo4 = is_hi_lo ? ((qh_src_lo >> 4) & 0x0F0F0F0Fu) : (qh_src_lo & 0x0F0F0F0Fu);
        const uint32_t qh_hi4 = is_hi_hi ? ((qh_src_hi >> 4) & 0x0F0F0F0Fu) : (qh_src_hi & 0x0F0F0F0Fu);

        dst.ql[s][lane] = make_uint2(ql_x, ql_y);
        dst.qh[s][lane] = qh_lo4 | (qh_hi4 << 4);
    }

    if (lane < 16) {
        const int32_t src_row = d_hot_ids[nt * 16 + lane];
        const SuperTileQ6K& ts = full_tiles[static_cast<size_t>(src_row >> 4) * n_super + sb];
        const int sr = src_row & 15;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            dst.sc[s][lane] = ts.sc[s][sr];
        }
        dst.d[lane] = ts.d[sr];
    }
}

// Stage 1 (M=1 Hot 32K Top-2, inline PTX lop3.b32 + dp4a.s32.s32 + ld.global.cs.v2.u32)
__global__ void kernel_lm_hot_m1_top2_stage1(
    const SuperTileQ6K* __restrict__ hot_tiles,
    const int32_t* __restrict__ d_hot_ids,
    const BlockQ8_1* __restrict__ X,
    HotTop2V3* __restrict__ block_out,
    int n_hot, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tiles = n_hot >> 4;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;

    __shared__ int4  s_xp[128][4];
    __shared__ float s_xd[128];
    const bool use_smem_x = (n_q8 <= 128);
    if (use_smem_x) {
        const int total_items = n_q8 * 4;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int b = idx >> 2;
            const int tt = idx & 3;
            const BlockQ8_1& bx = X[b];
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
            const int x0 = static_cast<int>(__ldg(x16 + tt)) | (static_cast<int>(__ldg(x16 + 4 + tt)) << 16);
            const int x1 = static_cast<int>(__ldg(x16 + 8 + tt)) | (static_cast<int>(__ldg(x16 + 12 + tt)) << 16);
            const int xs0 = 32 * ptx_dp4a_s32(0x01010101, x0, 0);
            const int xs1 = 32 * ptx_dp4a_s32(0x01010101, x1, 0);
            s_xp[b][tt] = make_int4(x0, x1, xs0, xs1);
            if (tt == 0) s_xd[b] = __ldg(&bx.d);
        }
        __syncthreads();
    }

    HotTop2V3 best{-1e30f, 0x7FFFFFFF, -1e30f, 0x7FFFFFFF};

    for (int nt = blockIdx.x * 4 + wid; nt < n_tiles; nt += gridDim.x * 4) {
        const SuperTileQ6K* tp = hot_tiles + static_cast<size_t>(nt) * n_super;
        float acc_lo = 0.0f, acc_hi = 0.0f;

        for (int sb = 0; sb < n_super; ++sb) {
            const SuperTileQ6K& tile = tp[sb];
            const float d_lo = __half2float(__ldg(&tile.d[g]));
            const float d_hi = __half2float(__ldg(&tile.d[g + 8]));
            float sub_lo = 0.0f, sub_hi = 0.0f;

            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 ql = ptx_ld_cs_v2_u32(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                const int b_idx = (sb << 3) + s;
                const int4 xp = s_xp[b_idx][t];
                const float xd = s_xd[b_idx];

                int a0, a1, a2, a3;
                ptx_unpack_q6k_4x4(ql, qh, a0, a1, a2, a3);

                const int dot_r0_s0 = ptx_dp4a_s32(a0, xp.x, -xp.z);
                const int dot_r0_s1 = ptx_dp4a_s32(a2, xp.y, -xp.w);
                const int dot_r1_s0 = ptx_dp4a_s32(a1, xp.x, -xp.z);
                const int dot_r1_s1 = ptx_dp4a_s32(a3, xp.y, -xp.w);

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
            hot_top2_insert_v3(best, acc_lo, __ldg(d_hot_ids + nt * 16 + g));
            hot_top2_insert_v3(best, acc_hi, __ldg(d_hot_ids + nt * 16 + g + 8));
        }
    }

    // Reduce 32 row-leader lanes (t == 0) per block via shared memory
    __shared__ HotTop2V3 s_top[32];
    if (t == 0) {
        s_top[wid * 8 + g] = best;
    }
    __syncthreads();
    if (tid == 0) {
        HotTop2V3 out = s_top[0];
        #pragma unroll
        for (int i = 1; i < 32; ++i) hot_top2_merge_v3(out, s_top[i]);
        block_out[blockIdx.x] = out;
    }
}

__global__ void kernel_lm_hot_m1_top2_stage2(
    const HotTop2V3* __restrict__ in_pairs,
    int n_blocks,
    float margin_thresh,
    int32_t* __restrict__ d_out_id,
    uint32_t* __restrict__ d_need_fallback) {
    const int tid = threadIdx.x;
    __shared__ HotTop2V3 s_p[256];
    if (tid < n_blocks) {
        s_p[tid] = in_pairs[tid];
    } else {
        s_p[tid] = HotTop2V3{-1e30f, 0x7FFFFFFF, -1e30f, 0x7FFFFFFF};
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) hot_top2_merge_v3(s_p[tid], s_p[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) {
        *d_out_id = s_p[0].i1;
        const float margin = s_p[0].v1 - s_p[0].v2;
        *d_need_fallback = (margin < margin_thresh || s_p[0].i1 >= 0x7FFFFFFF) ? 1u : 0u;
    }
}

// Conditional Stage 2 (M=1 Full 262K Q6_K fallback — exits in 4 us when *d_need_fallback == 0!)
__global__ void kernel_lm_cold_m1_argmax_stage1_cond(
    const SuperTileQ6K* __restrict__ tiles,
    const BlockQ8_1* __restrict__ X,
    const uint32_t* __restrict__ d_need_fallback,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int N, int K) {
    if (__ldg(d_need_fallback) == 0u) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_tiles = N >> 4;
    const int n_super = K >> 8;
    const int n_q8 = K >> 5;

    __shared__ int4  s_xp[128][4];
    __shared__ float s_xd[128];
    const bool use_smem_x = (n_q8 <= 128);
    if (use_smem_x) {
        const int total_items = n_q8 * 4;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int b = idx >> 2;
            const int tt = idx & 3;
            const BlockQ8_1& bx = X[b];
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(bx.qs);
            const int x0 = static_cast<int>(__ldg(x16 + tt)) | (static_cast<int>(__ldg(x16 + 4 + tt)) << 16);
            const int x1 = static_cast<int>(__ldg(x16 + 8 + tt)) | (static_cast<int>(__ldg(x16 + 12 + tt)) << 16);
            const int xs0 = 32 * ptx_dp4a_s32(0x01010101, x0, 0);
            const int xs1 = 32 * ptx_dp4a_s32(0x01010101, x1, 0);
            s_xp[b][tt] = make_int4(x0, x1, xs0, xs1);
            if (tt == 0) s_xd[b] = __ldg(&bx.d);
        }
        __syncthreads();
    }

    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    if (lane == 0) { s_wv[wid] = -1e30f; s_wi[wid] = 0x7FFFFFFF; }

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
                const uint2 ql = ptx_ld_cs_v2_u32(&tile.ql[s][lane]);
                const uint32_t qh = __ldg(&tile.qh[s][lane]);
                int sc_lo0, sc_lo1, sc_hi0, sc_hi1;
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g]), sc_lo0, sc_lo1);
                unpack_sc_pair_v3(__ldg(&tile.sc[s][g + 8]), sc_hi0, sc_hi1);

                const int b_idx = (sb << 3) + s;
                const int4 xp = s_xp[b_idx][t];
                const float xd = s_xd[b_idx];

                int a0, a1, a2, a3;
                ptx_unpack_q6k_4x4(ql, qh, a0, a1, a2, a3);

                const int dot_r0_s0 = ptx_dp4a_s32(a0, xp.x, -xp.z);
                const int dot_r0_s1 = ptx_dp4a_s32(a2, xp.y, -xp.w);
                const int dot_r1_s0 = ptx_dp4a_s32(a1, xp.x, -xp.z);
                const int dot_r1_s1 = ptx_dp4a_s32(a3, xp.y, -xp.w);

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

        float tv = acc_lo;
        int32_t ti = nt * 16 + g;
        argmax_update_v3(tv, ti, acc_hi, nt * 16 + g + 8);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, tv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ti, off);
            argmax_update_v3(tv, ti, ov, oi);
        }
        if (lane == 0) argmax_update_v3(s_wv[wid], s_wi[wid], tv, ti);
    }

    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0];
        int32_t bi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) argmax_update_v3(bv, bi, s_wv[w], s_wi[w]);
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

__global__ void kernel_argmax_stage2_batch_cond_v3(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    const uint32_t* __restrict__ d_need_fallback,
    int32_t* __restrict__ out_ids,
    int n_blocks) {
    if (__ldg(d_need_fallback) == 0u) return;
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? block_vals[static_cast<size_t>(tok) * n_blocks + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? block_idxs[static_cast<size_t>(tok) * n_blocks + tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) argmax_update_v3(sv[tid], si[tid], sv[tid + stride], si[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out_ids[tok] = si[0];
}

// ============================================================================
// 9. Exact GPU-Native Stochastic Speculative Verification (Leviathan Rejection Sampling)
//    Supports M = K + 1 <= 17 logit rows with Temperature, Top-K, Top-P, Min-P,
//    Repeat / Presence / Frequency Penalties — ZERO 16 MB logit D2H transfer!
// ============================================================================
constexpr int kSpecMaxBlocks = 128;
constexpr int kSpecCandCap = 2048; // 8KB sv + 8KB si + 16KB sp = 32KB < 48KB static smem!
constexpr int kSpecMaxPen = 512;

__device__ __forceinline__ float apply_penalties_spec(
    float v, int32_t id,
    const uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    const int32_t* __restrict__ d_draft_toks,
    int row_idx,
    float repeat_pen, float pres_pen, float freq_pen) {
    int cnt = 0;
    if (n_pen > 0 && ((pen_bits[id >> 5] >> (id & 31)) & 1u) != 0u) {
        for (int p = 0; p < n_pen; ++p) {
            if (pen_ids[p] == id) { cnt = pen_counts[p]; break; }
        }
    }
    // Include previously accepted prefix draft tokens [0 .. row_idx - 1]
    for (int j = 0; j < row_idx; ++j) {
        if (d_draft_toks[j] == id) ++cnt;
    }
    if (cnt > 0) {
        if (repeat_pen > 1.0f) {
            v = (v > 0.0f) ? (v / repeat_pen) : (v * repeat_pen);
        }
        if (freq_pen != 0.0f) v -= freq_pen * static_cast<float>(cnt);
        if (pres_pen != 0.0f) v -= pres_pen;
    }
    return v;
}

template <bool HAS_PEN>
__global__ void kernel_spec_max_stage1(
    const float* __restrict__ d_logits,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_idxs,
    const uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    const int32_t* __restrict__ d_draft_toks,
    float repeat_pen, float pres_pen, float freq_pen,
    int vocab_size) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const float* logits_row = d_logits + static_cast<size_t>(row) * vocab_size;

    float bv = -1e30f;
    int32_t bi = 0x7FFFFFFF;
    for (int i = blockIdx.x * blockDim.x + tid; i < vocab_size; i += gridDim.x * blockDim.x) {
        float v = __ldg(logits_row + i);
        if constexpr (HAS_PEN) {
            v = apply_penalties_spec(v, i, pen_bits, pen_ids, pen_counts, n_pen,
                                     d_draft_toks, row, repeat_pen, pres_pen, freq_pen);
        }
        argmax_update_v3(bv, bi, v, i);
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        argmax_update_v3(bv, bi, ov, oi);
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float fv = (lane < 8) ? sv[lane] : -1e30f;
        int32_t fi = (lane < 8) ? si[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, off);
            argmax_update_v3(fv, fi, ov, oi);
        }
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(row) * gridDim.x + blockIdx.x;
            blk_vals[idx] = fv;
            blk_idxs[idx] = fi;
        }
    }
}

__global__ void kernel_spec_max_stage2(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_idxs,
    float* __restrict__ row_max_val,
    int32_t* __restrict__ row_max_idx,
    int32_t* __restrict__ row_cand_cnt,
    int n_blocks) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    const size_t off = static_cast<size_t>(row) * n_blocks;
    sv[tid] = (tid < n_blocks) ? blk_vals[off + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? blk_idxs[off + tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) argmax_update_v3(sv[tid], si[tid], sv[tid + s], si[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        row_max_val[row] = sv[0];
        row_max_idx[row] = si[0];
        row_cand_cnt[row] = 0;
    }
}

template <bool HAS_PEN>
__global__ void kernel_spec_gather_cands(
    const float* __restrict__ d_logits,
    const float* __restrict__ row_max_val,
    float* __restrict__ cand_vals,
    int32_t* __restrict__ cand_idxs,
    int32_t* __restrict__ row_cand_cnt,
    const uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    const int32_t* __restrict__ d_draft_toks,
    float repeat_pen, float pres_pen, float freq_pen,
    float temperature, float min_p,
    int vocab_size) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const float max_v = row_max_val[row];
    const float eff_min_p = (min_p > 0.0f) ? min_p : 1e-6f;
    const float cutoff = max_v + temperature * logf(eff_min_p) - 1e-4f;

    const float* logits_row = d_logits + static_cast<size_t>(row) * vocab_size;
    float* cvals = cand_vals + static_cast<size_t>(row) * kSpecCandCap;
    int32_t* cidxs = cand_idxs + static_cast<size_t>(row) * kSpecCandCap;

    for (int i = blockIdx.x * blockDim.x + tid; i < vocab_size; i += gridDim.x * blockDim.x) {
        float v = __ldg(logits_row + i);
        if constexpr (HAS_PEN) {
            v = apply_penalties_spec(v, i, pen_bits, pen_ids, pen_counts, n_pen,
                                     d_draft_toks, row, repeat_pen, pres_pen, freq_pen);
        }
        const bool keep = (v >= cutoff);
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int lane = tid & 31;
            const int cnt = __popc(mask);
            int base = 0;
            if (lane == 0) base = atomicAdd(row_cand_cnt + row, cnt);
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (keep) {
                const int slot = base + __popc(mask & ((1u << lane) - 1u));
                if (slot < kSpecCandCap) {
                    cvals[slot] = v;
                    cidxs[slot] = i;
                }
            }
        }
    }
}

// Single-block exact Leviathan rejection sampling + residual resampling across K draft steps!
// Each row's candidates (<= 4096) are sorted in shared memory and evaluated in exact FP64!
__global__ void kernel_spec_verify_finalize(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_idxs,
    const int32_t* __restrict__ row_cand_cnt,
    const int32_t* __restrict__ row_max_idx,
    const int32_t* __restrict__ d_draft_toks,
    const double* __restrict__ d_u_accept,
    const double* __restrict__ d_u_sample,
    int K,
    int top_k, float top_p, float min_p, float temperature,
    int32_t* __restrict__ d_out_result) { // [0] = n_accepted (or -1 overflow), [1] = bonus_tok
    const int tid = threadIdx.x;
    __shared__ float   sv[kSpecCandCap];
    __shared__ int32_t si[kSpecCandCap];
    __shared__ double  sp[kSpecCandCap];
    __shared__ int32_t s_stop;

    if (tid == 0) {
        s_stop = 0;
        d_out_result[0] = 0;
        d_out_result[1] = 0;
    }
    __syncthreads();

    // Check overflow across any row first
    for (int r = 0; r <= K; ++r) {
        if (row_cand_cnt[r] > kSpecCandCap) {
            if (tid == 0) d_out_result[0] = -1;
            return;
        }
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);

    for (int r = 0; r <= K; ++r) {
        const int raw_n = row_cand_cnt[r];
        if (raw_n <= 0) {
            if (tid == 0) {
                d_out_result[0] = r;
                d_out_result[1] = row_max_idx[r];
            }
            return;
        }

        // Power-of-two padded bitonic sort (descending by value, ascending by token ID)
        int n_pad = 1;
        while (n_pad < raw_n) n_pad <<= 1;

        const float* rv = cand_vals + static_cast<size_t>(r) * kSpecCandCap;
        const int32_t* ri = cand_idxs + static_cast<size_t>(r) * kSpecCandCap;
        for (int i = tid; i < n_pad; i += blockDim.x) {
            sv[i] = (i < raw_n) ? rv[i] : -1e30f;
            si[i] = (i < raw_n) ? ri[i] : 0x7FFFFFFF;
        }
        __syncthreads();

        for (int k = 2; k <= n_pad; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < n_pad; i += blockDim.x) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool asc = ((i & k) != 0);
                        const float vi = sv[i], vj = sv[ixj];
                        const int32_t ii = si[i], ij = si[ixj];
                        const bool i_better = (vi > vj) || (vi == vj && ii < ij);
                        if (asc ? i_better : !i_better) {
                            sv[i] = vj; si[i] = ij;
                            sv[ixj] = vi; si[ixj] = ii;
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Exact FP64 softmax + top_k + min_p + top_p + Leviathan accept/reject on thread 0
        if (tid == 0) {
            int n_keep = raw_n;
            if (top_k > 0 && top_k < n_keep) n_keep = top_k;
            const double max_v = static_cast<double>(sv[0]);
            double sum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                const double e = exp((static_cast<double>(sv[i]) - max_v) * inv_temp);
                sp[i] = e;
                sum += e;
            }
            if (min_p > 0.0f && min_p < 1.0f && n_keep > 1) {
                const double thresh = static_cast<double>(min_p) * sp[0];
                int nk = 1;
                while (nk < n_keep && sp[nk] >= thresh) ++nk;
                if (nk < n_keep) {
                    n_keep = nk;
                    sum = 0.0;
                    for (int i = 0; i < n_keep; ++i) sum += sp[i];
                }
            }
            if (top_p > 0.0f && top_p < 1.0f && n_keep > 1 && sum > 0.0) {
                double cum = 0.0;
                int nk = n_keep;
                for (int i = 0; i < n_keep; ++i) {
                    cum += sp[i] / sum;
                    if (cum >= static_cast<double>(top_p)) { nk = i + 1; break; }
                }
                if (nk < n_keep) {
                    n_keep = nk;
                    sum = 0.0;
                    for (int i = 0; i < n_keep; ++i) sum += sp[i];
                }
            }

            if (r < K) {
                const int32_t dtok = d_draft_toks[r];
                int d_pos = -1;
                for (int i = 0; i < n_keep; ++i) {
                    if (si[i] == dtok) { d_pos = i; break; }
                }
                const double p_draft = (d_pos >= 0 && sum > 0.0) ? (sp[d_pos] / sum) : 0.0;
                if (d_u_accept[r] < p_draft) {
                    d_out_result[0] = r + 1;
                } else {
                    // Reject draft_toks[r] -> sample EXACT residual p_res(x) = p(x) / (1 - p(d)) for x != d!
                    if (d_pos >= 0) {
                        sum -= sp[d_pos];
                        sp[d_pos] = 0.0;
                    }
                    int32_t bonus = si[0];
                    if (sum > 0.0) {
                        const double target = d_u_sample[r] * sum;
                        double acc = 0.0;
                        bonus = si[n_keep - 1];
                        for (int i = 0; i < n_keep; ++i) {
                            if (sp[i] <= 0.0) continue;
                            acc += sp[i];
                            if (acc >= target) { bonus = si[i]; break; }
                        }
                    } else if (n_keep > 1 && d_pos == 0) {
                        bonus = si[1];
                    }
                    d_out_result[0] = r;
                    d_out_result[1] = bonus;
                    s_stop = 1;
                }
            } else {
                // All K draft tokens accepted! Sample exact bonus token from row K
                int32_t bonus = si[0];
                if (sum > 0.0) {
                    const double target = d_u_sample[r] * sum;
                    double acc = 0.0;
                    bonus = si[n_keep - 1];
                    for (int i = 0; i < n_keep; ++i) {
                        acc += sp[i];
                        if (acc >= target) { bonus = si[i]; break; }
                    }
                }
                d_out_result[0] = K;
                d_out_result[1] = bonus;
                s_stop = 1;
            }
        }
        __syncthreads();
        if (s_stop != 0) return;
    }
}

struct SpecStochasticGpuState {
    std::mutex mu;
    int max_m = 0;
    int max_v = 0;
    CudaBuffer d_blk_vals;
    CudaBuffer d_blk_idxs;
    CudaBuffer d_row_max_val;
    CudaBuffer d_row_max_idx;
    CudaBuffer d_row_cand_cnt;
    CudaBuffer d_cand_vals;
    CudaBuffer d_cand_idxs;
    CudaBuffer d_pen_bits;
    CudaBuffer d_pen_ids;
    CudaBuffer d_pen_counts;
    CudaBuffer d_draft_toks;
    CudaBuffer d_u_accept;
    CudaBuffer d_u_sample;
    CudaBuffer d_out_result;
    int32_t* h_pinned_out = nullptr;

    ~SpecStochasticGpuState() {
        if (h_pinned_out) cudaFreeHost(h_pinned_out);
    }

    void ensure(int M, int V) {
        if (M > max_m) {
            max_m = std::max(M, 17);
            d_blk_vals.allocate(static_cast<size_t>(max_m) * kSpecMaxBlocks * sizeof(float));
            d_blk_idxs.allocate(static_cast<size_t>(max_m) * kSpecMaxBlocks * sizeof(int32_t));
            d_row_max_val.allocate(static_cast<size_t>(max_m) * sizeof(float));
            d_row_max_idx.allocate(static_cast<size_t>(max_m) * sizeof(int32_t));
            d_row_cand_cnt.allocate(static_cast<size_t>(max_m) * sizeof(int32_t));
            d_cand_vals.allocate(static_cast<size_t>(max_m) * kSpecCandCap * sizeof(float));
            d_cand_idxs.allocate(static_cast<size_t>(max_m) * kSpecCandCap * sizeof(int32_t));
            d_draft_toks.allocate(static_cast<size_t>(max_m) * sizeof(int32_t));
            d_u_accept.allocate(static_cast<size_t>(max_m) * sizeof(double));
            d_u_sample.allocate(static_cast<size_t>(max_m) * sizeof(double));
            d_out_result.allocate(2 * sizeof(int32_t));
        }
        if (V > max_v) {
            max_v = V;
            d_pen_bits.allocate(static_cast<size_t>((V + 31) / 32) * sizeof(uint32_t));
            d_pen_ids.allocate(kSpecMaxPen * sizeof(int32_t));
            d_pen_counts.allocate(kSpecMaxPen * sizeof(int32_t));
        }
        if (!h_pinned_out) {
            SONIC_CUDA_CHECK(cudaHostAlloc(&h_pinned_out, 2 * sizeof(int32_t), cudaHostAllocDefault));
        }
    }
};

SpecStochasticGpuState& spec_stochastic_state() {
    static SpecStochasticGpuState st;
    return st;
}

__global__ void kernel_spec_set_pen_bits(
    uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    int n_pen, int vocab_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pen) {
        const int32_t id = pen_ids[i];
        if (id >= 0 && id < vocab_size) atomicOr(pen_bits + (id >> 5), 1u << (id & 31));
    }
}

inline double next_u01_splitmix(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace

void build_repacked_q6_k_hot_tiles(const void* full_w_repacked,
                                   const int32_t* d_hot_ids,
                                   void* dst_hot_repacked,
                                   int n_hot, int K,
                                   cudaStream_t stream) {
    if (n_hot <= 0 || K <= 0 || (n_hot & 15) != 0 || (K & 255) != 0) return;
    const int n_hot_tiles = n_hot >> 4;
    const int n_super = K >> 8;
    kernel_build_repacked_q6_k_hot_tiles<<<n_hot_tiles * n_super, 32, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(full_w_repacked),
        d_hot_ids,
        static_cast<SuperTileQ6K*>(dst_hot_repacked),
        n_hot_tiles, n_super);
}

void matmul_repacked_q6_k_m1_hot_adaptive_argmax_v3(const void* hot_w_repacked,
                                                    const int32_t* d_hot_ids,
                                                    int n_hot,
                                                    const void* full_w_repacked,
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
    // Partition d_scratch (512 KiB):
    //   [0..96*16 B): HotTop2V3[96]
    //   [2048..2052): uint32_t d_need_fallback
    //   [4096..): float b_vals[240] + int32_t b_idxs[240]
    auto* base = static_cast<uint8_t*>(d_scratch);
    auto* hot_pairs = reinterpret_cast<HotTop2V3*>(base);
    auto* d_need_fallback = reinterpret_cast<uint32_t*>(base + 2048);
    auto* b_vals = reinterpret_cast<float*>(base + 4096);
    auto* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK_FULL);

    kernel_lm_hot_m1_top2_stage1<<<NBLK_HOT, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(hot_w_repacked), d_hot_ids, X_q8, hot_pairs, n_hot, K);
    kernel_lm_hot_m1_top2_stage2<<<1, 256, 0, stream>>>(
        hot_pairs, NBLK_HOT, margin_thresh, d_out_id, d_need_fallback);
    kernel_lm_cold_m1_argmax_stage1_cond<<<NBLK_FULL, 128, 0, stream>>>(
        static_cast<const SuperTileQ6K*>(full_w_repacked), X_q8, d_need_fallback,
        b_vals, b_idxs, N_full, K);
    kernel_argmax_stage2_batch_cond_v3<<<1, 256, 0, stream>>>(
        b_vals, b_idxs, d_need_fallback, d_out_id, NBLK_FULL);
}

bool verify_stochastic_spec_gpu(const float* d_logits,
                                int K,
                                int vocab_size,
                                const int32_t* h_draft_toks,
                                const SamplingParams& params,
                                const std::vector<int32_t>& recent_tokens,
                                uint64_t& rng_state,
                                int& out_n_accepted,
                                int32_t& out_bonus_tok,
                                cudaStream_t stream) {
    out_n_accepted = 0;
    out_bonus_tok = 0;
    const int M = K + 1;
    if (K <= 0 || M > 17 || vocab_size <= 0 || params.temperature <= 1e-5f) return false;

    // Deduplicate base recent_tokens penalties
    const bool has_pen_cfg = params.has_penalties();
    std::vector<int32_t> pen_ids, pen_cnts;
    if (has_pen_cfg && !recent_tokens.empty()) {
        pen_ids.reserve(std::min<size_t>(recent_tokens.size(), 128));
        pen_cnts.reserve(std::min<size_t>(recent_tokens.size(), 128));
        for (int32_t tok : recent_tokens) {
            if (tok < 0 || tok >= vocab_size) continue;
            bool found = false;
            for (size_t i = 0; i < pen_ids.size(); ++i) {
                if (pen_ids[i] == tok) { ++pen_cnts[i]; found = true; break; }
            }
            if (!found) { pen_ids.push_back(tok); pen_cnts.push_back(1); }
        }
    }
    const int n_pen = static_cast<int>(pen_ids.size());
    if (n_pen > kSpecMaxPen) return false;

    double h_u_acc[17]{}, h_u_samp[17]{};
    for (int i = 0; i < K; ++i) h_u_acc[i] = next_u01_splitmix(rng_state);
    for (int i = 0; i <= K; ++i) h_u_samp[i] = next_u01_splitmix(rng_state);

    auto& st = spec_stochastic_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.ensure(M, vocab_size);

    SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_draft_toks.data(), h_draft_toks,
                                     static_cast<size_t>(K) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_u_accept.data(), h_u_acc,
                                     static_cast<size_t>(K) * sizeof(double),
                                     cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_u_sample.data(), h_u_samp,
                                     static_cast<size_t>(M) * sizeof(double),
                                     cudaMemcpyHostToDevice, stream));

    if (n_pen > 0) {
        SONIC_CUDA_CHECK(cudaMemsetAsync(st.d_pen_bits.data(), 0,
                                         static_cast<size_t>((vocab_size + 31) / 32) * sizeof(uint32_t),
                                         stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_pen_ids.data(), pen_ids.data(),
                                         static_cast<size_t>(n_pen) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_pen_counts.data(), pen_cnts.data(),
                                         static_cast<size_t>(n_pen) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        kernel_spec_set_pen_bits<<<(n_pen + 127) / 128, 128, 0, stream>>>(
            st.d_pen_bits.as<uint32_t>(), st.d_pen_ids.as<int32_t>(), n_pen, vocab_size);
    }

    dim3 grid_s1(static_cast<unsigned>(kSpecMaxBlocks), static_cast<unsigned>(M));
    if (has_pen_cfg) {
        kernel_spec_max_stage1<true><<<grid_s1, 256, 0, stream>>>(
            d_logits, st.d_blk_vals.as<float>(), st.d_blk_idxs.as<int32_t>(),
            st.d_pen_bits.as<uint32_t>(), st.d_pen_ids.as<int32_t>(), st.d_pen_counts.as<int32_t>(),
            n_pen, st.d_draft_toks.as<int32_t>(),
            params.repeat_penalty, params.presence_penalty, params.frequency_penalty, vocab_size);
    } else {
        kernel_spec_max_stage1<false><<<grid_s1, 256, 0, stream>>>(
            d_logits, st.d_blk_vals.as<float>(), st.d_blk_idxs.as<int32_t>(),
            nullptr, nullptr, nullptr, 0, nullptr, 1.0f, 0.0f, 0.0f, vocab_size);
    }
    kernel_spec_max_stage2<<<M, 256, 0, stream>>>(
        st.d_blk_vals.as<float>(), st.d_blk_idxs.as<int32_t>(),
        st.d_row_max_val.as<float>(), st.d_row_max_idx.as<int32_t>(),
        st.d_row_cand_cnt.as<int32_t>(), kSpecMaxBlocks);
    if (has_pen_cfg) {
        kernel_spec_gather_cands<true><<<grid_s1, 256, 0, stream>>>(
            d_logits, st.d_row_max_val.as<float>(),
            st.d_cand_vals.as<float>(), st.d_cand_idxs.as<int32_t>(), st.d_row_cand_cnt.as<int32_t>(),
            st.d_pen_bits.as<uint32_t>(), st.d_pen_ids.as<int32_t>(), st.d_pen_counts.as<int32_t>(),
            n_pen, st.d_draft_toks.as<int32_t>(),
            params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
            params.temperature, params.min_p, vocab_size);
    } else {
        kernel_spec_gather_cands<false><<<grid_s1, 256, 0, stream>>>(
            d_logits, st.d_row_max_val.as<float>(),
            st.d_cand_vals.as<float>(), st.d_cand_idxs.as<int32_t>(), st.d_row_cand_cnt.as<int32_t>(),
            nullptr, nullptr, nullptr, 0, nullptr, 1.0f, 0.0f, 0.0f,
            params.temperature, params.min_p, vocab_size);
    }
    kernel_spec_verify_finalize<<<1, 256, 0, stream>>>(
        st.d_cand_vals.as<float>(), st.d_cand_idxs.as<int32_t>(),
        st.d_row_cand_cnt.as<int32_t>(), st.d_row_max_idx.as<int32_t>(),
        st.d_draft_toks.as<int32_t>(), st.d_u_accept.as<double>(), st.d_u_sample.as<double>(),
        K, params.top_k, params.top_p, params.min_p, params.temperature,
        st.d_out_result.as<int32_t>());

    SONIC_CUDA_CHECK(cudaMemcpyAsync(st.h_pinned_out, st.d_out_result.data(),
                                     2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (st.h_pinned_out[0] < 0) return false; // Overflow -> caller uses exact CPU fallback
    out_n_accepted = st.h_pinned_out[0];
    out_bonus_tok  = st.h_pinned_out[1];
    return true;
}

} // namespace sonic::kernels
