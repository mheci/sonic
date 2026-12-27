#include "sonic/kernels.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

namespace sonic::kernels {

namespace {

constexpr int DECODE_SPLITS = 8;

__device__ __forceinline__ float warp_sum_attn(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Helper to read K or V element `d` from paged KV cache (F16 / FP8_E4M3 / Q8_0 / Q4_0)
template <int KV_DTYPE>
__device__ __forceinline__ float load_kv_elem(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int phys_page,
    int slot_in_page,
    int kv_head,
    int d,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    size_t page_bytes) {
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    if constexpr (KV_DTYPE == 0) { // F16
        const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
        return __half2float(reinterpret_cast<const __half*>(pool + page_off)[elem_idx]);
    } else if constexpr (KV_DTYPE == 1) { // FP8_E4M3 (per-32-element block scale)
        const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        const float v = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(pool + page_off)[elem_idx]);
        return v * scales[sc_idx];
    } else if constexpr (KV_DTYPE == 2) { // Q8_0
        const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        const int8_t q = reinterpret_cast<const int8_t*>(pool + page_off)[elem_idx];
        return static_cast<float>(q) * scales[sc_idx];
    } else { // Q4_0 (interleaved even/odd nibbles + 8 offset, per-32 scale)
        const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
        const size_t row_off = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * row_bytes;
        const uint8_t packed = (pool + page_off)[row_off + (d >> 1)];
        const int q = ((d & 1) == 0) ? (static_cast<int>(packed & 0xFu) - 8)
                                     : (static_cast<int>(packed >> 4) - 8);
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        return static_cast<float>(q) * scales[sc_idx];
    }
}

// Vectorized warp-wide row load from Paged KV Cache (F16 / FP8_E4M3 / Q8_0 / Q4_0) -> FP16 shared memory!
__device__ __forceinline__ uint4 pack_8f_to_u4_h2(float a0, float a1, float a2, float a3,
                                                  float a4, float a5, float a6, float a7) {
    __half2 h0 = __floats2half2_rn(a0, a1);
    __half2 h1 = __floats2half2_rn(a2, a3);
    __half2 h2 = __floats2half2_rn(a4, a5);
    __half2 h3 = __floats2half2_rn(a6, a7);
    uint4 out;
    memcpy(&out.x, &h0, 4);
    memcpy(&out.y, &h1, 4);
    memcpy(&out.z, &h2, 4);
    memcpy(&out.w, &h3, 4);
    return out;
}

template <int KV_DTYPE, int HEAD_DIM>
__device__ __forceinline__ void load_kv_row_to_smem_f16(
    const uint8_t* __restrict__ pool,
    const float* __restrict__ scales,
    int ppage, int slot, int kvh,
    int n_kv_heads, int page_tokens, size_t page_bytes,
    int lane,
    uint4* dst_u4) {
    constexpr int HD8 = HEAD_DIM >> 3;
    if constexpr (KV_DTYPE == 0) {
        const size_t off_bytes = static_cast<size_t>(ppage) * page_bytes +
            ((static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM) * sizeof(__half);
        const uint4* src = reinterpret_cast<const uint4*>(pool + off_bytes);
        #pragma unroll
        for (int i = lane; i < HD8; i += 32) {
            dst_u4[i] = __ldg(src + i);
        }
    } else if constexpr (KV_DTYPE == 1 || KV_DTYPE == 2) {
        // 1 byte/elem: hd=256 -> uint2 (8 elems/lane), hd=512 -> uint4 (16 elems/lane)
        const size_t off_bytes = static_cast<size_t>(ppage) * page_bytes +
            ((static_cast<size_t>(slot) * n_kv_heads + kvh) * HEAD_DIM);
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        auto cvt_u32 = [](uint32_t w, float sc) -> float4 {
            if constexpr (KV_DTYPE == 1) {
                __nv_fp8x4_e4m3 f4;
                memcpy(&f4, &w, 4);
                const float4 v = static_cast<float4>(f4);
                return make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
            } else {
                const int8_t b0 = static_cast<int8_t>(w & 0xFFu);
                const int8_t b1 = static_cast<int8_t>((w >> 8) & 0xFFu);
                const int8_t b2 = static_cast<int8_t>((w >> 16) & 0xFFu);
                const int8_t b3 = static_cast<int8_t>((w >> 24) & 0xFFu);
                return make_float4(b0 * sc, b1 * sc, b2 * sc, b3 * sc);
            }
        };
        if constexpr (HEAD_DIM == 256) {
            const float sc = __ldg(scales + sc_base + (lane >> 2));
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(pool + off_bytes) + lane);
            const float4 f0 = cvt_u32(w.x, sc);
            const float4 f1 = cvt_u32(w.y, sc);
            dst_u4[lane] = pack_8f_to_u4_h2(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
        } else {
            const float sc = __ldg(scales + sc_base + (lane >> 1));
            const uint4 w = __ldg(reinterpret_cast<const uint4*>(pool + off_bytes) + lane);
            const float4 f0 = cvt_u32(w.x, sc);
            const float4 f1 = cvt_u32(w.y, sc);
            const float4 f2 = cvt_u32(w.z, sc);
            const float4 f3 = cvt_u32(w.w, sc);
            dst_u4[lane * 2 + 0] = pack_8f_to_u4_h2(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
            dst_u4[lane * 2 + 1] = pack_8f_to_u4_h2(f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w);
        }
    } else {
        // Q4_0: 0.5 byte/elem: Marlin IEEE-FP16 zero-I2F/F2F unpack + bank-conflict-free half-row stores!
        constexpr size_t ROW_BYTES = HEAD_DIM >> 1;
        const size_t off_bytes = static_cast<size_t>(ppage) * page_bytes +
            (static_cast<size_t>(slot) * n_kv_heads + kvh) * ROW_BYTES;
        constexpr int N_BLK = HEAD_DIM >> 5;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kvh) * N_BLK;
        auto unpack_q4_u32 = [](uint32_t w, float sc) -> uint4 {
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
            return pack_8f_to_u4_h2(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc,
                                    f2.x * sc, f2.y * sc, f3.x * sc, f3.y * sc);
        };
        if constexpr (HEAD_DIM == 256) {
            const float sc = __ldg(scales + sc_base + (lane >> 2));
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pool + off_bytes) + lane);
            dst_u4[lane] = unpack_q4_u32(w, sc);
        } else {
            const float sc0 = __ldg(scales + sc_base + (lane >> 2));
            const float sc1 = __ldg(scales + sc_base + 8 + (lane >> 2));
            const uint32_t* src1 = reinterpret_cast<const uint32_t*>(pool + off_bytes);
            const uint32_t w0 = __ldg(src1 + lane);
            const uint32_t w1 = __ldg(src1 + 32 + lane);
            dst_u4[lane]      = unpack_q4_u32(w0, sc0);
            dst_u4[32 + lane] = unpack_q4_u32(w1, sc1);
        }
    }
}

// ============================================================================
// FlashAttention Prefill Kernel (Online Softmax, Causal + SWA, GQA, Paged KV)
// Grid: (n_q_heads, n_tokens), Block: 256 threads (8 warps)
// Each warp processes strided KV positions with online softmax, then warps reduce in smem!
// ============================================================================
template <int KV_DTYPE, int MAX_HEAD_DIM>
__global__ void kernel_flash_attn_prefill(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O,
    int start_pos,
    const int32_t* __restrict__ d_start_pos,
    const uint32_t* __restrict__ d_tree_mask,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k,
    size_t page_bytes_v,
    int swa_window,
    float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    const int qh = blockIdx.x;
    const int tok = blockIdx.y;
    if (qh >= n_q_heads || tok >= n_tokens) return;

    const int kv_head = qh / (n_q_heads / n_kv_heads);
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;
    const uint32_t tree_mask = d_tree_mask ? __ldg(d_tree_mask + tok) : 0u;
    const int kv_end = d_tree_mask ? (base_pos + n_tokens) : (base_pos + tok + 1);
    int kv_start = 0;
    if (swa_window > 0) {
        const int ref_end = d_tree_mask ? (base_pos + __popc(tree_mask)) : (base_pos + tok + 1);
        if (ref_end > swa_window) kv_start = ref_end - swa_window;
    }

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    // Load Q[tok, qh, 0..head_dim) into shared memory once
    __shared__ float sq[MAX_HEAD_DIM];
    const float* q_ptr = Q + (static_cast<size_t>(tok) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        sq[d] = q_ptr[d];
    }
    __syncthreads();

    // Per-warp online softmax state; each lane holds head_dim/32 elements of V accumulator
    // For head_dim = 512, that's 16 floats in registers per thread!
    constexpr int PER_LANE = MAX_HEAD_DIM / 32;
    float acc[PER_LANE];
    #pragma unroll
    for (int r = 0; r < PER_LANE; ++r) acc[r] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;
    const int n_chunks = head_dim >> 5;

    // Fast vectorized F16 path: half2 (32-bit) loads via __ldg!
    if constexpr (KV_DTYPE == 0) {
        const int n_half2 = head_dim >> 6; // number of (32 lanes * 2 halfs = 64 elements) chunks!
        for (int pos = kv_start + warp_id; pos < kv_end; pos += 8) {
            if (d_tree_mask && pos >= base_pos && (((tree_mask >> (pos - base_pos)) & 1u) == 0u)) continue;
            const int ring_pos = pos % max_tokens;
            const int lpage = ring_pos / page_tokens;
            const int slot  = ring_pos % page_tokens;
            const int ppage = page_table[lpage];

            const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const __half2* k2_ptr = reinterpret_cast<const __half2*>(k_pool + base) + (row_off >> 1);
            const __half2* v2_ptr = reinterpret_cast<const __half2*>(v_pool + static_cast<size_t>(ppage) * page_bytes_v) + (row_off >> 1);
            const float2*  q2_ptr = reinterpret_cast<const float2*>(sq);

            float dot = 0.0f;
            for (int r = 0; r < n_half2; ++r) {
                const int idx2 = (r << 5) + lane;
                const float2 kf = __half22float2(__ldg(k2_ptr + idx2));
                const float2 qf = q2_ptr[idx2];
                dot += qf.x * kf.x + qf.y * kf.y;
            }
            dot = warp_sum_attn(dot) * attn_scale;

            const float m_new = fmaxf(m_w, dot);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p     = expf(dot - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            for (int r = 0; r < n_half2; ++r) {
                const int idx2 = (r << 5) + lane;
                const float2 vf = __half22float2(__ldg(v2_ptr + idx2));
                acc[2 * r]     = acc[2 * r]     * alpha + p * vf.x;
                acc[2 * r + 1] = acc[2 * r + 1] * alpha + p * vf.y;
            }
        }
        // Write interleaved pairs back to s_o[warp_id * MAX_HEAD_DIM + d]
        __shared__ float s_m[8];
        __shared__ float s_l[8];
        __shared__ float s_o[8 * MAX_HEAD_DIM];
        if (lane == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
        for (int r = 0; r < n_half2; ++r) {
            const int d0 = ((r << 5) + lane) << 1;
            s_o[warp_id * MAX_HEAD_DIM + d0]     = acc[2 * r];
            s_o[warp_id * MAX_HEAD_DIM + d0 + 1] = acc[2 * r + 1];
        }
        __syncthreads();
        float* out_ptr = O + (static_cast<size_t>(tok) * n_q_heads + qh) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float m_all = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
            float l_all = 0.0f, o_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.0f) {
                    const float sw = expf(s_m[w] - m_all);
                    l_all += s_l[w] * sw;
                    o_all += s_o[w * MAX_HEAD_DIM + d] * sw;
                }
            }
            out_ptr[d] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
        }
    } else {
    for (int pos = kv_start + warp_id; pos < kv_end; pos += 8) {
        if (d_tree_mask && pos >= base_pos && (((tree_mask >> (pos - base_pos)) & 1u) == 0u)) continue;
        const int ring_pos = pos % max_tokens;
        const int lpage = ring_pos / page_tokens;
        const int slot  = ring_pos % page_tokens;
        const int ppage = page_table[lpage];

        float dot = 0.0f;
        for (int r = 0; r < n_chunks; ++r) {
            const int d = (r << 5) + lane;
            const float kv = load_kv_elem<K_DT>(
                k_pool, k_scales, ppage, slot, kv_head, d,
                n_kv_heads, head_dim, page_tokens, page_bytes_k);
            dot += sq[d] * kv;
        }
        dot = warp_sum_attn(dot) * attn_scale;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        for (int r = 0; r < n_chunks; ++r) {
            const int d = (r << 5) + lane;
            const float vv = load_kv_elem<V_DT>(
                v_pool, v_scales, ppage, slot, kv_head, d,
                n_kv_heads, head_dim, page_tokens, page_bytes_v);
            acc[r] = acc[r] * alpha + p * vv;
        }
    }

    // Combine 8 warps via shared memory using exact log-sum-exp reduction
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8 * MAX_HEAD_DIM];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    for (int r = 0; r < n_chunks; ++r) {
        s_o[warp_id * MAX_HEAD_DIM + (r << 5) + lane] = acc[r];
    }
    __syncthreads();

    float* out_ptr = O + (static_cast<size_t>(tok) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float o_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = expf(s_m[w] - m_all);
                l_all += s_l[w] * scale_w;
                o_all += s_o[w * MAX_HEAD_DIM + d] * scale_w;
            }
        }
        out_ptr[d] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    }
    }
}

// ============================================================================
// Split-KV FlashDecoding Step (CUDA Graph Compatible!)
// Phase 1: Grid (n_q_heads, DECODE_SPLITS), Block 256 (8 warps)
// Reads *d_seq_len from GPU memory so grid/block dimensions never change!
// ============================================================================
template <int KV_DTYPE, int MAX_HEAD_DIM>
__global__ void kernel_flash_decode_split(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ split_out, // [n_q_heads, DECODE_SPLITS, head_dim + 2]
    const int32_t* __restrict__ d_seq_len,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k,
    size_t page_bytes_v,
    int swa_window,
    float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    const int qh = blockIdx.x;
    const int split_id = blockIdx.y;
    if (qh >= n_q_heads || split_id >= DECODE_SPLITS) return;

    const int kv_end = *d_seq_len;
    int kv_start = 0;
    if (swa_window > 0 && kv_end > swa_window) {
        kv_start = kv_end - swa_window;
    }
    const int total_kv = kv_end - kv_start;
    const int per_split = (total_kv + DECODE_SPLITS - 1) / DECODE_SPLITS;
    const int s_begin = kv_start + split_id * per_split;
    const int s_end   = min(kv_end, s_begin + per_split);

    const size_t slot_stride = static_cast<size_t>(head_dim) + 2;
    float* dst = split_out + (static_cast<size_t>(qh) * DECODE_SPLITS + split_id) * slot_stride;

    if (s_begin >= s_end) {
        if (threadIdx.x == 0) {
            dst[head_dim] = -1e30f;
            dst[head_dim + 1] = 0.0f;
        }
        return;
    }

    const int kv_head = qh / (n_q_heads / n_kv_heads);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float sq[MAX_HEAD_DIM];
    const float* q_ptr = Q + static_cast<size_t>(qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        sq[d] = q_ptr[d];
    }
    __syncthreads();

    constexpr int PER_LANE = MAX_HEAD_DIM / 32;
    float acc[PER_LANE];
    #pragma unroll
    for (int r = 0; r < PER_LANE; ++r) acc[r] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;
    const int n_chunks = head_dim >> 5;

    if constexpr (KV_DTYPE == 0) {
        // Vectorized half2 __ldg path for F16 KV cache (2x faster Split-KV FlashDecoding at d=2048/4096!)
        const int n_half2 = head_dim >> 6;
        const float2* q2_ptr = reinterpret_cast<const float2*>(sq);
        for (int pos = s_begin + warp_id; pos < s_end; pos += 8) {
            const int ring_pos = pos % max_tokens;
            const int ppage = page_table[ring_pos / page_tokens];
            const int slot  = ring_pos % page_tokens;

            const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const __half2* k2_ptr = reinterpret_cast<const __half2*>(k_pool + base) + (row_off >> 1);
            const __half2* v2_ptr = reinterpret_cast<const __half2*>(v_pool + static_cast<size_t>(ppage) * page_bytes_v) + (row_off >> 1);

            float dot = 0.0f;
            for (int r = 0; r < n_half2; ++r) {
                const int idx2 = (r << 5) + lane;
                const float2 kf = __half22float2(__ldg(k2_ptr + idx2));
                const float2 qf = q2_ptr[idx2];
                dot += qf.x * kf.x + qf.y * kf.y;
            }
            dot = warp_sum_attn(dot) * attn_scale;

            const float m_new = fmaxf(m_w, dot);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p     = expf(dot - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            for (int r = 0; r < n_half2; ++r) {
                const int idx2 = (r << 5) + lane;
                const float2 vf = __half22float2(__ldg(v2_ptr + idx2));
                acc[2 * r]     = acc[2 * r]     * alpha + p * vf.x;
                acc[2 * r + 1] = acc[2 * r + 1] * alpha + p * vf.y;
            }
        }

        __shared__ float s_m[8];
        __shared__ float s_l[8];
        __shared__ float s_o[8 * MAX_HEAD_DIM];
        if (lane == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
        for (int r = 0; r < n_half2; ++r) {
            const int d0 = ((r << 5) + lane) << 1;
            s_o[warp_id * MAX_HEAD_DIM + d0]     = acc[2 * r];
            s_o[warp_id * MAX_HEAD_DIM + d0 + 1] = acc[2 * r + 1];
        }
        __syncthreads();

        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) l_all += s_l[w] * expf(s_m[w] - m_all);
        if (threadIdx.x == 0) {
            dst[head_dim] = m_all;
            dst[head_dim + 1] = l_all;
        }
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float o_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.0f) o_all += s_o[w * MAX_HEAD_DIM + d] * expf(s_m[w] - m_all);
            }
            dst[d] = o_all;
        }
    } else {
    const bool fast_pt16 = (page_tokens == 16);
    const bool no_wrap   = (swa_window == 0) && (kv_end <= max_tokens);
    const int n_blk = head_dim >> 5;
    for (int pos = s_begin + warp_id; pos < s_end; pos += 8) {
        const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
        const int lpage = fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens);
        const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
        const int ppage = __ldg(page_table + lpage);

        const size_t base_k = static_cast<size_t>(ppage) * page_bytes_k;
        const size_t base_v = static_cast<size_t>(ppage) * page_bytes_v;
        const size_t sc_base = ((static_cast<size_t>(ppage) * page_tokens + slot) * n_kv_heads + kv_head) * n_blk;

        float dot = 0.0f;
        if constexpr (K_DT == 1) {
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const uint8_t* k_row = k_pool + base_k + row_off;
            for (int r = 0; r < n_chunks; ++r) {
                const float sc = __ldg(k_scales + sc_base + r);
                const int d = (r << 5) + lane;
                const uint8_t raw = __ldg(k_row + d);
                __nv_fp8_e4m3 fp8v;
                memcpy(&fp8v, &raw, 1);
                dot = fmaf(sq[d], static_cast<float>(fp8v) * sc, dot);
            }
        } else if constexpr (K_DT == 2) {
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const int8_t* k_row = reinterpret_cast<const int8_t*>(k_pool + base_k + row_off);
            for (int r = 0; r < n_chunks; ++r) {
                const float sc = __ldg(k_scales + sc_base + r);
                const int d = (r << 5) + lane;
                dot = fmaf(sq[d], static_cast<float>(__ldg(k_row + d)) * sc, dot);
            }
        } else {
            const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
            const uint8_t* k_row = k_pool + base_k + (static_cast<size_t>(slot) * n_kv_heads + kv_head) * row_bytes;
            for (int r = 0; r < n_chunks; ++r) {
                const float sc = __ldg(k_scales + sc_base + r);
                const int d = (r << 5) + lane;
                const uint8_t packed = __ldg(k_row + (d >> 1));
                const int q = ((d & 1) == 0) ? (static_cast<int>(packed & 0xFu) - 8)
                                             : (static_cast<int>(packed >> 4) - 8);
                dot = fmaf(sq[d], static_cast<float>(q) * sc, dot);
            }
        }
        dot = warp_sum_attn(dot) * attn_scale;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float p     = __expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if constexpr (V_DT == 1) {
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const uint8_t* v_row = v_pool + base_v + row_off;
            for (int r = 0; r < n_chunks; ++r) {
                const float p_sc = p * __ldg(v_scales + sc_base + r);
                const int d = (r << 5) + lane;
                const uint8_t raw = __ldg(v_row + d);
                __nv_fp8_e4m3 fp8v;
                memcpy(&fp8v, &raw, 1);
                acc[r] = fmaf(acc[r], alpha, p_sc * static_cast<float>(fp8v));
            }
        } else if constexpr (V_DT == 2) {
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const int8_t* v_row = reinterpret_cast<const int8_t*>(v_pool + base_v + row_off);
            for (int r = 0; r < n_chunks; ++r) {
                const float p_sc = p * __ldg(v_scales + sc_base + r);
                const int d = (r << 5) + lane;
                acc[r] = fmaf(acc[r], alpha, p_sc * static_cast<float>(__ldg(v_row + d)));
            }
        } else {
            const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
            const uint8_t* v_row = v_pool + base_v + (static_cast<size_t>(slot) * n_kv_heads + kv_head) * row_bytes;
            for (int r = 0; r < n_chunks; ++r) {
                const float p_sc = p * __ldg(v_scales + sc_base + r);
                const int d = (r << 5) + lane;
                const uint8_t packed = __ldg(v_row + (d >> 1));
                const int q = ((d & 1) == 0) ? (static_cast<int>(packed & 0xFu) - 8)
                                             : (static_cast<int>(packed >> 4) - 8);
                acc[r] = fmaf(acc[r], alpha, p_sc * static_cast<float>(q));
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8 * MAX_HEAD_DIM];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    for (int r = 0; r < n_chunks; ++r) {
        s_o[warp_id * MAX_HEAD_DIM + (r << 5) + lane] = acc[r];
    }
    __syncthreads();

    float m_all = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) l_all += s_l[w] * expf(s_m[w] - m_all);
    }

    if (threadIdx.x == 0) {
        dst[head_dim]     = m_all;
        dst[head_dim + 1] = l_all;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float o_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                o_all += s_o[w * MAX_HEAD_DIM + d] * expf(s_m[w] - m_all);
            }
        }
        dst[d] = o_all;
    }
    }
}

__global__ void kernel_flash_decode_reduce(
    const float* __restrict__ split_out,
    float* __restrict__ O,
    int n_q_heads,
    int head_dim) {
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;

    const size_t slot_stride = static_cast<size_t>(head_dim) + 2;
    const float* head_base = split_out + static_cast<size_t>(qh) * DECODE_SPLITS * slot_stride;

    float m_all = -1e30f;
    #pragma unroll
    for (int s = 0; s < DECODE_SPLITS; ++s) {
        const float ls = head_base[s * slot_stride + head_dim + 1];
        if (ls > 0.0f) {
            m_all = fmaxf(m_all, head_base[s * slot_stride + head_dim]);
        }
    }
    float l_all = 0.0f;
    float w_s[DECODE_SPLITS];
    #pragma unroll
    for (int s = 0; s < DECODE_SPLITS; ++s) {
        const float ls = head_base[s * slot_stride + head_dim + 1];
        if (ls > 0.0f) {
            w_s[s] = expf(head_base[s * slot_stride + head_dim] - m_all);
            l_all += ls * w_s[s];
        } else {
            w_s[s] = 0.0f;
        }
    }

    float* out_ptr = O + static_cast<size_t>(qh) * head_dim;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < DECODE_SPLITS; ++s) {
            if (w_s[s] > 0.0f) {
                acc += head_base[s * slot_stride + d] * w_s[s];
            }
        }
        out_ptr[d] = acc * inv_l;
    }
}

template <int KV_DTYPE>
void dispatch_prefill(const float* Q, const PagedKVCache& kv, int layer, float* O,
                      int start_pos, const int32_t* d_start_pos, const uint32_t* d_tree_mask,
                      int n_tokens, int n_q_heads, float attn_scale,
                      cudaStream_t stream) {
    const int head_dim = kv.layer_head_dim(layer);
    const int swa_win  = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;
    dim3 grid(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(n_tokens));

    if (head_dim <= 256) {
        kernel_flash_attn_prefill<KV_DTYPE, 256><<<grid, 256, 0, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    } else {
        kernel_flash_attn_prefill<KV_DTYPE, 512><<<grid, 256, 0, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    }
}

template <int KV_DTYPE>
void dispatch_decode(const float* Q, const PagedKVCache& kv, int layer, float* O,
                     float* split_scratch, const int32_t* d_seq_len,
                     int n_q_heads, float attn_scale, cudaStream_t stream) {
    const int head_dim = kv.layer_head_dim(layer);
    const int swa_win  = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;
    dim3 grid(static_cast<unsigned>(n_q_heads), DECODE_SPLITS);

    if (head_dim <= 256) {
        kernel_flash_decode_split<KV_DTYPE, 256><<<grid, 256, 0, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            split_scratch, d_seq_len, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    } else {
        kernel_flash_decode_split<KV_DTYPE, 512><<<grid, 256, 0, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            split_scratch, d_seq_len, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    }

    kernel_flash_decode_reduce<<<n_q_heads, 256, 0, stream>>>(
        split_scratch, O, n_q_heads, head_dim);
}

// ============================================================================
// Tensor Core Prefill Attention Helpers (cuBLAS FP16 Tensor Cores for M >= 32!)
// ============================================================================

// Gather contiguous K or V [kv_len, head_dim] (F16) for a single KV head from PagedKVCache
__global__ void kernel_gather_kv_head_f16(
    const uint8_t* __restrict__ pool,
    const int32_t* __restrict__ page_table,
    __half* __restrict__ out, // [kv_len, head_dim]
    int kv_start,
    int kv_len,
    int kv_head,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int idx = blockIdx.x;
    if (idx >= kv_len) return;
    const int ring_pos = (kv_start + idx) % max_tokens;
    const int ppage = page_table[ring_pos / page_tokens];
    const int slot  = ring_pos % page_tokens;

    const __half2* src = reinterpret_cast<const __half2*>(
        pool + static_cast<size_t>(ppage) * page_bytes) +
        (((static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim) >> 1);
    __half2* dst = reinterpret_cast<__half2*>(out + static_cast<size_t>(idx) * head_dim);
    const int hd2 = head_dim >> 1;
    for (int d = threadIdx.x; d < hd2; d += blockDim.x) {
        dst[d] = __ldg(src + d);
    }
}

// Pack Q [q_len, n_q_heads, head_dim] (F32) for one KV-head group (gqa heads) -> [q_len * gqa, head_dim] (F16)
// Vectorized Pack Q [q_len, n_q_heads, head_dim] (F32) -> [q_len * gqa, head_dim] (F16)
__global__ void kernel_pack_q_group_f16(
    const float* __restrict__ Q,
    __half* __restrict__ Q_out,
    int q_off,
    int q_len,
    int qh_start,
    int gqa,
    int n_q_heads,
    int head_dim) {
    const int row = blockIdx.x;
    if (row >= q_len * gqa) return;
    const int t = row / gqa;
    const int g = row % gqa;
    const float4* src4 = reinterpret_cast<const float4*>(
        Q + (static_cast<size_t>(q_off + t) * n_q_heads + (qh_start + g)) * head_dim);
    uint2* dst4 = reinterpret_cast<uint2*>(Q_out + static_cast<size_t>(row) * head_dim);
    const int hd4 = head_dim >> 2;
    for (int i = threadIdx.x; i < hd4; i += blockDim.x) {
        const float4 v = __ldg(src4 + i);
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 pack;
        memcpy(&pack.x, &h0, 4);
        memcpy(&pack.y, &h1, 4);
        dst4[i] = pack;
    }
}

// Vectorized Unpack O_grp [q_len * gqa, head_dim] (F16) -> O [n_tokens, n_q_heads, head_dim] (F32)
__global__ void kernel_unpack_o_group_f16_to_f32(
    const __half* __restrict__ O_in,
    float* __restrict__ O_out,
    int q_off,
    int q_len,
    int qh_start,
    int gqa,
    int n_q_heads,
    int head_dim) {
    const int row = blockIdx.x;
    if (row >= q_len * gqa) return;
    const int t = row / gqa;
    const int g = row % gqa;
    const uint2* src4 = reinterpret_cast<const uint2*>(O_in + static_cast<size_t>(row) * head_dim);
    float4* dst4 = reinterpret_cast<float4*>(
        O_out + (static_cast<size_t>(q_off + t) * n_q_heads + (qh_start + g)) * head_dim);
    const int hd4 = head_dim >> 2;
    for (int i = threadIdx.x; i < hd4; i += blockDim.x) {
        const uint2 pack = __ldg(src4 + i);
        __half2 h0, h1;
        memcpy(&h0, &pack.x, 4);
        memcpy(&h1, &pack.y, 4);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        dst4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

// In-place causal + SWA masked softmax on F16 scores [n_rows, kv_len] -> F16 probs (FP32 internal accumulation!)
// Scores are ALREADY scaled by attn_scale inside cuBLAS alpha!
__global__ void kernel_masked_softmax_f16_inplace(
    __half* __restrict__ SP, // [n_rows, kv_len] (read as S, overwritten in-place with P)
    int q_start_pos,
    int kv_start,
    int kv_len,
    int gqa,
    int swa_window) {
    const int row = blockIdx.x;
    const int q_pos = q_start_pos + (row / gqa);
    const int k_max = min(kv_len - 1, q_pos - kv_start);
    const int k_min = (swa_window > 0) ? max(0, (q_pos - swa_window + 1) - kv_start) : 0;

    __half* row_ptr = SP + static_cast<size_t>(row) * kv_len;

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    float m = -1e30f;
    for (int k = k_min + threadIdx.x; k <= k_max; k += blockDim.x) {
        m = fmaxf(m, __half2float(__ldg(row_ptr + k)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if (lane == 0) smem[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float m_all = smem[0];

    float l = 0.0f;
    for (int k = k_min + threadIdx.x; k <= k_max; k += blockDim.x) {
        l += __expf(__half2float(__ldg(row_ptr + k)) - m_all);
    }
    l = warp_sum_attn(l);
    if (lane == 0) smem[wid] = l;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float inv_l = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;

    for (int k = threadIdx.x; k < kv_len; k += blockDim.x) {
        if (k >= k_min && k <= k_max) {
            row_ptr[k] = __float2half(__expf(__half2float(__ldg(row_ptr + k)) - m_all) * inv_l);
        } else {
            row_ptr[k] = __float2half(0.0f);
        }
    }
}

// ============================================================================
// Fused sm_89 Hybrid-Smem FlashAttention-2 Prefill (mma.sync.m16n8k16, FP32 S + 121TF FP16 O!)
// - HEAD_DIM=256: 4 warps (128T), Br=32, Bc=32, 33.8 KB shared sKV -> 2 blocks/SM (8 warps/SM)!
// - HEAD_DIM=512: 8 warps (256T), Br=32, Bc=32, 99.8 KB separate sK+sV -> 2 barriers/tile (0 QKV sync)!
// + Reversed causal tile scheduling (heaviest KV tiles launch FIRST -> zero tail straggler wave!)
// ============================================================================
template <int KV_DTYPE, int HEAD_DIM>
__global__ void kernel_flash_attn_prefill_fa2(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O,
    int start_pos,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int gqa,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k,
    size_t page_bytes_v,
    int swa_window,
    float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int LD_S = HEAD_DIM + 8; // +16B padding -> 0 smem bank conflicts!
    constexpr int D_PER_WARP = 128;
    constexpr int DN_TILES = D_PER_WARP / 8;       // 16 N-tiles -> 32 regs/thread (0 spills!)
    constexpr int D_SPLITS = HEAD_DIM / D_PER_WARP; // 2 (hd=256) or 4 (hd=512)
    constexpr int N_WARPS  = 2 * D_SPLITS;          // 4 warps (hd=256) or 8 warps (hd=512)

    extern __shared__ __half smem_fa2[];
    __half* sQ  = smem_fa2;                              // [BR, LD_S]
    __half* sKV = smem_fa2 + BR * LD_S;                  // [BC, LD_S] (shared K then V -> enables exact V-skip!)
    float2* sS2 = reinterpret_cast<float2*>(sKV + BC * LD_S); // [N_WARPS, 256] float2 (0-bank-conflict D-split S!)

    // Reverse tile launch order so heaviest causal tiles execute first (eliminates tail straggler!)
    const int q_tile_idx = (gridDim.x - 1) - blockIdx.x;
    const int kvh = blockIdx.y;
    const int br_tok = BR / gqa;
    const int q0 = q_tile_idx * br_tok;
    if (q0 >= n_tokens) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 1. Load Q tile [BR, HEAD_DIM] (F32 -> F16) into sQ once!
    const int hd4 = HEAD_DIM >> 2;
    for (int r = wid; r < BR; r += N_WARPS) {
        const int tok = q0 + (r / gqa);
        const int qh  = kvh * gqa + (r % gqa);
        uint2* dst4 = reinterpret_cast<uint2*>(sQ + r * LD_S);
        if (tok < n_tokens) {
            const float4* src4 = reinterpret_cast<const float4*>(
                Q + (static_cast<size_t>(tok) * n_q_heads + qh) * HEAD_DIM);
            for (int i = lane; i < hd4; i += 32) {
                const float4 v = __ldg(src4 + i);
                __half2 h0 = __floats2half2_rn(v.x, v.y);
                __half2 h1 = __floats2half2_rn(v.z, v.w);
                uint2 pack;
                memcpy(&pack.x, &h0, 4);
                memcpy(&pack.y, &h1, 4);
                dst4[i] = pack;
            }
        } else {
            for (int i = lane; i < hd4; i += 32) {
                dst4[i] = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    const int q_grp  = wid / D_SPLITS;
    const int d_part = wid % D_SPLITS;
    const int row_base = q_grp * 16;
    const int d_base   = d_part * D_PER_WARP;

    const int row_lo = row_base + g;
    const int row_hi = row_base + g + 8;
    const int tok_lo = q0 + (row_lo / gqa);
    const int tok_hi = q0 + (row_hi / gqa);
    const int q_pos_lo = start_pos + tok_lo;
    const int q_pos_hi = start_pos + tok_hi;

    const int q_abs_start = start_pos + q0;
    const int q_abs_end   = start_pos + min(n_tokens, q0 + br_tok);
    const int kv_begin = (swa_window > 0) ? max(0, q_abs_start - swa_window + 1) : 0;
    const int kv_end   = q_abs_end;

    // Register-resident FP16 O accumulator [16, 128] (32 uint32 regs -> 0 spills, full 121 TF TC!)
    uint32_t acc_o[DN_TILES][2];
    #pragma unroll
    for (int dn = 0; dn < DN_TILES; ++dn) {
        acc_o[dn][0] = 0u;
        acc_o[dn][1] = 0u;
    }
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;

    constexpr int HD8 = HEAD_DIM >> 3;
    const bool fast_pt16 = (page_tokens == 16);
    const bool no_wrap   = (swa_window == 0) && (kv_end <= max_tokens);
    float2* s_my_s2 = sS2 + (q_grp * D_SPLITS + d_part) * 256;

    for (int kv_tile = kv_begin; kv_tile < kv_end; kv_tile += BC) {
        // 2. Load K tile directly from PagedKVCache (F16 / FP8 / Q8 / Q4_0) using zero-IDIV page addressing!
        #pragma unroll
        for (int r = wid; r < BC; r += N_WARPS) {
            const int pos = kv_tile + r;
            uint4* dst_k = reinterpret_cast<uint4*>(sKV + r * LD_S);
            if (pos < kv_end) {
                const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
                load_kv_row_to_smem_f16<K_DT, HEAD_DIM>(
                    k_pool, k_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_k, lane, dst_k);
            } else {
                #pragma unroll
                for (int i = lane; i < HD8; i += 32) {
                    dst_k[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        // 3. D-Split Q@K^T (2x fewer MMAs at hd=256, 4x fewer MMAs at hd=512!) + 0-bank-conflict sS reduction!
        float s_part[4][4] = {{0.0f}};
        #pragma unroll
        for (int ki = 0; ki < (D_PER_WARP / 16); ++ki) {
            const int k_off = d_base + ki * 16;
            const uint32_t* sq_lo = reinterpret_cast<const uint32_t*>(sQ + row_lo * LD_S + k_off);
            const uint32_t* sq_hi = reinterpret_cast<const uint32_t*>(sQ + row_hi * LD_S + k_off);
            const uint32_t a0 = sq_lo[t];
            const uint32_t a1 = sq_hi[t];
            const uint32_t a2 = sq_lo[t + 4];
            const uint32_t a3 = sq_hi[t + 4];

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t* sk = reinterpret_cast<const uint32_t*>(sKV + (j * 8 + g) * LD_S + k_off);
                const uint32_t b0 = sk[t];
                const uint32_t b1 = sk[t + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s_part[j][0]), "=f"(s_part[j][1]), "=f"(s_part[j][2]), "=f"(s_part[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(s_part[j][0]), "f"(s_part[j][1]), "f"(s_part[j][2]), "f"(s_part[j][3]));
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_my_s2[j * 32 + lane]       = make_float2(s_part[j][0], s_part[j][1]);
            s_my_s2[128 + j * 32 + lane] = make_float2(s_part[j][2], s_part[j][3]);
        }
        __syncthreads();

        // 4. Reduce D-Split S + Causal/SWA Mask + Exact -20.0f V-Skip!
        const int kmin_lo = (swa_window > 0) ? max(0, q_pos_lo - swa_window + 1) : 0;
        const int kmin_hi = (swa_window > 0) ? max(0, q_pos_hi - swa_window + 1) : 0;
        const bool need_mask = (kv_tile + BC > q_abs_start) || (swa_window > 0 && kv_tile < q_abs_end - swa_window);

        float s_acc[4][4];
        float mt_lo = -1e30f, mt_hi = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int dp = 0; dp < D_SPLITS; ++dp) {
                const float2* s_dp2 = sS2 + (q_grp * D_SPLITS + dp) * 256;
                const float2 fl = s_dp2[j * 32 + lane];
                const float2 fh = s_dp2[128 + j * 32 + lane];
                v0 += fl.x; v1 += fl.y;
                v2 += fh.x; v3 += fh.y;
            }
            const int k0 = kv_tile + j * 8 + t * 2;
            const int k1 = k0 + 1;
            v0 *= attn_scale; v1 *= attn_scale;
            v2 *= attn_scale; v3 *= attn_scale;
            if (need_mask) {
                if (k0 > q_pos_lo || k0 < kmin_lo || k0 >= kv_end) v0 = -1e30f;
                if (k1 > q_pos_lo || k1 < kmin_lo || k1 >= kv_end) v1 = -1e30f;
                if (k0 > q_pos_hi || k0 < kmin_hi || k0 >= kv_end) v2 = -1e30f;
                if (k1 > q_pos_hi || k1 < kmin_hi || k1 >= kv_end) v3 = -1e30f;
            }
            s_acc[j][0] = v0; s_acc[j][1] = v1;
            s_acc[j][2] = v2; s_acc[j][3] = v3;
            mt_lo = fmaxf(mt_lo, fmaxf(v0, v1));
            mt_hi = fmaxf(mt_hi, fmaxf(v2, v3));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xFFFFFFFFu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xFFFFFFFFu, mt_hi, 2));

        const bool valid_lo = (tok_lo < n_tokens) && (mt_lo > -1e20f);
        const bool valid_hi = (tok_hi < n_tokens) && (mt_hi > -1e20f);

        // Exact mathematical zero-weight V-skip (exp(-20) = 2e-9 -> skips V load, unpack, expf, and P@V MMAs!).
        // Also synchronizes sS2 reads across all warps before sKV is overwritten by V or next K!
        const int tile_active = ((valid_lo && (mt_lo - m_lo > -20.0f)) ||
                                 (valid_hi && (mt_hi - m_hi > -20.0f))) ? 1 : 0;
        if (__syncthreads_or(tile_active) == 0) continue;

        float alpha_lo = 1.0f, alpha_hi = 1.0f;
        if (valid_lo) {
            const float m_new = fmaxf(m_lo, mt_lo);
            alpha_lo = (l_lo > 0.0f) ? __expf(m_lo - m_new) : 0.0f;
            m_lo = m_new;
        }
        if (valid_hi) {
            const float m_new = fmaxf(m_hi, mt_hi);
            alpha_hi = (l_hi > 0.0f) ? __expf(m_hi - m_new) : 0.0f;
            m_hi = m_new;
        }

        float lt_lo = 0.0f, lt_hi = 0.0f;
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p0 = (valid_lo && s_acc[j][0] > -1e20f) ? __expf(s_acc[j][0] - m_lo) : 0.0f;
            const float p1 = (valid_lo && s_acc[j][1] > -1e20f) ? __expf(s_acc[j][1] - m_lo) : 0.0f;
            const float p2 = (valid_hi && s_acc[j][2] > -1e20f) ? __expf(s_acc[j][2] - m_hi) : 0.0f;
            const float p3 = (valid_hi && s_acc[j][3] > -1e20f) ? __expf(s_acc[j][3] - m_hi) : 0.0f;
            lt_lo += p0 + p1;
            lt_hi += p2 + p3;

            __half2 h_lo = __floats2half2_rn(p0, p1);
            __half2 h_hi = __floats2half2_rn(p2, p3);
            const int ks = j >> 1;
            const int hi_k = j & 1;
            memcpy(&p_frag[ks][hi_k * 2 + 0], &h_lo, 4);
            memcpy(&p_frag[ks][hi_k * 2 + 1], &h_hi, 4);
        }
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 1);
        lt_lo += __shfl_xor_sync(0xFFFFFFFFu, lt_lo, 2);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 1);
        lt_hi += __shfl_xor_sync(0xFFFFFFFFu, lt_hi, 2);
        if (valid_lo) l_lo = l_lo * alpha_lo + lt_lo;
        if (valid_hi) l_hi = l_hi * alpha_hi + lt_hi;

        if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
            const __half2 ah_lo = __float2half2_rn(alpha_lo);
            const __half2 ah_hi = __float2half2_rn(alpha_hi);
            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                __half2 o0, o1;
                memcpy(&o0, &acc_o[dn][0], 4);
                memcpy(&o1, &acc_o[dn][1], 4);
                o0 = __hmul2(o0, ah_lo);
                o1 = __hmul2(o1, ah_hi);
                memcpy(&acc_o[dn][0], &o0, 4);
                memcpy(&acc_o[dn][1], &o1, 4);
            }
        }

        // Load V tile into sKV (sKV already synced via __syncthreads_or above!)
        #pragma unroll
        for (int r = wid; r < BC; r += N_WARPS) {
            const int pos = kv_tile + r;
            uint4* dst_v = reinterpret_cast<uint4*>(sKV + r * LD_S);
            if (pos < kv_end) {
                const int ring_pos = no_wrap ? pos : ((pos < max_tokens) ? pos : (pos % max_tokens));
                const int ppage = __ldg(page_table + (fast_pt16 ? (ring_pos >> 4) : (ring_pos / page_tokens)));
                const int slot  = fast_pt16 ? (ring_pos & 15) : (ring_pos % page_tokens);
                load_kv_row_to_smem_f16<V_DT, HEAD_DIM>(
                    v_pool, v_scales, ppage, slot, kvh, n_kv_heads, page_tokens, page_bytes_v, lane, dst_v);
            } else {
                #pragma unroll
                for (int i = lane; i < HD8; i += 32) dst_v[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. Compute O[16, 128] += P[16, 32] @ V[32, 128] in full-rate 121 TF FP16 TC (sKV ready!)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int v_row = ks * 16 + (lane & 15);
            const uint32_t pa0 = p_frag[ks][0];
            const uint32_t pa1 = p_frag[ks][1];
            const uint32_t pa2 = p_frag[ks][2];
            const uint32_t pa3 = p_frag[ks][3];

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
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                    : "=r"(acc_o[dn][0]), "=r"(acc_o[dn][1])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3),
                      "r"(b0), "r"(b1),
                      "r"(acc_o[dn][0]), "r"(acc_o[dn][1]));
            }
        }
        __syncthreads();
    }

    // 6. Final normalize & coalesced float2 store to O[tok, qh, d]!
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const int qh_lo = kvh * gqa + (row_lo % gqa);
    const int qh_hi = kvh * gqa + (row_hi % gqa);

    if (tok_lo < n_tokens) {
        float* o_lo = O + (static_cast<size_t>(tok_lo) * n_q_heads + qh_lo) * HEAD_DIM + d_base;
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            __half2 h0;
            memcpy(&h0, &acc_o[dn][0], 4);
            const float2 f0 = __half22float2(h0);
            *reinterpret_cast<float2*>(o_lo + dn * 8 + t * 2) = make_float2(f0.x * inv_lo, f0.y * inv_lo);
        }
    }
    if (tok_hi < n_tokens) {
        float* o_hi = O + (static_cast<size_t>(tok_hi) * n_q_heads + qh_hi) * HEAD_DIM + d_base;
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            __half2 h1;
            memcpy(&h1, &acc_o[dn][1], 4);
            const float2 f1 = __half22float2(h1);
            *reinterpret_cast<float2*>(o_hi + dn * 8 + t * 2) = make_float2(f1.x * inv_hi, f1.y * inv_hi);
        }
    }
}

template <int KV_DTYPE>
void launch_fa2_prefill(
    const float* Q, const PagedKVCache& kv, int layer, float* O,
    int start_pos, int n_tokens, int n_q_heads, int n_kv_heads, int gqa,
    int head_dim, int swa_win, float attn_scale, cudaStream_t stream) {
    const int br_tok = 32 / gqa;
    dim3 grid(static_cast<unsigned>((n_tokens + br_tok - 1) / br_tok),
              static_cast<unsigned>(n_kv_heads));
    if (head_dim == 256) {
        static bool attr_set_256 = false;
        constexpr size_t smem_bytes = (32 + 32) * (256 + 8) * sizeof(__half) + 4 * 256 * sizeof(float2); // 42.0 KB -> 2 blocks/SM!
        if (!attr_set_256) {
            cudaFuncSetAttribute(kernel_flash_attn_prefill_fa2<KV_DTYPE, 256>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
            attr_set_256 = true;
        }
        kernel_flash_attn_prefill_fa2<KV_DTYPE, 256><<<grid, 128, smem_bytes, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa,
            kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    } else {
        static bool attr_set_512 = false;
        constexpr size_t smem_bytes = (32 + 32) * (512 + 8) * sizeof(__half) + 8 * 256 * sizeof(float2); // 81.0 KB <= 100 KB sm_89!
        if (!attr_set_512) {
            cudaFuncSetAttribute(kernel_flash_attn_prefill_fa2<KV_DTYPE, 512>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
            attr_set_512 = true;
        }
        kernel_flash_attn_prefill_fa2<KV_DTYPE, 512><<<grid, 256, smem_bytes, stream>>>(
            Q,
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)),
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer),
            kv.v_scale_pool_ptr(layer),
            kv.d_page_table(layer),
            O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa,
            kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    }
}

bool try_flash_attn_prefill_tc(
    const float* Q, const PagedKVCache& kv, int layer, float* O,
    int start_pos, int n_tokens, int n_q_heads, float attn_scale,
    const MatmulWorkspace* ws, cudaStream_t stream) {
    if (n_tokens < 16) return false;

    const int head_dim   = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    const int gqa        = n_q_heads / n_kv_heads;
    const int swa_win    = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;

    // Fast Path 1: Single-launch Fused sm_89 Hybrid-Smem FlashAttention-2 for ALL KV dtypes (F16/FP8/Q8/Q4_0)!
    // F16 keeps n_tokens >= 64 (short prompts <64 use cuBLAS CUBLAS_COMPUTE_16F for 14/14 greedy parity);
    // FP8/Q8/Q4_0 use FA2 starting at n_tokens >= 32 (20x faster than scalar load_kv_elem fallback!).
    const int min_fa2_toks = (kv.dtype() == KVCacheDType::F16) ? 64 : 32;
    const int kv_end_all = start_pos + n_tokens;
    const int kv_begin_all = (swa_win > 0 && start_pos > swa_win) ? (start_pos - swa_win) : 0;
    const int kv_len_all = kv_end_all - kv_begin_all;
    if (n_tokens >= min_fa2_toks && (head_dim == 256 || head_dim == 512) && (32 % gqa) == 0 &&
        kv_len_all > 0 && kv_len_all <= kv.layer_max_tokens(layer)) {
        if (is_kv_k8v4(kv.dtype())) {
            launch_fa2_prefill<4>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa, head_dim, swa_win, attn_scale, stream);
            return true;
        }
        switch (kv.dtype()) {
            case KVCacheDType::FP8_E4M3:
                launch_fa2_prefill<1>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa, head_dim, swa_win, attn_scale, stream);
                return true;
            case KVCacheDType::Q8_0:
                launch_fa2_prefill<2>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa, head_dim, swa_win, attn_scale, stream);
                return true;
            case KVCacheDType::Q4_0:
                launch_fa2_prefill<3>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa, head_dim, swa_win, attn_scale, stream);
                return true;
            default:
                launch_fa2_prefill<0>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, n_kv_heads, gqa, head_dim, swa_win, attn_scale, stream);
                return true;
        }
    }

    if (kv.dtype() != KVCacheDType::F16) return false;
    if (!ws || !ws->cublas || !ws->f16_weight_scratch || !ws->f16_input_scratch) return false;
    if (n_tokens < 32) return false;

    const int kv_end = start_pos + n_tokens;
    int kv_start = 0;
    if (swa_win > 0 && start_pos > swa_win) {
        kv_start = start_pos - swa_win;
    }
    const int kv_len = kv_end - kv_start;
    if (kv_len <= 0 || kv_len > kv.layer_max_tokens(layer)) return false;

    // Partition ws->f16_weight_scratch (64 MiB):
    //   K_f16 [kv_len, head_dim] + V_f16 [kv_len, head_dim] + SP_f16 [BQ*gqa, kv_len] (in-place!)
    // Partition ws->f16_input_scratch (24 MiB):
    //   Q_f16 [BQ*gqa, head_dim] + O_f16 [BQ*gqa, head_dim]
    const size_t kv_mat_bytes = static_cast<size_t>(kv_len) * head_dim * sizeof(__half);
    const size_t kv_pair_bytes = ((kv_mat_bytes * 2 + 255) & ~size_t(255));
    if (kv_pair_bytes + 4ULL * 1024 * 1024 > ws->f16_weight_scratch_bytes) return false;

    const size_t avail_sp = ws->f16_weight_scratch_bytes - kv_pair_bytes;
    const size_t bytes_per_q_tok = static_cast<size_t>(gqa) * kv_len * sizeof(__half);
    int BQ = static_cast<int>(avail_sp / std::max<size_t>(1, bytes_per_q_tok));
    const int max_bq_in = static_cast<int>(ws->f16_input_scratch_bytes /
                                           (static_cast<size_t>(gqa) * head_dim * 2 * sizeof(__half)));
    // Tile BQ <= 512 for short-to-medium prefill (cuts launch count 2x!) and <= 256 for long-context causal slicing
    const int bq_cap = (kv_len <= 1024) ? 512 : 256;
    BQ = std::min({BQ, max_bq_in, n_tokens, bq_cap});
    if (BQ < 16) return false;

    uint8_t* w_base = static_cast<uint8_t*>(ws->f16_weight_scratch);
    __half* d_K  = reinterpret_cast<__half*>(w_base);
    __half* d_V  = reinterpret_cast<__half*>(w_base + ((kv_mat_bytes + 255) & ~size_t(255)));
    __half* d_SP = reinterpret_cast<__half*>(w_base + kv_pair_bytes);

    uint8_t* x_base = static_cast<uint8_t*>(ws->f16_input_scratch);
    __half* d_Q_grp = reinterpret_cast<__half*>(x_base);
    const size_t q_bytes = ((static_cast<size_t>(BQ) * gqa * head_dim * sizeof(__half) + 255) & ~size_t(255));
    __half* d_O_grp = reinterpret_cast<__half*>(x_base + q_bytes);

    const __half h_scale = __float2half(attn_scale);
    const __half h_one   = __float2half(1.0f);
    const __half h_zero  = __float2half(0.0f);
    SONIC_CUBLAS_CHECK(cublasSetStream(ws->cublas, stream));

    for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
        // Gather K and V for this KV head once across all Q tiles and GQA heads!
        kernel_gather_kv_head_f16<<<kv_len, 128, 0, stream>>>(
            static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), kv.d_page_table(layer),
            d_K, kv_start, kv_len, kvh, n_kv_heads, head_dim,
            kv.page_tokens(), kv.layer_max_tokens(layer), kv.layer_page_bytes(layer));
        kernel_gather_kv_head_f16<<<kv_len, 128, 0, stream>>>(
            static_cast<const uint8_t*>(kv.v_pool_ptr(layer)), kv.d_page_table(layer),
            d_V, kv_start, kv_len, kvh, n_kv_heads, head_dim,
            kv.page_tokens(), kv.layer_max_tokens(layer), kv.layer_page_bytes(layer));

        for (int q0 = 0; q0 < n_tokens; q0 += BQ) {
            const int bq = std::min(BQ, n_tokens - q0);
            const int n_rows = bq * gqa;
            const int q_abs_start = start_pos + q0;
            const int q_abs_end   = q_abs_start + bq;

            // Tight causal + SWA local KV window for this Q tile (zero-copy slice of d_K/d_V!)
            const int kv_loc_start = (swa_win > 0) ? std::max(kv_start, q_abs_start - swa_win + 1) : kv_start;
            const int kv_loc_end   = std::min(kv_end, q_abs_end);
            const int kv_loc_len   = kv_loc_end - kv_loc_start;
            const int kv_off       = kv_loc_start - kv_start;
            const __half* d_K_loc  = d_K + static_cast<size_t>(kv_off) * head_dim;
            const __half* d_V_loc  = d_V + static_cast<size_t>(kv_off) * head_dim;

            kernel_pack_q_group_f16<<<n_rows, 128, 0, stream>>>(
                Q, d_Q_grp, q0, bq, kvh * gqa, gqa, n_q_heads, head_dim);

            // S[n_rows, kv_loc_len] (F16) = attn_scale * Q_grp @ K_loc^T (60 TFLOP/s CUBLAS_COMPUTE_16F!)
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                ws->cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                kv_loc_len, n_rows, head_dim,
                &h_scale,
                d_K_loc, CUDA_R_16F, head_dim,
                d_Q_grp, CUDA_R_16F, head_dim,
                &h_zero,
                d_SP, CUDA_R_16F, kv_loc_len,
                CUBLAS_COMPUTE_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            // In-place Causal + SWA Masked Softmax -> P[n_rows, kv_loc_len] F16
            kernel_masked_softmax_f16_inplace<<<n_rows, 256, 0, stream>>>(
                d_SP, q_abs_start, kv_loc_start, kv_loc_len, gqa, swa_win);

            // O_grp[n_rows, head_dim] (F16) = P @ V_loc (60 TFLOP/s CUBLAS_COMPUTE_16F!)
            SONIC_CUBLAS_CHECK(cublasGemmEx(
                ws->cublas,
                CUBLAS_OP_N, CUBLAS_OP_N,
                head_dim, n_rows, kv_loc_len,
                &h_one,
                d_V_loc, CUDA_R_16F, head_dim,
                d_SP, CUDA_R_16F, kv_loc_len,
                &h_zero,
                d_O_grp, CUDA_R_16F, head_dim,
                CUBLAS_COMPUTE_16F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            kernel_unpack_o_group_f16_to_f32<<<n_rows, 128, 0, stream>>>(
                d_O_grp, O, q0, bq, kvh * gqa, gqa, n_q_heads, head_dim);
        }
    }
    return true;
}

} // namespace

void flash_attention_prefill(const float* Q, const PagedKVCache& kv, int layer, float* O,
                             int start_pos, int n_tokens, int n_q_heads,
                             float attn_scale, cudaStream_t stream,
                             const MatmulWorkspace* ws, const int32_t* d_start_pos,
                             const uint32_t* d_tree_mask) {
    if (n_tokens <= 0) return;
    if (!d_start_pos && !d_tree_mask && try_flash_attn_prefill_tc(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, attn_scale, ws, stream)) {
        return;
    }
    if (is_kv_k8v4(kv.dtype())) {
        dispatch_prefill<4>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
        return;
    }
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_prefill<1>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_prefill<2>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q4_0:
            dispatch_prefill<3>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
            break;
        default:
            dispatch_prefill<0>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
            break;
    }
}

// ============================================================================
// Batched Multi-Sequence Paged FlashDecoding (B = 1..16 independent sequences!)
// Grid: (n_q_heads, batch_size), Block: 256 (8 warps)
// Sequence `b` attends to [d_kv_starts[b], d_kv_starts[b] + d_kv_lens[b]) (with SWA clamp).
// ============================================================================
template <int KV_DTYPE, int MAX_HEAD_DIM>
__global__ void kernel_flash_decode_batched(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    float* __restrict__ O,
    const int32_t* __restrict__ d_kv_starts,
    const int32_t* __restrict__ d_kv_lens,
    int batch_size,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k,
    size_t page_bytes_v,
    int swa_window,
    float attn_scale) {
    constexpr int K_DT = (KV_DTYPE == 4) ? 2 : KV_DTYPE;
    constexpr int V_DT = (KV_DTYPE == 4) ? 3 : KV_DTYPE;
    const int qh = blockIdx.x;
    const int b  = blockIdx.y;
    if (qh >= n_q_heads || b >= batch_size) return;

    const int kv_head = qh / (n_q_heads / n_kv_heads);
    const int base_slot = d_kv_starts[b];
    const int seq_len = d_kv_lens[b];
    const int kv_end = base_slot + seq_len;
    int kv_start = base_slot;
    if (swa_window > 0 && seq_len > swa_window) {
        kv_start = kv_end - swa_window;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float sq[MAX_HEAD_DIM];
    const float* q_ptr = Q + (static_cast<size_t>(b) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) sq[d] = q_ptr[d];
    __syncthreads();

    constexpr int PER_LANE = MAX_HEAD_DIM / 32;
    float acc[PER_LANE];
    #pragma unroll
    for (int r = 0; r < PER_LANE; ++r) acc[r] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;
    const int n_chunks = head_dim >> 5;

    if constexpr (KV_DTYPE == 0) {
        const int n_half2 = head_dim >> 6;
        const float2* q2_ptr = reinterpret_cast<const float2*>(sq);
        for (int pos = kv_start + warp_id; pos < kv_end; pos += 8) {
            const int ring_pos = pos % max_tokens;
            const int ppage = page_table[ring_pos / page_tokens];
            const int slot  = ring_pos % page_tokens;
            const size_t base = static_cast<size_t>(ppage) * page_bytes_k;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const __half2* k2_ptr = reinterpret_cast<const __half2*>(k_pool + base) + (row_off >> 1);
            const __half2* v2_ptr = reinterpret_cast<const __half2*>(v_pool + static_cast<size_t>(ppage) * page_bytes_v) + (row_off >> 1);

            float dot = 0.0f;
            for (int r = 0; r < n_half2; ++r) {
                const int idx2 = (r << 5) + lane;
                const float2 kf = __half22float2(__ldg(k2_ptr + idx2));
                const float2 qf = q2_ptr[idx2];
                dot += qf.x * kf.x + qf.y * kf.y;
            }
            dot = warp_sum_attn(dot) * attn_scale;

            const float m_new = fmaxf(m_w, dot);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p     = expf(dot - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            for (int r = 0; r < n_half2; ++r) {
                const int idx2 = (r << 5) + lane;
                const float2 vf = __half22float2(__ldg(v2_ptr + idx2));
                acc[2 * r]     = acc[2 * r]     * alpha + p * vf.x;
                acc[2 * r + 1] = acc[2 * r + 1] * alpha + p * vf.y;
            }
        }
        __shared__ float s_m[8], s_l[8], s_o[8 * MAX_HEAD_DIM];
        if (lane == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
        for (int r = 0; r < n_half2; ++r) {
            const int d0 = ((r << 5) + lane) << 1;
            s_o[warp_id * MAX_HEAD_DIM + d0]     = acc[2 * r];
            s_o[warp_id * MAX_HEAD_DIM + d0 + 1] = acc[2 * r + 1];
        }
        __syncthreads();
        float* out_ptr = O + (static_cast<size_t>(b) * n_q_heads + qh) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float m_all = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
            float l_all = 0.0f, o_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.0f) {
                    const float sw = expf(s_m[w] - m_all);
                    l_all += s_l[w] * sw;
                    o_all += s_o[w * MAX_HEAD_DIM + d] * sw;
                }
            }
            out_ptr[d] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
        }
    } else {
        for (int pos = kv_start + warp_id; pos < kv_end; pos += 8) {
            const int ring_pos = pos % max_tokens;
            const int ppage = page_table[ring_pos / page_tokens];
            const int slot  = ring_pos % page_tokens;
            float dot = 0.0f;
            for (int r = 0; r < n_chunks; ++r) {
                const int d = (r << 5) + lane;
                dot += sq[d] * load_kv_elem<K_DT>(k_pool, k_scales, ppage, slot, kv_head, d,
                                                  n_kv_heads, head_dim, page_tokens, page_bytes_k);
            }
            dot = warp_sum_attn(dot) * attn_scale;
            const float m_new = fmaxf(m_w, dot);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p     = expf(dot - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            for (int r = 0; r < n_chunks; ++r) {
                const int d = (r << 5) + lane;
                acc[r] = acc[r] * alpha + p * load_kv_elem<V_DT>(v_pool, v_scales, ppage, slot, kv_head, d,
                                                                 n_kv_heads, head_dim, page_tokens, page_bytes_v);
            }
        }
        __shared__ float s_m[8], s_l[8], s_o[8 * MAX_HEAD_DIM];
        if (lane == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
        for (int r = 0; r < n_chunks; ++r) s_o[warp_id * MAX_HEAD_DIM + (r << 5) + lane] = acc[r];
        __syncthreads();
        float* out_ptr = O + (static_cast<size_t>(b) * n_q_heads + qh) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float m_all = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
            float l_all = 0.0f, o_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.0f) {
                    const float sw = expf(s_m[w] - m_all);
                    l_all += s_l[w] * sw;
                    o_all += s_o[w * MAX_HEAD_DIM + d] * sw;
                }
            }
            out_ptr[d] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
        }
    }
}

template <int KV_DTYPE>
void dispatch_decode_batched(const float* Q, const PagedKVCache& kv, int layer, float* O,
                             const int32_t* d_kv_starts, const int32_t* d_kv_lens,
                             int batch_size, int n_q_heads, float attn_scale, cudaStream_t stream) {
    const int head_dim = kv.layer_head_dim(layer);
    const int swa_win  = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;
    dim3 grid(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(batch_size));
    if (head_dim <= 256) {
        kernel_flash_decode_batched<KV_DTYPE, 256><<<grid, 256, 0, stream>>>(
            Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer), kv.d_page_table(layer),
            O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    } else {
        kernel_flash_decode_batched<KV_DTYPE, 512><<<grid, 256, 0, stream>>>(
            Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer), kv.d_page_table(layer),
            O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer),
            kv.layer_page_bytes_k(layer), kv.layer_page_bytes_v(layer), swa_win, attn_scale);
    }
}

void flash_decoding_batched(const float* Q, const PagedKVCache& kv, int layer, float* O,
                            const int32_t* d_kv_starts, const int32_t* d_kv_lens,
                            int batch_size, int n_q_heads, float attn_scale, cudaStream_t stream) {
    if (batch_size <= 0) return;
    if (flash_decoding_gqa_batched(Q, kv, layer, O, nullptr, nullptr, d_kv_starts, d_kv_lens,
                                   batch_size, n_q_heads, attn_scale, stream)) {
        return;
    }
    if (is_kv_k8v4(kv.dtype())) {
        dispatch_decode_batched<4>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
        return;
    }
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_decode_batched<1>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_decode_batched<2>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q4_0:
            dispatch_decode_batched<3>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
        default:
            dispatch_decode_batched<0>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
    }
}

void flash_decoding_step(const float* Q, const PagedKVCache& kv, int layer, float* O,
                         float* split_scratch, const int32_t* d_seq_len,
                         int n_q_heads, float attn_scale, cudaStream_t stream) {
    if (is_kv_k8v4(kv.dtype())) {
        dispatch_decode<4>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
        return;
    }
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_decode<1>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_decode<2>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q4_0:
            dispatch_decode<3>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
        default:
            dispatch_decode<0>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
    }
}

} // namespace sonic::kernels
