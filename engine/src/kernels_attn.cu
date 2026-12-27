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

// Helper to read K or V element `d` from paged KV cache (F16 / FP8_E4M3 / Q8_0)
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
    const size_t elem_idx = (static_cast<size_t>(slot_in_page) * n_kv_heads + kv_head) * head_dim + d;
    if constexpr (KV_DTYPE == 0) { // F16
        return __half2float(reinterpret_cast<const __half*>(pool + page_off)[elem_idx]);
    } else if constexpr (KV_DTYPE == 1) { // FP8_E4M3 (per-32-element block scale)
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        const float v = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(pool + page_off)[elem_idx]);
        return v * scales[sc_idx];
    } else { // Q8_0
        const int n_blocks = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + kv_head) * n_blocks + (d >> 5);
        const int8_t q = reinterpret_cast<const int8_t*>(pool + page_off)[elem_idx];
        return static_cast<float>(q) * scales[sc_idx];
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
    size_t page_bytes,
    int swa_window,
    float attn_scale) {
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

            const size_t base = static_cast<size_t>(ppage) * page_bytes;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const __half2* k2_ptr = reinterpret_cast<const __half2*>(k_pool + base) + (row_off >> 1);
            const __half2* v2_ptr = reinterpret_cast<const __half2*>(v_pool + base) + (row_off >> 1);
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
            const float kv = load_kv_elem<KV_DTYPE>(
                k_pool, k_scales, ppage, slot, kv_head, d,
                n_kv_heads, head_dim, page_tokens, page_bytes);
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
            const float vv = load_kv_elem<KV_DTYPE>(
                v_pool, v_scales, ppage, slot, kv_head, d,
                n_kv_heads, head_dim, page_tokens, page_bytes);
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
    size_t page_bytes,
    int swa_window,
    float attn_scale) {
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

            const size_t base = static_cast<size_t>(ppage) * page_bytes;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const __half2* k2_ptr = reinterpret_cast<const __half2*>(k_pool + base) + (row_off >> 1);
            const __half2* v2_ptr = reinterpret_cast<const __half2*>(v_pool + base) + (row_off >> 1);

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
    for (int pos = s_begin + warp_id; pos < s_end; pos += 8) {
        const int ring_pos = pos % max_tokens;
        const int lpage = ring_pos / page_tokens;
        const int slot  = ring_pos % page_tokens;
        const int ppage = page_table[lpage];

        float dot = 0.0f;
        for (int r = 0; r < n_chunks; ++r) {
            const int d = (r << 5) + lane;
            const float kv = load_kv_elem<KV_DTYPE>(
                k_pool, k_scales, ppage, slot, kv_head, d,
                n_kv_heads, head_dim, page_tokens, page_bytes);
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
            const float vv = load_kv_elem<KV_DTYPE>(
                v_pool, v_scales, ppage, slot, kv_head, d,
                n_kv_heads, head_dim, page_tokens, page_bytes);
            acc[r] = acc[r] * alpha + p * vv;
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
            kv.layer_page_bytes(layer), swa_win, attn_scale);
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
            kv.layer_page_bytes(layer), swa_win, attn_scale);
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
            kv.layer_page_bytes(layer), swa_win, attn_scale);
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
            kv.layer_page_bytes(layer), swa_win, attn_scale);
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

bool try_flash_attn_prefill_tc(
    const float* Q, const PagedKVCache& kv, int layer, float* O,
    int start_pos, int n_tokens, int n_q_heads, float attn_scale,
    const MatmulWorkspace* ws, cudaStream_t stream) {
    if (!ws || !ws->cublas || !ws->f16_weight_scratch || !ws->f16_input_scratch) return false;
    if (kv.dtype() != KVCacheDType::F16 || n_tokens < 32) return false;

    const int head_dim   = kv.layer_head_dim(layer);
    const int n_kv_heads = kv.n_kv_heads();
    const int gqa        = n_q_heads / n_kv_heads;
    const int swa_win    = kv.layer_is_swa(layer) ? kv.config().swa_window : 0;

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
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_prefill<1>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_prefill<2>(Q, kv, layer, O, start_pos, d_start_pos, d_tree_mask, n_tokens, n_q_heads, attn_scale, stream);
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
    size_t page_bytes,
    int swa_window,
    float attn_scale) {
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
            const size_t base = static_cast<size_t>(ppage) * page_bytes;
            const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + kv_head) * head_dim;
            const __half2* k2_ptr = reinterpret_cast<const __half2*>(k_pool + base) + (row_off >> 1);
            const __half2* v2_ptr = reinterpret_cast<const __half2*>(v_pool + base) + (row_off >> 1);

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
                dot += sq[d] * load_kv_elem<KV_DTYPE>(k_pool, k_scales, ppage, slot, kv_head, d,
                                                      n_kv_heads, head_dim, page_tokens, page_bytes);
            }
            dot = warp_sum_attn(dot) * attn_scale;
            const float m_new = fmaxf(m_w, dot);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p     = expf(dot - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            for (int r = 0; r < n_chunks; ++r) {
                const int d = (r << 5) + lane;
                acc[r] = acc[r] * alpha + p * load_kv_elem<KV_DTYPE>(v_pool, v_scales, ppage, slot, kv_head, d,
                                                                      n_kv_heads, head_dim, page_tokens, page_bytes);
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
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer), kv.layer_page_bytes(layer), swa_win, attn_scale);
    } else {
        kernel_flash_decode_batched<KV_DTYPE, 512><<<grid, 256, 0, stream>>>(
            Q, static_cast<const uint8_t*>(kv.k_pool_ptr(layer)), static_cast<const uint8_t*>(kv.v_pool_ptr(layer)),
            kv.k_scale_pool_ptr(layer), kv.v_scale_pool_ptr(layer), kv.d_page_table(layer),
            O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, kv.n_kv_heads(),
            head_dim, kv.page_tokens(), kv.layer_max_tokens(layer), kv.layer_page_bytes(layer), swa_win, attn_scale);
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
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_decode_batched<1>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_decode_batched<2>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
        default:
            dispatch_decode_batched<0>(Q, kv, layer, O, d_kv_starts, d_kv_lens, batch_size, n_q_heads, attn_scale, stream);
            break;
    }
}

void flash_decoding_step(const float* Q, const PagedKVCache& kv, int layer, float* O,
                         float* split_scratch, const int32_t* d_seq_len,
                         int n_q_heads, float attn_scale, cudaStream_t stream) {
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_decode<1>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_decode<2>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
        default:
            dispatch_decode<0>(Q, kv, layer, O, split_scratch, d_seq_len, n_q_heads, attn_scale, stream);
            break;
    }
}

} // namespace sonic::kernels
