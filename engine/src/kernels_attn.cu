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
    const int q_pos = start_pos + tok;
    const int kv_end = q_pos + 1;
    int kv_start = 0;
    if (swa_window > 0 && kv_end > swa_window) {
        kv_start = kv_end - swa_window;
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

    for (int pos = kv_start + warp_id; pos < kv_end; pos += 8) {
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
                      int start_pos, int n_tokens, int n_q_heads, float attn_scale,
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
            O, start_pos, n_tokens, n_q_heads, kv.n_kv_heads(),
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
            O, start_pos, n_tokens, n_q_heads, kv.n_kv_heads(),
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

} // namespace

void flash_attention_prefill(const float* Q, const PagedKVCache& kv, int layer, float* O,
                             int start_pos, int n_tokens, int n_q_heads,
                             float attn_scale, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    switch (kv.dtype()) {
        case KVCacheDType::FP8_E4M3:
            dispatch_prefill<1>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, attn_scale, stream);
            break;
        case KVCacheDType::Q8_0:
            dispatch_prefill<2>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, attn_scale, stream);
            break;
        default:
            dispatch_prefill<0>(Q, kv, layer, O, start_pos, n_tokens, n_q_heads, attn_scale, stream);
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
