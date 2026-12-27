#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/kernels.h"
#include "sonic/kv_cache.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace sonic::sparse_kv {

// Configuration for Sonic MFlashKV + Strata-QSA 2-level sparse global KV attention.
// Reads optional environment overrides once via `SparseKVConfig::from_env()`:
//   SONIC_SPARSE_TOPK_PAGES  (default 128 -> 2,048 landmark tokens; 0 disables sparse selection)
//   SONIC_SPARSE_THRESHOLD   (default 4096 -> dense when seq_len <= threshold)
//   SONIC_SPARSE_SINK_PAGES  (default 4 -> 64 sink tokens)
//   SONIC_SPARSE_LOCAL_PAGES (default 32 -> 512 local window tokens)
struct SparseKVConfig {
    int sink_pages = 4;            // Always-preserved initial sink pages [0 .. sink_pages)
    int local_pages = 32;          // Always-preserved recent local pages [n_pages - local_pages .. n_pages)
    int top_k_pages = 128;         // Selected high-upper-bound landmark pages (0 = disable sparse)
    int activation_seq_len = 4096; // Activate sparse selection only when seq_len > activation_seq_len
    bool touch_lru = false;        // Optionally update SonicPureLRU recency for selected pages

    int max_selected_pages() const {
        return sink_pages + local_pages + top_k_pages;
    }

    bool enabled() const {
        return top_k_pages > 0;
    }

    static SparseKVConfig from_env();
};

// Lightweight GPU workspace (~74 KiB at 128K) shared across all global attention layers.
// Reused sequentially on the same CUDA stream; 100% CUDA Graph capture-safe!
class SonicSparseKVWorkspace {
public:
    SonicSparseKVWorkspace() = default;
    ~SonicSparseKVWorkspace() { free(); }

    SonicSparseKVWorkspace(const SonicSparseKVWorkspace&) = delete;
    SonicSparseKVWorkspace& operator=(const SonicSparseKVWorkspace&) = delete;

    // Allocate or grow device buffers to cover `(n_kv_heads, max_pages, max_selected)`.
    void ensure_capacity(int n_kv_heads, int max_pages, int max_selected);
    void free();

    float*   d_page_scores() const { return d_page_scores_.as<float>(); }
    int32_t* d_selected_pages() const { return d_selected_pages_.as<int32_t>(); }
    int32_t* d_selected_count() const { return d_selected_count_.as<int32_t>(); }

    int n_kv_heads() const { return n_kv_heads_; }
    int max_pages() const { return max_pages_; }
    int max_selected() const { return max_selected_; }
    size_t vram_bytes() const {
        return d_page_scores_.size() + d_selected_pages_.size() + d_selected_count_.size();
    }

private:
    CudaBuffer d_page_scores_;    // [n_kv_heads, max_pages] float
    CudaBuffer d_selected_pages_; // [n_kv_heads, max_selected] int32_t (logical page indices, ascending)
    CudaBuffer d_selected_count_; // [n_kv_heads] int32_t (-1 = dense fallback, >=0 = selected page count)

    int n_kv_heads_ = 0;
    int max_pages_ = 0;
    int max_selected_ = 0;
};

// ============================================================================
// Stage 1: Inline PTX sm_89 QSA Page Selector (`dp4a.s32.s32` + `ld.global.nc.v4.u32`)
// ============================================================================
// Computes the mathematically exact Quest/QSA upper bound
//     score(q, page p) = sum_d max(q_d * k_min[p, d], q_d * k_max[p, d])
// normalized per GQA head against the sink-page reference so no retrieval head
// is drowned out by other heads, and selects:
//     [0 .. sink_pages)  U  Top-K(middle)  U  [n_pages - local_pages .. n_pages).
//
// Writes `d_selected_pages[kvh, 0..count)` and `d_selected_count[kvh]` in GPU memory.
// Sets `d_selected_count[kvh] = -1` when `*d_seq_len <= cfg.activation_seq_len` or
// `n_pages <= cfg.max_selected_pages()` so sparse attention seamlessly falls through
// to exact dense attention inside the SAME captured CUDA Graph (ZERO host syncs!).
//
// Supports M = 1 (single-token decode) and M = 2..32 (tree/linear verify: scores up to 4
// representative queries in the SAME single DRAM pass over k_min/k_max!).
bool mflashkv_qsa_select(const float* Q,           // [M, n_q_heads, head_dim]
                         const PagedKVCache& kv,
                         int layer,
                         const int32_t* d_seq_len, // GPU-resident total active KV length
                         int M,                    // 1 for decode, 2..32 for verify
                         int n_q_heads,
                         float attn_scale,
                         const SparseKVConfig& cfg,
                         SonicSparseKVWorkspace& ws,
                         cudaStream_t stream);

// ============================================================================
// Stage 2a: Sparse 4x-GQA Single-Launch FlashDecoding (M = 1, Inline PTX lop3.b32)
// ============================================================================
// Exact FlashDecoding over ONLY `ws.d_selected_pages()` (~164 pages = 2,624 tokens
// instead of 131,072 -> >45x KV bandwidth cut!). Automatically falls back to dense
// `[0 .. *d_seq_len)` on GPU when `ws.d_selected_count()[kvh] < 0`.
// Supports F16, FP8_E4M3, Q8_0, Q4_0, and K8V4 KV caches + optional direct `BlockQ8_1` output!
bool flash_decode_gqa_m1_sparse(const float* Q,
                                const PagedKVCache& kv,
                                int layer,
                                const SonicSparseKVWorkspace& ws,
                                float* O_f32,
                                kernels::BlockQ8_1* O_q8,
                                float* split_scratch,
                                int32_t* d_counters,
                                const int32_t* d_seq_len,
                                int n_q_heads,
                                float attn_scale,
                                cudaStream_t stream);

// ============================================================================
// Stage 2b: Sparse Shared-KV Multi-Query Tensor Core Verify Attention (M = 2..32)
// ============================================================================
// Reads ONLY `ws.d_selected_pages()` ONCE across all `M * GQA` verify queries using
// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FULL FP32 acc_o, STACK:0)!
// Handles causal + arbitrary `d_tree_mask` on the active tail pages, and seamlessly
// falls back to dense `[0 .. base_pos + M)` on GPU when `ws.d_selected_count()[kvh] < 0`.
// Supports F16, FP8_E4M3, Q8_0, Q4_0, and K8V4 + optional direct `BlockQ8_1` / `F16` output!
bool flash_verify_shared_kv_sparse(const float* Q,
                                   const PagedKVCache& kv,
                                   int layer,
                                   const SonicSparseKVWorkspace& ws,
                                   float* O_f32,
                                   kernels::BlockQ8_1* O_q8,
                                   void* O_f16,
                                   float* split_scratch,
                                   int32_t* d_counters,
                                   const int32_t* d_start_pos,
                                   const uint32_t* d_tree_mask,
                                   int n_tokens,
                                   int n_q_heads,
                                   float attn_scale,
                                   cudaStream_t stream);

// Convenience one-call wrappers (Select + Sparse Attention in 1 call, CUDA Graph safe!)
bool flash_decode_gqa_m1_mflashkv(const float* Q,
                                  PagedKVCache& kv,
                                  int layer,
                                  const SparseKVConfig& cfg,
                                  SonicSparseKVWorkspace& ws,
                                  float* O_f32,
                                  kernels::BlockQ8_1* O_q8,
                                  float* split_scratch,
                                  int32_t* d_counters,
                                  const int32_t* d_seq_len,
                                  int n_q_heads,
                                  float attn_scale,
                                  cudaStream_t stream);

bool flash_verify_shared_kv_mflashkv(const float* Q,
                                     PagedKVCache& kv,
                                     int layer,
                                     const SparseKVConfig& cfg,
                                     SonicSparseKVWorkspace& ws,
                                     float* O_f32,
                                     kernels::BlockQ8_1* O_q8,
                                     void* O_f16,
                                     float* split_scratch,
                                     int32_t* d_counters,
                                     const int32_t* d_start_pos,
                                     const uint32_t* d_tree_mask,
                                     int n_tokens,
                                     int n_q_heads,
                                     float attn_scale,
                                     cudaStream_t stream);

// Also provide a clean helper for K8V4 attention (dense or sparse) and for updating
// sparse page bounding boxes after external KV writes (e.g., `qkv_norm_rope_append_kv`).
void sparse_kv_sync_appended_pages_gpu(PagedKVCache& kv,
                                       int layer,
                                       const int32_t* d_base_pos,
                                       int n_tokens,
                                       cudaStream_t stream);

} // namespace sonic::sparse_kv
