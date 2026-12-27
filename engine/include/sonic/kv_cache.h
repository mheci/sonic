#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace sonic {

struct KVCacheConfig {
    int n_layers = 42;
    int n_kv_heads = 2;
    int head_dim_global = 512;
    int head_dim_swa = 256;
    int swa_window = 512;
    int max_context = 4096;
    int page_tokens = 16;          // Tokens per KV page
    KVCacheDType dtype = KVCacheDType::F16;
    MemoryTierMode tier_mode = MemoryTierMode::AUTO;

    // Per-layer flags: empty means all global, own KV
    std::vector<bool> is_swa;
    // Physical KV source layer index per logical layer (-1 or == il means owns KV)
    std::vector<int> kv_source;
};

struct KVLayerMeta {
    int physical_layer = -1; // Index into physical_layers_
    bool is_swa = false;
    int head_dim = 256;
    int max_tokens = 4096;   // Ring size for SWA, max_context for global
    int max_pages = 256;
    size_t page_bytes_k = 0; // 4 KiB-aligned bytes per K page (and per V page)
};

// GPU-side PureLRU Page Table + 4 KiB-aligned Paged KV Cache
// Supports F16, FP8_E4M3, and Q8_0 KV storage, SWA ring wrap, shared KV layers,
// prefix hash reuse, rollback for speculative decoding, and NVMe save/load.
class PagedKVCache {
public:
    static constexpr size_t PAGE_ALIGN = 4096;

    PagedKVCache() = default;
    ~PagedKVCache() { free(); }

    PagedKVCache(const PagedKVCache&) = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;

    Status init(const KVCacheConfig& cfg);
    void free();
    void clear();

    // Truncate sequence length (for speculative decoding rollback or session reset)
    void truncate(int new_seq_len, cudaStream_t stream = nullptr);

    // Copy a single KV slot across all physical layers (for non-contiguous Tree Speculation compaction!)
    void copy_kv_slot(int dst_pos, int src_pos, cudaStream_t stream);

    // Ensure logical pages for positions [start_pos, start_pos + n_tokens) are mapped in VRAM
    Status ensure_positions(int start_pos, int n_tokens, cudaStream_t stream = nullptr);

    // Append new K/V tensors `[n_tokens, n_kv_heads, head_dim]` (F32) into the paged KV cache
    // for logical layer `layer` at positions `[start_pos, start_pos + n_tokens)`.
    void append_kv(int layer,
                   const float* d_k,
                   const float* d_v,
                   int start_pos,
                   int n_tokens,
                   cudaStream_t stream);

    // Single-token CUDA Graph compatible KV append reading position from `*d_pos` on GPU.
    void append_kv_single_gpu(int layer,
                              const float* d_k,
                              const float* d_v,
                              const int32_t* d_pos,
                              cudaStream_t stream);

    // Multi-token CUDA Graph compatible KV append reading base position from `*d_pos` on GPU.
    void append_kv_gpu_pos(int layer,
                           const float* d_k,
                           const float* d_v,
                           const int32_t* d_pos,
                           int n_tokens,
                           cudaStream_t stream);

    // Batched multi-sequence CUDA Graph compatible KV append: token `b` writes to slot `d_kv_slots[b]`.
    void append_kv_batched_gpu(int layer,
                               const float* d_k,
                               const float* d_v,
                               const int32_t* d_kv_slots,
                               int batch_size,
                               cudaStream_t stream);

    // Update GPU-resident `d_seq_len` (for CUDA Graph compatible decode)
    void set_seq_len(int seq_len, cudaStream_t stream = nullptr);
    int  seq_len() const { return seq_len_; }
    int* d_seq_len() const { return d_seq_len_.as<int>(); }

    // Layer indirection helpers
    int  physical_layer_of(int layer) const { return layer_meta_[layer].physical_layer; }
    bool layer_owns_kv(int layer) const;
    bool layer_is_swa(int layer) const { return layer_meta_[layer].is_swa; }
    int  layer_head_dim(int layer) const { return layer_meta_[layer].head_dim; }
    int  layer_max_tokens(int layer) const { return layer_meta_[layer].max_tokens; }
    int  layer_max_pages(int layer) const { return layer_meta_[layer].max_pages; }
    size_t layer_page_bytes(int layer) const { return layer_meta_[layer].page_bytes_k; }

    // Physical page pool & GPU PureLRU page table pointers for attention kernels
    void*    k_pool_ptr(int layer) const;
    void*    v_pool_ptr(int layer) const;
    float*   k_scale_pool_ptr(int layer) const; // Used for FP8_E4M3 / Q8_0
    float*   v_scale_pool_ptr(int layer) const;
    int32_t* d_page_table(int layer) const;
    uint32_t* d_lru_clock() const { return d_lru_clock_.as<uint32_t>(); }
    uint32_t* d_lru_stamps(int layer) const;

    const KVCacheConfig& config() const { return cfg_; }
    KVCacheDType dtype() const { return cfg_.dtype; }
    int page_tokens() const { return cfg_.page_tokens; }
    int n_kv_heads() const { return cfg_.n_kv_heads; }
    int num_physical_layers() const { return static_cast<int>(phys_layers_.size()); }

    // Prefix reuse helpers
    int match_prefix(const std::vector<int32_t>& tokens) const;
    void record_prefix_tokens(const std::vector<int32_t>& tokens);
    uint64_t prefix_hash() const { return prefix_hash_; }

    // NVMe prefix persistence
    Status save_to_nvme(const std::string& path, const std::vector<int32_t>& tokens) const;
    Status load_from_nvme(const std::string& path, std::vector<int32_t>& out_tokens);

    // Telemetry stats
    size_t   vram_bytes() const { return total_vram_bytes_; }
    uint32_t pages_in_vram() const { return total_pages_vram_; }
    uint32_t pages_in_ram() const { return total_pages_ram_; }
    uint32_t pages_in_nvme() const { return total_pages_nvme_; }
    uint32_t pages_total() const { return total_pages_vram_ + total_pages_ram_ + total_pages_nvme_; }

private:
    struct PhysicalLayerPool {
        int owner_layer = 0;
        bool is_swa = false;
        int head_dim = 256;
        int max_tokens = 4096;
        int max_pages = 256;
        size_t page_bytes = 4096;
        size_t scale_elems_per_page = 0;

        CudaBuffer k_pool;       // [max_pages, page_bytes]
        CudaBuffer v_pool;       // [max_pages, page_bytes]
        CudaBuffer k_scales;     // [max_pages, scale_elems_per_page] (F32 for FP8/Q8)
        CudaBuffer v_scales;
        CudaBuffer d_page_table; // [max_pages] logical_page -> physical_page (identity or PureLRU)
        CudaBuffer d_lru_stamps; // [max_pages] uint32 timestamps updated by GPU PureLRU
        std::vector<int32_t> h_page_table;
    };

    KVCacheConfig cfg_;
    std::vector<KVLayerMeta> layer_meta_;
    std::vector<PhysicalLayerPool> phys_layers_;
    CudaBuffer d_seq_len_;
    CudaBuffer d_lru_clock_;

    int seq_len_ = 0;
    std::vector<int32_t> cached_tokens_;
    uint64_t prefix_hash_ = 0;

    size_t total_vram_bytes_ = 0;
    uint32_t total_pages_vram_ = 0;
    uint32_t total_pages_ram_ = 0;
    uint32_t total_pages_nvme_ = 0;
};

} // namespace sonic
