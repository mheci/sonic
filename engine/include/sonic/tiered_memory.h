#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/types.h"

#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sonic {

enum class TensorTier : uint8_t {
    VRAM       = 0,
    PINNED_RAM = 1,
    NVME       = 2,
};

struct ManagedTensor {
    TensorMeta meta;
    TensorTier tier = TensorTier::VRAM;
    uint32_t file_id = 0;

    // Valid when tier == VRAM
    void*   gpu_ptr = nullptr;
    bool    repacked = false;     // true when converted at load time to GPU-native SuperTileQ4K / SuperTileQ6K!
    uint8_t sonic_weight_fmt = 0; // SonicWeightFormat tag when loaded from a .sonic (SNCM v1) container
    float*  d_fp8_scale = nullptr; // Precomputed device scalar max(|W|)/448.0f for sm_89 FP8 TC prefill!

    // Valid when tier == PINNED_RAM
    void* ram_ptr = nullptr;

    // Source fallback pointer (mmap view) for fast initial upload
    const uint8_t* mmap_ptr = nullptr;
};

// Direct 4 KiB-aligned async NVMe file reader:
// - Windows 11: FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS
// - Linux: O_DIRECT + pread
class DirectNvmeReader {
public:
    static constexpr int MAX_NVME_QD = 32;

    DirectNvmeReader() = default;
    ~DirectNvmeReader();

    DirectNvmeReader(const DirectNvmeReader&) = delete;
    DirectNvmeReader& operator=(const DirectNvmeReader&) = delete;

    Status open(const std::string& path);
    void close();
    bool is_open() const;

    // Reads [offset, offset + nbytes) from disk using 4 KiB aligned direct IO into a
    // 4 KiB-aligned staging buffer, then writes exact unaligned slice to `dst` (or leaves
    // it in `aligned_staging` when `dst == nullptr`).
    Status read_exact(uint64_t offset, size_t nbytes, void* dst,
                      void* aligned_staging, size_t staging_cap);

    // Zero-copy single-slice direct NVMe read: reads aligned sectors directly into
    // `aligned_staging` and sets `out_slice_ptr` to the exact unaligned start offset inside
    // `aligned_staging`. Caller must ensure `align_up_4k(lead_pad + nbytes) <= staging_cap`.
    Status read_aligned_inplace(uint64_t offset, size_t nbytes,
                                void* aligned_staging, size_t staging_cap,
                                const uint8_t*& out_slice_ptr);

    // Concurrent multi-chunk overlapped direct NVMe reader (up to QD=32 on Windows 11 OVERLAPPED IO)
    // Used for high-bandwidth streaming & sustained NVMe throughput measurement.
    Status read_concurrent(uint64_t offset, size_t total_bytes, void* aligned_buf,
                           size_t buf_bytes, int queue_depth = 16);

    // Concurrent batch scatter-gather of `n_items` random 4 KiB-aligned slices (continuous QD=32 on Windows 11!)
    Status read_batch_exact(const uint64_t* offsets, size_t item_bytes, int n_items,
                            uint8_t* dst_contiguous, void* aligned_staging, size_t staging_cap);

    uint64_t bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }
    uint64_t read_ops() const { return read_ops_.load(std::memory_order_relaxed); }
    double   avg_bandwidth_gbps() const;

private:
    std::string path_;
    uint64_t file_size_ = 0;
#ifdef _WIN32
    void* handle_ = nullptr;
    void* iocp_ = nullptr;
    bool skip_iocp_on_success_ = false;
#else
    int fd_ = -1;
    bool direct_io_ = false;
#endif
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<uint64_t> read_ops_{0};
    std::atomic<uint64_t> total_io_ns_{0};
};

class TieredMemoryManager {
public:
    static constexpr size_t NVME_SECTOR_SIZE = 4096;
    static constexpr int    STAGING_SLOTS    = 2;

    TieredMemoryManager() = default;
    ~TieredMemoryManager();

    TieredMemoryManager(const TieredMemoryManager&) = delete;
    TieredMemoryManager& operator=(const TieredMemoryManager&) = delete;

    Status init(MemoryTierMode mode,
                size_t vram_budget_bytes = 0,
                size_t ram_cache_budget_bytes = 4ULL * 1024 * 1024 * 1024,
                size_t staging_slot_bytes = 64ULL * 1024 * 1024);

    void shutdown();

    // Register a backing model file for direct NVMe streaming; returns file_id.
    Status register_file(const std::string& path, uint32_t& out_file_id);

    // Pre-reserve a contiguous VRAM arena (256-byte aligned sub-allocations) before registering
    // immutable model weights. Eliminates ~1 GiB of Windows WDDM CUDA sub-allocator slab
    // fragmentation across hundreds of mixed-size tensor cudaMalloc calls!
    Status reserve_vram_arena(size_t total_bytes);

    // Register and place a tensor according to the active tier policy.
    // `prefer_sparse_offload`: set true for huge lookup tables like Gemma 4's 2.3 GB PLE table.
    Status register_tensor(const TensorMeta& meta,
                           uint32_t file_id,
                           const uint8_t* mmap_ptr,
                           bool prefer_sparse_offload,
                           ManagedTensor** out_handle = nullptr);

    ManagedTensor* find(const std::string& name);

    // Replace a VRAM tensor's backing GPU buffer in-place (e.g. after load-time repacking),
    // immediately freeing the old GGML buffer so VRAM usage stays minimal.
    bool replace_vram_buffer(ManagedTensor* t, CudaBuffer&& new_buf, bool mark_repacked = true);

    // Returns a GPU device pointer for the tensor, streaming from Pinned RAM or Direct NVMe
    // into the double-buffered GPU scratch slot on `dma_stream` if the tensor is offloaded.
    void* get_gpu_ptr(ManagedTensor* t, cudaStream_t compute_stream);

    // Asynchronously prefetches an offloaded tensor into the next GPU scratch slot on `dma_stream`.
    void prefetch_async(ManagedTensor* t);

    // Gathers `n_rows` rows (indices in `host_row_ids`) of a 2D tensor `[row_elems, n_vocab]`
    // directly into `dst_gpu` (raw quantized bytes or dequantized). Avoids loading a 2.3 GB table to VRAM!
    Status gather_raw_rows_to_gpu(ManagedTensor* t,
                                  const int32_t* host_row_ids,
                                  int n_rows,
                                  void* dst_gpu,
                                  cudaStream_t stream);

    // Measures real sustained 4 KiB-aligned direct NVMe read bandwidth (GB/s) on file_id 0.
    double benchmark_nvme_bandwidth(uint32_t file_id, size_t total_bytes = 64ULL * 1024 * 1024);

    MemoryTierMode mode() const { return mode_; }
    cudaStream_t dma_stream() const { return dma_stream_.get(); }

    uint64_t vram_allocated_bytes() const { return vram_used_; }
    uint64_t ram_allocated_bytes() const { return ram_used_; }
    uint64_t nvme_bytes_read() const;
    uint64_t nvme_read_ops() const;
    double   nvme_bandwidth_gbps() const;

private:
    TensorTier choose_tier(size_t nbytes, bool prefer_sparse_offload) const;
    Status load_to_ram_lru(ManagedTensor* t, void*& out_ram_ptr);
    void flush_pending_uploads();

    MemoryTierMode mode_ = MemoryTierMode::AUTO;
    size_t vram_budget_ = 0;
    size_t ram_budget_ = 0;
    size_t vram_used_ = 0;
    size_t ram_used_ = 0;

    CudaStream dma_stream_;
    CudaEvent  dma_done_[STAGING_SLOTS];
    CudaEvent  compute_done_[STAGING_SLOTS];
    cudaStream_t slot_compute_stream_[STAGING_SLOTS] = {nullptr, nullptr};
    bool       slot_compute_used_[STAGING_SLOTS] = {false, false};
    CudaEvent  upload_done_[STAGING_SLOTS];
    bool       upload_pending_[STAGING_SLOTS] = {false, false};
    size_t     upload_cursor_[STAGING_SLOTS] = {0, 0};
    int        upload_slot_ = 0;
    PinnedBuffer host_staging_[STAGING_SLOTS];
    CudaBuffer   gpu_scratch_[STAGING_SLOTS];
    ManagedTensor* scratch_resident_[STAGING_SLOTS] = {nullptr, nullptr};
    int next_slot_ = 0;

    // Event-synchronized double-buffered pinned staging for multi-row gathers
    // (plus dedicated ring buffer for zero-copy single-row NVMe reads).
    PinnedBuffer row_staging_[STAGING_SLOTS];
    CudaEvent    row_staging_done_[STAGING_SLOTS];
    bool         row_staging_pending_[STAGING_SLOTS] = {false, false};
    int          row_stage_slot_ = 0;
    PinnedBuffer row_nvme_ring_;
    int          row_ring_slot_ = 0;

    // O(1) pinned-RAM hot-token LRU cache for sparse NVMe lookup tables in GPU_RAM_NVME mode
    struct RowLruCache;
    struct RowLruCacheDeleter {
        void operator()(RowLruCache* p) const noexcept;
    };
    std::unordered_map<ManagedTensor*, std::unique_ptr<RowLruCache, RowLruCacheDeleter>> row_caches_;

    std::vector<std::unique_ptr<DirectNvmeReader>> files_;
    std::vector<std::unique_ptr<ManagedTensor>> tensors_;
    std::unordered_map<std::string, ManagedTensor*> tensor_map_;
    std::vector<CudaBuffer> vram_blocks_;
    std::vector<CudaBuffer> vram_arenas_;
    bool   vram_arena_active_ = false;
    size_t vram_arena_idx_    = 0;
    size_t vram_arena_off_    = 0;
    std::vector<PinnedBuffer> ram_blocks_;

    // L2 RAM LRU for GPU_RAM_NVME dynamic streaming
    struct LruEntry {
        ManagedTensor* tensor = nullptr;
        PinnedBuffer buf;
    };
    std::list<LruEntry> ram_lru_;
    std::unordered_map<ManagedTensor*, std::list<LruEntry>::iterator> ram_lru_map_;
    size_t ram_lru_bytes_ = 0;

    std::mutex mu_;
};

} // namespace sonic
