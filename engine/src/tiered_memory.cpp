#include "sonic/tiered_memory.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sonic {

namespace {

inline uint64_t align_down_4k(uint64_t v) { return v & ~4095ULL; }
inline uint64_t align_up_4k(uint64_t v) { return (v + 4095ULL) & ~4095ULL; }

} // namespace

DirectNvmeReader::~DirectNvmeReader() {
    close();
}

bool DirectNvmeReader::is_open() const {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

void DirectNvmeReader::close() {
#ifdef _WIN32
    if (io_event_) { CloseHandle(static_cast<HANDLE>(io_event_)); io_event_ = nullptr; }
    if (handle_) { CloseHandle(static_cast<HANDLE>(handle_)); handle_ = nullptr; }
#else
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    file_size_ = 0;
}

Status DirectNvmeReader::open(const std::string& path) {
    close();
    path_ = path;
#ifdef _WIN32
    HANDLE h = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return Status::Error(1, "DirectNvmeReader failed to open (NO_BUFFERING|OVERLAPPED): " + path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li)) {
        CloseHandle(h);
        return Status::Error(2, "GetFileSizeEx failed: " + path);
    }
    HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!ev) {
        CloseHandle(h);
        return Status::Error(3, "CreateEvent failed for overlapped IO");
    }
    handle_ = h;
    io_event_ = ev;
    file_size_ = static_cast<uint64_t>(li.QuadPart);
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    direct_io_ = true;
    if (fd_ < 0) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        direct_io_ = false;
    }
    if (fd_ < 0) {
        return Status::Error(1, "DirectNvmeReader failed to open: " + path);
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
        close();
        return Status::Error(2, "fstat failed: " + path);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
#endif
    return Status::Ok();
}

Status DirectNvmeReader::read_exact(uint64_t offset, size_t nbytes, void* dst,
                                    void* aligned_staging, size_t staging_cap) {
    if (!is_open()) return Status::Error(1, "DirectNvmeReader not open");
    if (nbytes == 0) return Status::Ok();
    if (offset + nbytes > file_size_) {
        return Status::Error(2, "NVMe read out of file bounds");
    }

    const auto t0 = std::chrono::steady_clock::now();

    uint8_t* out_ptr = static_cast<uint8_t*>(dst);
    uint64_t cur_off = offset;
    size_t remaining = nbytes;
    uint64_t total_disk_bytes = 0;

    // Chunked 4 KiB-aligned reads fitting inside `aligned_staging`
    const size_t max_chunk = (staging_cap >= 8192) ? align_down_4k(staging_cap) : 4096;

    while (remaining > 0) {
        const uint64_t aligned_off = align_down_4k(cur_off);
        const size_t lead_pad = static_cast<size_t>(cur_off - aligned_off);
        const size_t want = std::min(remaining, max_chunk - lead_pad);
        const size_t aligned_len = static_cast<size_t>(align_up_4k(lead_pad + want));

#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        ov.hEvent = static_cast<HANDLE>(io_event_);
        ResetEvent(static_cast<HANDLE>(io_event_));

        DWORD got = 0;
        BOOL ok = ReadFile(static_cast<HANDLE>(handle_), aligned_staging,
                           static_cast<DWORD>(aligned_len), &got, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(static_cast<HANDLE>(handle_), &ov, &got, TRUE)) {
                    return Status::Error(3, "GetOverlappedResult failed during NVMe read");
                }
            } else {
                return Status::Error(4, "ReadFile direct NVMe error: " + std::to_string(err));
            }
        }
        if (got < lead_pad + want) {
            return Status::Error(5, "Short direct NVMe read");
        }
        total_disk_bytes += got;
#else
        ssize_t got = ::pread(fd_, aligned_staging, aligned_len, static_cast<off_t>(aligned_off));
        if (got < static_cast<ssize_t>(lead_pad + want)) {
            return Status::Error(4, "pread direct NVMe failed");
        }
        total_disk_bytes += static_cast<uint64_t>(got);
#endif
        if (out_ptr != nullptr) {
            std::memcpy(out_ptr, static_cast<const uint8_t*>(aligned_staging) + lead_pad, want);
            out_ptr += want;
        }
        cur_off += want;
        remaining -= want;
        read_ops_.fetch_add(1, std::memory_order_relaxed);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    bytes_read_.fetch_add(total_disk_bytes, std::memory_order_relaxed);
    total_io_ns_.fetch_add(ns, std::memory_order_relaxed);
    return Status::Ok();
}

Status DirectNvmeReader::read_concurrent(uint64_t offset, size_t total_bytes, void* aligned_buf,
                                         size_t buf_bytes, int queue_depth) {
    if (!is_open()) return Status::Error(1, "DirectNvmeReader not open");
    if (total_bytes == 0) return Status::Ok();
    const uint64_t aligned_start = align_down_4k(offset);
    if (aligned_start >= file_size_) return Status::Error(2, "NVMe read offset out of bounds");
    const size_t avail = static_cast<size_t>(std::min<uint64_t>(total_bytes, file_size_ - aligned_start));
    const size_t aligned_total = static_cast<size_t>(align_down_4k(avail));
    if (aligned_total == 0) return Status::Ok();

#ifdef _WIN32
    const int qd = std::max(1, std::min(queue_depth, 16));
    const size_t max_slot = align_down_4k(buf_bytes / static_cast<size_t>(qd));
    const size_t chunk = std::min<size_t>(max_slot, 2ULL * 1024 * 1024);
    if (chunk < 4096) {
        return read_exact(aligned_start, aligned_total, nullptr, aligned_buf, buf_bytes);
    }

    std::vector<OVERLAPPED> ovs(static_cast<size_t>(qd));
    std::vector<HANDLE> evs(static_cast<size_t>(qd), nullptr);
    std::vector<bool> active(static_cast<size_t>(qd), false);
    for (int i = 0; i < qd; ++i) {
        evs[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    }
    auto cleanup = [&]() {
        for (HANDLE h : evs) if (h) CloseHandle(h);
    };

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t next_off = aligned_start;
    const uint64_t end_off = aligned_start + aligned_total;
    int in_flight = 0;
    uint64_t total_disk_bytes = 0;

    auto issue = [&](int slot) -> Status {
        if (next_off >= end_off) return Status::Ok();
        const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk, end_off - next_off));
        std::memset(&ovs[slot], 0, sizeof(OVERLAPPED));
        ovs[slot].Offset = static_cast<DWORD>(next_off & 0xFFFFFFFFULL);
        ovs[slot].OffsetHigh = static_cast<DWORD>(next_off >> 32);
        ovs[slot].hEvent = evs[slot];
        ResetEvent(evs[slot]);
        uint8_t* dst = static_cast<uint8_t*>(aligned_buf) + static_cast<size_t>(slot) * chunk;
        DWORD got = 0;
        BOOL ok = ReadFile(static_cast<HANDLE>(handle_), dst, static_cast<DWORD>(want), &got, &ovs[slot]);
        next_off += want;
        read_ops_.fetch_add(1, std::memory_order_relaxed);
        if (ok) {
            total_disk_bytes += got;
            SetEvent(evs[slot]);
            active[slot] = true;
            ++in_flight;
            return Status::Ok();
        }
        const DWORD err = GetLastError();
        if (err == ERROR_IO_PENDING) {
            active[slot] = true;
            ++in_flight;
            return Status::Ok();
        }
        return Status::Error(4, "Concurrent ReadFile NVMe error: " + std::to_string(err));
    };

    for (int i = 0; i < qd && next_off < end_off; ++i) {
        Status st = issue(i);
        if (!st) { cleanup(); return st; }
    }

    while (in_flight > 0) {
        std::vector<HANDLE> wait_handles;
        std::vector<int> wait_slots;
        wait_handles.reserve(static_cast<size_t>(in_flight));
        wait_slots.reserve(static_cast<size_t>(in_flight));
        for (int i = 0; i < qd; ++i) {
            if (active[i]) {
                wait_handles.push_back(evs[i]);
                wait_slots.push_back(i);
            }
        }
        const DWORD w = WaitForMultipleObjects(
            static_cast<DWORD>(wait_handles.size()), wait_handles.data(), FALSE, INFINITE);
        if (w < WAIT_OBJECT_0 || w >= WAIT_OBJECT_0 + wait_handles.size()) {
            cleanup();
            return Status::Error(5, "WaitForMultipleObjects failed during NVMe read");
        }
        const int slot = wait_slots[w - WAIT_OBJECT_0];
        DWORD got = 0;
        if (!GetOverlappedResult(static_cast<HANDLE>(handle_), &ovs[slot], &got, TRUE)) {
            cleanup();
            return Status::Error(6, "GetOverlappedResult failed in concurrent NVMe read");
        }
        total_disk_bytes += got;
        active[slot] = false;
        --in_flight;
        if (next_off < end_off) {
            Status st = issue(slot);
            if (!st) { cleanup(); return st; }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    bytes_read_.fetch_add(total_disk_bytes, std::memory_order_relaxed);
    total_io_ns_.fetch_add(ns, std::memory_order_relaxed);
    cleanup();
    return Status::Ok();
#else
    return read_exact(aligned_start, aligned_total, nullptr, aligned_buf, buf_bytes);
#endif
}

Status DirectNvmeReader::read_batch_exact(const uint64_t* offsets, size_t item_bytes, int n_items,
                                          uint8_t* dst_contiguous, void* aligned_staging, size_t staging_cap) {
    if (!is_open()) return Status::Error(1, "DirectNvmeReader not open");
    if (n_items <= 0 || item_bytes == 0) return Status::Ok();
#ifdef _WIN32
    if (n_items == 1) {
        return read_exact(offsets[0], item_bytes, dst_contiguous, aligned_staging, staging_cap);
    }
    // Issue up to QD=16 concurrent overlapped 4 KiB-aligned NVMe reads in parallel!
    const size_t slot_stride = align_up_4k(item_bytes + 4096);
    const int max_qd = std::max(1, std::min({16, n_items, static_cast<int>(staging_cap / slot_stride)}));
    std::vector<OVERLAPPED> ovs(static_cast<size_t>(max_qd));
    std::vector<HANDLE> evs(static_cast<size_t>(max_qd), nullptr);
    std::vector<size_t> lead_pads(static_cast<size_t>(max_qd), 0);
    for (int i = 0; i < max_qd; ++i) evs[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    auto cleanup = [&]() { for (HANDLE h : evs) if (h) CloseHandle(h); };

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_disk_bytes = 0;

    for (int base = 0; base < n_items; base += max_qd) {
        const int batch = std::min(max_qd, n_items - base);
        for (int i = 0; i < batch; ++i) {
            const uint64_t cur_off = offsets[base + i];
            const uint64_t aligned_off = align_down_4k(cur_off);
            const size_t lead_pad = static_cast<size_t>(cur_off - aligned_off);
            const size_t aligned_len = static_cast<size_t>(align_up_4k(lead_pad + item_bytes));
            lead_pads[i] = lead_pad;
            std::memset(&ovs[i], 0, sizeof(OVERLAPPED));
            ovs[i].Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
            ovs[i].OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
            ovs[i].hEvent = evs[i];
            ResetEvent(evs[i]);
            uint8_t* slot_ptr = static_cast<uint8_t*>(aligned_staging) + static_cast<size_t>(i) * slot_stride;
            DWORD got = 0;
            BOOL ok = ReadFile(static_cast<HANDLE>(handle_), slot_ptr, static_cast<DWORD>(aligned_len), &got, &ovs[i]);
            if (ok) {
                SetEvent(evs[i]);
            } else if (GetLastError() != ERROR_IO_PENDING) {
                cleanup();
                return Status::Error(4, "Batch ReadFile direct NVMe error");
            }
            read_ops_.fetch_add(1, std::memory_order_relaxed);
        }
        WaitForMultipleObjects(static_cast<DWORD>(batch), evs.data(), TRUE, INFINITE);
        for (int i = 0; i < batch; ++i) {
            DWORD got = 0;
            if (!GetOverlappedResult(static_cast<HANDLE>(handle_), &ovs[i], &got, TRUE)) {
                cleanup();
                return Status::Error(5, "Batch GetOverlappedResult failed");
            }
            total_disk_bytes += got;
            const uint8_t* slot_ptr = static_cast<const uint8_t*>(aligned_staging) + static_cast<size_t>(i) * slot_stride;
            std::memcpy(dst_contiguous + static_cast<size_t>(base + i) * item_bytes,
                        slot_ptr + lead_pads[i], item_bytes);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    bytes_read_.fetch_add(total_disk_bytes, std::memory_order_relaxed);
    total_io_ns_.fetch_add(ns, std::memory_order_relaxed);
    cleanup();
    return Status::Ok();
#else
    for (int i = 0; i < n_items; ++i) {
        Status st = read_exact(offsets[i], item_bytes, dst_contiguous + static_cast<size_t>(i) * item_bytes,
                               aligned_staging, staging_cap);
        if (!st) return st;
    }
    return Status::Ok();
#endif
}

double DirectNvmeReader::avg_bandwidth_gbps() const {
    const uint64_t b = bytes_read_.load(std::memory_order_relaxed);
    const uint64_t ns = total_io_ns_.load(std::memory_order_relaxed);
    if (b == 0 || ns == 0) return 0.0;
    return static_cast<double>(b) / static_cast<double>(ns); // bytes/ns == GB/s (1e9)
}

TieredMemoryManager::~TieredMemoryManager() {
    shutdown();
}

Status TieredMemoryManager::init(MemoryTierMode mode,
                                 size_t vram_budget_bytes,
                                 size_t ram_cache_budget_bytes,
                                 size_t staging_slot_bytes) {
    shutdown();
    mode_ = mode;
    ram_budget_ = ram_cache_budget_bytes;

    const GpuMemoryInfo gpu = query_gpu_memory_info(0);
    if (vram_budget_bytes == 0) {
        // Reserve 1.15 GiB for KV cache, activations, cuBLAS workspace, and Windows DWM headroom
        const size_t reserve = 1200ULL * 1024 * 1024;
        vram_budget_ = (gpu.free_bytes > reserve) ? (gpu.free_bytes - reserve)
                                                  : (gpu.free_bytes * 70 / 100);
    } else {
        vram_budget_ = vram_budget_bytes;
    }

    dma_stream_.create(cudaStreamNonBlocking);
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        dma_done_[i].create(cudaEventDisableTiming);
        // Always allocate at least 4 MiB staging for NVMe / row gather; larger if offloading layers
        const size_t slot_sz = (mode == MemoryTierMode::GPU_ONLY)
                                   ? (4ULL * 1024 * 1024)
                                   : staging_slot_bytes;
        host_staging_[i].allocate(align_up_4k(slot_sz));
        scratch_resident_[i] = nullptr;
    }
    row_staging_.allocate(8ULL * 1024 * 1024); // 8 MiB aligned staging for PLE/embedding row gathers

    return Status::Ok();
}

void TieredMemoryManager::shutdown() {
    if (dma_stream_.get()) {
        cudaStreamSynchronize(dma_stream_.get());
    }
    ram_lru_map_.clear();
    ram_lru_.clear();
    ram_lru_bytes_ = 0;
    tensor_map_.clear();
    tensors_.clear();
    vram_blocks_.clear();
    ram_blocks_.clear();
    files_.clear();
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        gpu_scratch_[i].free();
        host_staging_[i].free();
        dma_done_[i].destroy();
        scratch_resident_[i] = nullptr;
    }
    row_staging_.free();
    dma_stream_.destroy();
    vram_used_ = 0;
    ram_used_ = 0;
}

Status TieredMemoryManager::register_file(const std::string& path, uint32_t& out_file_id) {
    auto reader = std::make_unique<DirectNvmeReader>();
    Status st = reader->open(path);
    if (!st) return st;
    out_file_id = static_cast<uint32_t>(files_.size());
    files_.push_back(std::move(reader));
    return Status::Ok();
}

TensorTier TieredMemoryManager::choose_tier(size_t nbytes, bool prefer_sparse_offload) const {
    const bool fits_vram = (vram_used_ + nbytes <= vram_budget_);

    switch (mode_) {
        case MemoryTierMode::GPU_ONLY:
            return TensorTier::VRAM;
        case MemoryTierMode::GPU_RAM:
            if (prefer_sparse_offload) return TensorTier::PINNED_RAM;
            return fits_vram ? TensorTier::VRAM : TensorTier::PINNED_RAM;
        case MemoryTierMode::GPU_NVME:
            if (prefer_sparse_offload) return TensorTier::NVME;
            return fits_vram ? TensorTier::VRAM : TensorTier::NVME;
        case MemoryTierMode::GPU_RAM_NVME:
            if (prefer_sparse_offload) return TensorTier::NVME;
            return fits_vram ? TensorTier::VRAM : TensorTier::NVME;
        case MemoryTierMode::AUTO:
        default:
            if (prefer_sparse_offload) {
                return (ram_used_ + nbytes <= ram_budget_) ? TensorTier::PINNED_RAM : TensorTier::NVME;
            }
            if (fits_vram) return TensorTier::VRAM;
            if (ram_used_ + nbytes <= ram_budget_) return TensorTier::PINNED_RAM;
            return TensorTier::NVME;
    }
}

Status TieredMemoryManager::register_tensor(const TensorMeta& meta,
                                            uint32_t file_id,
                                            const uint8_t* mmap_ptr,
                                            bool prefer_sparse_offload,
                                            ManagedTensor** out_handle) {
    auto mt = std::make_unique<ManagedTensor>();
    mt->meta = meta;
    mt->file_id = file_id;
    mt->mmap_ptr = mmap_ptr;
    mt->tier = choose_tier(static_cast<size_t>(meta.nbytes), prefer_sparse_offload);

    const size_t nbytes = static_cast<size_t>(meta.nbytes);

    if (mt->tier == TensorTier::VRAM) {
        try {
            CudaBuffer buf(nbytes);
            if (mmap_ptr) {
                SONIC_CUDA_CHECK(cudaMemcpy(buf.data(), mmap_ptr, nbytes, cudaMemcpyHostToDevice));
            }
            mt->gpu_ptr = buf.data();
            vram_used_ += nbytes;
            vram_blocks_.push_back(std::move(buf));
        } catch (const std::exception& e) {
            if (mode_ == MemoryTierMode::GPU_ONLY) {
                return Status::Error(10, std::string("VRAM allocation failed in GPU_ONLY mode for ") +
                                             meta.name + ": " + e.what());
            }
            // Graceful tier demotion on allocation pressure
            mt->tier = (mode_ == MemoryTierMode::GPU_NVME) ? TensorTier::NVME : TensorTier::PINNED_RAM;
        }
    }

    if (mt->tier == TensorTier::PINNED_RAM) {
        PinnedBuffer pbuf(nbytes);
        if (mmap_ptr) {
            std::memcpy(pbuf.data(), mmap_ptr, nbytes);
        }
        mt->ram_ptr = pbuf.data();
        ram_used_ += nbytes;
        ram_blocks_.push_back(std::move(pbuf));
    }

    ManagedTensor* raw = mt.get();
    tensor_map_[meta.name] = raw;
    tensors_.push_back(std::move(mt));
    if (out_handle) *out_handle = raw;
    return Status::Ok();
}

ManagedTensor* TieredMemoryManager::find(const std::string& name) {
    auto it = tensor_map_.find(name);
    return it == tensor_map_.end() ? nullptr : it->second;
}

bool TieredMemoryManager::replace_vram_buffer(ManagedTensor* t, CudaBuffer&& new_buf, bool mark_repacked) {
    if (!t || t->tier != TensorTier::VRAM || !t->gpu_ptr) return false;
    for (auto& blk : vram_blocks_) {
        if (blk.data() == t->gpu_ptr) {
            const size_t old_sz = blk.size();
            const size_t new_sz = new_buf.size();
            blk = std::move(new_buf);
            t->gpu_ptr = blk.data();
            t->repacked = mark_repacked;
            vram_used_ = vram_used_ - old_sz + new_sz;
            return true;
        }
    }
    return false;
}

Status TieredMemoryManager::load_to_ram_lru(ManagedTensor* t, void*& out_ram_ptr) {
    auto it = ram_lru_map_.find(t);
    if (it != ram_lru_map_.end()) {
        ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
        out_ram_ptr = it->second->buf.data();
        return Status::Ok();
    }

    const size_t nbytes = static_cast<size_t>(t->meta.nbytes);
    while (ram_lru_bytes_ + nbytes > ram_budget_ && !ram_lru_.empty()) {
        auto& victim = ram_lru_.back();
        ram_lru_bytes_ -= victim.buf.size();
        ram_lru_map_.erase(victim.tensor);
        ram_lru_.pop_back();
    }

    LruEntry entry;
    entry.tensor = t;
    entry.buf.allocate(align_up_4k(nbytes));

    if (t->file_id < files_.size()) {
        Status st = files_[t->file_id]->read_exact(
            t->meta.file_offset, nbytes, entry.buf.data(),
            host_staging_[next_slot_].data(), host_staging_[next_slot_].size());
        if (!st) return st;
    } else if (t->mmap_ptr) {
        std::memcpy(entry.buf.data(), t->mmap_ptr, nbytes);
    }

    out_ram_ptr = entry.buf.data();
    ram_lru_bytes_ += entry.buf.size();
    ram_lru_.push_front(std::move(entry));
    ram_lru_map_[t] = ram_lru_.begin();
    return Status::Ok();
}

void TieredMemoryManager::prefetch_async(ManagedTensor* t) {
    if (!t || t->tier == TensorTier::VRAM) return;
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (scratch_resident_[i] == t) return;
    }

    const int slot = next_slot_;
    next_slot_ = (next_slot_ + 1) % STAGING_SLOTS;
    const size_t nbytes = static_cast<size_t>(t->meta.nbytes);

    if (gpu_scratch_[slot].size() < nbytes) {
        gpu_scratch_[slot].allocate(nbytes);
    }

    void* src_pinned = nullptr;
    if (t->tier == TensorTier::PINNED_RAM && t->ram_ptr) {
        src_pinned = t->ram_ptr;
    } else if (mode_ == MemoryTierMode::GPU_RAM_NVME && nbytes <= ram_budget_ / 2) {
        if (!load_to_ram_lru(t, src_pinned)) return;
    } else {
        if (host_staging_[slot].size() < align_up_4k(nbytes)) {
            host_staging_[slot].allocate(align_up_4k(nbytes));
        }
        if (t->file_id < files_.size()) {
            Status st = files_[t->file_id]->read_exact(
                t->meta.file_offset, nbytes, host_staging_[slot].data(),
                host_staging_[slot].data(), host_staging_[slot].size());
            if (!st) return;
        } else if (t->mmap_ptr) {
            std::memcpy(host_staging_[slot].data(), t->mmap_ptr, nbytes);
        }
        src_pinned = host_staging_[slot].data();
    }

    SONIC_CUDA_CHECK(cudaMemcpyAsync(
        gpu_scratch_[slot].data(), src_pinned, nbytes,
        cudaMemcpyHostToDevice, dma_stream_.get()));
    dma_done_[slot].record(dma_stream_.get());
    scratch_resident_[slot] = t;
}

void* TieredMemoryManager::get_gpu_ptr(ManagedTensor* t, cudaStream_t compute_stream) {
    if (!t) return nullptr;
    if (t->tier == TensorTier::VRAM) return t->gpu_ptr;

    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (scratch_resident_[i] == t) {
            dma_done_[i].wait_on(compute_stream);
            return gpu_scratch_[i].data();
        }
    }

    prefetch_async(t);
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (scratch_resident_[i] == t) {
            dma_done_[i].wait_on(compute_stream);
            return gpu_scratch_[i].data();
        }
    }
    return nullptr;
}

Status TieredMemoryManager::gather_raw_rows_to_gpu(ManagedTensor* t,
                                                   const int32_t* host_row_ids,
                                                   int n_rows,
                                                   void* dst_gpu,
                                                   cudaStream_t stream) {
    if (!t || n_rows <= 0) return Status::Ok();
    const size_t row_bytes = tensor_nbytes(t->meta.dtype, t->meta.dims[0]);
    const size_t total_bytes = row_bytes * static_cast<size_t>(n_rows);

    if (t->tier == TensorTier::VRAM) {
        const uint8_t* base = static_cast<const uint8_t*>(t->gpu_ptr);
        uint8_t* dst = static_cast<uint8_t*>(dst_gpu);
        for (int i = 0; i < n_rows; ++i) {
            const uint64_t r = static_cast<uint64_t>(host_row_ids[i]);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                dst + i * row_bytes, base + r * row_bytes, row_bytes,
                cudaMemcpyDeviceToDevice, stream));
        }
        return Status::Ok();
    }

    if (t->tier == TensorTier::PINNED_RAM && t->ram_ptr) {
        const uint8_t* base = static_cast<const uint8_t*>(t->ram_ptr);
        if (n_rows == 1) {
            // Zero-copy direct async DMA from pinned host memory!
            const uint64_t r = static_cast<uint64_t>(host_row_ids[0]);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                dst_gpu, base + r * row_bytes, row_bytes,
                cudaMemcpyHostToDevice, stream));
            return Status::Ok();
        }
        if (row_staging_.size() < align_up_4k(total_bytes + 8192)) {
            row_staging_.allocate(align_up_4k(total_bytes + 8192));
        }
        uint8_t* stage = row_staging_.as<uint8_t>();
        for (int i = 0; i < n_rows; ++i) {
            const uint64_t r = static_cast<uint64_t>(host_row_ids[i]);
            std::memcpy(stage + i * row_bytes, base + r * row_bytes, row_bytes);
        }
        SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, stage, total_bytes, cudaMemcpyHostToDevice, stream));
        return Status::Ok();
    }

    if (row_staging_.size() < align_up_4k(total_bytes + 8192)) {
        row_staging_.allocate(align_up_4k(total_bytes + 8192));
    }

    uint8_t* stage = row_staging_.as<uint8_t>();
    {
        // Direct 4 KiB-aligned concurrent QD=16 overlapped NVMe batch read per token row!
        void* nvme_tmp = host_staging_[0].data();
        const size_t nvme_cap = host_staging_[0].size();
        if (t->file_id < files_.size()) {
            std::vector<uint64_t> offs(static_cast<size_t>(n_rows));
            for (int i = 0; i < n_rows; ++i) {
                offs[i] = t->meta.file_offset + static_cast<uint64_t>(host_row_ids[i]) * row_bytes;
            }
            Status st = files_[t->file_id]->read_batch_exact(
                offs.data(), row_bytes, n_rows, stage, nvme_tmp, nvme_cap);
            if (!st) return st;
        } else if (t->mmap_ptr) {
            for (int i = 0; i < n_rows; ++i) {
                const uint64_t r = static_cast<uint64_t>(host_row_ids[i]);
                std::memcpy(stage + i * row_bytes, t->mmap_ptr + r * row_bytes, row_bytes);
            }
        }
    }

    SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, stage, total_bytes, cudaMemcpyHostToDevice, stream));
    return Status::Ok();
}

double TieredMemoryManager::benchmark_nvme_bandwidth(uint32_t file_id, size_t total_bytes) {
    if (file_id >= files_.size()) return 0.0;
    auto& reader = *files_[file_id];
    const auto t0 = std::chrono::steady_clock::now();
    Status st = reader.read_concurrent(4096, total_bytes, host_staging_[0].data(), host_staging_[0].size(), 8);
    if (!st) return 0.0;
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    return (secs > 0.0) ? (static_cast<double>(total_bytes) / (secs * 1e9)) : 0.0;
}

uint64_t TieredMemoryManager::nvme_bytes_read() const {
    uint64_t s = 0;
    for (const auto& f : files_) s += f->bytes_read();
    return s;
}

uint64_t TieredMemoryManager::nvme_read_ops() const {
    uint64_t s = 0;
    for (const auto& f : files_) s += f->read_ops();
    return s;
}

double TieredMemoryManager::nvme_bandwidth_gbps() const {
    double best = 0.0;
    for (const auto& f : files_) {
        best = std::max(best, f->avg_bandwidth_gbps());
    }
    return best;
}

} // namespace sonic
