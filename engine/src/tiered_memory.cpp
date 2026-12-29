#include "sonic/tiered_memory.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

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

void parallel_memcpy(void* dst, const void* src, size_t nbytes) {
    if (nbytes == 0) return;
    constexpr size_t PARALLEL_THRESHOLD = 8ULL * 1024 * 1024;
    if (nbytes < PARALLEL_THRESHOLD) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    unsigned hw = std::thread::hardware_concurrency();
    unsigned n_threads = std::min(8u, std::max(2u, hw > 1 ? (hw / 2) : 2u));
    const size_t min_chunk = 2ULL * 1024 * 1024;
    while (n_threads > 1 && nbytes / n_threads < min_chunk) {
        --n_threads;
    }
    if (n_threads <= 1) {
        std::memcpy(dst, src, nbytes);
        return;
    }

    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    const size_t chunk = align_up_4k((nbytes + n_threads - 1) / n_threads);

    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    for (unsigned t = 1; t < n_threads; ++t) {
        const size_t off = static_cast<size_t>(t) * chunk;
        if (off >= nbytes) break;
        const size_t len = std::min(chunk, nbytes - off);
        workers.emplace_back([d, s, off, len]() {
            std::memcpy(d + off, s + off, len);
        });
    }
    const size_t len0 = std::min(chunk, nbytes);
    std::memcpy(d, s, len0);
    for (auto& w : workers) w.join();
}

} // namespace

// ============================================================================
// O(1) Pinned-RAM Hot-Token LRU Cache (Zero-Alloc Lookup/Insert/Evict)
// ============================================================================

struct TieredMemoryManager::RowLruCache {
    struct Node {
        int32_t row_id = -1;
        int32_t prev = -1;
        int32_t next = -1;
    };

    size_t row_bytes = 0;
    int32_t capacity = 0;
    int32_t count = 0;
    int32_t head = -1;
    int32_t tail = -1;
    uint32_t mask = 0;

    PinnedBuffer slab;
    std::vector<Node> nodes;
    std::vector<int32_t> table;

    bool init(size_t rbytes, size_t max_cache_bytes) {
        if (rbytes == 0 || max_cache_bytes < rbytes * 64) return false;
        const size_t raw_cap = std::min<size_t>(4096, max_cache_bytes / rbytes);
        if (raw_cap < 64) return false;

        row_bytes = rbytes;
        capacity = static_cast<int32_t>(raw_cap);
        count = 0;
        head = -1;
        tail = -1;

        uint32_t tsz = 256;
        while (tsz < static_cast<uint32_t>(capacity) * 4u) tsz <<= 1;
        mask = tsz - 1u;

        slab.allocate(align_up_4k(static_cast<size_t>(capacity) * row_bytes));
        nodes.assign(static_cast<size_t>(capacity), Node{});
        table.assign(tsz, -1);
        return true;
    }

    static inline uint32_t hash_row(int32_t key) {
        uint32_t x = static_cast<uint32_t>(key);
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        return (x >> 16) ^ x;
    }

    inline int32_t ht_find(int32_t row_id) const {
        uint32_t idx = hash_row(row_id) & mask;
        while (table[idx] != -1) {
            const int32_t s = table[idx];
            if (nodes[s].row_id == row_id) return s;
            idx = (idx + 1u) & mask;
        }
        return -1;
    }

    inline void ht_insert(int32_t row_id, int32_t slot) {
        uint32_t idx = hash_row(row_id) & mask;
        while (table[idx] != -1) {
            idx = (idx + 1u) & mask;
        }
        table[idx] = slot;
    }

    inline void ht_erase(int32_t row_id) {
        uint32_t idx = hash_row(row_id) & mask;
        while (table[idx] != -1) {
            if (nodes[table[idx]].row_id == row_id) {
                uint32_t hole = idx;
                uint32_t cur = (hole + 1u) & mask;
                while (table[cur] != -1) {
                    const uint32_t home = hash_row(nodes[table[cur]].row_id) & mask;
                    const uint32_t dist_cur = (cur - home) & mask;
                    const uint32_t dist_hole = (hole - home) & mask;
                    if (dist_hole < dist_cur) {
                        table[hole] = table[cur];
                        hole = cur;
                    }
                    cur = (cur + 1u) & mask;
                }
                table[hole] = -1;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    inline void move_to_front(int32_t slot) {
        if (slot == head) return;
        Node& n = nodes[slot];
        if (n.prev != -1) nodes[n.prev].next = n.next;
        if (n.next != -1) nodes[n.next].prev = n.prev;
        if (slot == tail) tail = n.prev;
        n.prev = -1;
        n.next = head;
        if (head != -1) nodes[head].prev = slot;
        head = slot;
        if (tail == -1) tail = slot;
    }

    inline uint8_t* slot_ptr(int32_t slot) const {
        return slab.as<uint8_t>() + static_cast<size_t>(slot) * row_bytes;
    }

    const uint8_t* lookup(int32_t row_id) {
        const int32_t slot = ht_find(row_id);
        if (slot < 0) return nullptr;
        move_to_front(slot);
        return slot_ptr(slot);
    }

    uint8_t* insert(int32_t row_id, const void* src_data) {
        const int32_t existing = ht_find(row_id);
        if (existing >= 0) {
            move_to_front(existing);
            return slot_ptr(existing);
        }

        int32_t slot = -1;
        if (count < capacity) {
            slot = count++;
            nodes[slot].row_id = row_id;
            nodes[slot].prev = -1;
            nodes[slot].next = head;
            if (head != -1) nodes[head].prev = slot;
            head = slot;
            if (tail == -1) tail = slot;
        } else {
            slot = tail;
            ht_erase(nodes[slot].row_id);
            nodes[slot].row_id = row_id;
            move_to_front(slot);
        }
        ht_insert(row_id, slot);
        uint8_t* dst = slot_ptr(slot);
        if (src_data) {
            std::memcpy(dst, src_data, row_bytes);
        }
        return dst;
    }
};

void TieredMemoryManager::RowLruCacheDeleter::operator()(RowLruCache* p) const noexcept {
    delete p;
}

// ============================================================================
// DirectNvmeReader (Persistent Overlapped Event Pool + Continuous QD=32)
// ============================================================================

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
    if (iocp_) {
        CloseHandle(static_cast<HANDLE>(iocp_));
        iocp_ = nullptr;
    }
    if (handle_) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
    skip_iocp_on_success_ = false;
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
    HANDLE iocp = CreateIoCompletionPort(h, nullptr, 0, 1);
    if (!iocp) {
        CloseHandle(h);
        return Status::Error(3, "CreateIoCompletionPort failed for direct NVMe IO");
    }
    skip_iocp_on_success_ = (SetFileCompletionNotificationModes(
        h, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE) != 0);
    handle_ = h;
    iocp_ = iocp;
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

Status DirectNvmeReader::read_aligned_inplace(uint64_t offset, size_t nbytes,
                                              void* aligned_staging, size_t staging_cap,
                                              const uint8_t*& out_slice_ptr) {
    out_slice_ptr = nullptr;
    if (!is_open()) return Status::Error(1, "DirectNvmeReader not open");
    if (nbytes == 0) return Status::Ok();
    if (offset + nbytes > file_size_) {
        return Status::Error(2, "NVMe read out of file bounds");
    }

    const uint64_t aligned_off = align_down_4k(offset);
    const size_t lead_pad = static_cast<size_t>(offset - aligned_off);
    const size_t aligned_len = static_cast<size_t>(align_up_4k(lead_pad + nbytes));
    if (aligned_len > staging_cap) {
        return Status::Error(6, "Aligned staging buffer too small for inplace NVMe read");
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_disk_bytes = 0;

#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);

    DWORD got = 0;
    BOOL ok = ReadFile(static_cast<HANDLE>(handle_), aligned_staging,
                       static_cast<DWORD>(aligned_len), &got, &ov);
    if (!ok) {
        DWORD err = GetLastError();
        if (err == ERROR_IO_PENDING) {
            ULONG_PTR key = 0;
            LPOVERLAPPED done_ov = nullptr;
            if (!GetQueuedCompletionStatus(static_cast<HANDLE>(iocp_), &got, &key, &done_ov, INFINITE)) {
                return Status::Error(3, "GetQueuedCompletionStatus failed during inplace NVMe read");
            }
        } else {
            return Status::Error(4, "ReadFile direct NVMe error: " + std::to_string(err));
        }
    } else if (!skip_iocp_on_success_) {
        ULONG_PTR key = 0;
        LPOVERLAPPED done_ov = nullptr;
        GetQueuedCompletionStatus(static_cast<HANDLE>(iocp_), &got, &key, &done_ov, INFINITE);
    }
    if (got < lead_pad + nbytes) {
        return Status::Error(5, "Short direct NVMe read");
    }
    total_disk_bytes = got;
#else
    ssize_t got = ::pread(fd_, aligned_staging, aligned_len, static_cast<off_t>(aligned_off));
    if (got < static_cast<ssize_t>(lead_pad + nbytes)) {
        return Status::Error(4, "pread direct NVMe failed");
    }
    total_disk_bytes = static_cast<uint64_t>(got);
#endif

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    bytes_read_.fetch_add(total_disk_bytes, std::memory_order_relaxed);
    read_ops_.fetch_add(1, std::memory_order_relaxed);
    total_io_ns_.fetch_add(ns, std::memory_order_relaxed);

    out_slice_ptr = static_cast<const uint8_t*>(aligned_staging) + lead_pad;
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

        DWORD got = 0;
        BOOL ok = ReadFile(static_cast<HANDLE>(handle_), aligned_staging,
                           static_cast<DWORD>(aligned_len), &got, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                ULONG_PTR key = 0;
                LPOVERLAPPED done_ov = nullptr;
                if (!GetQueuedCompletionStatus(static_cast<HANDLE>(iocp_), &got, &key, &done_ov, INFINITE)) {
                    return Status::Error(3, "GetQueuedCompletionStatus failed during NVMe read");
                }
            } else {
                return Status::Error(4, "ReadFile direct NVMe error: " + std::to_string(err));
            }
        } else if (!skip_iocp_on_success_) {
            ULONG_PTR key = 0;
            LPOVERLAPPED done_ov = nullptr;
            GetQueuedCompletionStatus(static_cast<HANDLE>(iocp_), &got, &key, &done_ov, INFINITE);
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
    const int qd = std::max(1, std::min(queue_depth, MAX_NVME_QD));
    const size_t max_slot = align_down_4k(buf_bytes / static_cast<size_t>(qd));
    // 1-2 MiB chunks at QD=16..32 via IOCP saturate PCIe Gen4 NVMe controllers cleanly
    const size_t chunk = std::min<size_t>(max_slot, 2ULL * 1024 * 1024);
    if (chunk < 4096) {
        return read_exact(aligned_start, aligned_total, nullptr, aligned_buf, buf_bytes);
    }

    OVERLAPPED ovs[MAX_NVME_QD];
    OVERLAPPED_ENTRY entries[MAX_NVME_QD];

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t next_off = aligned_start;
    const uint64_t end_off = aligned_start + aligned_total;
    int in_flight = 0;
    uint64_t total_disk_bytes = 0;
    uint64_t ops_count = 0;

    auto issue = [&](int slot) -> Status {
        while (next_off < end_off) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk, end_off - next_off));
            std::memset(&ovs[slot], 0, sizeof(OVERLAPPED));
            ovs[slot].Offset = static_cast<DWORD>(next_off & 0xFFFFFFFFULL);
            ovs[slot].OffsetHigh = static_cast<DWORD>(next_off >> 32);
            uint8_t* dst = static_cast<uint8_t*>(aligned_buf) + static_cast<size_t>(slot) * chunk;
            DWORD got = 0;
            BOOL ok = ReadFile(static_cast<HANDLE>(handle_), dst, static_cast<DWORD>(want), &got, &ovs[slot]);
            next_off += want;
            ++ops_count;
            if (ok) {
                if (skip_iocp_on_success_) {
                    total_disk_bytes += got;
                    continue; // Completed synchronously (skipped IOCP)
                }
                ++in_flight;
                return Status::Ok();
            }
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                ++in_flight;
                return Status::Ok();
            }
            return Status::Error(4, "Concurrent ReadFile NVMe error: " + std::to_string(err));
        }
        return Status::Ok();
    };

    for (int i = 0; i < qd && next_off < end_off; ++i) {
        Status st = issue(i);
        if (!st) return st;
    }

    while (in_flight > 0) {
        ULONG n_done = 0;
        if (!GetQueuedCompletionStatusEx(
                static_cast<HANDLE>(iocp_), entries, static_cast<ULONG>(qd), &n_done, INFINITE, FALSE)) {
            return Status::Error(5, "GetQueuedCompletionStatusEx failed during NVMe read");
        }
        for (ULONG k = 0; k < n_done; ++k) {
            OVERLAPPED* done_ov = entries[k].lpOverlapped;
            const int slot = static_cast<int>(done_ov - ovs);
            if (done_ov->Internal != 0) {
                return Status::Error(6, "Async NVMe IO completed with NTSTATUS error");
            }
            total_disk_bytes += entries[k].dwNumberOfBytesTransferred;
            --in_flight;
            if (next_off < end_off) {
                Status st = issue(slot);
                if (!st) return st;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    bytes_read_.fetch_add(total_disk_bytes, std::memory_order_relaxed);
    read_ops_.fetch_add(ops_count, std::memory_order_relaxed);
    total_io_ns_.fetch_add(ns, std::memory_order_relaxed);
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
    // Continuous sliding-window QD=32 overlapped 4 KiB-aligned NVMe scatter-gather via IOCP!
    const size_t slot_stride = align_up_4k(item_bytes + 4096);
    const int max_qd = std::max(1, std::min({MAX_NVME_QD, n_items, static_cast<int>(staging_cap / slot_stride)}));

    OVERLAPPED ovs[MAX_NVME_QD];
    OVERLAPPED_ENTRY entries[MAX_NVME_QD];
    size_t lead_pads[MAX_NVME_QD] = {};
    int slot_item[MAX_NVME_QD];

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_disk_bytes = 0;
    uint64_t ops_count = 0;
    int next_item = 0;
    int in_flight = 0;

    auto issue = [&](int slot) -> Status {
        while (next_item < n_items) {
            const int idx = next_item++;
            const uint64_t cur_off = offsets[idx];
            if (cur_off + item_bytes > file_size_) {
                return Status::Error(2, "Batch NVMe read out of file bounds");
            }
            const uint64_t aligned_off = align_down_4k(cur_off);
            const size_t lead_pad = static_cast<size_t>(cur_off - aligned_off);
            const size_t aligned_len = static_cast<size_t>(align_up_4k(lead_pad + item_bytes));
            lead_pads[slot] = lead_pad;
            slot_item[slot] = idx;

            std::memset(&ovs[slot], 0, sizeof(OVERLAPPED));
            ovs[slot].Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
            ovs[slot].OffsetHigh = static_cast<DWORD>(aligned_off >> 32);

            uint8_t* slot_ptr = static_cast<uint8_t*>(aligned_staging) + static_cast<size_t>(slot) * slot_stride;
            DWORD got = 0;
            BOOL ok = ReadFile(static_cast<HANDLE>(handle_), slot_ptr,
                               static_cast<DWORD>(aligned_len), &got, &ovs[slot]);
            ++ops_count;
            if (ok) {
                if (skip_iocp_on_success_) {
                    total_disk_bytes += got;
                    std::memcpy(dst_contiguous + static_cast<size_t>(idx) * item_bytes,
                                slot_ptr + lead_pad, item_bytes);
                    continue;
                }
                ++in_flight;
                return Status::Ok();
            }
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                ++in_flight;
                return Status::Ok();
            }
            return Status::Error(4, "Batch ReadFile direct NVMe error: " + std::to_string(err));
        }
        return Status::Ok();
    };

    for (int i = 0; i < max_qd && next_item < n_items; ++i) {
        Status st = issue(i);
        if (!st) return st;
    }

    while (in_flight > 0) {
        ULONG n_done = 0;
        if (!GetQueuedCompletionStatusEx(
                static_cast<HANDLE>(iocp_), entries, static_cast<ULONG>(max_qd), &n_done, INFINITE, FALSE)) {
            return Status::Error(5, "GetQueuedCompletionStatusEx failed in batch NVMe read");
        }
        for (ULONG k = 0; k < n_done; ++k) {
            OVERLAPPED* done_ov = entries[k].lpOverlapped;
            const int slot = static_cast<int>(done_ov - ovs);
            if (done_ov->Internal != 0) {
                return Status::Error(5, "Batch NVMe IO completed with NTSTATUS error");
            }
            total_disk_bytes += entries[k].dwNumberOfBytesTransferred;
            const uint8_t* slot_ptr = static_cast<const uint8_t*>(aligned_staging) + static_cast<size_t>(slot) * slot_stride;
            std::memcpy(dst_contiguous + static_cast<size_t>(slot_item[slot]) * item_bytes,
                        slot_ptr + lead_pads[slot], item_bytes);
            --in_flight;
            if (next_item < n_items) {
                Status st = issue(slot);
                if (!st) return st;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    bytes_read_.fetch_add(total_disk_bytes, std::memory_order_relaxed);
    read_ops_.fetch_add(ops_count, std::memory_order_relaxed);
    total_io_ns_.fetch_add(ns, std::memory_order_relaxed);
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

// ============================================================================
// TieredMemoryManager
// ============================================================================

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
        compute_done_[i].create(cudaEventDisableTiming);
        upload_done_[i].create(cudaEventDisableTiming);
        upload_pending_[i] = false;
        upload_cursor_[i] = 0;
        slot_compute_stream_[i] = nullptr;
        slot_compute_used_[i] = false;
        // Allocate at least 32 MiB pinned staging even in GPU_ONLY so pipelined model upload flies
        const size_t slot_sz = (mode == MemoryTierMode::GPU_ONLY)
                                   ? (32ULL * 1024 * 1024)
                                   : staging_slot_bytes;
        host_staging_[i].allocate(align_up_4k(slot_sz));
        scratch_resident_[i] = nullptr;
    }
    upload_slot_ = 0;
    row_stage_slot_ = 0;
    row_ring_slot_ = 0;
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        row_staging_done_[i].create(cudaEventDisableTiming);
        row_staging_pending_[i] = false;
        row_staging_[i].allocate(8ULL * 1024 * 1024); // 8 MiB aligned double-buffered staging for PLE/embedding gathers
    }
    row_nvme_ring_.allocate(2ULL * 1024 * 1024);

    return Status::Ok();
}

void TieredMemoryManager::flush_pending_uploads() {
    bool any = false;
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (upload_pending_[i]) {
            upload_done_[i].synchronize();
            upload_pending_[i] = false;
            upload_cursor_[i] = 0;
            any = true;
        }
    }
    if (any) {
        upload_slot_ = 0;
    }
}

void TieredMemoryManager::shutdown() {
    flush_pending_uploads();
    if (dma_stream_.get()) {
        cudaStreamSynchronize(dma_stream_.get());
    }
    row_caches_.clear();
    ram_lru_map_.clear();
    ram_lru_.clear();
    ram_lru_bytes_ = 0;
    tensor_map_.clear();
    tensors_.clear();
    vram_blocks_.clear();
    vram_arenas_.clear();
    vram_arena_active_ = false;
    vram_arena_idx_ = 0;
    vram_arena_off_ = 0;
    ram_blocks_.clear();
    files_.clear();
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        gpu_scratch_[i].free();
        host_staging_[i].free();
        dma_done_[i].destroy();
        compute_done_[i].destroy();
        upload_done_[i].destroy();
        upload_pending_[i] = false;
        upload_cursor_[i] = 0;
        slot_compute_stream_[i] = nullptr;
        slot_compute_used_[i] = false;
        scratch_resident_[i] = nullptr;
    }
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (row_staging_pending_[i]) {
            row_staging_done_[i].synchronize();
            row_staging_pending_[i] = false;
        }
        row_staging_[i].free();
        row_staging_done_[i].destroy();
    }
    row_nvme_ring_.free();
    dma_stream_.destroy();
    vram_used_ = 0;
    ram_used_ = 0;
    upload_slot_ = 0;
    row_stage_slot_ = 0;
    row_ring_slot_ = 0;
}

Status TieredMemoryManager::register_file(const std::string& path, uint32_t& out_file_id) {
    auto reader = std::make_unique<DirectNvmeReader>();
    Status st = reader->open(path);
    if (!st) return st;
    out_file_id = static_cast<uint32_t>(files_.size());
    files_.push_back(std::move(reader));
    return Status::Ok();
}

Status TieredMemoryManager::reserve_vram_arena(size_t total_bytes) {
    if (total_bytes == 0 || mode_ == MemoryTierMode::GPU_NVME) {
        return Status::Ok();
    }
    constexpr size_t kAlign2M = 2ULL * 1024 * 1024;
    size_t target = (total_bytes + kAlign2M - 1u) & ~(kAlign2M - 1u);
    if (mode_ != MemoryTierMode::GPU_ONLY && vram_budget_ > 0) {
        const size_t avail = (vram_budget_ > vram_used_) ? (vram_budget_ - vram_used_) : 0u;
        target = std::min(target, avail);
    }
    if (target < kAlign2M) {
        return Status::Ok();
    }

    // Allocate 256 MiB aligned slabs (0.00 MiB WDDM slab fragmentation across 700+ mixed-size tensors,
    // while avoiding a single monolithic 6+ GiB WDDM allocation that WDDM would evict all-at-once
    // under heavy desktop compositor VRAM pressure!).
    constexpr size_t kSlab = 256ULL * 1024 * 1024;
    size_t remaining = target;
    const size_t first_idx = vram_arenas_.size();
    while (remaining >= kAlign2M) {
        const size_t chunk = std::min(remaining, kSlab);
        try {
            CudaBuffer slab(chunk);
            vram_arenas_.push_back(std::move(slab));
            remaining -= chunk;
        } catch (const std::exception&) {
            break;
        }
    }
    if (vram_arenas_.size() > first_idx) {
        vram_arena_active_ = true;
        vram_arena_idx_ = first_idx;
        vram_arena_off_ = 0;
    }
    return Status::Ok();
}

TensorTier TieredMemoryManager::choose_tier(size_t nbytes, bool prefer_sparse_offload) const {
    const size_t eff_bytes = vram_arena_active_ ? ((nbytes + 255u) & ~size_t(255u)) : nbytes;
    const bool fits_vram = (vram_used_ + eff_bytes <= vram_budget_);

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
            const size_t aligned_nbytes = (nbytes + 255u) & ~size_t(255u);
            uint8_t* dst_dev = nullptr;
            CudaBuffer standalone_buf;
            bool used_arena = false;

            if (vram_arena_active_ && aligned_nbytes > 0) {
                while (vram_arena_idx_ < vram_arenas_.size()) {
                    auto& arena = vram_arenas_[vram_arena_idx_];
                    if (vram_arena_off_ + aligned_nbytes <= arena.size()) {
                        dst_dev = arena.as<uint8_t>() + vram_arena_off_;
                        vram_arena_off_ += aligned_nbytes;
                        used_arena = true;
                        break;
                    }
                    ++vram_arena_idx_;
                    vram_arena_off_ = 0;
                }
            }
            if (!used_arena) {
                standalone_buf.allocate(nbytes);
                dst_dev = static_cast<uint8_t*>(standalone_buf.data());
            }

            if (mmap_ptr && nbytes > 0) {
                // Double-buffered pinned staging + async H2D on default stream (0):
                // - Overlaps CPU mmap page faults/copies with PCIe Gen4 pinned H2D DMA (~12 GB/s)
                // - Implicitly ordered before downstream default-stream repack kernels with zero races!
                size_t off = 0;
                while (off < nbytes) {
                    int s = upload_slot_;
                    const size_t cap = host_staging_[s].size();
                    const size_t rem = nbytes - off;

                    // If current slot has room for this tensor/slice, pack right into cursor;
                    // otherwise flip to the other staging slot and wait only for that slot's prior DMA.
                    if (upload_cursor_[s] > 0 && upload_cursor_[s] + std::min(rem, cap) > cap) {
                        upload_done_[s].record(nullptr);
                        upload_pending_[s] = true;
                        s = (s + 1) % STAGING_SLOTS;
                        upload_slot_ = s;
                        if (upload_pending_[s]) {
                            upload_done_[s].synchronize();
                            upload_pending_[s] = false;
                        }
                        upload_cursor_[s] = 0;
                    }

                    const size_t avail = host_staging_[s].size() - upload_cursor_[s];
                    const size_t chunk = std::min(rem, avail);
                    uint8_t* stage_ptr = host_staging_[s].as<uint8_t>() + upload_cursor_[s];
                    parallel_memcpy(stage_ptr, mmap_ptr + off, chunk);
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(
                        dst_dev + off, stage_ptr, chunk, cudaMemcpyHostToDevice, nullptr));
                    upload_cursor_[s] += chunk;
                    off += chunk;

                    // If this slot is now full, record completion and flip so the next chunk overlaps!
                    if (upload_cursor_[s] >= host_staging_[s].size()) {
                        upload_done_[s].record(nullptr);
                        upload_pending_[s] = true;
                        const int next_s = (s + 1) % STAGING_SLOTS;
                        upload_slot_ = next_s;
                        if (upload_pending_[next_s]) {
                            upload_done_[next_s].synchronize();
                            upload_pending_[next_s] = false;
                        }
                        upload_cursor_[next_s] = 0;
                    }
                }
                // Record event on current active slot if partially filled so flush_pending_uploads() tracks it
                if (upload_cursor_[upload_slot_] > 0) {
                    upload_done_[upload_slot_].record(nullptr);
                    upload_pending_[upload_slot_] = true;
                }
            }
            mt->gpu_ptr = dst_dev;
            if (used_arena) {
                vram_used_ += aligned_nbytes;
            } else {
                vram_used_ += nbytes;
                vram_blocks_.push_back(std::move(standalone_buf));
            }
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
        if (mmap_ptr && nbytes > 0) {
            parallel_memcpy(pbuf.data(), mmap_ptr, nbytes);
        }
        mt->ram_ptr = pbuf.data();
        ram_used_ += nbytes;
        ram_blocks_.push_back(std::move(pbuf));
    }

    ManagedTensor* raw = mt.get();
    // Pre-allocate hot-token pinned L2 LRU slab at load time for sparse NVMe tables in GPU_RAM_NVME
    // so first-token TTFT never pays cudaHostAlloc latency and RAM telemetry is immediately accurate.
    if (mode_ == MemoryTierMode::GPU_RAM_NVME && prefer_sparse_offload &&
        raw->tier == TensorTier::NVME && raw->meta.dims[0] > 0) {
        const size_t rbytes = tensor_nbytes(raw->meta.dtype, raw->meta.dims[0]);
        const size_t budget = std::min<size_t>(36ULL * 1024 * 1024, ram_budget_ / 4);
        std::unique_ptr<RowLruCache, RowLruCacheDeleter> created(new RowLruCache());
        if (created->init(rbytes, budget)) {
            ram_used_ += created->slab.size();
            row_caches_.emplace(raw, std::move(created));
        }
    }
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

    flush_pending_uploads();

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
    flush_pending_uploads();
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (scratch_resident_[i] == t) return;
    }

    const int slot = next_slot_;
    next_slot_ = (next_slot_ + 1) % STAGING_SLOTS;
    const size_t nbytes = static_cast<size_t>(t->meta.nbytes);

    // Prevent Compute->DMA overwrite race: wait for prior compute kernels reading this slot!
    if (slot_compute_used_[slot]) {
        compute_done_[slot].record(slot_compute_stream_[slot]);
        compute_done_[slot].wait_on(dma_stream_.get());
        slot_compute_used_[slot] = false;
    }

    if (gpu_scratch_[slot].size() < nbytes) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(dma_stream_.get()));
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
    if (upload_pending_[0] || upload_pending_[1]) {
        flush_pending_uploads();
    }
    if (t->tier == TensorTier::VRAM) return t->gpu_ptr;

    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (scratch_resident_[i] == t) {
            dma_done_[i].wait_on(compute_stream);
            slot_compute_stream_[i] = compute_stream;
            slot_compute_used_[i] = true;
            return gpu_scratch_[i].data();
        }
    }

    prefetch_async(t);
    for (int i = 0; i < STAGING_SLOTS; ++i) {
        if (scratch_resident_[i] == t) {
            dma_done_[i].wait_on(compute_stream);
            slot_compute_stream_[i] = compute_stream;
            slot_compute_used_[i] = true;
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
    if (upload_pending_[0] || upload_pending_[1]) {
        flush_pending_uploads();
    }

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
        const int s = row_stage_slot_;
        row_stage_slot_ = (row_stage_slot_ + 1) % STAGING_SLOTS;
        if (row_staging_pending_[s]) {
            row_staging_done_[s].synchronize();
            row_staging_pending_[s] = false;
        }
        if (row_staging_[s].size() < align_up_4k(total_bytes + 8192)) {
            row_staging_[s].allocate(align_up_4k(total_bytes + 8192));
        }
        uint8_t* stage = row_staging_[s].as<uint8_t>();
        for (int i = 0; i < n_rows; ++i) {
            const uint64_t r = static_cast<uint64_t>(host_row_ids[i]);
            std::memcpy(stage + i * row_bytes, base + r * row_bytes, row_bytes);
        }
        SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, stage, total_bytes, cudaMemcpyHostToDevice, stream));
        row_staging_done_[s].record(stream);
        row_staging_pending_[s] = true;
        return Status::Ok();
    }

    // ---- NVMe Tier: O(1) Hot-Token Pinned L2 LRU Cache in GPU_RAM_NVME ONLY ----
    // GPU_NVME strictly keeps 0 MiB RAM cache!
    RowLruCache* cache = nullptr;
    if (mode_ == MemoryTierMode::GPU_RAM_NVME) {
        auto it = row_caches_.find(t);
        if (it == row_caches_.end()) {
            std::unique_ptr<RowLruCache, RowLruCacheDeleter> created(new RowLruCache());
            const size_t budget = std::min<size_t>(36ULL * 1024 * 1024, ram_budget_ / 4);
            if (created->init(row_bytes, budget)) {
                ram_used_ += created->slab.size();
                cache = created.get();
                row_caches_.emplace(t, std::move(created));
            } else {
                row_caches_.emplace(t, std::unique_ptr<RowLruCache, RowLruCacheDeleter>(nullptr));
            }
        } else {
            cache = it->second.get();
        }
    }

    // Fast Path A: Single-token decode (n_rows == 1)
    if (n_rows == 1) {
        const int32_t row_id = host_row_ids[0];
        if (cache) {
            if (const uint8_t* hit = cache->lookup(row_id)) {
                // Zero-copy direct async DMA from pinned L2 LRU slab!
                SONIC_CUDA_CHECK(cudaMemcpyAsync(
                    dst_gpu, hit, row_bytes, cudaMemcpyHostToDevice, stream));
                return Status::Ok();
            }
        }

        // Cache miss (GPU_RAM_NVME) or pure direct NVMe (GPU_NVME):
        // Zero-copy 4 KiB-aligned read directly into a rotating pinned staging slot!
        const size_t need_slot = align_up_4k(row_bytes + 4096);
        constexpr int RING_SLOTS = 8;
        const size_t ring_stride = std::max<size_t>(65536, need_slot);
        if (row_nvme_ring_.size() < ring_stride * RING_SLOTS) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            row_nvme_ring_.allocate(ring_stride * RING_SLOTS);
        }
        const int rslot = row_ring_slot_;
        row_ring_slot_ = (row_ring_slot_ + 1) % RING_SLOTS;
        uint8_t* aligned_slot = row_nvme_ring_.as<uint8_t>() + static_cast<size_t>(rslot) * ring_stride;

        const uint8_t* slice_ptr = nullptr;
        if (t->file_id < files_.size()) {
            const uint64_t off = t->meta.file_offset + static_cast<uint64_t>(row_id) * row_bytes;
            Status st = files_[t->file_id]->read_aligned_inplace(
                off, row_bytes, aligned_slot, ring_stride, slice_ptr);
            if (!st) return st;
        } else if (t->mmap_ptr) {
            std::memcpy(aligned_slot, t->mmap_ptr + static_cast<uint64_t>(row_id) * row_bytes, row_bytes);
            slice_ptr = aligned_slot;
        }

        // Launch H2D DMA FIRST so GPU transfer overlaps with inserting into the LRU slab!
        SONIC_CUDA_CHECK(cudaMemcpyAsync(
            dst_gpu, slice_ptr, row_bytes, cudaMemcpyHostToDevice, stream));
        if (cache && slice_ptr) {
            cache->insert(row_id, slice_ptr);
        }
        return Status::Ok();
    }

    // Fast Path B: Multi-token prefill / verify batch (n_rows > 1)
    // Event-synchronized double-buffered pinned staging (zero host-overwrite race across back-to-back chunks!)
    const int s = row_stage_slot_;
    row_stage_slot_ = (row_stage_slot_ + 1) % STAGING_SLOTS;
    if (row_staging_pending_[s]) {
        row_staging_done_[s].synchronize();
        row_staging_pending_[s] = false;
    }

    const size_t stage_bytes = align_up_4k(total_bytes + 4096);
    if (row_staging_[s].size() < stage_bytes) {
        row_staging_[s].allocate(stage_bytes);
    }
    uint8_t* stage = row_staging_[s].as<uint8_t>();

    int first_miss = -1;
    if (cache) {
        for (int i = 0; i < n_rows; ++i) {
            if (const uint8_t* hit = cache->lookup(host_row_ids[i])) {
                std::memcpy(stage + static_cast<size_t>(i) * row_bytes, hit, row_bytes);
            } else {
                first_miss = i;
                break;
            }
        }
        if (first_miss < 0) {
            // 100% cache hit across the entire batch — zero allocations, zero NVMe IOs!
            SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, stage, total_bytes, cudaMemcpyHostToDevice, stream));
            row_staging_done_[s].record(stream);
            row_staging_pending_[s] = true;
            return Status::Ok();
        }
    } else {
        first_miss = 0;
    }

    const size_t need_staging = stage_bytes + align_up_4k(total_bytes + 4096);
    if (row_staging_[s].size() < need_staging) {
        // Preserve already-copied prefix [0, first_miss) if row_staging_[s] reallocates
        std::vector<uint8_t> saved;
        if (first_miss > 0) {
            saved.resize(static_cast<size_t>(first_miss) * row_bytes);
            std::memcpy(saved.data(), stage, saved.size());
        }
        row_staging_[s].allocate(need_staging);
        stage = row_staging_[s].as<uint8_t>();
        if (!saved.empty()) {
            std::memcpy(stage, saved.data(), saved.size());
        }
    }
    uint8_t* miss_buf = stage + stage_bytes;

    std::vector<int32_t> miss_slot_for_i(static_cast<size_t>(n_rows), -1);
    std::vector<int32_t> unique_miss_rows;
    std::vector<uint64_t> unique_miss_offs;
    unique_miss_rows.reserve(static_cast<size_t>(n_rows - first_miss));
    unique_miss_offs.reserve(static_cast<size_t>(n_rows - first_miss));
    std::unordered_map<int32_t, int32_t> batch_miss_map;
    batch_miss_map.reserve(static_cast<size_t>(n_rows - first_miss));

    for (int i = first_miss; i < n_rows; ++i) {
        const int32_t row_id = host_row_ids[i];
        if (cache && i > first_miss) {
            if (const uint8_t* hit = cache->lookup(row_id)) {
                std::memcpy(stage + static_cast<size_t>(i) * row_bytes, hit, row_bytes);
                continue;
            }
        }
        auto it = batch_miss_map.find(row_id);
        if (it != batch_miss_map.end()) {
            miss_slot_for_i[i] = it->second;
        } else {
            const int32_t u = static_cast<int32_t>(unique_miss_rows.size());
            batch_miss_map.emplace(row_id, u);
            unique_miss_rows.push_back(row_id);
            unique_miss_offs.push_back(t->meta.file_offset + static_cast<uint64_t>(row_id) * row_bytes);
            miss_slot_for_i[i] = u;
        }
    }

    if (!unique_miss_rows.empty()) {
        const int n_miss = static_cast<int>(unique_miss_rows.size());
        void* nvme_tmp = host_staging_[0].data();
        const size_t nvme_cap = host_staging_[0].size();
        if (t->file_id < files_.size()) {
            Status st = files_[t->file_id]->read_batch_exact(
                unique_miss_offs.data(), row_bytes, n_miss, miss_buf, nvme_tmp, nvme_cap);
            if (!st) return st;
        } else if (t->mmap_ptr) {
            for (int u = 0; u < n_miss; ++u) {
                const uint64_t r = static_cast<uint64_t>(unique_miss_rows[u]);
                std::memcpy(miss_buf + static_cast<size_t>(u) * row_bytes,
                            t->mmap_ptr + r * row_bytes, row_bytes);
            }
        }

        if (cache) {
            for (int u = 0; u < n_miss; ++u) {
                cache->insert(unique_miss_rows[u], miss_buf + static_cast<size_t>(u) * row_bytes);
            }
        }
        for (int i = 0; i < n_rows; ++i) {
            const int32_t u = miss_slot_for_i[i];
            if (u >= 0) {
                std::memcpy(stage + static_cast<size_t>(i) * row_bytes,
                            miss_buf + static_cast<size_t>(u) * row_bytes, row_bytes);
            }
        }
    }

    SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, stage, total_bytes, cudaMemcpyHostToDevice, stream));
    row_staging_done_[s].record(stream);
    row_staging_pending_[s] = true;
    return Status::Ok();
}

double TieredMemoryManager::benchmark_nvme_bandwidth(uint32_t file_id, size_t total_bytes) {
    if (file_id >= files_.size()) return 0.0;
    flush_pending_uploads();
    auto& reader = *files_[file_id];
    const auto t0 = std::chrono::steady_clock::now();
    Status st = reader.read_concurrent(4096, total_bytes, host_staging_[0].data(), host_staging_[0].size(), 16);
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
