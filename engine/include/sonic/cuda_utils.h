#pragma once

#include "sonic/types.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace sonic {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) at %s:%d: %s",
                      static_cast<int>(err), cudaGetErrorString(err), file, line, expr);
        throw std::runtime_error(buf);
    }
}

inline void cublas_check(cublasStatus_t st, const char* expr, const char* file, int line) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "cuBLAS error %d at %s:%d: %s",
                      static_cast<int>(st), file, line, expr);
        throw std::runtime_error(buf);
    }
}

#define SONIC_CUDA_CHECK(expr) ::sonic::cuda_check((expr), #expr, __FILE__, __LINE__)
#define SONIC_CUBLAS_CHECK(expr) ::sonic::cublas_check((expr), #expr, __FILE__, __LINE__)

class CudaBuffer {
public:
    CudaBuffer() = default;
    explicit CudaBuffer(size_t nbytes) { allocate(nbytes); }
    ~CudaBuffer() { free(); }

    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    CudaBuffer(CudaBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    CudaBuffer& operator=(CudaBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void allocate(size_t nbytes) {
        if (nbytes == 0) {
            free();
            return;
        }
        if (ptr_ && size_ >= nbytes) {
            return;
        }
        free();
        SONIC_CUDA_CHECK(cudaMalloc(&ptr_, nbytes));
        size_ = nbytes;
    }

    void free() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    void zero(cudaStream_t stream = nullptr) {
        if (ptr_ && size_ > 0) {
            SONIC_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, size_, stream));
        }
    }

    void* data() const { return ptr_; }
    template <typename T>
    T* as() const { return static_cast<T*>(ptr_); }
    size_t size() const { return size_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t nbytes) { allocate(nbytes); }
    ~PinnedBuffer() { free(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    void allocate(size_t nbytes) {
        if (nbytes == 0) {
            free();
            return;
        }
        if (ptr_ && size_ >= nbytes) {
            return;
        }
        free();
        // 4 KiB aligned pinned host memory for both Direct NVMe IO and async CUDA DMA
        SONIC_CUDA_CHECK(cudaHostAlloc(&ptr_, nbytes, cudaHostAllocDefault));
        size_ = nbytes;
    }

    void free() {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    void* data() const { return ptr_; }
    template <typename T>
    T* as() const { return static_cast<T*>(ptr_); }
    size_t size() const { return size_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

class CudaStream {
public:
    CudaStream() = default;
    ~CudaStream() { destroy(); }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr)) {}

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            destroy();
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    void create(unsigned int flags = cudaStreamNonBlocking) {
        destroy();
        SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    void destroy() {
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    void synchronize() const {
        if (stream_) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    cudaStream_t get() const { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() = default;
    ~CudaEvent() { destroy(); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept
        : event_(std::exchange(other.event_, nullptr)) {}

    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
            destroy();
            event_ = std::exchange(other.event_, nullptr);
        }
        return *this;
    }

    void create(unsigned int flags = cudaEventDisableTiming) {
        destroy();
        SONIC_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }

    void destroy() {
        if (event_) {
            cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

    void record(cudaStream_t stream = nullptr) const {
        SONIC_CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void wait_on(cudaStream_t stream) const {
        SONIC_CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0));
    }

    void synchronize() const {
        SONIC_CUDA_CHECK(cudaEventSynchronize(event_));
    }

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

class CublasHandle {
public:
    CublasHandle() = default;
    ~CublasHandle() { destroy(); }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    void create(cudaStream_t stream = nullptr) {
        destroy();
        SONIC_CUBLAS_CHECK(cublasCreate(&handle_));
        SONIC_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_TENSOR_OP_MATH));
        if (stream) {
            SONIC_CUBLAS_CHECK(cublasSetStream(handle_, stream));
        }
    }

    void set_stream(cudaStream_t stream) const {
        if (handle_) {
            SONIC_CUBLAS_CHECK(cublasSetStream(handle_, stream));
        }
    }

    void destroy() {
        if (handle_) {
            cublasDestroy(handle_);
            handle_ = nullptr;
        }
    }

    cublasHandle_t get() const { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;
};

struct GpuMemoryInfo {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    size_t used_bytes = 0;
    std::string device_name;
    int sm_major = 0;
    int sm_minor = 0;
};

inline GpuMemoryInfo query_gpu_memory_info(int device = 0) {
    GpuMemoryInfo info;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        info.device_name = prop.name;
        info.sm_major = prop.major;
        info.sm_minor = prop.minor;
    }
    if (cudaMemGetInfo(&info.free_bytes, &info.total_bytes) == cudaSuccess) {
        info.used_bytes = info.total_bytes - info.free_bytes;
    }
    return info;
}

} // namespace sonic
