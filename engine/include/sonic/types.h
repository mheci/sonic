#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sonic {

enum class DType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    BF16    = 30,
    FP8_E4M3 = 100,
    I32     = 101,
    UNKNOWN = 255
};

enum class MemoryTierMode : uint32_t {
    AUTO         = 0,
    GPU_ONLY     = 1,
    GPU_RAM      = 2,
    GPU_NVME     = 3,
    GPU_RAM_NVME = 4,
};

enum class KVCacheDType : uint32_t {
    F16      = 0,
    FP8_E4M3 = 1,
    Q8_0     = 2,
    BF16     = 3,
    Q4_0     = 4,
};

enum class ModelArch : uint32_t {
    UNKNOWN          = 0,
    GEMMA4           = 1,
    GEMMA4_ASSISTANT = 2,
    LLAMA            = 3,
    QWEN2            = 4,
    QWEN3            = 5,
    MISTRAL          = 6,
    DEEPSEEK         = 7,
};

// Standard GGML quantization block sizes and byte lengths
constexpr size_t QK_K = 256;
constexpr size_t QK4_0 = 32;
constexpr size_t QK8_0 = 32;

inline size_t dtype_block_size(DType dt) {
    switch (dt) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:
        case DType::FP8_E4M3:
        case DType::I32:
            return 1;
        case DType::Q4_0:
        case DType::Q8_0:
            return 32;
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::Q8_K:
            return 256;
        default:
            return 1;
    }
}

inline size_t dtype_type_size(DType dt) {
    switch (dt) {
        case DType::F32:      return 4;
        case DType::I32:      return 4;
        case DType::F16:      return 2;
        case DType::BF16:     return 2;
        case DType::FP8_E4M3: return 1;
        case DType::Q4_0:     return 18;   // 2B f16 scale + 16B nibbles
        case DType::Q8_0:     return 34;   // 2B f16 scale + 32B int8
        case DType::Q4_K:     return 144;  // 2B d + 2B dmin + 12B scales + 128B qs
        case DType::Q5_K:     return 176;  // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
        case DType::Q6_K:     return 210;  // 128B ql + 64B qh + 16B scales + 2B d
        case DType::Q8_K:     return 292;  // 4B d + 256B qs + 32B bsums
        default:              return 0;
    }
}

inline size_t tensor_nbytes(DType dt, uint64_t nelements) {
    const size_t bs = dtype_block_size(dt);
    const size_t ts = dtype_type_size(dt);
    return static_cast<size_t>((nelements / bs) * ts);
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:      return "F32";
        case DType::F16:      return "F16";
        case DType::BF16:     return "BF16";
        case DType::FP8_E4M3: return "FP8_E4M3";
        case DType::Q4_0:     return "Q4_0";
        case DType::Q8_0:     return "Q8_0";
        case DType::Q4_K:     return "Q4_K";
        case DType::Q5_K:     return "Q5_K";
        case DType::Q6_K:     return "Q6_K";
        case DType::Q8_K:     return "Q8_K";
        case DType::I32:      return "I32";
        default:              return "UNKNOWN";
    }
}

struct TensorMeta {
    std::string name;
    DType dtype = DType::UNKNOWN;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1}; // GGML order: dims[0] is innermost/contiguous
    uint64_t file_offset = 0;        // Absolute byte offset in source file
    uint64_t nbytes = 0;
    uint32_t shard_index = 0;

    uint64_t nelements() const {
        return dims[0] * dims[1] * dims[2] * dims[3];
    }
};

struct Status {
    bool ok = true;
    int code = 0;
    std::string message;

    static Status Ok() { return {true, 0, {}}; }
    static Status Error(int c, std::string msg) { return {false, c, std::move(msg)}; }
    explicit operator bool() const { return ok; }
};

struct SamplingParams {
    float    temperature = 0.0f;
    int      top_k = 64;
    float    top_p = 0.95f;
    float    min_p = 0.05f;
    float    repeat_penalty = 1.0f;
    float    presence_penalty = 0.0f;
    float    frequency_penalty = 0.0f;
    uint64_t seed = 42;

    bool has_penalties() const {
        return repeat_penalty > 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
    bool is_pure_greedy() const {
        return temperature <= 1e-5f && !has_penalties();
    }
};

struct TelemetrySnapshot {
    uint64_t timestamp_us = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    uint64_t ram_cache_bytes = 0;
    uint64_t nvme_bytes_read = 0;
    uint64_t nvme_read_ops = 0;
    double   nvme_bandwidth_gbps = 0.0;
    double   prefill_tok_per_sec = 0.0;
    double   decode_tok_per_sec = 0.0;
    double   mtp_acceptance_rate = 0.0;
    double   mtp_speedup = 1.0;
    uint32_t kv_pages_vram = 0;
    uint32_t kv_pages_ram = 0;
    uint32_t kv_pages_nvme = 0;
    uint32_t kv_pages_total = 0;
    uint32_t active_sequences = 0;
    uint32_t cuda_graph_hits = 0;
    uint32_t gpu_temp_c = 0;
    uint32_t gpu_util_pct = 0;
    MemoryTierMode tier_mode = MemoryTierMode::AUTO;
    KVCacheDType kv_dtype = KVCacheDType::F16;
    bool model_loaded = false;
    bool mmproj_loaded = false;
    bool mtp_loaded = false;
};

} // namespace sonic
