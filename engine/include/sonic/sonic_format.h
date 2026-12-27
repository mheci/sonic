#pragma once

#include "sonic/gguf.h"
#include "sonic/kernels.h"
#include "sonic/model.h"
#include "sonic/tokenizer.h"
#include "sonic/types.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sonic {

// ============================================================================
// Sonic Native CUDA Matrix Container Format (.sonic / SNCM v1)
// 4 KiB page-aligned, zero-copy mmap container storing GPU-native sm_89
// warp-tiled bitplanes (SUPERTILE_Q4K, SUPERTILE_Q6K, SONIC_Q4_G32, SONIC_Q3_G64),
// precomputed FP8/INT8 scales, full ModelConfig JSON, and embedded Tokenizer.
// ============================================================================

inline constexpr uint32_t SONIC_FORMAT_MAGIC   = 0x4D434E53u; // "SNCM" little-endian
inline constexpr uint32_t SONIC_FORMAT_VERSION = 1u;
inline constexpr uint64_t SONIC_PAGE_ALIGN     = 4096u;
inline constexpr uint32_t SONIC_HEADER_SIZE    = 4096u;

enum SonicHeaderFlags : uint32_t {
    SONIC_FLAG_NONE                 = 0u,
    SONIC_FLAG_HAS_TOKENIZER        = 1u << 0,
    SONIC_FLAG_HAS_FP8_SCALES       = 1u << 1,
    SONIC_FLAG_HAS_INT8_ROW_SCALES  = 1u << 2,
    SONIC_FLAG_HAS_SHA256           = 1u << 3,
    SONIC_FLAG_HAS_TIE_LM_HEAD_Q4   = 1u << 4,
};

enum SonicTensorFlags : uint32_t {
    SONIC_TENSOR_FLAG_NONE                = 0u,
    SONIC_TENSOR_FLAG_SPARSE_OFFLOAD      = 1u << 0, // e.g. Gemma 4 per_layer_token_embd.weight (4 KiB NVMe/RAM streaming)
    SONIC_TENSOR_FLAG_HAS_FP8_SCALE       = 1u << 1,
    SONIC_TENSOR_FLAG_HAS_INT8_ROW_SCALES = 1u << 2,
    SONIC_TENSOR_FLAG_REPACKED            = 1u << 3, // Pre-packed GPU-native layout; ZERO load-time repacking!
    SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD    = 1u << 4, // Companion pre-quantized LM head (e.g. output.q4_g32 in lossless)
};

enum class SonicConvertProfile : uint32_t {
    LOSSLESS = 0, // SuperTileQ4K / SuperTileQ6K + optional SONIC_Q4_G32 LM head (zero quality loss)
    BALANCED = 1, // Attention/Norms/Edge-layers SuperTileQ4K, middle FFN SONIC_Q3_G64 (3.50 bpw), LM head SONIC_Q4_G32
    TURBO    = 2, // All FFN + PLE gates/projs SONIC_Q3_G64 (3.50 bpw), LM head SONIC_Q4_G32 (maximum M=1 tok/s)
};

enum class SonicWeightFormat : uint32_t {
    RAW_F32       = 0,
    RAW_F16       = 1,
    RAW_BF16      = 2,
    RAW_Q4_0      = 3,
    RAW_Q8_0      = 4,
    RAW_Q4_K      = 5,
    RAW_Q5_K      = 6,
    RAW_Q6_K      = 7,
    RAW_Q8_K      = 8,
    RAW_FP8_E4M3  = 9,
    RAW_I32       = 10,

    // GPU-native sm_89 pre-packed formats (ZERO load-time repacking!)
    SUPERTILE_Q4K = 100, // 2368 B per 16x256 SuperTileQ4K (4.625 bpw, 100% bit-exact Q4_K)
    SUPERTILE_Q6K = 101, // 3392 B per 16x256 SuperTileQ6K (6.625 bpw, 100% bit-exact Q6_K)
    SONIC_Q4_G32  = 102, // Contiguous [uint4 qs | __half scales] (4.50 bpw, symmetric group-32 INT4)
    SONIC_Q3_G64  = 103, // Contiguous [uint4 lo2 | uint2 hi1 | __half2 sz] (3.50 bpw, asymmetric group-64 bitplanes)
};

inline const char* sonic_profile_name(SonicConvertProfile p) {
    switch (p) {
        case SonicConvertProfile::LOSSLESS: return "lossless";
        case SonicConvertProfile::BALANCED: return "balanced";
        case SonicConvertProfile::TURBO:    return "turbo";
        default:                            return "unknown";
    }
}

inline bool parse_sonic_profile(std::string_view s, SonicConvertProfile& out) {
    if (s == "lossless") { out = SonicConvertProfile::LOSSLESS; return true; }
    if (s == "balanced") { out = SonicConvertProfile::BALANCED; return true; }
    if (s == "turbo")    { out = SonicConvertProfile::TURBO;    return true; }
    return false;
}

inline const char* sonic_weight_format_name(SonicWeightFormat fmt) {
    switch (fmt) {
        case SonicWeightFormat::RAW_F32:       return "RAW_F32";
        case SonicWeightFormat::RAW_F16:       return "RAW_F16";
        case SonicWeightFormat::RAW_BF16:      return "RAW_BF16";
        case SonicWeightFormat::RAW_Q4_0:      return "RAW_Q4_0";
        case SonicWeightFormat::RAW_Q8_0:      return "RAW_Q8_0";
        case SonicWeightFormat::RAW_Q4_K:      return "RAW_Q4_K";
        case SonicWeightFormat::RAW_Q5_K:      return "RAW_Q5_K";
        case SonicWeightFormat::RAW_Q6_K:      return "RAW_Q6_K";
        case SonicWeightFormat::RAW_Q8_K:      return "RAW_Q8_K";
        case SonicWeightFormat::RAW_FP8_E4M3:  return "RAW_FP8_E4M3";
        case SonicWeightFormat::RAW_I32:       return "RAW_I32";
        case SonicWeightFormat::SUPERTILE_Q4K: return "SUPERTILE_Q4K";
        case SonicWeightFormat::SUPERTILE_Q6K: return "SUPERTILE_Q6K";
        case SonicWeightFormat::SONIC_Q4_G32:  return "SONIC_Q4_G32";
        case SonicWeightFormat::SONIC_Q3_G64:  return "SONIC_Q3_G64";
        default:                               return "UNKNOWN";
    }
}

inline SonicWeightFormat dtype_to_raw_sonic_format(DType dt) {
    switch (dt) {
        case DType::F32:      return SonicWeightFormat::RAW_F32;
        case DType::F16:      return SonicWeightFormat::RAW_F16;
        case DType::BF16:     return SonicWeightFormat::RAW_BF16;
        case DType::Q4_0:     return SonicWeightFormat::RAW_Q4_0;
        case DType::Q8_0:     return SonicWeightFormat::RAW_Q8_0;
        case DType::Q4_K:     return SonicWeightFormat::RAW_Q4_K;
        case DType::Q5_K:     return SonicWeightFormat::RAW_Q5_K;
        case DType::Q6_K:     return SonicWeightFormat::RAW_Q6_K;
        case DType::Q8_K:     return SonicWeightFormat::RAW_Q8_K;
        case DType::FP8_E4M3: return SonicWeightFormat::RAW_FP8_E4M3;
        case DType::I32:      return SonicWeightFormat::RAW_I32;
        default:              return SonicWeightFormat::RAW_F32;
    }
}

// Fixed 4 KiB header at file offset 0 (little-endian POD)
struct SonicFileHeader {
    uint32_t magic;                  // SONIC_FORMAT_MAGIC ("SNCM")
    uint32_t version;                // SONIC_FORMAT_VERSION (1)
    uint32_t header_size;            // 4096
    uint32_t flags;                  // SonicHeaderFlags bitmask
    uint32_t target_sm;              // Target CUDA SM (e.g. 89 for Ada)
    uint32_t profile;                // SonicConvertProfile
    uint32_t arch;                   // ModelArch
    uint32_t tensor_count;           // Number of SonicTensorDesc entries
    uint64_t total_file_bytes;       // Expected exact total file size
    uint64_t config_json_offset;     // 4 KiB-aligned offset to UTF-8 ModelConfig JSON
    uint64_t config_json_size;       // Exact JSON byte length
    uint64_t tokenizer_offset;       // 4 KiB-aligned offset to embedded binary tokenizer blob (0 if absent)
    uint64_t tokenizer_size;         // Exact tokenizer blob byte length
    uint64_t tensor_table_offset;    // 4 KiB-aligned offset to SonicTensorDesc[tensor_count]
    uint64_t tensor_table_size;      // tensor_count * sizeof(SonicTensorDesc)
    uint64_t data_offset;            // 4 KiB-aligned offset where tensor payloads begin
    uint32_t header_crc32;           // IEEE CRC32 of header with header_crc32 & metadata_sha256 zeroed
    uint32_t metadata_crc32;         // IEEE CRC32 over config_json + tokenizer + tensor_table
    uint8_t  metadata_sha256[32];    // SHA-256 over zeroed-checksum header + config_json + tokenizer + tensor_table
    char     model_name[128];        // UTF-8 null-terminated model name
    char     source_format[64];      // e.g. "gguf-v3"
    uint8_t  reserved[3768];         // Zero-padded to exact 4096 bytes
};
static_assert(sizeof(SonicFileHeader) == 4096, "SonicFileHeader must be exactly 4096 bytes");

// Fixed 192-byte tensor descriptor (64-byte aligned stride)
struct SonicTensorDesc {
    char     name[96];               // Null-terminated tensor name (e.g. "blk.12.ffn_gate.weight")
    uint32_t format;                 // SonicWeightFormat
    uint32_t original_dtype;         // Source DType
    uint32_t ndims;                  // 1..4
    uint32_t flags;                  // SonicTensorFlags bitmask
    uint64_t dims[4];                // GGML order: dims[0]=K (innermost), dims[1]=N
    uint64_t data_offset;            // 4 KiB-aligned absolute offset in file
    uint64_t data_nbytes;            // Exact byte size of packed tensor payload
    uint64_t row_scales_offset;      // 4 KiB-aligned absolute offset of float[N] INT8 row scales (0 if absent)
    uint64_t row_scales_nbytes;      // N * sizeof(float), or 0 if absent
    float    fp8_tensor_scale;       // Precomputed max(|W|)/448.0f for sm_89 FP8 TC (0.0f if N/A)
    uint32_t data_crc32;             // IEEE CRC32 of tensor payload bytes
    uint8_t  reserved[8];            // Zero-padded to 192 bytes

    SonicWeightFormat weight_format() const { return static_cast<SonicWeightFormat>(format); }
    DType orig_dtype() const { return static_cast<DType>(original_dtype); }
    bool is_sparse_offload() const { return (flags & SONIC_TENSOR_FLAG_SPARSE_OFFLOAD) != 0; }
    bool is_repacked() const { return (flags & SONIC_TENSOR_FLAG_REPACKED) != 0; }
    bool has_fp8_scale() const { return (flags & SONIC_TENSOR_FLAG_HAS_FP8_SCALE) != 0; }
    bool has_int8_row_scales() const { return (flags & SONIC_TENSOR_FLAG_HAS_INT8_ROW_SCALES) != 0; }
    bool is_optional_lm_head() const { return (flags & SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD) != 0; }
    uint64_t nelements() const { return dims[0] * dims[1] * dims[2] * dims[3]; }
};
static_assert(sizeof(SonicTensorDesc) == 192, "SonicTensorDesc must be exactly 192 bytes");

// Embedded binary tokenizer header inside the tokenizer section (followed by compact GGUF-v3 0-tensor KV blob)
inline constexpr uint32_t SONIC_TOK_MAGIC   = 0x4B544E53u; // "SNTK"
inline constexpr uint32_t SONIC_TOK_VERSION = 1u;

struct SonicTokenizerBlobHeader {
    uint32_t magic;              // SONIC_TOK_MAGIC ("SNTK")
    uint32_t version;            // 1
    uint32_t vocab_size;         // Number of tokens
    uint32_t merge_count;        // Number of BPE merges
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  unk_id;
    int32_t  pad_id;
    uint64_t payload_nbytes;     // Exact size of trailing compact GGUF-v3 tokenizer KV blob
    uint32_t payload_crc32;      // IEEE CRC32 of trailing payload
    uint32_t reserved;
};
static_assert(sizeof(SonicTokenizerBlobHeader) == 48, "SonicTokenizerBlobHeader must be 48 bytes");

// ============================================================================
// Alignment & Packed Bitplane Layout Helpers (Shared by CPU & CUDA)
// ============================================================================
inline constexpr size_t sonic_align_up_size(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

inline constexpr uint64_t sonic_align_up_u64(uint64_t v, uint64_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

// SONIC_Q3_G64 planar layout (3.50 bpw, 64B-aligned contiguous planes):
//   Plane 0 [0       .. off_hi1): uint4   lo2[N * (K/64)]  (16B / group -> 512B coalesced warp load)
//   Plane 1 [off_hi1 .. off_sz ): uint2   hi1[N * (K/64)]  ( 8B / group -> 256B coalesced warp load)
//   Plane 2 [off_sz  .. total  ): __half2 sz [N * (K/64)]  ( 4B / group -> 128B coalesced warp load, {scale, zero})
inline void sonic_q3_g64_layout(int N, int K, size_t& off_hi1, size_t& off_sz, size_t& total_bytes) {
    const size_t n_groups  = static_cast<size_t>(N) * static_cast<size_t>(K >> 6);
    const size_t lo2_bytes = n_groups * 16u;
    const size_t hi1_bytes = n_groups * 8u;
    const size_t sz_bytes  = n_groups * 4u;
    off_hi1     = sonic_align_up_size(lo2_bytes, 64u);
    off_sz      = sonic_align_up_size(off_hi1 + hi1_bytes, 64u);
    total_bytes = sonic_align_up_size(off_sz + sz_bytes, 64u);
}

inline size_t sonic_q3_g64_bytes(int N, int K) {
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    return total;
}

// SONIC_Q4_G32 planar layout (4.50 bpw, 64B-aligned contiguous planes — 100% compatible with kernels_repacked.cu!):
//   Plane 0 [0          .. off_scales): uint4  qs    [N * (K/32)]  (16B / group, unsigned nibble q = q_signed + 8)
//   Plane 1 [off_scales .. total     ): __half scales[N * (K/32)]  ( 2B / group)
inline void sonic_q4_g32_layout(int N, int K, size_t& off_scales, size_t& total_bytes) {
    const size_t n_groups = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    const size_t qs_bytes = n_groups * 16u;
    const size_t sc_bytes = n_groups * 2u;
    off_scales  = sonic_align_up_size(qs_bytes, 64u);
    total_bytes = sonic_align_up_size(off_scales + sc_bytes, 64u);
}

inline size_t sonic_q4_g32_bytes(int N, int K) {
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    return total;
}

// ============================================================================
// Integrity Helpers (Zero-Dependency IEEE CRC32 & FIPS 180-4 SHA-256)
// ============================================================================
uint32_t sonic_crc32_update(uint32_t crc, const void* data, size_t nbytes);
uint32_t sonic_crc32(const void* data, size_t nbytes);

struct SonicSha256 {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buf_len;

    void init();
    void update(const void* data, size_t nbytes);
    void finalize(uint8_t out[32]);
};

std::string sonic_sha256_hex(const uint8_t digest[32]);

// ============================================================================
// ModelConfig JSON Serialization / Parsing
// ============================================================================
std::string serialize_config_to_json(const ModelConfig& cfg);
Status parse_config_from_json(std::string_view json_str, ModelConfig& out_cfg);

// ============================================================================
// Zero-Copy mmap Reader for .sonic (SNCM v1) Files
// ============================================================================
class SonicFormatFile {
public:
    SonicFormatFile() = default;
    ~SonicFormatFile();

    SonicFormatFile(const SonicFormatFile&) = delete;
    SonicFormatFile& operator=(const SonicFormatFile&) = delete;
    SonicFormatFile(SonicFormatFile&& other) noexcept;
    SonicFormatFile& operator=(SonicFormatFile&& other) noexcept;

    // Opens & mmaps a .sonic container; verifies magic, version, 4 KiB alignment,
    // header CRC32, metadata CRC32, and metadata SHA-256 when verify_metadata=true.
    Status open(const std::string& path, bool verify_metadata = true);
    void close();

    // Optional full-file verification checking every tensor's CRC32 payload checksum.
    Status verify_all_tensors() const;

    bool is_open() const { return mapped_ptr_ != nullptr; }
    const std::string& path() const { return path_; }
    uint64_t file_size() const { return file_size_; }
    const uint8_t* mapped_base() const { return mapped_ptr_; }

    const SonicFileHeader& header() const { return header_; }
    SonicConvertProfile profile() const { return static_cast<SonicConvertProfile>(header_.profile); }
    const ModelConfig& model_config() const { return cfg_; }
    std::string_view config_json() const { return config_json_; }

    bool has_tokenizer() const { return tokenizer_ptr_ != nullptr && tokenizer_size_ >= sizeof(SonicTokenizerBlobHeader); }
    const uint8_t* tokenizer_blob(size_t& out_nbytes) const {
        out_nbytes = tokenizer_size_;
        return tokenizer_ptr_;
    }

    // Loads embedded binary tokenizer blob directly into `out_tokenizer` (100% bit-exact GGUF parity).
    Status load_tokenizer(Tokenizer& out_tokenizer) const;

    const std::vector<SonicTensorDesc>& tensors() const { return tensors_; }
    const SonicTensorDesc* find_tensor(const std::string& name) const;

    const uint8_t* tensor_data(const SonicTensorDesc& desc) const;
    const uint8_t* tensor_data(const std::string& name) const;
    const float*   tensor_int8_row_scales(const SonicTensorDesc& desc) const;

    // Convenience converter for registering a .sonic tensor into TieredMemoryManager.
    static TensorMeta to_tensor_meta(const SonicTensorDesc& desc);

private:
    std::string path_;
    uint64_t file_size_ = 0;
    const uint8_t* mapped_ptr_ = nullptr;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif

    SonicFileHeader header_{};
    ModelConfig cfg_{};
    std::string_view config_json_;
    const uint8_t* tokenizer_ptr_ = nullptr;
    size_t tokenizer_size_ = 0;

    std::vector<SonicTensorDesc> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

// Convenience helper matching parse_config_from_gguf(...)
inline ModelConfig parse_config_from_sonic(const SonicFormatFile& sf) {
    return sf.model_config();
}

// ============================================================================
// GGUF -> .sonic (SNCM v1) Converter Options, Stats & Entrypoint
// ============================================================================
struct SonicConvertOptions {
    SonicConvertProfile profile = SonicConvertProfile::BALANCED;
    uint32_t target_sm = 89;
    bool use_gpu = true;           // Automatically falls back to CPU if no CUDA device is available
    bool compute_row_scales = true;
    bool compute_tensor_crc32 = true;
    bool verbose = true;
    // Optional progress callback: (tensor_index, total_tensors, tensor_name, chosen_format)
    std::function<void(size_t, size_t, const std::string&, SonicWeightFormat)> progress_cb;
};

struct SonicConvertStats {
    uint64_t input_file_bytes = 0;
    uint64_t output_file_bytes = 0;
    uint64_t active_compute_input_bytes = 0;
    uint64_t active_compute_output_bytes = 0;
    uint64_t sparse_offload_bytes = 0;
    size_t   total_tensors = 0;
    size_t   count_supertile_q4k = 0;
    size_t   count_supertile_q6k = 0;
    size_t   count_sonic_q4_g32 = 0;
    size_t   count_sonic_q3_g64 = 0;
    size_t   count_raw = 0;
    double   elapsed_seconds = 0.0;
    bool     used_gpu = false;
};

Status convert_gguf_to_sonic(const std::string& gguf_path,
                             const std::string& sonic_path,
                             const SonicConvertOptions& opts,
                             SonicConvertStats* out_stats = nullptr);

// ============================================================================
// Hand-Written Inline PTX sm_89 Kernels for SONIC_Q3_G64 & SONIC_Q4_G32
// Implemented in engine/src/kernels_sonic_q3.cu
// ============================================================================
namespace kernels {

// Single-token M=1 GEMV + M=2..16 single-weight-read batch verify for SONIC_Q3_G64 x BlockQ8_1.
// Y[M, N] = X[M, K] @ W^T. Requires K % 64 == 0.
void matmul_sonic_q3_g64_q8_1_m1(const void* W_q3,
                                 const BlockQ8_1* X_q8,
                                 float* Y,
                                 int M,
                                 int N,
                                 int K,
                                 cudaStream_t stream);

// Fused FFN Gate + Up + GeGLU -> optional Y_f32 and/or direct BlockQ8_1 Y_q8 (ZERO global intermediates!).
// Requires K % 64 == 0; if Y_q8 != nullptr, N must be a multiple of 32.
void matmul_sonic_q3_g64_gate_up_geglu_m1(const void* W_gate_q3,
                                          const void* W_up_q3,
                                          const BlockQ8_1* X_q8,
                                          float* Y_f32,
                                          BlockQ8_1* Y_q8,
                                          int M,
                                          int N,
                                          int K,
                                          cudaStream_t stream);

// Fused FFN Gate + Up + SwiGLU (for Llama/Qwen/Mistral/DeepSeek) -> optional Y_f32 and/or direct BlockQ8_1 Y_q8.
void matmul_sonic_q3_g64_gate_up_swiglu_m1(const void* W_gate_q3,
                                           const void* W_up_q3,
                                           const BlockQ8_1* X_q8,
                                           float* Y_f32,
                                           BlockQ8_1* Y_q8,
                                           int M,
                                           int N,
                                           int K,
                                           cudaStream_t stream);

// Coalesced GPU dequantization of SONIC_Q3_G64 -> F16 (for Tensor Core prefill M >= 32)
void dequant_sonic_q3_g64_to_f16(const void* W_q3,
                                 void* dst_f16,
                                 int N,
                                 int K,
                                 cudaStream_t stream);

// Exact GPU dequantization of SONIC_Q3_G64 -> F32 (for tests & verification)
void dequant_sonic_q3_g64_to_f32(const void* W_q3,
                                 float* dst_f32,
                                 int N,
                                 int K,
                                 cudaStream_t stream);

// Coalesced GPU dequantization of SONIC_Q3_G64 -> row-wise INT8 (for 121 TOPS sm_89 INT8 TC prefill!)
void dequant_sonic_q3_g64_to_int8_rowwise(const void* W_q3,
                                          void* dst_i8,
                                          const float* d_row_scales,
                                          int N,
                                          int K,
                                          cudaStream_t stream);

// Computes per-row INT8 scales (max|w|/127) and/or per-tensor FP8 scale (max|w|/448) from SONIC_Q3_G64.
void compute_sonic_q3_g64_scales(const void* W_q3,
                                 float* dst_row_scales,
                                 float* dst_fp8_scale,
                                 int N,
                                 int K,
                                 cudaStream_t stream);

// GPU MSE-optimal asymmetric 3-bit group-64 packer: F32[N, K] -> SONIC_Q3_G64 (K % 64 == 0)
void quantize_f32_to_sonic_q3_g64(const float* src_f32,
                                  void* dst_q3,
                                  int N,
                                  int K,
                                  cudaStream_t stream);

// CPU offline pack / dequant reference helpers (100% bit-compatible with GPU kernels)
void quantize_f32_to_sonic_q3_g64_cpu(const float* src_f32,
                                      void* dst_q3,
                                      int N,
                                      int K);

void dequant_sonic_q3_g64_to_f32_cpu(const void* src_q3,
                                     float* dst_f32,
                                     int N,
                                     int K);

// SONIC_Q4_G32 contiguous buffer helpers (100% binary-compatible with kernels_repacked.cu Q4_G32!)
void quantize_f32_to_sonic_q4_g32(const float* src_f32,
                                  void* dst_q4,
                                  int N,
                                  int K,
                                  cudaStream_t stream);

void quantize_f32_to_sonic_q4_g32_cpu(const float* src_f32,
                                      void* dst_q4,
                                      int N,
                                      int K);

void dequant_sonic_q4_g32_to_f16(const void* W_q4,
                                 void* dst_f16,
                                 int N,
                                 int K,
                                 cudaStream_t stream);

// Token embedding row gather directly from a SONIC_Q4_G32 tied embedding/LM-head table!
void get_rows_sonic_q4_g32(const void* W_q4,
                           const int32_t* d_ids,
                           float* out,
                           int n_rows,
                           int N,
                           int K,
                           float scale,
                           cudaStream_t stream);

// Inline PTX sm_89 SONIC_Q4_G32 x BlockQ8_1 matmul (M = 1..16, optional softcap)
void matmul_sonic_q4_g32_q8_1(const void* W_q4,
                              const BlockQ8_1* X_q8,
                              float* Y,
                              int M,
                              int N,
                              int K,
                              float softcap,
                              cudaStream_t stream);

} // namespace kernels
} // namespace sonic
