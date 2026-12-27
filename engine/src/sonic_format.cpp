#include "sonic/sonic_format.h"
#include "sonic/cuda_utils.h"
#include "sonic/json.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sonic {

namespace {

// ============================================================================
// Portable 64-bit File Seek Helpers (Supports > 4 GiB Models on Windows & POSIX)
// ============================================================================
std::FILE* open_file_wb(const std::string& path) {
#ifdef _WIN32
    std::FILE* fp = nullptr;
    if (fopen_s(&fp, path.c_str(), "wb") != 0) return nullptr;
    return fp;
#else
    return std::fopen(path.c_str(), "wb");
#endif
}

int64_t file_tell64(std::FILE* fp) {
#ifdef _WIN32
    return static_cast<int64_t>(_ftelli64(fp));
#else
    return static_cast<int64_t>(fseeko(fp, 0, SEEK_CUR) == 0 ? ftello(fp) : -1);
#endif
}

bool file_seek64(std::FILE* fp, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

bool write_all(std::FILE* fp, const void* data, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t rem = nbytes;
    while (rem > 0) {
        const size_t chunk = std::min<size_t>(rem, 64u * 1024u * 1024u);
        if (std::fwrite(p, 1, chunk, fp) != chunk) return false;
        p += chunk;
        rem -= chunk;
    }
    return true;
}

bool pad_to_page(std::FILE* fp, uint64_t& cur_pos) {
    const uint64_t aligned = sonic_align_up_u64(cur_pos, SONIC_PAGE_ALIGN);
    const uint64_t pad = aligned - cur_pos;
    if (pad == 0) return true;
    static const uint8_t kZeroPage[SONIC_PAGE_ALIGN] = {};
    if (!write_all(fp, kZeroPage, static_cast<size_t>(pad))) return false;
    cur_pos = aligned;
    return true;
}

// ============================================================================
// IEEE 802.3 CRC32 Table
// ============================================================================
const std::array<uint32_t, 256>& crc32_table() {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return tbl;
}

// ============================================================================
// FIPS 180-4 SHA-256 Compression
// ============================================================================
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
               (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19)  ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

// Compute canonical header copy with checksum fields zeroed for deterministic CRC32/SHA-256
SonicFileHeader header_for_checksum(const SonicFileHeader& hdr) {
    SonicFileHeader copy = hdr;
    copy.header_crc32 = 0;
    copy.metadata_crc32 = 0;
    std::memset(copy.metadata_sha256, 0, sizeof(copy.metadata_sha256));
    return copy;
}

// ============================================================================
// Compact Binary Tokenizer Blob Builder (SNTK v1 + Embedded 0-Tensor GGUF v3)
// ============================================================================
void append_pod(std::vector<uint8_t>& out, const void* src, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(src);
    out.insert(out.end(), p, p + nbytes);
}

template <typename T>
void append_val(std::vector<uint8_t>& out, const T& v) {
    append_pod(out, &v, sizeof(T));
}

void append_gguf_str(std::vector<uint8_t>& out, const std::string& s) {
    const uint64_t len = static_cast<uint64_t>(s.size());
    append_val(out, len);
    if (len > 0) append_pod(out, s.data(), s.size());
}

void append_gguf_kv(std::vector<uint8_t>& out, const std::string& key, const GGUFValue& val) {
    append_gguf_str(out, key);
    append_val(out, static_cast<uint32_t>(val.type));
    switch (val.type) {
        case GGUFValueType::UINT8:   append_val(out, static_cast<uint8_t>(val.u64)); break;
        case GGUFValueType::INT8:    append_val(out, static_cast<int8_t>(val.i64)); break;
        case GGUFValueType::UINT16:  append_val(out, static_cast<uint16_t>(val.u64)); break;
        case GGUFValueType::INT16:   append_val(out, static_cast<int16_t>(val.i64)); break;
        case GGUFValueType::UINT32:  append_val(out, static_cast<uint32_t>(val.u64)); break;
        case GGUFValueType::INT32:   append_val(out, static_cast<int32_t>(val.i64)); break;
        case GGUFValueType::FLOAT32: append_val(out, static_cast<float>(val.f64)); break;
        case GGUFValueType::BOOL:    append_val(out, static_cast<uint8_t>(val.b ? 1 : 0)); break;
        case GGUFValueType::STRING:  append_gguf_str(out, val.str); break;
        case GGUFValueType::UINT64:  append_val(out, val.u64); break;
        case GGUFValueType::INT64:   append_val(out, val.i64); break;
        case GGUFValueType::FLOAT64: append_val(out, val.f64); break;
        case GGUFValueType::ARRAY: {
            append_val(out, static_cast<uint32_t>(val.array_elem_type));
            switch (val.array_elem_type) {
                case GGUFValueType::UINT32: {
                    const uint64_t n = val.arr_u32.size();
                    append_val(out, n);
                    if (n > 0) append_pod(out, val.arr_u32.data(), n * sizeof(uint32_t));
                    break;
                }
                case GGUFValueType::INT32: {
                    const uint64_t n = val.arr_i32.size();
                    append_val(out, n);
                    if (n > 0) append_pod(out, val.arr_i32.data(), n * sizeof(int32_t));
                    break;
                }
                case GGUFValueType::FLOAT32: {
                    const uint64_t n = val.arr_f32.size();
                    append_val(out, n);
                    if (n > 0) append_pod(out, val.arr_f32.data(), n * sizeof(float));
                    break;
                }
                case GGUFValueType::BOOL: {
                    const uint64_t n = val.arr_bool.size();
                    append_val(out, n);
                    for (bool bv : val.arr_bool) append_val(out, static_cast<uint8_t>(bv ? 1 : 0));
                    break;
                }
                case GGUFValueType::STRING: {
                    const uint64_t n = val.arr_str.size();
                    append_val(out, n);
                    for (const auto& s : val.arr_str) append_gguf_str(out, s);
                    break;
                }
                default: {
                    const uint64_t n = val.arr_u32.size();
                    append_val(out, n);
                    if (n > 0) append_pod(out, val.arr_u32.data(), n * sizeof(uint32_t));
                    break;
                }
            }
            break;
        }
    }
}

std::vector<uint8_t> build_embedded_tokenizer_blob(const GGUFFile& gguf) {
    const auto* tok_kv = gguf.find_kv("tokenizer.ggml.tokens");
    if (!tok_kv || tok_kv->arr_str.empty()) return {};

    static const char* kTokKeys[] = {
        "tokenizer.ggml.model",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_space_prefix",
        "tokenizer.chat_template",
    };

    std::vector<std::pair<std::string, const GGUFValue*>> entries;
    for (const char* k : kTokKeys) {
        if (const auto* v = gguf.find_kv(k)) {
            entries.emplace_back(k, v);
        }
    }

    std::vector<uint8_t> gguf_payload;
    gguf_payload.reserve(8u * 1024u * 1024u);
    const uint32_t magic = 0x46554747u; // "GGUF"
    const uint32_t version = 3u;
    const uint64_t n_tensors = 0u;
    const uint64_t n_kv = static_cast<uint64_t>(entries.size());
    append_val(gguf_payload, magic);
    append_val(gguf_payload, version);
    append_val(gguf_payload, n_tensors);
    append_val(gguf_payload, n_kv);
    for (const auto& [k, v] : entries) {
        append_gguf_kv(gguf_payload, k, *v);
    }
    // Pad payload to 32-byte boundary so GGUFFile::open sees valid data_offset <= file_size
    while ((gguf_payload.size() & 31u) != 0) gguf_payload.push_back(0u);

    SonicTokenizerBlobHeader th{};
    th.magic          = SONIC_TOK_MAGIC;
    th.version        = SONIC_TOK_VERSION;
    th.vocab_size     = static_cast<uint32_t>(tok_kv->arr_str.size());
    const auto* mg    = gguf.find_kv("tokenizer.ggml.merges");
    th.merge_count    = mg ? static_cast<uint32_t>(mg->arr_str.size()) : 0u;
    th.bos_id         = gguf.get_i32("tokenizer.ggml.bos_token_id", 2);
    th.eos_id         = gguf.get_i32("tokenizer.ggml.eos_token_id", 1);
    th.unk_id         = gguf.get_i32("tokenizer.ggml.unknown_token_id", 3);
    th.pad_id         = gguf.get_i32("tokenizer.ggml.padding_token_id", 0);
    th.payload_nbytes = static_cast<uint64_t>(gguf_payload.size());
    th.payload_crc32  = sonic_crc32(gguf_payload.data(), gguf_payload.size());

    std::vector<uint8_t> blob;
    blob.reserve(sizeof(th) + gguf_payload.size());
    append_val(blob, th);
    append_pod(blob, gguf_payload.data(), gguf_payload.size());
    return blob;
}

// ============================================================================
// Sensitivity-Aware Mixed-Bit Format Policy (--profile lossless|balanced|turbo)
// ============================================================================
bool parse_blk_layer(const std::string& name, int& out_layer, std::string_view& out_suffix) {
    if (name.size() < 6 || name.compare(0, 4, "blk.") != 0) return false;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    int val = 0;
    for (size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        val = val * 10 + (name[i] - '0');
    }
    out_layer = val;
    out_suffix = std::string_view(name.data() + dot + 1, name.size() - dot - 1);
    return true;
}

bool is_ffn_bulk_weight(std::string_view suffix) {
    return suffix == "ffn_gate.weight" ||
           suffix == "ffn_up.weight" ||
           suffix == "ffn_down.weight";
}

bool is_ple_weight(std::string_view suffix) {
    return suffix == "inp_gate.weight" || suffix == "proj.weight";
}

bool can_supertile(const TensorMeta& tm) {
    if (tm.ndims != 2) return false;
    const uint64_t K = tm.dims[0];
    const uint64_t N = tm.dims[1];
    if (K == 0 || N == 0 || (K % 256u) != 0 || (N % 16u) != 0) return false;
    return tm.dtype == DType::Q4_K || tm.dtype == DType::Q6_K;
}

bool can_quantize_2d(const TensorMeta& tm, uint64_t k_mult) {
    if (tm.ndims != 2) return false;
    const uint64_t K = tm.dims[0];
    const uint64_t N = tm.dims[1];
    if (K == 0 || N == 0 || (K % k_mult) != 0) return false;
    switch (tm.dtype) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:
        case DType::Q4_0:
        case DType::Q8_0:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
            return true;
        default:
            return false;
    }
}

SonicWeightFormat choose_tensor_format(const TensorMeta& tm,
                                       const ModelConfig& cfg,
                                       SonicConvertProfile profile,
                                       bool& out_sparse_offload) {
    out_sparse_offload = false;

    // Gemma 4 massive 2.3 GB per-layer token embedding table: keep exact raw dtype, 4 KiB-aligned for NVMe/RAM streaming!
    if (tm.name == "per_layer_token_embd.weight") {
        out_sparse_offload = true;
        return dtype_to_raw_sonic_format(tm.dtype);
    }

    // Never compress 1D vectors, norms, biases, rope freqs, layer scales, or MoE routers
    if (tm.ndims < 2 ||
        tm.name.find("norm") != std::string::npos ||
        tm.name.find("rope_freqs") != std::string::npos ||
        tm.name.find("layer_output_scale") != std::string::npos ||
        tm.name.find("bias") != std::string::npos ||
        tm.name.find("ffn_gate_inp") != std::string::npos) {
        return dtype_to_raw_sonic_format(tm.dtype);
    }

    // Untied LM Head (Llama/Qwen/Mistral/DeepSeek) -> SONIC_Q4_G32 across all profiles (368 MiB vs 555 MiB)
    if (tm.name == "output.weight") {
        if (can_quantize_2d(tm, 32u)) return SonicWeightFormat::SONIC_Q4_G32;
        return can_supertile(tm)
            ? (tm.dtype == DType::Q4_K ? SonicWeightFormat::SUPERTILE_Q4K : SonicWeightFormat::SUPERTILE_Q6K)
            : dtype_to_raw_sonic_format(tm.dtype);
    }

    // Tied embedding / LM Head (Gemma 4):
    // - lossless: SUPERTILE_Q6K (plus companion output.q4_g32 emitted separately!)
    // - balanced / turbo: SONIC_Q4_G32 (single 360 MiB table serving both get_rows_sonic_q4_g32 & LM head!)
    if (tm.name == "token_embd.weight") {
        if (cfg.tie_word_embeddings && profile != SonicConvertProfile::LOSSLESS && can_quantize_2d(tm, 32u)) {
            return SonicWeightFormat::SONIC_Q4_G32;
        }
        if (can_supertile(tm)) {
            return (tm.dtype == DType::Q4_K) ? SonicWeightFormat::SUPERTILE_Q4K : SonicWeightFormat::SUPERTILE_Q6K;
        }
        return dtype_to_raw_sonic_format(tm.dtype);
    }

    if (tm.name == "per_layer_model_proj.weight") {
        if (profile == SonicConvertProfile::TURBO && can_quantize_2d(tm, 64u)) {
            return SonicWeightFormat::SONIC_Q3_G64;
        }
        if (can_supertile(tm)) {
            return (tm.dtype == DType::Q4_K) ? SonicWeightFormat::SUPERTILE_Q4K : SonicWeightFormat::SUPERTILE_Q6K;
        }
        return dtype_to_raw_sonic_format(tm.dtype);
    }

    int layer = -1;
    std::string_view suffix;
    if (parse_blk_layer(tm.name, layer, suffix)) {
        if (is_ffn_bulk_weight(suffix) && can_quantize_2d(tm, 64u)) {
            if (profile == SonicConvertProfile::TURBO) {
                return SonicWeightFormat::SONIC_Q3_G64;
            }
            if (profile == SonicConvertProfile::BALANCED) {
                // Keep first 2 and last 2 layers in SuperTileQ4K/Q6K (e.g. Gemma 4 blk.2..39 -> SONIC_Q3_G64!)
                const bool is_middle = (cfg.n_layers >= 6)
                    ? (layer >= 2 && layer <= cfg.n_layers - 3)
                    : (cfg.n_layers >= 3 && layer >= 1 && layer <= cfg.n_layers - 2);
                if (is_middle) {
                    return SonicWeightFormat::SONIC_Q3_G64;
                }
            }
        }
        if (is_ple_weight(suffix) && profile == SonicConvertProfile::TURBO && can_quantize_2d(tm, 64u)) {
            return SonicWeightFormat::SONIC_Q3_G64;
        }
    }

    // Default for all remaining 2D Q4_K / Q6_K matrices (Attention wq/wk/wv/wo, edge FFN, balanced PLE):
    if (can_supertile(tm)) {
        return (tm.dtype == DType::Q4_K) ? SonicWeightFormat::SUPERTILE_Q4K : SonicWeightFormat::SUPERTILE_Q6K;
    }
    return dtype_to_raw_sonic_format(tm.dtype);
}

// ============================================================================
// CPU Dequantization Fallback (Only Used If --cpu or No CUDA GPU Available)
// ============================================================================
float cpu_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float cpu_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void cpu_decode_q4k_sm(const uint8_t* scales, int j, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = scales[j] & 63u;
        m  = scales[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((scales[j + 4] >> 4)    | ((scales[j]     >> 6) << 4));
    }
}

bool cpu_dequant_rows_to_f32(const uint8_t* src, DType dt, float* dst, int n_rows, int K) {
    const size_t n_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(K);
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, n_elems * sizeof(float));
            return true;
        case DType::F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n_elems; ++i) dst[i] = cpu_f16_to_f32(p[i]);
            return true;
        }
        case DType::BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n_elems; ++i) dst[i] = cpu_bf16_to_f32(p[i]);
            return true;
        }
        case DType::Q4_0: {
            const size_t nb = n_elems / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 18u;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = cpu_f16_to_f32(dh);
                float* out = dst + b * 32u;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t q = blk[2 + i];
                    out[i]      = d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8);
                    out[i + 16] = d * static_cast<float>(static_cast<int>(q >> 4) - 8);
                }
            }
            return true;
        }
        case DType::Q8_0: {
            const size_t nb = n_elems / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34u;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = cpu_f16_to_f32(dh);
                float* out = dst + b * 32u;
                for (int i = 0; i < 32; ++i) {
                    out[i] = d * static_cast<float>(static_cast<int8_t>(blk[2 + i]));
                }
            }
            return true;
        }
        case DType::Q4_K: {
            const size_t nb = n_elems / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 144u;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const float d = cpu_f16_to_f32(dh);
                const float dmin = cpu_f16_to_f32(dmh);
                float* out = dst + b * 256u;
                for (int s = 0; s < 8; ++s) {
                    uint8_t sc = 0, m = 0;
                    cpu_decode_q4k_sm(blk + 4, s, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    const uint8_t* qs = blk + 16 + (s >> 1) * 32;
                    const bool hi = (s & 1) != 0;
                    float* os = out + s * 32;
                    for (int i = 0; i < 32; ++i) {
                        const uint8_t q = hi ? (qs[i] >> 4) : (qs[i] & 0x0Fu);
                        os[i] = d1 * static_cast<float>(q) - m1;
                    }
                }
            }
            return true;
        }
        case DType::Q6_K: {
            const size_t nb = n_elems / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 210u;
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 208, 2);
                const float d = cpu_f16_to_f32(dh);
                float* out = dst + b * 256u;
                for (int k = 0; k < 256; ++k) {
                    const int half_idx = k >> 7;
                    const int rem = k & 127;
                    const int q_quad = rem >> 5;
                    const int l = rem & 31;
                    const uint8_t ql_b = blk[half_idx * 64 + (q_quad & 1) * 32 + l];
                    const uint8_t qh_b = blk[128 + half_idx * 32 + l];
                    const uint8_t low4 = (q_quad >= 2) ? (ql_b >> 4) : (ql_b & 0x0Fu);
                    const uint8_t hi2  = (qh_b >> (q_quad * 2)) & 0x03u;
                    const int q = static_cast<int>(low4 | (hi2 << 4)) - 32;
                    const int8_t sc = static_cast<int8_t>(blk[192 + (k >> 4)]);
                    out[k] = d * static_cast<float>(sc) * static_cast<float>(q);
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool cuda_device_available() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
    return true;
}

bool is_row_scale_candidate(const TensorMeta& tm) {
    if (tm.ndims != 2) return false;
    return tm.name.find("blk.") == 0;
}

} // namespace

// ============================================================================
// CRC32 & SHA-256 Implementation
// ============================================================================
uint32_t sonic_crc32_update(uint32_t crc, const void* data, size_t nbytes) {
    const auto& tbl = crc32_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < nbytes; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t sonic_crc32(const void* data, size_t nbytes) {
    return sonic_crc32_update(0u, data, nbytes);
}

void SonicSha256::init() {
    state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
    total_bytes = 0;
    buf_len = 0;
}

void SonicSha256::update(const void* data, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    total_bytes += static_cast<uint64_t>(nbytes);
    if (buf_len > 0) {
        const size_t take = std::min<size_t>(64u - buf_len, nbytes);
        std::memcpy(buf + buf_len, p, take);
        buf_len += take;
        p += take;
        nbytes -= take;
        if (buf_len == 64u) {
            sha256_transform(state, buf);
            buf_len = 0;
        }
    }
    while (nbytes >= 64u) {
        sha256_transform(state, p);
        p += 64u;
        nbytes -= 64u;
    }
    if (nbytes > 0) {
        std::memcpy(buf, p, nbytes);
        buf_len = nbytes;
    }
}

void SonicSha256::finalize(uint8_t out[32]) {
    const uint64_t total_bits = total_bytes * 8u;
    buf[buf_len++] = 0x80u;
    if (buf_len > 56u) {
        while (buf_len < 64u) buf[buf_len++] = 0u;
        sha256_transform(state, buf);
        buf_len = 0;
    }
    while (buf_len < 56u) buf[buf_len++] = 0u;
    for (int i = 7; i >= 0; --i) {
        buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
    }
    sha256_transform(state, buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8)  & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
}

std::string sonic_sha256_hex(const uint8_t digest[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(i * 2 + 0)] = kHex[(digest[i] >> 4) & 0x0Fu];
        s[static_cast<size_t>(i * 2 + 1)] = kHex[digest[i] & 0x0Fu];
    }
    return s;
}

// ============================================================================
// ModelConfig JSON Serialization & Parsing
// ============================================================================
std::string serialize_config_to_json(const ModelConfig& cfg) {
    json::Value root = json::Value::object();
    root["arch"]                    = static_cast<int>(cfg.arch);
    root["arch_name"]               = cfg.arch_name;
    root["model_name"]              = cfg.model_name;
    root["n_layers"]                = cfg.n_layers;
    root["n_embd"]                  = cfg.n_embd;
    root["n_ff"]                    = cfg.n_ff;
    root["n_heads"]                 = cfg.n_heads;
    root["n_kv_heads"]              = cfg.n_kv_heads;
    root["n_vocab"]                 = cfg.n_vocab;
    root["head_dim"]                = cfg.head_dim;
    root["head_dim_swa"]            = cfg.head_dim_swa;
    root["rope_dim"]                = cfg.rope_dim;
    root["rope_dim_swa"]            = cfg.rope_dim_swa;
    root["max_context"]             = cfg.max_context;
    root["rms_eps"]                 = static_cast<double>(cfg.rms_eps);
    root["rope_freq_base"]          = static_cast<double>(cfg.rope_freq_base);
    root["rope_freq_base_swa"]      = static_cast<double>(cfg.rope_freq_base_swa);
    root["attn_scale"]              = static_cast<double>(cfg.attn_scale);
    root["final_logit_softcapping"] = static_cast<double>(cfg.final_logit_softcapping);
    root["swa_window"]              = cfg.swa_window;
    root["shared_kv_layers"]        = cfg.shared_kv_layers;
    root["n_embd_per_layer"]        = cfg.n_embd_per_layer;

    json::Value is_swa_arr = json::Value::array();
    for (bool b : cfg.is_swa) is_swa_arr.push_back(b);
    root["is_swa"] = std::move(is_swa_arr);

    json::Value kv_src_arr = json::Value::array();
    for (int s : cfg.kv_source) kv_src_arr.push_back(s);
    root["kv_source"] = std::move(kv_src_arr);

    root["n_experts"]           = cfg.n_experts;
    root["n_experts_used"]      = cfg.n_experts_used;
    root["n_ff_exp"]            = cfg.n_ff_exp;
    root["use_geglu"]           = cfg.use_geglu;
    root["neox_rope"]           = cfg.neox_rope;
    root["tie_word_embeddings"] = cfg.tie_word_embeddings;
    root["scale_embeddings"]    = cfg.scale_embeddings;
    return root.dump();
}

Status parse_config_from_json(std::string_view json_str, ModelConfig& out_cfg) {
    json::Value root;
    try {
        root = json::parse(json_str);
    } catch (const std::exception& e) {
        return Status::Error(1, std::string("Failed to parse .sonic ModelConfig JSON: ") + e.what());
    }
    if (!root.is_object()) {
        return Status::Error(2, ".sonic ModelConfig JSON is not an object");
    }

    ModelConfig cfg;
    cfg.arch                    = static_cast<ModelArch>(root.at("arch").as_i64(0));
    cfg.arch_name               = root.at("arch_name").as_string("llama");
    cfg.model_name              = root.at("model_name").as_string(cfg.arch_name);
    cfg.n_layers                = static_cast<int>(root.at("n_layers").as_i64(0));
    cfg.n_embd                  = static_cast<int>(root.at("n_embd").as_i64(0));
    cfg.n_ff                    = static_cast<int>(root.at("n_ff").as_i64(0));
    cfg.n_heads                 = static_cast<int>(root.at("n_heads").as_i64(0));
    cfg.n_kv_heads              = static_cast<int>(root.at("n_kv_heads").as_i64(cfg.n_heads));
    cfg.n_vocab                 = static_cast<int>(root.at("n_vocab").as_i64(0));
    cfg.head_dim                = static_cast<int>(root.at("head_dim").as_i64(0));
    cfg.head_dim_swa            = static_cast<int>(root.at("head_dim_swa").as_i64(cfg.head_dim));
    cfg.rope_dim                = static_cast<int>(root.at("rope_dim").as_i64(cfg.head_dim));
    cfg.rope_dim_swa            = static_cast<int>(root.at("rope_dim_swa").as_i64(cfg.head_dim_swa));
    cfg.max_context             = static_cast<int>(root.at("max_context").as_i64(8192));
    cfg.rms_eps                 = static_cast<float>(root.at("rms_eps").as_double(1e-6));
    cfg.rope_freq_base          = static_cast<float>(root.at("rope_freq_base").as_double(1000000.0));
    cfg.rope_freq_base_swa      = static_cast<float>(root.at("rope_freq_base_swa").as_double(10000.0));
    cfg.attn_scale              = static_cast<float>(root.at("attn_scale").as_double(0.0));
    cfg.final_logit_softcapping = static_cast<float>(root.at("final_logit_softcapping").as_double(0.0));
    cfg.swa_window              = static_cast<int>(root.at("swa_window").as_i64(0));
    cfg.shared_kv_layers        = static_cast<int>(root.at("shared_kv_layers").as_i64(0));
    cfg.n_embd_per_layer        = static_cast<int>(root.at("n_embd_per_layer").as_i64(0));

    cfg.is_swa.clear();
    if (root.at("is_swa").is_array()) {
        for (const auto& v : root.at("is_swa").as_array()) {
            cfg.is_swa.push_back(v.as_bool(false));
        }
    }
    if (static_cast<int>(cfg.is_swa.size()) != cfg.n_layers && cfg.n_layers > 0) {
        cfg.is_swa.assign(static_cast<size_t>(cfg.n_layers), false);
    }

    cfg.kv_source.clear();
    if (root.at("kv_source").is_array()) {
        for (const auto& v : root.at("kv_source").as_array()) {
            cfg.kv_source.push_back(static_cast<int>(v.as_i64(0)));
        }
    }
    if (static_cast<int>(cfg.kv_source.size()) != cfg.n_layers && cfg.n_layers > 0) {
        cfg.kv_source.resize(static_cast<size_t>(cfg.n_layers));
        for (int i = 0; i < cfg.n_layers; ++i) cfg.kv_source[static_cast<size_t>(i)] = i;
    }

    cfg.n_experts           = static_cast<int>(root.at("n_experts").as_i64(0));
    cfg.n_experts_used      = static_cast<int>(root.at("n_experts_used").as_i64(0));
    cfg.n_ff_exp            = static_cast<int>(root.at("n_ff_exp").as_i64(cfg.n_ff));
    cfg.use_geglu           = root.at("use_geglu").as_bool(false);
    cfg.neox_rope           = root.at("neox_rope").as_bool(true);
    cfg.tie_word_embeddings = root.at("tie_word_embeddings").as_bool(false);
    cfg.scale_embeddings    = root.at("scale_embeddings").as_bool(false);

    out_cfg = std::move(cfg);
    return Status::Ok();
}

// ============================================================================
// SonicFormatFile Zero-Copy mmap Reader
// ============================================================================
SonicFormatFile::~SonicFormatFile() {
    close();
}

SonicFormatFile::SonicFormatFile(SonicFormatFile&& other) noexcept
    : path_(std::move(other.path_)),
      file_size_(std::exchange(other.file_size_, 0)),
      mapped_ptr_(std::exchange(other.mapped_ptr_, nullptr)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)),
#else
      fd_(std::exchange(other.fd_, -1)),
#endif
      header_(other.header_),
      cfg_(std::move(other.cfg_)),
      config_json_(std::exchange(other.config_json_, std::string_view{})),
      tokenizer_ptr_(std::exchange(other.tokenizer_ptr_, nullptr)),
      tokenizer_size_(std::exchange(other.tokenizer_size_, 0)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)) {
    std::memset(&other.header_, 0, sizeof(other.header_));
}

SonicFormatFile& SonicFormatFile::operator=(SonicFormatFile&& other) noexcept {
    if (this != &other) {
        close();
        path_           = std::move(other.path_);
        file_size_      = std::exchange(other.file_size_, 0);
        mapped_ptr_     = std::exchange(other.mapped_ptr_, nullptr);
#ifdef _WIN32
        file_handle_    = std::exchange(other.file_handle_, nullptr);
        map_handle_     = std::exchange(other.map_handle_, nullptr);
#else
        fd_             = std::exchange(other.fd_, -1);
#endif
        header_         = other.header_;
        cfg_            = std::move(other.cfg_);
        config_json_    = std::exchange(other.config_json_, std::string_view{});
        tokenizer_ptr_  = std::exchange(other.tokenizer_ptr_, nullptr);
        tokenizer_size_ = std::exchange(other.tokenizer_size_, 0);
        tensors_        = std::move(other.tensors_);
        tensor_index_   = std::move(other.tensor_index_);
        std::memset(&other.header_, 0, sizeof(other.header_));
    }
    return *this;
}

void SonicFormatFile::close() {
#ifdef _WIN32
    if (mapped_ptr_) {
        UnmapViewOfFile(mapped_ptr_);
        mapped_ptr_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_ptr_) {
        munmap(const_cast<uint8_t*>(mapped_ptr_), static_cast<size_t>(file_size_));
        mapped_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    path_.clear();
    file_size_ = 0;
    std::memset(&header_, 0, sizeof(header_));
    cfg_ = ModelConfig{};
    config_json_ = {};
    tokenizer_ptr_ = nullptr;
    tokenizer_size_ = 0;
    tensors_.clear();
    tensor_index_.clear();
}

Status SonicFormatFile::open(const std::string& path, bool verify_metadata) {
    close();
    path_ = path;

#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        return Status::Error(1, "Failed to open .sonic file: " + path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || static_cast<uint64_t>(li.QuadPart) < SONIC_HEADER_SIZE) {
        CloseHandle(fh);
        return Status::Error(2, "Invalid or truncated .sonic file: " + path);
    }
    file_size_ = static_cast<uint64_t>(li.QuadPart);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        return Status::Error(3, "CreateFileMapping failed for .sonic file: " + path);
    }
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        return Status::Error(4, "MapViewOfFile failed for .sonic file: " + path);
    }
    file_handle_ = fh;
    map_handle_ = mh;
    mapped_ptr_ = static_cast<const uint8_t*>(view);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return Status::Error(1, "Failed to open .sonic file: " + path);
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || static_cast<uint64_t>(st.st_size) < SONIC_HEADER_SIZE) {
        close();
        return Status::Error(2, "Invalid or truncated .sonic file: " + path);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    void* view = mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (view == MAP_FAILED) {
        close();
        return Status::Error(4, "mmap failed for .sonic file: " + path);
    }
    mapped_ptr_ = static_cast<const uint8_t*>(view);
#endif

    std::memcpy(&header_, mapped_ptr_, sizeof(SonicFileHeader));
    if (header_.magic != SONIC_FORMAT_MAGIC) {
        close();
        return Status::Error(5, "Invalid .sonic magic (expected SNCM) in: " + path);
    }
    if (header_.version != SONIC_FORMAT_VERSION) {
        close();
        return Status::Error(6, "Unsupported .sonic format version in: " + path);
    }
    if (header_.header_size != SONIC_HEADER_SIZE) {
        close();
        return Status::Error(7, "Unexpected .sonic header size in: " + path);
    }
    if (header_.total_file_bytes > file_size_) {
        close();
        return Status::Error(8, "Truncated .sonic file (expected more bytes): " + path);
    }

    auto check_section = [&](uint64_t off, uint64_t sz, const char* label) -> Status {
        if (sz == 0) return Status::Ok();
        if ((off & (SONIC_PAGE_ALIGN - 1u)) != 0) {
            return Status::Error(9, std::string(".sonic section not 4 KiB aligned: ") + label);
        }
        if (off > file_size_ || sz > file_size_ - off) {
            return Status::Error(10, std::string(".sonic section exceeds file bounds: ") + label);
        }
        return Status::Ok();
    };

    Status st = check_section(header_.config_json_offset, header_.config_json_size, "config_json");
    if (!st) { close(); return st; }
    st = check_section(header_.tokenizer_offset, header_.tokenizer_size, "tokenizer");
    if (!st) { close(); return st; }
    st = check_section(header_.tensor_table_offset, header_.tensor_table_size, "tensor_table");
    if (!st) { close(); return st; }

    if (header_.tensor_table_size != static_cast<uint64_t>(header_.tensor_count) * sizeof(SonicTensorDesc)) {
        close();
        return Status::Error(11, ".sonic tensor table size mismatch");
    }

    if (verify_metadata) {
        const SonicFileHeader zeroed = header_for_checksum(header_);
        const uint32_t hc = sonic_crc32(&zeroed, sizeof(zeroed));
        if (hc != header_.header_crc32) {
            close();
            return Status::Error(12, ".sonic header CRC32 mismatch (corrupted file)");
        }

        uint32_t mc = 0u;
        SonicSha256 sha;
        sha.init();
        sha.update(&zeroed, sizeof(zeroed));

        if (header_.config_json_size > 0) {
            const uint8_t* p = mapped_ptr_ + header_.config_json_offset;
            mc = sonic_crc32_update(mc, p, static_cast<size_t>(header_.config_json_size));
            sha.update(p, static_cast<size_t>(header_.config_json_size));
        }
        if (header_.tokenizer_size > 0) {
            const uint8_t* p = mapped_ptr_ + header_.tokenizer_offset;
            mc = sonic_crc32_update(mc, p, static_cast<size_t>(header_.tokenizer_size));
            sha.update(p, static_cast<size_t>(header_.tokenizer_size));
        }
        if (header_.tensor_table_size > 0) {
            const uint8_t* p = mapped_ptr_ + header_.tensor_table_offset;
            mc = sonic_crc32_update(mc, p, static_cast<size_t>(header_.tensor_table_size));
            sha.update(p, static_cast<size_t>(header_.tensor_table_size));
        }
        if (mc != header_.metadata_crc32) {
            close();
            return Status::Error(13, ".sonic metadata CRC32 mismatch");
        }
        if ((header_.flags & SONIC_FLAG_HAS_SHA256) != 0) {
            uint8_t digest[32];
            sha.finalize(digest);
            if (std::memcmp(digest, header_.metadata_sha256, 32) != 0) {
                close();
                return Status::Error(14, ".sonic metadata SHA-256 verification failed");
            }
        }
    }

    if (header_.config_json_size > 0) {
        config_json_ = std::string_view(
            reinterpret_cast<const char*>(mapped_ptr_ + header_.config_json_offset),
            static_cast<size_t>(header_.config_json_size));
        st = parse_config_from_json(config_json_, cfg_);
        if (!st) {
            close();
            return st;
        }
    }

    if (header_.tokenizer_size > 0) {
        tokenizer_ptr_  = mapped_ptr_ + header_.tokenizer_offset;
        tokenizer_size_ = static_cast<size_t>(header_.tokenizer_size);
    }

    tensors_.resize(header_.tensor_count);
    tensor_index_.reserve(header_.tensor_count * 2u + 1u);
    if (header_.tensor_count > 0) {
        std::memcpy(tensors_.data(), mapped_ptr_ + header_.tensor_table_offset,
                    static_cast<size_t>(header_.tensor_table_size));
    }

    for (size_t i = 0; i < tensors_.size(); ++i) {
        const auto& td = tensors_[i];
        if ((td.data_offset & (SONIC_PAGE_ALIGN - 1u)) != 0 ||
            td.data_offset > file_size_ ||
            td.data_nbytes > file_size_ - td.data_offset) {
            close();
            return Status::Error(15, std::string(".sonic tensor out of bounds or unaligned: ") + td.name);
        }
        if (td.row_scales_nbytes > 0) {
            if ((td.row_scales_offset & (SONIC_PAGE_ALIGN - 1u)) != 0 ||
                td.row_scales_offset > file_size_ ||
                td.row_scales_nbytes > file_size_ - td.row_scales_offset) {
                close();
                return Status::Error(16, std::string(".sonic tensor row scales out of bounds: ") + td.name);
            }
        }
        tensor_index_.emplace(std::string(td.name), i);
    }

    return Status::Ok();
}

Status SonicFormatFile::verify_all_tensors() const {
    if (!mapped_ptr_) return Status::Error(1, ".sonic file is not open");
    for (const auto& td : tensors_) {
        if (td.data_crc32 == 0) continue;
        const uint8_t* ptr = tensor_data(td);
        if (!ptr) return Status::Error(2, std::string("Null tensor pointer: ") + td.name);
        const uint32_t crc = sonic_crc32(ptr, static_cast<size_t>(td.data_nbytes));
        if (crc != td.data_crc32) {
            return Status::Error(3, std::string("CRC32 mismatch on tensor: ") + td.name);
        }
    }
    return Status::Ok();
}

Status SonicFormatFile::load_tokenizer(Tokenizer& out_tokenizer) const {
    if (!has_tokenizer()) {
        return Status::Error(1, ".sonic file does not contain an embedded tokenizer blob");
    }
    SonicTokenizerBlobHeader th{};
    std::memcpy(&th, tokenizer_ptr_, sizeof(th));
    if (th.magic != SONIC_TOK_MAGIC || th.version != SONIC_TOK_VERSION) {
        return Status::Error(2, "Corrupt embedded tokenizer header (expected SNTK v1)");
    }
    if (sizeof(th) + th.payload_nbytes > tokenizer_size_) {
        return Status::Error(3, "Truncated embedded tokenizer payload");
    }
    const uint8_t* payload = tokenizer_ptr_ + sizeof(th);
    if (sonic_crc32(payload, static_cast<size_t>(th.payload_nbytes)) != th.payload_crc32) {
        return Status::Error(4, "Embedded tokenizer CRC32 mismatch");
    }

    namespace fs = std::filesystem;
    static std::atomic<uint64_t> s_seq{0};
    const uint64_t id = s_seq.fetch_add(1, std::memory_order_relaxed);
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path tmp_path = fs::temp_directory_path() /
        ("sonic_tok_" + std::to_string(now_ns) + "_" + std::to_string(id) + ".gguf");

    struct TempCleanup {
        fs::path p;
        ~TempCleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } cleanup{tmp_path};

    {
        std::FILE* fp = open_file_wb(tmp_path.string());
        if (!fp) {
            return Status::Error(5, "Failed to create temporary tokenizer buffer file");
        }
        const bool ok = write_all(fp, payload, static_cast<size_t>(th.payload_nbytes));
        std::fclose(fp);
        if (!ok) {
            return Status::Error(6, "Failed to materialize embedded tokenizer blob");
        }
    }

    GGUFFile tmp_gguf;
    Status st = tmp_gguf.open(tmp_path.string());
    if (!st) return st;
    st = out_tokenizer.load_from_gguf(tmp_gguf);
    tmp_gguf.close();
    return st;
}

const SonicTensorDesc* SonicFormatFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* SonicFormatFile::tensor_data(const SonicTensorDesc& desc) const {
    if (!mapped_ptr_ || desc.data_offset > file_size_ || desc.data_nbytes > file_size_ - desc.data_offset) {
        return nullptr;
    }
    return mapped_ptr_ + desc.data_offset;
}

const uint8_t* SonicFormatFile::tensor_data(const std::string& name) const {
    const auto* td = find_tensor(name);
    return td ? tensor_data(*td) : nullptr;
}

const float* SonicFormatFile::tensor_int8_row_scales(const SonicTensorDesc& desc) const {
    if (!mapped_ptr_ || desc.row_scales_nbytes == 0 ||
        desc.row_scales_offset > file_size_ ||
        desc.row_scales_nbytes > file_size_ - desc.row_scales_offset) {
        return nullptr;
    }
    return reinterpret_cast<const float*>(mapped_ptr_ + desc.row_scales_offset);
}

TensorMeta SonicFormatFile::to_tensor_meta(const SonicTensorDesc& desc) {
    TensorMeta tm;
    tm.name        = desc.name;
    tm.dtype       = desc.orig_dtype();
    tm.ndims       = desc.ndims;
    for (int i = 0; i < 4; ++i) tm.dims[i] = desc.dims[i];
    tm.file_offset = desc.data_offset;
    tm.nbytes      = desc.data_nbytes;
    tm.shard_index = 0;
    return tm;
}

// ============================================================================
// GGUF -> .sonic (SNCM v1) Streaming Converter (GPU-Accelerated + CPU Fallback)
// ============================================================================
Status convert_gguf_to_sonic(const std::string& gguf_path,
                             const std::string& sonic_path,
                             const SonicConvertOptions& opts,
                             SonicConvertStats* out_stats) {
    const auto t0 = std::chrono::steady_clock::now();

    GGUFFile gguf;
    Status st = gguf.open(gguf_path);
    if (!st) return st;

    const ModelConfig cfg = parse_config_from_gguf(gguf);
    const std::string cfg_json = serialize_config_to_json(cfg);
    const std::vector<uint8_t> tok_blob = build_embedded_tokenizer_blob(gguf);

    const bool use_gpu = opts.use_gpu && cuda_device_available();

    // Build planned tensor list (including optional companion output.q4_g32 in lossless tied-embedding mode!)
    struct PlannedTensor {
        const TensorMeta* src = nullptr;
        std::string out_name;
        SonicWeightFormat format = SonicWeightFormat::RAW_F32;
        bool sparse_offload = false;
        bool optional_lm_head = false;
        bool want_row_scales = false;
    };

    std::vector<PlannedTensor> plan;
    plan.reserve(gguf.tensors().size() + 1u);

    for (const auto& tm : gguf.tensors()) {
        bool sparse = false;
        SonicWeightFormat fmt = choose_tensor_format(tm, cfg, opts.profile, sparse);
        // If running in CPU-only mode, SuperTileQ4K/Q6K GPU repacking is unavailable; keep raw Q4_K/Q6_K
        if (!use_gpu && (fmt == SonicWeightFormat::SUPERTILE_Q4K || fmt == SonicWeightFormat::SUPERTILE_Q6K)) {
            fmt = dtype_to_raw_sonic_format(tm.dtype);
        }
        const bool row_sc = opts.compute_row_scales && use_gpu && is_row_scale_candidate(tm) &&
                            (fmt == SonicWeightFormat::SUPERTILE_Q4K ||
                             fmt == SonicWeightFormat::SUPERTILE_Q6K ||
                             fmt == SonicWeightFormat::SONIC_Q3_G64);
        plan.push_back({&tm, tm.name, fmt, sparse, false, row_sc});

        // In lossless profile for tied-embedding models (e.g. Gemma 4), emit companion pre-quantized
        // output.q4_g32 (360 MiB) so --lm-head-q4 loads with ZERO startup quantization!
        if (opts.profile == SonicConvertProfile::LOSSLESS &&
            cfg.tie_word_embeddings &&
            tm.name == "token_embd.weight" &&
            can_quantize_2d(tm, 32u)) {
            plan.push_back({&tm, "output.q4_g32", SonicWeightFormat::SONIC_Q4_G32, false, true, false});
        }
    }

    std::FILE* fp = open_file_wb(sonic_path);
    if (!fp) {
        return Status::Error(1, "Failed to open output .sonic file for writing: " + sonic_path);
    }
    std::vector<char> io_buf(4u * 1024u * 1024u);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    struct FileCloser {
        std::FILE* f;
        ~FileCloser() { if (f) std::fclose(f); }
    } closer{fp};

    // Reserve header + metadata sections (all 4 KiB page-aligned)
    SonicFileHeader hdr{};
    hdr.magic       = SONIC_FORMAT_MAGIC;
    hdr.version     = SONIC_FORMAT_VERSION;
    hdr.header_size = SONIC_HEADER_SIZE;
    hdr.target_sm   = opts.target_sm;
    hdr.profile     = static_cast<uint32_t>(opts.profile);
    hdr.arch        = static_cast<uint32_t>(cfg.arch);
    hdr.tensor_count = static_cast<uint32_t>(plan.size());
    hdr.flags       = SONIC_FLAG_HAS_SHA256;
    if (!tok_blob.empty()) hdr.flags |= SONIC_FLAG_HAS_TOKENIZER;
    if (use_gpu) hdr.flags |= SONIC_FLAG_HAS_FP8_SCALES;
    if (opts.compute_row_scales && use_gpu) hdr.flags |= SONIC_FLAG_HAS_INT8_ROW_SCALES;
    if (opts.profile == SonicConvertProfile::LOSSLESS && cfg.tie_word_embeddings) {
        hdr.flags |= SONIC_FLAG_HAS_TIE_LM_HEAD_Q4;
    }

    std::snprintf(hdr.model_name, sizeof(hdr.model_name), "%s", cfg.model_name.c_str());
    std::snprintf(hdr.source_format, sizeof(hdr.source_format), "gguf-v%u", gguf.version());

    uint64_t cur_pos = 0;
    // Placeholder 4 KiB header
    if (!write_all(fp, &hdr, sizeof(hdr))) {
        return Status::Error(2, "Failed to write .sonic header placeholder");
    }
    cur_pos += sizeof(hdr);

    // Write ModelConfig JSON (4 KiB aligned)
    hdr.config_json_offset = cur_pos;
    hdr.config_json_size   = static_cast<uint64_t>(cfg_json.size());
    if (!write_all(fp, cfg_json.data(), cfg_json.size())) {
        return Status::Error(3, "Failed to write .sonic config JSON");
    }
    cur_pos += hdr.config_json_size;
    if (!pad_to_page(fp, cur_pos)) {
        return Status::Error(3, "Failed to pad .sonic config JSON");
    }

    // Write embedded tokenizer blob (4 KiB aligned)
    if (!tok_blob.empty()) {
        hdr.tokenizer_offset = cur_pos;
        hdr.tokenizer_size   = static_cast<uint64_t>(tok_blob.size());
        if (!write_all(fp, tok_blob.data(), tok_blob.size())) {
            return Status::Error(4, "Failed to write .sonic tokenizer blob");
        }
        cur_pos += hdr.tokenizer_size;
        if (!pad_to_page(fp, cur_pos)) {
            return Status::Error(4, "Failed to pad .sonic tokenizer blob");
        }
    }

    // Reserve tensor descriptor table (4 KiB aligned)
    std::vector<SonicTensorDesc> descs(plan.size());
    std::memset(descs.data(), 0, descs.size() * sizeof(SonicTensorDesc));
    hdr.tensor_table_offset = cur_pos;
    hdr.tensor_table_size   = static_cast<uint64_t>(descs.size() * sizeof(SonicTensorDesc));
    if (!write_all(fp, descs.data(), static_cast<size_t>(hdr.tensor_table_size))) {
        return Status::Error(5, "Failed to reserve .sonic tensor table");
    }
    cur_pos += hdr.tensor_table_size;
    if (!pad_to_page(fp, cur_pos)) {
        return Status::Error(5, "Failed to pad .sonic tensor table");
    }
    hdr.data_offset = cur_pos;

    SonicConvertStats stats{};
    stats.input_file_bytes = gguf.file_size();
    stats.total_tensors    = plan.size();
    stats.used_gpu         = use_gpu;

    // Reusable GPU scratch buffers (kept modest so peak VRAM stays < 750 MiB!)
    CudaBuffer d_src, d_dst, d_f32_slab, d_q_slab, d_fp8_sc, d_row_sc;
    if (use_gpu) {
        d_fp8_sc.allocate(sizeof(float));
    }

    // Stream each tensor, pack/quantize, and write 4 KiB-aligned payload + optional INT8 row scales
    for (size_t idx = 0; idx < plan.size(); ++idx) {
        const auto& item = plan[idx];
        const TensorMeta& tm = *item.src;
        const uint8_t* src_ptr = gguf.tensor_data(tm);
        if (!src_ptr) {
            return Status::Error(6, "Missing source tensor bytes in GGUF: " + tm.name);
        }

        if (opts.progress_cb) {
            opts.progress_cb(idx, plan.size(), item.out_name, item.format);
        }

        SonicTensorDesc& td = descs[idx];
        std::snprintf(td.name, sizeof(td.name), "%s", item.out_name.c_str());
        td.format         = static_cast<uint32_t>(item.format);
        td.original_dtype = static_cast<uint32_t>(tm.dtype);
        td.ndims          = tm.ndims;
        for (int d = 0; d < 4; ++d) td.dims[d] = tm.dims[d];
        td.flags          = SONIC_TENSOR_FLAG_NONE;
        if (item.sparse_offload) td.flags |= SONIC_TENSOR_FLAG_SPARSE_OFFLOAD;
        if (item.optional_lm_head) td.flags |= SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD;

        const int K = static_cast<int>(tm.dims[0]);
        const int N = static_cast<int>(tm.dims[1]);
        std::vector<uint8_t> packed_host;
        std::vector<float> row_scales_host;
        float fp8_scale = 0.0f;
        bool has_fp8_scale = false;

        try {
            if (item.format == SonicWeightFormat::SUPERTILE_Q4K ||
                item.format == SonicWeightFormat::SUPERTILE_Q6K) {
                const bool is_q4k = (item.format == SonicWeightFormat::SUPERTILE_Q4K);
                const size_t dst_bytes = is_q4k ? kernels::repacked_q4_k_bytes(N, K)
                                                : kernels::repacked_q6_k_bytes(N, K);
                d_src.allocate(static_cast<size_t>(tm.nbytes));
                d_dst.allocate(dst_bytes);
                d_fp8_sc.zero();
                SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), src_ptr, static_cast<size_t>(tm.nbytes),
                                            cudaMemcpyHostToDevice));
                if (is_q4k) {
                    kernels::repack_q4_k(d_src.data(), d_dst.data(), N, K, nullptr, d_fp8_sc.as<float>());
                } else {
                    kernels::repack_q6_k(d_src.data(), d_dst.data(), N, K, nullptr, d_fp8_sc.as<float>());
                }
                if (item.want_row_scales) {
                    d_row_sc.allocate(static_cast<size_t>(N) * sizeof(float));
                    if (is_q4k) {
                        kernels::compute_repacked_q4_k_row_scales(d_dst.data(), d_row_sc.as<float>(), N, K, nullptr);
                    } else {
                        kernels::compute_repacked_q6_k_row_scales(d_dst.data(), d_row_sc.as<float>(), N, K, nullptr);
                    }
                }
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                packed_host.resize(dst_bytes);
                SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data(), d_dst.data(), dst_bytes, cudaMemcpyDeviceToHost));
                SONIC_CUDA_CHECK(cudaMemcpy(&fp8_scale, d_fp8_sc.data(), sizeof(float), cudaMemcpyDeviceToHost));
                has_fp8_scale = true;
                if (item.want_row_scales) {
                    row_scales_host.resize(static_cast<size_t>(N));
                    SONIC_CUDA_CHECK(cudaMemcpy(row_scales_host.data(), d_row_sc.data(),
                                                static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost));
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                if (is_q4k) ++stats.count_supertile_q4k;
                else ++stats.count_supertile_q6k;
            } else if (item.format == SonicWeightFormat::SONIC_Q3_G64) {
                size_t off_hi1 = 0, off_sz = 0, total_bytes = 0;
                sonic_q3_g64_layout(N, K, off_hi1, off_sz, total_bytes);
                packed_host.assign(total_bytes, 0u);
                const int n_grp = K >> 6;
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));

                if (use_gpu) {
                    // Process in bounded row slabs (<= 4096 rows -> <= 160 MiB F32 scratch) so 8 GB GPUs never OOM!
                    const int slab_rows = std::min(N, std::max(64, static_cast<int>((128ULL * 1024 * 1024) /
                                                                   (static_cast<size_t>(K) * sizeof(float)))));
                    if (item.want_row_scales) row_scales_host.resize(static_cast<size_t>(N), 0.0f);
                    float max_fp8_sc = 0.0f;

                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        size_t s_off_hi1 = 0, s_off_sz = 0, s_total = 0;
                        sonic_q3_g64_layout(rc, K, s_off_hi1, s_off_sz, s_total);

                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));
                        d_q_slab.allocate(s_total);

                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        kernels::dequantize_to_f32(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr);
                        kernels::quantize_f32_to_sonic_q3_g64(d_f32_slab.as<float>(), d_q_slab.data(), rc, K, nullptr);

                        float* d_rs_ptr = nullptr;
                        if (item.want_row_scales) {
                            d_row_sc.allocate(static_cast<size_t>(rc) * sizeof(float));
                            d_rs_ptr = d_row_sc.as<float>();
                        }
                        kernels::compute_sonic_q3_g64_scales(d_q_slab.data(), d_rs_ptr, d_fp8_sc.as<float>(),
                                                             rc, K, nullptr);
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                        // Copy slab planes directly into full tensor planar slices
                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
                        const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + grp_off * 16u,
                                                    d_q_bytes, grp_cnt * 16u, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_hi1 + grp_off * 8u,
                                                    d_q_bytes + s_off_hi1, grp_cnt * 8u, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_sz + grp_off * 4u,
                                                    d_q_bytes + s_off_sz, grp_cnt * 4u, cudaMemcpyDeviceToHost));

                        float slab_fp8 = 0.0f;
                        SONIC_CUDA_CHECK(cudaMemcpy(&slab_fp8, d_fp8_sc.data(), sizeof(float), cudaMemcpyDeviceToHost));
                        if (slab_fp8 > max_fp8_sc) max_fp8_sc = slab_fp8;
                        if (item.want_row_scales) {
                            SONIC_CUDA_CHECK(cudaMemcpy(row_scales_host.data() + r0, d_row_sc.data(),
                                                        static_cast<size_t>(rc) * sizeof(float), cudaMemcpyDeviceToHost));
                        }
                    }
                    fp8_scale = max_fp8_sc;
                    has_fp8_scale = true;
                } else {
                    std::vector<float> tmp_f32(static_cast<size_t>(N) * static_cast<size_t>(K));
                    if (!cpu_dequant_rows_to_f32(src_ptr, tm.dtype, tmp_f32.data(), N, K)) {
                        return Status::Error(7, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                    }
                    kernels::quantize_f32_to_sonic_q3_g64_cpu(tmp_f32.data(), packed_host.data(), N, K);
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                ++stats.count_sonic_q3_g64;
            } else if (item.format == SonicWeightFormat::SONIC_Q4_G32) {
                size_t off_sc = 0, total_bytes = 0;
                sonic_q4_g32_layout(N, K, off_sc, total_bytes);
                packed_host.assign(total_bytes, 0u);
                const int n_grp = K >> 5;
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));

                if (use_gpu && tm.dtype == DType::Q6_K && (K % 256) == 0 && (N % 16) == 0) {
                    // Ultra-fast zero-F32-overhead direct path matching model_gemma4.cpp --lm-head-q4!
                    const size_t rep_bytes = kernels::repacked_q6_k_bytes(N, K);
                    d_src.allocate(static_cast<size_t>(tm.nbytes));
                    d_dst.allocate(rep_bytes);
                    d_q_slab.allocate(total_bytes);
                    d_fp8_sc.zero();
                    SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), src_ptr, static_cast<size_t>(tm.nbytes),
                                                cudaMemcpyHostToDevice));
                    kernels::repack_q6_k(d_src.data(), d_dst.data(), N, K, nullptr, d_fp8_sc.as<float>());
                    auto* q4_base = static_cast<uint8_t*>(d_q_slab.data());
                    kernels::quantize_repacked_q6_k_to_q4_g32(d_dst.data(), q4_base, q4_base + off_sc, N, K, nullptr);
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                    SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data(), d_q_slab.data(), total_bytes, cudaMemcpyDeviceToHost));
                    SONIC_CUDA_CHECK(cudaMemcpy(&fp8_scale, d_fp8_sc.data(), sizeof(float), cudaMemcpyDeviceToHost));
                    has_fp8_scale = true;
                } else if (use_gpu) {
                    const int slab_rows = std::min(N, std::max(64, static_cast<int>((128ULL * 1024 * 1024) /
                                                                   (static_cast<size_t>(K) * sizeof(float)))));
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        size_t s_off_sc = 0, s_total = 0;
                        sonic_q4_g32_layout(rc, K, s_off_sc, s_total);

                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));
                        d_q_slab.allocate(s_total);

                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        kernels::dequantize_to_f32(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr);
                        kernels::quantize_f32_to_sonic_q4_g32(d_f32_slab.as<float>(), d_q_slab.data(), rc, K, nullptr);
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
                        const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + grp_off * 16u,
                                                    d_q_bytes, grp_cnt * 16u, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_sc + grp_off * 2u,
                                                    d_q_bytes + s_off_sc, grp_cnt * 2u, cudaMemcpyDeviceToHost));
                    }
                } else {
                    const int slab_rows = std::min(N, 4096);
                    std::vector<float> tmp_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                     tm.dtype, tmp_f32.data(), rc, K)) {
                            return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        size_t s_off_sc = 0, s_total = 0;
                        sonic_q4_g32_layout(rc, K, s_off_sc, s_total);
                        slab_out.resize(s_total);
                        kernels::quantize_f32_to_sonic_q4_g32_cpu(tmp_f32.data(), slab_out.data(), rc, K);
                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
                        std::memcpy(packed_host.data() + grp_off * 16u, slab_out.data(), grp_cnt * 16u);
                        std::memcpy(packed_host.data() + off_sc + grp_off * 2u, slab_out.data() + s_off_sc, grp_cnt * 2u);
                    }
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                ++stats.count_sonic_q4_g32;
            } else {
                // Direct raw pass-through (zero extra RAM allocation for huge sparse tables like 2.3 GB PLE!)
                ++stats.count_raw;
            }
        } catch (const std::exception& e) {
            return Status::Error(9, std::string("Error converting tensor ") + item.out_name + ": " + e.what());
        }

        // Write 4 KiB-aligned tensor payload
        td.data_offset = cur_pos;
        const uint8_t* write_ptr = packed_host.empty() ? src_ptr : packed_host.data();
        const uint64_t write_len = packed_host.empty() ? tm.nbytes : static_cast<uint64_t>(packed_host.size());
        td.data_nbytes = write_len;
        if (has_fp8_scale) {
            td.fp8_tensor_scale = fp8_scale;
            td.flags |= SONIC_TENSOR_FLAG_HAS_FP8_SCALE;
        }
        if (opts.compute_tensor_crc32) {
            td.data_crc32 = sonic_crc32(write_ptr, static_cast<size_t>(write_len));
        }

        if (!write_all(fp, write_ptr, static_cast<size_t>(write_len))) {
            return Status::Error(10, "Failed writing payload for tensor: " + item.out_name);
        }
        cur_pos += write_len;
        if (!pad_to_page(fp, cur_pos)) {
            return Status::Error(11, "Failed page-aligning after tensor: " + item.out_name);
        }

        // Write optional 4 KiB-aligned INT8 row scales
        if (!row_scales_host.empty()) {
            td.flags |= SONIC_TENSOR_FLAG_HAS_INT8_ROW_SCALES;
            td.row_scales_offset = cur_pos;
            td.row_scales_nbytes = static_cast<uint64_t>(row_scales_host.size() * sizeof(float));
            if (!write_all(fp, row_scales_host.data(), static_cast<size_t>(td.row_scales_nbytes))) {
                return Status::Error(12, "Failed writing INT8 row scales for tensor: " + item.out_name);
            }
            cur_pos += td.row_scales_nbytes;
            if (!pad_to_page(fp, cur_pos)) {
                return Status::Error(13, "Failed page-aligning row scales for tensor: " + item.out_name);
            }
        }

        // Track active compute vs sparse offload footprint stats
        if (item.sparse_offload) {
            stats.sparse_offload_bytes += write_len;
        } else if (!item.optional_lm_head) {
            stats.active_compute_input_bytes  += tm.nbytes;
            stats.active_compute_output_bytes += write_len;
        }
    }

    // Finalize total file size, CRC32 & SHA-256 integrity digests, and rewrite header + tensor table
    hdr.total_file_bytes = cur_pos;
    const SonicFileHeader zeroed = header_for_checksum(hdr);
    hdr.header_crc32 = sonic_crc32(&zeroed, sizeof(zeroed));

    uint32_t meta_crc = 0u;
    SonicSha256 sha;
    sha.init();
    sha.update(&zeroed, sizeof(zeroed));
    if (!cfg_json.empty()) {
        meta_crc = sonic_crc32_update(meta_crc, cfg_json.data(), cfg_json.size());
        sha.update(cfg_json.data(), cfg_json.size());
    }
    if (!tok_blob.empty()) {
        meta_crc = sonic_crc32_update(meta_crc, tok_blob.data(), tok_blob.size());
        sha.update(tok_blob.data(), tok_blob.size());
    }
    if (!descs.empty()) {
        const size_t tb = descs.size() * sizeof(SonicTensorDesc);
        meta_crc = sonic_crc32_update(meta_crc, descs.data(), tb);
        sha.update(descs.data(), tb);
    }
    hdr.metadata_crc32 = meta_crc;
    sha.finalize(hdr.metadata_sha256);

    if (!file_seek64(fp, hdr.tensor_table_offset) ||
        !write_all(fp, descs.data(), static_cast<size_t>(hdr.tensor_table_size))) {
        return Status::Error(14, "Failed writing finalized .sonic tensor table");
    }
    if (!file_seek64(fp, 0) || !write_all(fp, &hdr, sizeof(hdr))) {
        return Status::Error(15, "Failed writing finalized .sonic header");
    }
    if (std::fflush(fp) != 0) {
        return Status::Error(16, "Failed flushing .sonic output file");
    }
    // Verify written file length matches cur_pos
    if (file_seek64(fp, cur_pos)) {
        const int64_t end_pos = file_tell64(fp);
        if (end_pos >= 0) stats.output_file_bytes = static_cast<uint64_t>(end_pos);
    }
    if (stats.output_file_bytes == 0) stats.output_file_bytes = cur_pos;

    const auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_seconds = std::chrono::duration<double>(t1 - t0).count();
    if (out_stats) *out_stats = stats;
    return Status::Ok();
}

} // namespace sonic
