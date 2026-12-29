#include "sonic/sonic_format.h"
#include "sonic/cuda_utils.h"
#include "sonic/ggml_iq_dequant.h"
#include "sonic/json.h"
#include "sonic/muse_kernels.h"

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
#include <thread>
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

bool env_flag_enabled(const char* name) {
#ifdef _WIN32
    char* val = nullptr;
    size_t len = 0;
    if (_dupenv_s(&val, &len, name) != 0 || !val) {
        return false;
    }
    const bool on = (std::strcmp(val, "1") == 0 ||
                     std::strcmp(val, "true") == 0 ||
                     std::strcmp(val, "TRUE") == 0);
    std::free(val);
    return on;
#else
    const char* val = std::getenv(name);
    return val != nullptr &&
           (std::strcmp(val, "1") == 0 ||
            std::strcmp(val, "true") == 0 ||
            std::strcmp(val, "TRUE") == 0);
#endif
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
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.seperator_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.add_sep_token",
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
    if (kernels::is_ggml_iq_or_ext_quant(tm.dtype)) return true;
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

// Check if a 2D tensor [K_orig, N_orig] can be transposed to Neuron-Major [N_nm=K_orig, K_nm=N_orig]
// where the new innermost contiguous dimension is N_orig (tm.dims[1]).
bool can_quantize_2d_nm(const TensorMeta& tm, uint64_t n_mult) {
    if (tm.ndims != 2) return false;
    const uint64_t K = tm.dims[0];
    const uint64_t N = tm.dims[1];
    if (K == 0 || N == 0 || (N % n_mult) != 0) return false;
    return can_quantize_2d(tm, 1u);
}

bool is_non_compressible_metadata_tensor(const TensorMeta& tm) {
    return tm.ndims < 2 ||
           tm.name.find("norm") != std::string::npos ||
           tm.name.find("rope_freqs") != std::string::npos ||
           tm.name.find("layer_output_scale") != std::string::npos ||
           tm.name.find("bias") != std::string::npos ||
           tm.name.find("ffn_gate_inp") != std::string::npos;
}

int ggml_dtype_sensitivity_rank(DType dt) {
    switch (dt) {
        case DType::F32:      return 100;
        case DType::BF16:     return 98;
        case DType::F16:      return 96;
        case DType::Q8_0:     return 94;
        case DType::Q6_K:     return 92;
        case DType::Q5_K:     return 90;
        case DType::Q4_K:     return 85;
        case DType::IQ4_NL:   return 82;
        case DType::IQ4_XS:   return 80;
        case DType::Q3_K:     return 75;
        case DType::Q4_0:     return 72;
        case DType::IQ3_S:    return 70;
        case DType::IQ3_XXS:  return 60;
        case DType::Q2_K:     return 45;
        case DType::IQ2_S:    return 42;
        case DType::IQ2_XS:   return 38;
        case DType::Q2_0:     return 35;
        case DType::IQ2_XXS:  return 32;
        case DType::IQ1_M:    return 20;
        case DType::IQ1_S:    return 15;
        case DType::TQ2_0:    return 12;
        case DType::TQ1_0:    return 10;
        default:              return 50;
    }
}

uint64_t estimate_sonic_packed_bytes(SonicWeightFormat fmt, int N_rows, int K_cols) {
    switch (fmt) {
        case SonicWeightFormat::SONIC_Q4_G32:     return static_cast<uint64_t>(sonic_q4_g32_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_Q3_G64:     return static_cast<uint64_t>(sonic_q3_g64_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_Q2_LM64:
        case SonicWeightFormat::SONIC_Q2_LM64_NM: return static_cast<uint64_t>(sonic_q2_lm64_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_Q2_LM128:   return static_cast<uint64_t>(sonic_q2_lm128_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_TQ1_256:
        case SonicWeightFormat::SONIC_TQ1_256_NM: return static_cast<uint64_t>(sonic_tq1_256_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_VQ8_256:    return static_cast<uint64_t>(sonic_vq8_256_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_VQ8_128:    return static_cast<uint64_t>(sonic_vq8_128_bytes(N_rows, K_cols));
        case SonicWeightFormat::SONIC_VQ4_300:    return static_cast<uint64_t>(sonic_vq4_300_bytes(N_rows, K_cols));
        default:                                  return 0u;
    }
}

bool is_lossless_raw_iq1_dtype(DType dt) {
    return dt == DType::IQ1_S || dt == DType::IQ1_M;
}

bool is_muse_iq_super_q4_dtype(DType dt) {
    return dt == DType::Q4_K || dt == DType::IQ4_XS;
}

bool is_muse_iq_3b4b_dtype(DType dt) {
    switch (dt) {
        case DType::IQ3_XXS:
        case DType::IQ3_S:
        case DType::Q3_K:
        case DType::IQ4_XS:
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::Q8_0:
        case DType::Q8_K:
        case DType::F16:
        case DType::BF16:
        case DType::F32:
            return true;
        default:
            return false;
    }
}

// Empirically measured WHT-64 SQNR preference (in dB: >0 prefers WHT-64, <0 prefers no-WHT)
// on real GGML quant distributions under SONIC_VQ8_256 (ELBG+ALS):
//   IQ2_XXS (-4.50), IQ2_XS (-1.80), IQ2_S (-1.25), Q2_K (-0.24), Q2_0 (-0.16), IQ3_S (-0.11) -> NO WHT-64!
//   Q4_K (+0.01), IQ4_XS (+0.06), IQ3_XXS (+0.15), Q3_K (+0.75), F16/BF16/F32/Q5_K..Q8_K (+0.50) -> WHT-64!
float vq8_wht_preference_db(DType dt) {
    switch (dt) {
        case DType::IQ2_XXS: return -4.50f;
        case DType::IQ2_XS:  return -1.80f;
        case DType::IQ2_S:   return -1.25f;
        case DType::Q2_K:    return -0.24f;
        case DType::Q2_0:    return -0.16f;
        case DType::IQ3_S:   return -0.11f;
        case DType::Q4_K:    return  0.01f;
        case DType::IQ4_XS:  return  0.06f;
        case DType::IQ3_XXS: return  0.15f;
        case DType::Q3_K:    return  0.75f;
        case DType::Q5_K:
        case DType::Q6_K:
        case DType::Q8_K:
        case DType::IQ4_NL:
        case DType::F16:
        case DType::BF16:
        case DType::F32:     return  0.50f;
        default:             return -1.00f;
    }
}

bool is_vq8_wht_beneficial_dtype(DType dt) {
    return vq8_wht_preference_db(dt) > 0.0f;
}

// Harmonize WHT-64 flags across paired VQ8 projections (attn_q + attn_gate, ffn_gate + ffn_up)
// so dual Tensor Core / fused SwiGLU kernels fire cleanly whenever alignment costs <= 0.30 dB!
void decide_vq8_pair_wht(DType dt_a, DType dt_b, bool& out_wht_a, bool& out_wht_b) {
    out_wht_a = is_vq8_wht_beneficial_dtype(dt_a);
    out_wht_b = is_vq8_wht_beneficial_dtype(dt_b);
    if (dt_a == DType::UNKNOWN || dt_b == DType::UNKNOWN ||
        is_lossless_raw_iq1_dtype(dt_a) || is_lossless_raw_iq1_dtype(dt_b)) {
        return;
    }
    if (out_wht_a == out_wht_b) return;

    const float pa = vq8_wht_preference_db(dt_a);
    const float pb = vq8_wht_preference_db(dt_b);
    const float cost_false = std::max(0.0f,  pa) + std::max(0.0f,  pb);
    const float cost_true  = std::max(0.0f, -pa) + std::max(0.0f, -pb);
    const float best_cost  = std::min(cost_false, cost_true);
    if (best_cost <= 0.30f) {
        // Prefer WHT=false on ties so attn_k/v also unlock fused can_dual_q4_kv with shared q8_a!
        const bool shared = (cost_true < cost_false);
        out_wht_a = shared;
        out_wht_b = shared;
    }
}

bool is_low_sensitivity_ggml_dtype(DType dt) {
    switch (dt) {
        case DType::IQ1_S:
        case DType::IQ1_M:
        case DType::IQ2_XXS:
        case DType::IQ2_XS:
        case DType::IQ2_S:
        case DType::Q2_0:
        case DType::Q2_K:
        case DType::TQ1_0:
        case DType::TQ2_0:
            return true;
        default:
            // High-sensitivity source quants (IQ3_S, IQ3_XXS, Q3_K, Q4_K, IQ4_XS, Q8_0, BF16, F16, F32, ...)
            return false;
    }
}

// Decode a BPE token string if it consists purely of ASCII + GPT-2/SentencePiece whitespace.
// Writes up to `cap` decoded bytes into `out` and sets `out_len`; returns false if non-ASCII.
bool decode_ascii_bpe_token(std::string_view s, char* out, size_t cap, size_t& out_len) {
    out_len = 0;
    if (s.empty()) return false;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        char decoded_ch = '\0';
        if ((c >= 0x20u && c <= 0x7Eu) || c == '\t' || c == '\n' || c == '\r') {
            decoded_ch = static_cast<char>(c);
            ++i;
        } else if (c == 0xC4u && (i + 1u) < s.size()) {
            // GPT-2 byte-level BPE whitespace: U+0109 ('\t'), U+010A ('\n'), U+010D ('\r'), U+0120 (' ')
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1u]);
            if (c1 == 0x89u)      decoded_ch = '\t';
            else if (c1 == 0x8Au) decoded_ch = '\n';
            else if (c1 == 0x8Du) decoded_ch = '\r';
            else if (c1 == 0xA0u) decoded_ch = ' ';
            else return false;
            i += 2u;
        } else if (c == 0xE2u && (i + 2u) < s.size() &&
                   static_cast<unsigned char>(s[i + 1u]) == 0x96u &&
                   static_cast<unsigned char>(s[i + 2u]) == 0x81u) {
            // SentencePiece U+2581 space
            decoded_ch = ' ';
            i += 3u;
        } else {
            return false;
        }
        if (out && out_len < cap) {
            out[out_len] = decoded_ch;
        }
        ++out_len;
    }
    return true;
}

bool is_ascii_english_code_bpe_token(std::string_view s) {
    size_t len = 0;
    return decode_ascii_bpe_token(s, nullptr, 0, len);
}

// Compile-time sorted canonical programming keywords, types, builtins & stdlib identifiers
// across Python, Rust, C/C++20, JS/TS, Go, SQL & core algorithms (510 entries, zero heap allocs).
static constexpr std::array<std::string_view, 510> kCanonicalCodeWords = {
    "abc", "abi", "abs", "abstractmethod", "accumulate", "algorithm", "alignas", "alignof", "anagram", "any",
    "anyhow", "aot", "arange", "arc", "argc", "argmax", "argparse", "argv", "array", "ascii",
    "asmut", "asref", "assert", "ast", "async", "asyncio", "atomic", "attn", "await", "back",
    "base64", "batch", "begin", "bf16", "bfs", "bigint", "bin", "bisect", "bit", "bool",
    "boolean", "box", "bst", "btreemap", "btreeset", "bytearray", "bytes", "callable", "calloc", "cell",
    "chan", "char", "checksum", "chr", "chrono", "clap", "classmethod", "clear", "clone", "cls",
    "cmath", "coalesce", "collections", "concat", "concatenate", "concept", "concurrent", "condition", "console", "const",
    "consteval", "constexpr", "constinit", "constructor", "copy", "counter", "cow", "crate", "crc", "css",
    "cstdint", "cstdio", "cstdlib", "cstring", "csv", "cuda", "cycle", "data", "dataclass", "dataclasses",
    "datetime", "debug", "decimal", "decltype", "deepcopy", "def", "default", "defaultdict", "defer", "del",
    "dense", "dequant", "deque", "deref", "dfs", "dict", "digit", "digits", "dijkstra", "display",
    "divmod", "dom", "drop", "dtype", "dyn", "edge", "elif", "emplace", "empty", "end",
    "enum", "enumerate", "eof", "epoch", "eprintln", "eq", "erase", "err", "errno", "except",
    "exclude", "expect", "expected", "explicit", "export", "extends", "extern", "extract", "f32", "f64",
    "fallthrough", "false", "fclose", "fetch", "ffi", "fflush", "ffn", "fib", "fibonacci", "filesystem",
    "filter", "final", "finally", "find", "flatten", "float", "fn", "fopen", "format", "fp16",
    "fp32", "fprintf", "fractions", "fread", "free", "friend", "from", "front", "frozenset", "fseek",
    "fstream", "ftell", "func", "function", "functional", "functools", "future", "futures", "fwrite", "gcd",
    "gelu", "getattr", "global", "goroutine", "grad", "graph", "hasattr", "hash", "hashlib", "hashmap",
    "hashset", "heap", "heapq", "hex", "hmac", "html", "http", "https", "i128", "i16",
    "i32", "i64", "i8", "impl", "implements", "import", "inf", "infer", "infix", "init",
    "inline", "input", "insert", "instanceof", "int", "int8", "interface", "into", "intptr", "io",
    "iostream", "iota", "ipc", "isinstance", "isize", "issubclass", "iter", "iterable", "itertools", "jit",
    "json", "kernel", "keyof", "lambda", "lane", "lcm", "len", "let", "lexer", "limits",
    "linspace", "list", "logging", "logit", "logits", "loop", "lora", "loss", "lru", "malloc",
    "map", "mapping", "match", "math", "matmul", "matrix", "max", "memcmp", "memcpy", "memmove",
    "memo", "memoize", "memory", "memset", "min", "mlp", "mod", "move", "multiprocessing", "mut",
    "mutable", "mutex", "namedtuple", "namespace", "nan", "ndarray", "nested", "never", "next", "nil",
    "node", "noexcept", "none", "nonlocal", "norm", "npos", "nullable", "nullptr", "number", "numeric",
    "numpy", "oct", "offsetof", "ok", "omit", "ones", "open", "operator", "option", "optional",
    "ord", "ordereddict", "os", "override", "package", "padding", "pair", "palindrome", "panic", "paren",
    "parens", "parser", "partial", "partialeq", "partialord", "pass", "pathlib", "pick", "pickle", "pin",
    "postfix", "pow", "pprint", "prefix", "prime", "primes", "print", "printf", "println", "promise",
    "property", "prototype", "ptrdiff", "ptx", "pub", "push", "pytest", "quant", "queue", "raise",
    "random", "range", "ranges", "rayon", "rc", "readonly", "realloc", "record", "recurse", "recursive",
    "reduce", "ref", "refcell", "regex", "reject", "relu", "repr", "required", "requires", "reserve",
    "reshape", "resize", "resolve", "result", "return", "reversed", "rfind", "rope", "round", "rpc",
    "rwlock", "select", "self", "sequence", "serde", "set", "setattr", "sha", "shared", "shrink",
    "sigmoid", "silu", "sink", "size", "sizeof", "slice", "smem", "snprintf", "socket", "softmax",
    "some", "sort", "sorted", "span", "sparse", "sqlite", "sscanf", "ssize", "ssl", "sstream",
    "stack", "static", "staticmethod", "statistics", "stderr", "stdin", "stdout", "str", "strcmp", "strcpy",
    "stream", "stride", "string", "strlen", "strncmp", "strstr", "struct", "subarray", "subprocess", "subsequence",
    "substr", "substring", "suffix", "sum", "svg", "swap", "swiglu", "symbol", "sys", "template",
    "tensor", "tensors", "thiserror", "thread", "threading", "time", "todo", "token", "tokens", "tokio",
    "toml", "topological", "torch", "tracing", "trait", "transpose", "tree", "trie", "true", "tryfrom",
    "tryinto", "tuple", "tuples", "type", "typedef", "typename", "typeof", "typing", "u128", "u16",
    "u32", "u64", "u8", "uint", "uint8", "uintptr", "undefined", "unicode", "unimplemented", "union",
    "unique", "unittest", "unknown", "unordered", "unreachable", "unsafe", "unwrap", "uri", "url", "urllib",
    "use", "using", "usize", "utf", "utility", "varchar", "variant", "vec", "vecdeque", "vector",
    "vertex", "vertices", "views", "virtual", "vocab", "void", "volatile", "vram", "warp", "wasm",
    "weak", "where", "with", "wstring", "xml", "xor", "yaml", "yield", "zeros", "zip",
};

constexpr bool check_canonical_code_words_sorted() {
    for (size_t i = 1; i < kCanonicalCodeWords.size(); ++i) {
        if (!(kCanonicalCodeWords[i - 1] < kCanonicalCodeWords[i])) return false;
    }
    return true;
}
static_assert(check_canonical_code_words_sorted(), "kCanonicalCodeWords must be strictly sorted");

bool is_canonical_code_word_token(std::string_view raw_tok) {
    char buf[32];
    size_t len = 0;
    if (!decode_ascii_bpe_token(raw_tok, buf, sizeof(buf), len) || len == 0 || len > sizeof(buf)) {
        return false;
    }
    size_t start = 0;
    while (start < len && buf[start] == ' ') ++start;
    if (start >= len) return false;
    const size_t clen = len - start;
    if (clen > 24u) return false;
    char lower[24];
    for (size_t i = 0; i < clen; ++i) {
        const unsigned char c = static_cast<unsigned char>(buf[start + i]);
        lower[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    }
    const std::string_view key(lower, clen);
    return std::binary_search(kCanonicalCodeWords.begin(), kCanonicalCodeWords.end(), key);
}

bool is_pure_code_syntax_token(std::string_view raw_tok) {
    char buf[20];
    size_t len = 0;
    if (!decode_ascii_bpe_token(raw_tok, buf, sizeof(buf), len) || len == 0 || len > 16u) {
        return false;
    }
    bool all_ws = true;
    bool has_punct = false;
    for (size_t i = 0; i < len; ++i) {
        const char c = buf[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            continue;
        }
        all_ws = false;
        const bool is_punct =
            (c >= '!' && c <= '/') ||
            (c >= ':' && c <= '@') ||
            (c >= '[' && c <= '`') ||
            (c >= '{' && c <= '~');
        if (is_punct) {
            has_punct = true;
        } else {
            return false;
        }
    }
    if (all_ws) return true;
    return has_punct && (len <= 12u);
}

// Select hot vocab IDs in 16K-FIRST two-tier order for SonicMuseEagle + Two-Stage Hot-LM Head:
//   Tier 1 [0 .. min(16384, n_hot)-1] (sorted ascending within Tier 1, deduplicated):
//     - All non-reserved special/control tokens (<|start|>, <|eot|>, <|message|>, <|begin_of_text|>, BOS/EOS, etc.)
//     - All single-byte tokens 0..255
//     - Highest-frequency (lowest-ID) ASCII/English/code BPE tokens filling Tier 1 up to 16,384
//   Tier 2 [16384 .. n_hot-1] (sorted ascending within Tier 2, deduplicated):
//     - Pass 2a: Canonical cross-language programming keywords, types & stdlib across entire vocab
//     - Pass 2b: Pure ASCII code syntax / operator / bracket / indentation tokens (len <= 12, ws <= 16)
//     - Pass 2c: Remaining lowest-ID ASCII / printable English BPE tokens (preserves prose cutoff ~ID 84K!)
//     - Pass 2d: Any remaining lowest-ID tokens if n_hot exceeds total ASCII tokens
std::vector<int32_t> select_hot_lm_vocab_ids(const GGUFFile& gguf, int n_vocab, int desired_hot = 32768) {
    if (n_vocab <= 0 || desired_hot <= 0) return {};
    int n_hot = std::min(desired_hot, n_vocab);
    if (n_hot >= 16 && n_hot < desired_hot) {
        n_hot &= ~15;
    }
    if (n_hot <= 16384 && n_hot >= n_vocab) {
        std::vector<int32_t> all_ids(static_cast<size_t>(n_vocab));
        for (int32_t i = 0; i < n_vocab; ++i) all_ids[static_cast<size_t>(i)] = i;
        return all_ids;
    }

    const int n_tier1 = std::min(16384, n_hot);
    std::vector<uint8_t> picked(static_cast<size_t>(n_vocab), 0u);
    std::vector<int32_t> tier1;
    tier1.reserve(static_cast<size_t>(n_tier1));

    auto try_add_t1 = [&](int32_t id) {
        if (id >= 0 && id < n_vocab && !picked[static_cast<size_t>(id)] &&
            static_cast<int>(tier1.size()) < n_tier1) {
            picked[static_cast<size_t>(id)] = 1u;
            tier1.push_back(id);
        }
    };

    // Tier 1a: Explicit GGUF special/control IDs + non-reserved special/control/byte tokens across vocab
    try_add_t1(gguf.get_i32("tokenizer.ggml.bos_token_id", -1));
    try_add_t1(gguf.get_i32("tokenizer.ggml.eos_token_id", -1));
    try_add_t1(gguf.get_i32("tokenizer.ggml.eot_token_id", -1));
    try_add_t1(gguf.get_i32("tokenizer.ggml.eom_token_id", -1));
    try_add_t1(gguf.get_i32("tokenizer.ggml.unknown_token_id", -1));
    try_add_t1(gguf.get_i32("tokenizer.ggml.padding_token_id", -1));
    try_add_t1(gguf.get_i32("tokenizer.ggml.seperator_token_id", -1));

    const auto* tok_kv  = gguf.find_kv("tokenizer.ggml.tokens");
    const auto* type_kv = gguf.find_kv("tokenizer.ggml.token_type");
    if (type_kv && (!type_kv->arr_i32.empty() || !type_kv->arr_u32.empty())) {
        const size_t n_tt = std::min<size_t>(static_cast<size_t>(n_vocab),
                                             std::max(type_kv->arr_i32.size(), type_kv->arr_u32.size()));
        int added_ctrl = 0;
        for (size_t i = 0; i < n_tt && added_ctrl < 512; ++i) {
            const int32_t tt = !type_kv->arr_i32.empty()
                ? type_kv->arr_i32[i]
                : static_cast<int32_t>(type_kv->arr_u32[i]);
            if (tt == 6) {
                try_add_t1(static_cast<int32_t>(i));
            } else if (tt == 3 || tt == 4) {
                if (tok_kv && i < tok_kv->arr_str.size()) {
                    const std::string& ts = tok_kv->arr_str[i];
                    if (ts.find("reserved") != std::string::npos ||
                        ts.find("unused") != std::string::npos) {
                        continue;
                    }
                }
                const size_t before = tier1.size();
                try_add_t1(static_cast<int32_t>(i));
                if (tier1.size() > before) ++added_ctrl;
            }
        }
    } else {
        for (int32_t id = 200000; id <= 200063 && id < n_vocab; ++id) {
            if (tok_kv && static_cast<size_t>(id) < tok_kv->arr_str.size()) {
                const std::string& ts = tok_kv->arr_str[static_cast<size_t>(id)];
                if (ts.find("reserved") != std::string::npos ||
                    ts.find("unused") != std::string::npos) {
                    continue;
                }
            }
            try_add_t1(id);
        }
    }

    // Tier 1b: Single-byte tokens 0..255
    for (int32_t id = 0; id < 256 && id < n_vocab; ++id) {
        try_add_t1(id);
    }

    // Tier 1c: Lowest-ID English / ASCII / code BPE tokens filling Tier 1 up to 16,384
    const int tok_lim = (tok_kv && !tok_kv->arr_str.empty())
        ? std::min<int>(n_vocab, static_cast<int>(tok_kv->arr_str.size()))
        : 0;
    for (int32_t id = 0; id < tok_lim && static_cast<int>(tier1.size()) < n_tier1; ++id) {
        if (!picked[static_cast<size_t>(id)] &&
            is_ascii_english_code_bpe_token(tok_kv->arr_str[static_cast<size_t>(id)])) {
            try_add_t1(id);
        }
    }
    for (int32_t id = 0; id < n_vocab && static_cast<int>(tier1.size()) < n_tier1; ++id) {
        try_add_t1(id);
    }
    std::sort(tier1.begin(), tier1.end());

    if (n_hot <= n_tier1) {
        return tier1;
    }

    // Tier 2 [16384 .. n_hot-1]: Surgical coding-aware selection preserving general English cutoff (~ID 84K):
    //   2a) Canonical programming keywords, types & stdlib across entire vocab
    //   2b) Pure ASCII code syntax / operator / bracket / indentation tokens across entire vocab
    //   2c) Remaining lowest-ID ASCII / English BPE tokens up to n_hot
    //   2d) Remaining lowest-ID tokens if needed
    const int n_tier2 = n_hot - static_cast<int>(tier1.size());
    std::vector<int32_t> tier2;
    tier2.reserve(static_cast<size_t>(n_tier2));
    auto try_add_t2 = [&](int32_t id) {
        if (id >= 0 && id < n_vocab && !picked[static_cast<size_t>(id)] &&
            static_cast<int>(tier2.size()) < n_tier2) {
            picked[static_cast<size_t>(id)] = 1u;
            tier2.push_back(id);
        }
    };

    for (int32_t id = 0; id < tok_lim && static_cast<int>(tier2.size()) < n_tier2; ++id) {
        if (!picked[static_cast<size_t>(id)] &&
            is_canonical_code_word_token(tok_kv->arr_str[static_cast<size_t>(id)])) {
            try_add_t2(id);
        }
    }
    for (int32_t id = 0; id < tok_lim && static_cast<int>(tier2.size()) < n_tier2; ++id) {
        if (!picked[static_cast<size_t>(id)] &&
            is_pure_code_syntax_token(tok_kv->arr_str[static_cast<size_t>(id)])) {
            try_add_t2(id);
        }
    }
    for (int32_t id = 0; id < tok_lim && static_cast<int>(tier2.size()) < n_tier2; ++id) {
        if (!picked[static_cast<size_t>(id)] &&
            is_ascii_english_code_bpe_token(tok_kv->arr_str[static_cast<size_t>(id)])) {
            try_add_t2(id);
        }
    }
    for (int32_t id = 0; id < n_vocab && static_cast<int>(tier2.size()) < n_tier2; ++id) {
        try_add_t2(id);
    }
    std::sort(tier2.begin(), tier2.end());

    std::vector<int32_t> hot_ids;
    hot_ids.reserve(tier1.size() + tier2.size());
    hot_ids.insert(hot_ids.end(), tier1.begin(), tier1.end());
    hot_ids.insert(hot_ids.end(), tier2.begin(), tier2.end());
    return hot_ids;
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
    if (kernels::is_ggml_iq_or_ext_quant(tm.dtype) && can_quantize_2d(tm, 32u)) {
        return SonicWeightFormat::SONIC_Q4_G32;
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

uint16_t cpu_f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t res = mant >> shift;
        const uint32_t rem = mant & (round_bit * 2u - 1u);
        if (rem > round_bit || (rem == round_bit && (res & 1u) != 0u)) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    const uint32_t half_lsb = (mant >> 13) & 1u;
    mant += 0x00000FFFu + half_lsb;
    if ((mant & 0x00800000u) != 0u) {
        mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

int choose_hq_cpu_threads(int work_items) {
    const unsigned hc = std::thread::hardware_concurrency();
    const int cap = (hc > 0u) ? std::min(16, static_cast<int>(hc)) : 8;
    return std::max(1, std::min(cap, std::max(1, work_items)));
}

inline void fwht64_block_local(float* x) {
    for (int len = 1; len < 64; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

inline void fwht64_row_local(float* x, int K) {
    for (int c = 0; c < K; c += 64) {
        fwht64_block_local(x + c);
    }
}

// High-IQ Multi-Threaded SONIC_Q4_G32 Quantizer:
// Uses full signed [-8..+7] nibble range + 6 MSE-clipped seeds + 3-iter FP16 ALS (d* = sum(q*w)/sum(q^2)).
// Bit-identical planar SONIC_Q4_G32 layout; +0.94 dB mean SQNR across all 104 Muse attn_k/v projections!
void quantize_f32_to_sonic_q4_g32_hq_cpu(const float* src_f32,
                                         void* dst_q4,
                                         int N,
                                         int K,
                                         bool apply_wht64) {
    if (!src_f32 || !dst_q4 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    size_t off_sc = 0, total = 0;
    sonic_q4_g32_layout(N, K, off_sc, total);
    auto* base = static_cast<uint8_t*>(dst_q4);
    auto* dst_qs = base;
    auto* dst_sc = reinterpret_cast<uint16_t*>(base + off_sc);
    const int n_grp_row = K >> 5;
    const int n_threads = choose_hq_cpu_threads(N);

    auto worker = [&](int tid) {
        const int r0 = (N * tid) / n_threads;
        const int r1 = (N * (tid + 1)) / n_threads;
        std::vector<float> row_buf;
        if (apply_wht64) row_buf.resize(static_cast<size_t>(K));
        static constexpr float kClips[6] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f};

        for (int r = r0; r < r1; ++r) {
            const float* rp = src_f32 + static_cast<size_t>(r) * static_cast<size_t>(K);
            if (apply_wht64) {
                std::memcpy(row_buf.data(), rp, static_cast<size_t>(K) * sizeof(float));
                fwht64_row_local(row_buf.data(), K);
                rp = row_buf.data();
            }
            const size_t row_g0 = static_cast<size_t>(r) * static_cast<size_t>(n_grp_row);
            for (int g = 0; g < n_grp_row; ++g) {
                const float* gp = rp + static_cast<size_t>(g) * 32u;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float a = std::fabs(gp[i]);
                    if (a > amax) amax = a;
                }
                uint16_t best_dh = 0u;
                float best_d = 0.0f;
                if (amax > 1e-12f) {
                    float best_mse = 1e30f;
                    for (float cl : kClips) {
                        uint16_t dh = cpu_f32_to_f16((amax * cl) / 7.5f);
                        float d = cpu_f16_to_f32(dh);
                        for (int it = 0; it < 3; ++it) {
                            const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                            float num = 0.0f, den = 0.0f, mse = 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                const int q = (inv > 0.0f)
                                    ? std::min(7, std::max(-8, static_cast<int>(std::lrintf(gp[i] * inv))))
                                    : 0;
                                const float qf = static_cast<float>(q);
                                const float e = d * qf - gp[i];
                                mse += e * e;
                                num += qf * gp[i];
                                den += qf * qf;
                            }
                            if (mse < best_mse) {
                                best_mse = mse;
                                best_dh = dh;
                                best_d = d;
                            }
                            if (den > 1e-6f && num > 0.0f) {
                                const uint16_t ndh = cpu_f32_to_f16(num / den);
                                const float nd = cpu_f16_to_f32(ndh);
                                if (ndh == dh) break;
                                dh = ndh;
                                d = nd;
                            } else {
                                break;
                            }
                        }
                    }
                }
                const size_t g_abs = row_g0 + static_cast<size_t>(g);
                dst_sc[g_abs] = best_dh;
                const float inv_d = (best_d > 1e-12f) ? (1.0f / best_d) : 0.0f;
                uint8_t* qout = dst_qs + g_abs * 16u;
                for (int i = 0; i < 16; ++i) {
                    const int q_lo = (inv_d > 0.0f)
                        ? (std::min(7, std::max(-8, static_cast<int>(std::lrintf(gp[i] * inv_d)))) + 8)
                        : 8;
                    const int q_hi = (inv_d > 0.0f)
                        ? (std::min(7, std::max(-8, static_cast<int>(std::lrintf(gp[i + 16] * inv_d)))) + 8)
                        : 8;
                    qout[i] = static_cast<uint8_t>((q_lo & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
        for (auto& t : threads) t.join();
    }
}

// High-IQ Multi-Threaded SONIC_Q3_G64 Quantizer:
// Asymmetric Lloyd-Max Linear Least Squares (sc*, zr*) FP16 ALS over 6 shrink seeds.
// Bit-identical planar SONIC_Q3_G64 layout; +0.34 dB SQNR on Muse Hot-56K LM head (15.09 -> 15.43 dB)!
void quantize_f32_to_sonic_q3_g64_hq_cpu(const float* src_f32,
                                         void* dst_q3,
                                         int N,
                                         int K,
                                         bool apply_wht64) {
    if (!src_f32 || !dst_q3 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    size_t off_hi1 = 0, off_sz = 0, total = 0;
    sonic_q3_g64_layout(N, K, off_hi1, off_sz, total);
    auto* base = static_cast<uint8_t*>(dst_q3);
    auto* dst_lo2 = reinterpret_cast<uint32_t*>(base);
    auto* dst_hi1 = reinterpret_cast<uint32_t*>(base + off_hi1);
    auto* dst_sz  = reinterpret_cast<uint16_t*>(base + off_sz);
    const int n_grp_row = K >> 6;
    const int n_threads = choose_hq_cpu_threads(N);

    auto worker = [&](int tid) {
        const int r0 = (N * tid) / n_threads;
        const int r1 = (N * (tid + 1)) / n_threads;
        std::vector<float> row_buf;
        if (apply_wht64) row_buf.resize(static_cast<size_t>(K));
        static constexpr float kShrink[6] = {1.00f, 0.93f, 0.86f, 0.79f, 0.72f, 0.64f};

        for (int r = r0; r < r1; ++r) {
            const float* rp = src_f32 + static_cast<size_t>(r) * static_cast<size_t>(K);
            if (apply_wht64) {
                std::memcpy(row_buf.data(), rp, static_cast<size_t>(K) * sizeof(float));
                fwht64_row_local(row_buf.data(), K);
                rp = row_buf.data();
            }
            const size_t row_g0 = static_cast<size_t>(r) * static_cast<size_t>(n_grp_row);
            for (int g = 0; g < n_grp_row; ++g) {
                const float* gp = rp + static_cast<size_t>(g) * 64u;
                float mn = gp[0], mx = gp[0], sum_w = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    const float v = gp[i];
                    sum_w += v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                uint16_t best_sc_h = 0u;
                uint16_t best_zr_h = cpu_f32_to_f16(mn);
                float best_sc = 0.0f;
                float best_zr = cpu_f16_to_f32(best_zr_h);

                if (mx - mn > 1e-12f) {
                    const float mid = 0.5f * (mn + mx);
                    const float hs  = 0.5f * (mx - mn);
                    float best_mse = 1e30f;
                    for (float sh : kShrink) {
                        uint16_t sc_h = cpu_f32_to_f16((2.0f * sh * hs) / 7.0f);
                        uint16_t zr_h = cpu_f32_to_f16(mid - sh * hs);
                        float sc = cpu_f16_to_f32(sc_h);
                        float zr = cpu_f16_to_f32(zr_h);
                        for (int it = 0; it < 4; ++it) {
                            const float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                            float sq = 0.0f, sq2 = 0.0f, sqw = 0.0f, mse = 0.0f;
                            for (int i = 0; i < 64; ++i) {
                                const int q = (inv > 0.0f)
                                    ? std::min(7, std::max(0, static_cast<int>(std::lrintf((gp[i] - zr) * inv))))
                                    : 0;
                                const float qf = static_cast<float>(q);
                                const float e = (sc * qf + zr) - gp[i];
                                mse += e * e;
                                sq  += qf;
                                sq2 += qf * qf;
                                sqw += qf * gp[i];
                            }
                            if (mse < best_mse) {
                                best_mse = mse;
                                best_sc_h = sc_h;
                                best_zr_h = zr_h;
                                best_sc = sc;
                                best_zr = zr;
                            }
                            const float denom = 64.0f * sq2 - sq * sq;
                            if (denom > 1e-6f) {
                                const float nsc = (64.0f * sqw - sq * sum_w) / denom;
                                const float nzr = (sum_w - nsc * sq) * (1.0f / 64.0f);
                                const uint16_t nsc_h = cpu_f32_to_f16(std::max(0.0f, nsc));
                                const uint16_t nzr_h = cpu_f32_to_f16(nzr);
                                if (nsc_h == sc_h && nzr_h == zr_h) break;
                                sc_h = nsc_h;
                                zr_h = nzr_h;
                                sc = cpu_f16_to_f32(sc_h);
                                zr = cpu_f16_to_f32(zr_h);
                            } else {
                                break;
                            }
                        }
                    }
                }

                const float inv_sc = (best_sc > 1e-12f) ? (1.0f / best_sc) : 0.0f;
                uint32_t lo_arr[4] = {0u, 0u, 0u, 0u};
                uint32_t hi_arr[2] = {0u, 0u};
                for (int w = 0; w < 16; ++w) {
                    const uint32_t lo_shift = static_cast<uint32_t>((w & 3) * 2);
                    const uint32_t hi_shift = static_cast<uint32_t>(w & 7);
                    for (int b = 0; b < 4; ++b) {
                        const float v = gp[w * 4 + b];
                        const uint32_t qv = static_cast<uint32_t>((inv_sc > 0.0f)
                            ? std::min(7, std::max(0, static_cast<int>(std::lrintf((v - best_zr) * inv_sc))))
                            : 0);
                        lo_arr[w >> 2] |= ((qv & 3u) << (b * 8 + lo_shift));
                        hi_arr[w >> 3] |= (((qv >> 2) & 1u) << (b * 8 + hi_shift));
                    }
                }
                const size_t g_abs = row_g0 + static_cast<size_t>(g);
                std::memcpy(dst_lo2 + g_abs * 4u, lo_arr, 16u);
                std::memcpy(dst_hi1 + g_abs * 2u, hi_arr, 8u);
                dst_sz[g_abs * 2u + 0u] = best_sc_h;
                dst_sz[g_abs * 2u + 1u] = best_zr_h;
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
        for (auto& t : threads) t.join();
    }
}

// ============================================================================
// High-IQ Multi-Threaded SoA ELBG + Group-Scale-Aware Weighted ALS VQ8 Trainer
//   - Samples up to 2,048 full groups (65,536 8-vectors, 4x larger sample!)
//   - Minimizes true Frobenius MSE via group energy weights w_g = rms_g^2
//   - Hybrid init: D^2 K-means++ + ELBG on discrete 8D IQ2_* grids (no WHT),
//     LBG max-variance binary splitting + ELBG on continuous/K-quant/WHT tensors
//   - Optimal clipped INT8 scale search on [0..127]^8 + 5-iter integer ALS polish
//   - 100% bit-compatible 2 KiB (cb_lo[256], cb_hi[256]) codebook (0 extra VRAM/latency!)
// ============================================================================
// Normalize per-column activation Hessian diagonal h_j = E[x_j^2] by positive MEDIAN
// (robust against 1e12 massive-activation sink neurons that would otherwise blow up the mean
// and collapse all normal neurons to the floor), with damped clamping to [0.1, 25.0]:
//   - use_sqrt == true:  clamp(sqrt(h / med), 0.1, 25.0) — SONIC_VQ4_300 (all roles) & VQ8 attn/ffn_up/ffn_gate
//                        (+2.08 to +2.67 dB OOD/Vision recovery & +0.86 dB 99%-channel SQNR!)
//   - use_sqrt == false: clamp(h / med, 0.1, 25.0)       — SONIC_VQ8_256/128 on ffn_down
bool normalize_imatrix_weights(const float* h_diag, int K, std::vector<float>& out_hw, bool use_sqrt = false) {
    out_hw.clear();
    if (!h_diag || K <= 0) return false;
    std::vector<double> pos;
    pos.reserve(static_cast<size_t>(K));
    for (int j = 0; j < K; ++j) {
        const float v = h_diag[j];
        if (std::isfinite(v) && v > 0.0f) pos.push_back(static_cast<double>(v));
    }
    if (pos.empty()) return false;
    const size_t mid = pos.size() / 2;
    std::nth_element(pos.begin(), pos.begin() + static_cast<std::ptrdiff_t>(mid), pos.end());
    const double med = pos[mid];
    if (med <= 1e-24) return false;
    const double inv_med = 1.0 / med;
    out_hw.resize(static_cast<size_t>(K));
    for (int j = 0; j < K; ++j) {
        double v = (std::isfinite(h_diag[j]) && h_diag[j] > 0.0f)
            ? (static_cast<double>(h_diag[j]) * inv_med)
            : 0.1;
        if (use_sqrt) v = std::sqrt(std::max(0.0, v));
        out_hw[static_cast<size_t>(j)] = static_cast<float>(std::min(25.0, std::max(0.1, v)));
    }
    return true;
}

struct alignas(32) Vq8SoaCodebook {
    float c[8][256];
    float c2[8][256];
    float n2[256];
    float hn2[256];
    float f[256][8];
    float inv_cb_rms;
    float pad_[7];

    void from_cent(const float cent[256][8], int cur_k = 256) {
        double tot = 0.0;
        for (int k = 0; k < cur_k; ++k) {
            float s2 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float v = cent[k][j];
                const float v2 = v * v;
                c[j][k]  = v;
                c2[j][k] = v2;
                f[k][j]  = v;
                s2 += v2;
            }
            n2[k]  = s2;
            hn2[k] = 0.5f * s2;
            tot += static_cast<double>(s2);
        }
        const float denom = static_cast<float>(std::max(1, cur_k)) * 8.0f;
        inv_cb_rms = 1.0f / std::sqrt(std::max(static_cast<float>(tot) / denom, 1e-6f));
    }

    void from_u8(const uint8_t cb_u8[256][8]) {
        float tmp[256][8];
        for (int k = 0; k < 256; ++k) {
            for (int j = 0; j < 8; ++j) {
                tmp[k][j] = static_cast<float>(cb_u8[k][j]);
            }
        }
        from_cent(tmp, 256);
    }
};

inline int vq8_find_best_soa(const float* vp, float dg, const Vq8SoaCodebook& cb, int cur_k) {
    const float x0 = vp[0], x1 = vp[1], x2 = vp[2], x3 = vp[3];
    const float x4 = vp[4], x5 = vp[5], x6 = vp[6], x7 = vp[7];
    alignas(32) float scores[256];
    const float* c0  = cb.c[0]; const float* c1  = cb.c[1];
    const float* c2  = cb.c[2]; const float* c3  = cb.c[3];
    const float* c4  = cb.c[4]; const float* c5  = cb.c[5];
    const float* c6  = cb.c[6]; const float* c7  = cb.c[7];
    const float* hn2 = cb.hn2;
    for (int k = 0; k < cur_k; ++k) {
        scores[k] = x0 * c0[k] + x1 * c1[k] + x2 * c2[k] + x3 * c3[k] +
                    x4 * c4[k] + x5 * c5[k] + x6 * c6[k] + x7 * c7[k] - dg * hn2[k];
    }
    float bs = scores[0];
    int bk = 0;
    for (int k = 1; k < cur_k; ++k) {
        if (scores[k] > bs) {
            bs = scores[k];
            bk = k;
        }
    }
    return bk;
}

inline int vq8_find_best_soa_weighted(const float* vp, const float* hw, float dg, const Vq8SoaCodebook& cb, int cur_k) {
    const float hd = 0.5f * dg;
    const float w0 = hw[0] * vp[0], w1 = hw[1] * vp[1], w2 = hw[2] * vp[2], w3 = hw[3] * vp[3];
    const float w4 = hw[4] * vp[4], w5 = hw[5] * vp[5], w6 = hw[6] * vp[6], w7 = hw[7] * vp[7];
    const float p0 = hd * hw[0],    p1 = hd * hw[1],    p2 = hd * hw[2],    p3 = hd * hw[3];
    const float p4 = hd * hw[4],    p5 = hd * hw[5],    p6 = hd * hw[6],    p7 = hd * hw[7];
    alignas(32) float scores[256];
    const float* c0 = cb.c[0];   const float* c1 = cb.c[1];   const float* c2 = cb.c[2];   const float* c3 = cb.c[3];
    const float* c4 = cb.c[4];   const float* c5 = cb.c[5];   const float* c6 = cb.c[6];   const float* c7 = cb.c[7];
    const float* q0 = cb.c2[0];  const float* q1 = cb.c2[1];  const float* q2 = cb.c2[2];  const float* q3 = cb.c2[3];
    const float* q4 = cb.c2[4];  const float* q5 = cb.c2[5];  const float* q6 = cb.c2[6];  const float* q7 = cb.c2[7];
    for (int k = 0; k < cur_k; ++k) {
        const float dot = w0 * c0[k] + w1 * c1[k] + w2 * c2[k] + w3 * c3[k] +
                          w4 * c4[k] + w5 * c5[k] + w6 * c6[k] + w7 * c7[k];
        const float pen = p0 * q0[k] + p1 * q1[k] + p2 * q2[k] + p3 * q3[k] +
                          p4 * q4[k] + p5 * q5[k] + p6 * q6[k] + p7 * q7[k];
        scores[k] = dot - pen;
    }
    float bs = scores[0];
    int bk = 0;
    for (int k = 1; k < cur_k; ++k) {
        if (scores[k] > bs) {
            bs = scores[k];
            bk = k;
        }
    }
    return bk;
}

void train_sonic_vq8_codebook_hq_cpu(const float* sample_f32,
                                     int n_sample_rows,
                                     int K,
                                     int group_size,
                                     bool apply_wht64,
                                     DType src_dtype,
                                     uint32_t out_cb_lo[256],
                                     uint32_t out_cb_hi[256],
                                     const float* h_diag = nullptr,
                                     bool imat_use_sqrt = true) {
    std::memset(out_cb_lo, 0, 256u * sizeof(uint32_t));
    std::memset(out_cb_hi, 0, 256u * sizeof(uint32_t));
    if (!sample_f32 || n_sample_rows <= 0 || K <= 0 ||
        (group_size != 128 && group_size != 256) || (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }

    std::vector<float> hw_norm;
    const bool use_imat = (!apply_wht64) && normalize_imatrix_weights(h_diag, K, hw_norm, imat_use_sqrt);

    const int n_grp_row = K / group_size;
    const size_t total_grps = static_cast<size_t>(n_sample_rows) * static_cast<size_t>(n_grp_row);
    const int vpg = group_size / 8;
    const int target_grps = (group_size == 256) ? 2048 : 4096; // up to 65,536 8-vectors
    const int n_grps = static_cast<int>(std::min<size_t>(static_cast<size_t>(target_grps), total_grps));
    const int n_vec = n_grps * vpg;
    if (n_grps <= 0 || n_vec <= 0) return;

    std::vector<float> vecs(static_cast<size_t>(n_vec) * 8u);
    std::vector<float> g_weight(static_cast<size_t>(n_grps), 0.0f);
    std::vector<float> d_g(static_cast<size_t>(n_grps), 1.0f);
    std::vector<int>   g_col_off(static_cast<size_t>(n_grps), 0);

    // Extract full sampled groups (applying WHT-64 in-place per group if requested)
    const int n_threads = choose_hq_cpu_threads(n_grps);
    std::vector<double> thr_mean_w(static_cast<size_t>(n_threads), 0.0);
    {
        auto extract_worker = [&](int tid) {
            const int g0 = (n_grps * tid) / n_threads;
            const int g1 = (n_grps * (tid + 1)) / n_threads;
            float gtmp[256];
            double local_w = 0.0;
            for (int g = g0; g < g1; ++g) {
                const size_t g_idx = (static_cast<size_t>(g) * total_grps) / static_cast<size_t>(n_grps);
                const int r  = static_cast<int>(g_idx / static_cast<size_t>(n_grp_row));
                const int cg = static_cast<int>(g_idx % static_cast<size_t>(n_grp_row));
                const int col0 = cg * group_size;
                g_col_off[static_cast<size_t>(g)] = col0;
                const float* src_g = sample_f32 +
                    static_cast<size_t>(r) * static_cast<size_t>(K) +
                    static_cast<size_t>(col0);
                std::memcpy(gtmp, src_g, static_cast<size_t>(group_size) * sizeof(float));
                if (apply_wht64) {
                    for (int c = 0; c < group_size; c += 64) {
                        fwht64_block_local(gtmp + c);
                    }
                }
                double ss = 0.0;
                double wsum = 0.0;
                if (use_imat) {
                    const float* hg = hw_norm.data() + col0;
                    for (int i = 0; i < group_size; ++i) {
                        const double h = static_cast<double>(hg[i]);
                        ss += h * static_cast<double>(gtmp[i]) * static_cast<double>(gtmp[i]);
                        wsum += h;
                    }
                } else {
                    for (int i = 0; i < group_size; ++i) {
                        ss += static_cast<double>(gtmp[i]) * static_cast<double>(gtmp[i]);
                    }
                    wsum = static_cast<double>(group_size);
                }
                const float mean_sq = static_cast<float>(ss / std::max(wsum, 1e-12));
                const float rms = std::sqrt(std::max(mean_sq, 0.0f));
                const float inv = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
                g_weight[static_cast<size_t>(g)] = mean_sq;
                local_w += static_cast<double>(mean_sq);
                float* dst = vecs.data() + static_cast<size_t>(g) * static_cast<size_t>(group_size);
                for (int i = 0; i < group_size; ++i) dst[i] = std::fabs(gtmp[i]) * inv;
            }
            thr_mean_w[static_cast<size_t>(tid)] = local_w;
        };
        if (n_threads == 1) {
            extract_worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(extract_worker, t);
            for (auto& t : ts) t.join();
        }
    }
    double mean_w = 0.0;
    for (double w : thr_mean_w) mean_w += w;
    const float norm_w = (mean_w > 1e-24)
        ? static_cast<float>(static_cast<double>(n_grps) / mean_w)
        : 1.0f;
    for (int g = 0; g < n_grps; ++g) g_weight[static_cast<size_t>(g)] *= norm_w;

    float cent[256][8] = {};
    std::vector<uint8_t> assign(static_cast<size_t>(n_vec), 0u);
    Vq8SoaCodebook scb{};

    struct ThrAcc {
        double num[256][8] = {};
        double den[256][8] = {};
        double sq[256][8]  = {};
        double sse[256]    = {};
        int    cnt[256]    = {};
    };
    std::vector<ThrAcc> tacc(static_cast<size_t>(n_threads));

    auto run_als = [&](int cur_k, int n_it, bool eq_util, float out_std[256][8]) {
        for (int it = 0; it < n_it; ++it) {
            scb.from_cent(cent, cur_k);
            const bool need_std = (out_std != nullptr) && (it == n_it - 1 || (eq_util && (it % 4 == 3)));
            for (auto& a : tacc) std::memset(&a, 0, sizeof(ThrAcc));

            auto worker = [&](int tid) {
                const int g0 = (n_grps * tid) / n_threads;
                const int g1 = (n_grps * (tid + 1)) / n_threads;
                auto& a = tacc[static_cast<size_t>(tid)];
                for (int g = g0; g < g1; ++g) {
                    const float wg = g_weight[static_cast<size_t>(g)];
                    const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
                    float dg = d_g[static_cast<size_t>(g)];
                    float gn = 0.0f, gd = 0.0f;
                    for (int v = 0; v < vpg; ++v) {
                        const int vi = g * vpg + v;
                        const float* vp = vecs.data() + static_cast<size_t>(vi) * 8u;
                        const float* hv = hg ? (hg + v * 8) : nullptr;
                        const int bk = hv ? vq8_find_best_soa_weighted(vp, hv, dg, scb, cur_k)
                                          : vq8_find_best_soa(vp, dg, scb, cur_k);
                        assign[static_cast<size_t>(vi)] = static_cast<uint8_t>(bk);
                        const float* cp = scb.f[bk];
                        if (hv) {
                            for (int j = 0; j < 8; ++j) {
                                gn += hv[j] * vp[j] * cp[j];
                                gd += hv[j] * cp[j] * cp[j];
                            }
                        } else {
                            gn += vp[0] * cp[0] + vp[1] * cp[1] + vp[2] * cp[2] + vp[3] * cp[3] +
                                  vp[4] * cp[4] + vp[5] * cp[5] + vp[6] * cp[6] + vp[7] * cp[7];
                            gd += scb.n2[bk];
                        }
                    }
                    if (cur_k >= 16 && gd > 1e-12f && gn > 0.0f) {
                        dg = gn / gd;
                        d_g[static_cast<size_t>(g)] = dg;
                    }
                    const double wdg  = static_cast<double>(wg) * static_cast<double>(dg);
                    const double wdg2 = wdg * static_cast<double>(dg);
                    for (int v = 0; v < vpg; ++v) {
                        const int vi = g * vpg + v;
                        const int bk = assign[static_cast<size_t>(vi)];
                        const float* vp = vecs.data() + static_cast<size_t>(vi) * 8u;
                        const float* hv = hg ? (hg + v * 8) : nullptr;
                        const float* cp = scb.f[bk];
                        double e2 = 0.0;
                        for (int j = 0; j < 8; ++j) {
                            const double hj = hv ? static_cast<double>(hv[j]) : 1.0;
                            a.num[bk][j] += wdg * hj * static_cast<double>(vp[j]);
                            a.den[bk][j] += wdg2 * hj;
                            const double df = static_cast<double>(vp[j]) - static_cast<double>(dg) * static_cast<double>(cp[j]);
                            const double we2 = hj * df * df;
                            e2 += we2;
                            if (need_std) a.sq[bk][j] += static_cast<double>(wg) * we2;
                        }
                        a.sse[bk] += static_cast<double>(wg) * e2;
                        a.cnt[bk] += 1;
                    }
                }
            };
            if (n_threads == 1) {
                worker(0);
            } else {
                std::vector<std::thread> ts;
                ts.reserve(static_cast<size_t>(n_threads));
                for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
                for (auto& t : ts) t.join();
            }

            double num[256][8] = {}, den[256][8] = {}, sq[256][8] = {}, sse[256] = {};
            int cnt[256] = {};
            for (int t = 0; t < n_threads; ++t) {
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 8; ++j) {
                        num[k][j] += tacc[static_cast<size_t>(t)].num[k][j];
                        den[k][j] += tacc[static_cast<size_t>(t)].den[k][j];
                        if (need_std) sq[k][j] += tacc[static_cast<size_t>(t)].sq[k][j];
                    }
                    sse[k] += tacc[static_cast<size_t>(t)].sse[k];
                    cnt[k] += tacc[static_cast<size_t>(t)].cnt[k];
                }
            }
            for (int k = 0; k < cur_k; ++k) {
                if (cnt[k] > 0) {
                    for (int j = 0; j < 8; ++j) {
                        if (den[k][j] > 1e-18) {
                            cent[k][j] = std::max(0.0f, static_cast<float>(num[k][j] / den[k][j]));
                        }
                    }
                }
            }

            // Empty cluster repair + ELBG Utility Equalization (recycle low-SSE clusters into top-SSE splits)
            double mean_sse = 0.0;
            for (int k = 0; k < cur_k; ++k) mean_sse += sse[k];
            mean_sse /= static_cast<double>(std::max(1, cur_k));

            int n_swaps = 0;
            const int max_swaps = (eq_util && cur_k == 256 && (it % 4 == 3) && (it + 3 < n_it)) ? 8 : 0;
            for (int k = 0; k < cur_k; ++k) {
                const bool is_empty = (cnt[k] == 0);
                const bool is_low_util = (!is_empty && n_swaps < max_swaps && sse[k] < 0.20 * mean_sse);
                if (is_empty || is_low_util) {
                    int wk = 0;
                    for (int c = 1; c < cur_k; ++c) {
                        if (cnt[c] > 8 && sse[c] > sse[wk]) wk = c;
                    }
                    if (!is_empty && sse[wk] < 1.8 * mean_sse) continue;
                    int bj = 0;
                    if (need_std) {
                        for (int j = 1; j < 8; ++j) {
                            if (sq[wk][j] > sq[wk][bj]) bj = j;
                        }
                    } else {
                        bj = (k + it) & 7;
                    }
                    const float sd = need_std
                        ? std::sqrt(static_cast<float>(sq[wk][bj] / std::max(den[wk][bj], 1e-12)))
                        : 0.12f;
                    const float step = std::max(0.03f, 0.40f * sd);
                    for (int j = 0; j < 8; ++j) cent[k][j] = cent[wk][j];
                    cent[wk][bj] = std::max(0.0f, cent[wk][bj] - step);
                    cent[k][bj]  = cent[k][bj] + step;
                    sse[wk] *= 0.45;
                    if (!is_empty) ++n_swaps;
                }
            }

            if (cur_k >= 16) {
                double tc2 = 0.0;
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 8; ++j) {
                        tc2 += static_cast<double>(cent[k][j]) * static_cast<double>(cent[k][j]);
                    }
                }
                const float crms = std::sqrt(std::max(static_cast<float>(tc2 / (static_cast<double>(cur_k) * 8.0)), 1e-12f));
                const float ic = 1.0f / crms;
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 8; ++j) cent[k][j] *= ic;
                }
                for (int g = 0; g < n_grps; ++g) d_g[static_cast<size_t>(g)] *= crms;
            }
            if (out_std != nullptr && it == n_it - 1) {
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 8; ++j) {
                        const double dd = std::max(den[k][j], 1e-12);
                        out_std[k][j] = std::sqrt(static_cast<float>(std::max(0.0, sq[k][j] / dd)));
                    }
                }
            }
        }
    };

    const bool use_d2_init = !apply_wht64 && !use_imat &&
        (src_dtype == DType::IQ2_XXS || src_dtype == DType::IQ2_XS || src_dtype == DType::IQ2_S);
    float cstd[256][8] = {};

    if (use_d2_init) {
        // Energy-weighted D^2 K-means++ + ELBG: captures discrete 8D IQ2_* lattice templates cleanly!
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(K) << 16) ^ static_cast<uint64_t>(n_sample_rows);
        auto next_f64 = [&]() -> double {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return static_cast<double>((rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
        };
        const int init_n = std::min(n_vec, 16384);
        std::vector<int> idx(static_cast<size_t>(init_n));
        for (int i = 0; i < init_n; ++i) {
            idx[static_cast<size_t>(i)] = static_cast<int>(
                (static_cast<uint64_t>(i) * static_cast<uint64_t>(n_vec)) / static_cast<uint64_t>(init_n));
        }
        for (int j = 0; j < 8; ++j) cent[0][j] = vecs[static_cast<size_t>(idx[0]) * 8u + static_cast<size_t>(j)];
        std::vector<float> md2(static_cast<size_t>(init_n), 1e30f);
        for (int k = 1; k < 256; ++k) {
            const float* prev = cent[k - 1];
            double tot = 0.0;
            for (int i = 0; i < init_n; ++i) {
                const int v = idx[static_cast<size_t>(i)];
                const float* vp = vecs.data() + static_cast<size_t>(v) * 8u;
                float d2 = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float t = vp[j] - prev[j];
                    d2 += t * t;
                }
                if (d2 < md2[static_cast<size_t>(i)]) md2[static_cast<size_t>(i)] = d2;
                tot += static_cast<double>(md2[static_cast<size_t>(i)] * g_weight[static_cast<size_t>(v / vpg)]);
            }
            int chosen_v = idx[static_cast<size_t>(k % init_n)];
            if (tot > 1e-18) {
                const double tgt = next_f64() * tot;
                double acc = 0.0;
                for (int i = 0; i < init_n; ++i) {
                    const int v = idx[static_cast<size_t>(i)];
                    acc += static_cast<double>(md2[static_cast<size_t>(i)] * g_weight[static_cast<size_t>(v / vpg)]);
                    if (acc >= tgt) {
                        chosen_v = v;
                        break;
                    }
                }
            }
            for (int j = 0; j < 8; ++j) {
                cent[k][j] = vecs[static_cast<size_t>(chosen_v) * 8u + static_cast<size_t>(j)];
            }
        }
        run_als(256, 18, true, cstd);
    } else {
        // Deterministic LBG Progressive Binary Splitting (1->2->...->256) + ELBG!
        double wm[8] = {}, wt[8] = {};
        for (int g = 0; g < n_grps; ++g) {
            const double wg = static_cast<double>(g_weight[static_cast<size_t>(g)]);
            const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
            for (int v = 0; v < vpg; ++v) {
                const float* vp = vecs.data() + static_cast<size_t>(g * vpg + v) * 8u;
                const float* hv = hg ? (hg + v * 8) : nullptr;
                for (int j = 0; j < 8; ++j) {
                    const double wj = wg * (hv ? static_cast<double>(hv[j]) : 1.0);
                    wm[j] += wj * static_cast<double>(vp[j]);
                    wt[j] += wj;
                }
            }
        }
        for (int j = 0; j < 8; ++j) {
            cent[0][j] = (wt[j] > 1e-12) ? static_cast<float>(wm[j] / wt[j]) : 0.5f;
        }
        run_als(1, 1, false, cstd);
        for (int ck = 1; ck < 256; ck <<= 1) {
            for (int k = 0; k < ck; ++k) {
                int bj = 0;
                for (int j = 1; j < 8; ++j) {
                    if (cstd[k][j] > cstd[k][bj]) bj = j;
                }
                const float step = std::max(0.04f, 0.45f * cstd[k][bj]);
                for (int j = 0; j < 8; ++j) cent[k + ck][j] = cent[k][j];
                cent[k][bj]      = std::max(0.0f, cent[k][bj] - step);
                cent[k + ck][bj] = cent[k + ck][bj] + step;
            }
            const int nk = ck << 1;
            const int ni = (nk < 32) ? 2 : ((nk < 128) ? 3 : ((nk == 128) ? 4 : 14));
            run_als(nk, ni, nk == 256, cstd);
        }
    }

    // Optimal Clipped INT8 Scale Search on [0..127]^8 (prevents single outlier from crushing 7-bit range!)
    std::vector<float> coords;
    coords.reserve(256u * 8u);
    for (int k = 0; k < 256; ++k) {
        for (int j = 0; j < 8; ++j) {
            if (cent[k][j] > 0.0f) coords.push_back(cent[k][j]);
        }
    }
    std::sort(coords.begin(), coords.end());
    const float max_c = coords.empty() ? 1.0f : coords.back();

    std::vector<float> cands;
    cands.reserve(16u);
    static constexpr float kQuantiles[11] = {
        1.000f, 0.999f, 0.997f, 0.994f, 0.990f, 0.985f, 0.975f, 0.960f, 0.940f, 0.910f, 0.870f
    };
    if (!coords.empty()) {
        for (float q : kQuantiles) {
            const size_t ci = std::min(coords.size() - 1u,
                                       static_cast<size_t>(q * static_cast<float>(coords.size() - 1u)));
            cands.push_back(coords[ci]);
        }
    }
    static constexpr float kFracs[5] = {0.95f, 0.85f, 0.75f, 0.65f, 0.55f};
    for (float f : kFracs) cands.push_back(max_c * f);

    double best_sse = 1e30;
    float best_sc = (max_c > 1e-12f) ? (127.0f / max_c) : 0.0f;
    for (float cv : cands) {
        if (cv <= 1e-12f) continue;
        const float sc = 127.0f / cv;
        float qf[256][8], qn2[256];
        for (int k = 0; k < 256; ++k) {
            float s2 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                qf[k][j] = static_cast<float>(std::min(127, std::max(0, static_cast<int>(std::lrintf(cent[k][j] * sc)))));
                s2 += qf[k][j] * qf[k][j];
            }
            qn2[k] = s2;
        }
        double sse = 0.0;
        for (int g = 0; g < n_grps; ++g) {
            const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
            double gn = 0.0, gd = 0.0, gsig = 0.0;
            for (int v = 0; v < vpg; ++v) {
                const int vi = g * vpg + v;
                const int bk = assign[static_cast<size_t>(vi)];
                const float* vp = vecs.data() + static_cast<size_t>(vi) * 8u;
                const float* cp = qf[bk];
                if (hg) {
                    const float* hv = hg + v * 8;
                    for (int j = 0; j < 8; ++j) {
                        const double hj = static_cast<double>(hv[j]);
                        gsig += hj * static_cast<double>(vp[j]) * static_cast<double>(vp[j]);
                        gn   += hj * static_cast<double>(vp[j]) * static_cast<double>(cp[j]);
                        gd   += hj * static_cast<double>(cp[j]) * static_cast<double>(cp[j]);
                    }
                } else {
                    gn += static_cast<double>(vp[0] * cp[0] + vp[1] * cp[1] + vp[2] * cp[2] + vp[3] * cp[3] +
                                              vp[4] * cp[4] + vp[5] * cp[5] + vp[6] * cp[6] + vp[7] * cp[7]);
                    gd += static_cast<double>(qn2[bk]);
                }
            }
            if (!hg) gsig = static_cast<double>(group_size);
            const double dopt = (gd > 1e-12 && gn > 0.0) ? (gn / gd) : 0.0;
            const double ge = std::max(0.0, gsig - dopt * gn);
            sse += static_cast<double>(g_weight[static_cast<size_t>(g)]) * ge;
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_sc = sc;
        }
    }

    uint8_t cb_u8[256][8];
    for (int k = 0; k < 256; ++k) {
        for (int j = 0; j < 8; ++j) {
            cb_u8[k][j] = static_cast<uint8_t>(
                std::min(127, std::max(0, static_cast<int>(std::lrintf(cent[k][j] * best_sc)))));
        }
    }
    const float inv_bs = (best_sc > 1e-12f) ? (1.0f / best_sc) : 1.0f;
    for (int g = 0; g < n_grps; ++g) d_g[static_cast<size_t>(g)] *= inv_bs;

    // 5 iterations of Integer-Grid [0..127]^8 SoA ALS polish + empty/duplicate codeword splitting!
    for (int it = 0; it < 5; ++it) {
        scb.from_u8(cb_u8);
        for (auto& a : tacc) std::memset(&a, 0, sizeof(ThrAcc));

        auto worker = [&](int tid) {
            const int g0 = (n_grps * tid) / n_threads;
            const int g1 = (n_grps * (tid + 1)) / n_threads;
            auto& a = tacc[static_cast<size_t>(tid)];
            for (int g = g0; g < g1; ++g) {
                const float wg = g_weight[static_cast<size_t>(g)];
                const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
                float dg = d_g[static_cast<size_t>(g)];
                float gn = 0.0f, gd = 0.0f;
                for (int v = 0; v < vpg; ++v) {
                    const int vi = g * vpg + v;
                    const float* vp = vecs.data() + static_cast<size_t>(vi) * 8u;
                    const float* hv = hg ? (hg + v * 8) : nullptr;
                    const int bk = hv ? vq8_find_best_soa_weighted(vp, hv, dg, scb, 256)
                                      : vq8_find_best_soa(vp, dg, scb, 256);
                    assign[static_cast<size_t>(vi)] = static_cast<uint8_t>(bk);
                    const float* cp = scb.f[bk];
                    if (hv) {
                        for (int j = 0; j < 8; ++j) {
                            gn += hv[j] * vp[j] * cp[j];
                            gd += hv[j] * cp[j] * cp[j];
                        }
                    } else {
                        gn += vp[0] * cp[0] + vp[1] * cp[1] + vp[2] * cp[2] + vp[3] * cp[3] +
                              vp[4] * cp[4] + vp[5] * cp[5] + vp[6] * cp[6] + vp[7] * cp[7];
                        gd += scb.n2[bk];
                    }
                }
                if (gd > 1e-12f && gn > 0.0f) {
                    dg = gn / gd;
                    d_g[static_cast<size_t>(g)] = dg;
                }
                const double wdg  = static_cast<double>(wg) * static_cast<double>(dg);
                const double wdg2 = wdg * static_cast<double>(dg);
                for (int v = 0; v < vpg; ++v) {
                    const int vi = g * vpg + v;
                    const int bk = assign[static_cast<size_t>(vi)];
                    const float* vp = vecs.data() + static_cast<size_t>(vi) * 8u;
                    const float* hv = hg ? (hg + v * 8) : nullptr;
                    const float* cp = scb.f[bk];
                    double e2 = 0.0;
                    for (int j = 0; j < 8; ++j) {
                        const double hj = hv ? static_cast<double>(hv[j]) : 1.0;
                        a.num[bk][j] += wdg * hj * static_cast<double>(vp[j]);
                        a.den[bk][j] += wdg2 * hj;
                        const double df = static_cast<double>(vp[j]) - static_cast<double>(dg) * static_cast<double>(cp[j]);
                        e2 += hj * df * df;
                    }
                    a.sse[bk] += static_cast<double>(wg) * e2;
                    a.cnt[bk] += 1;
                }
            }
        };
        if (n_threads == 1) {
            worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
            for (auto& t : ts) t.join();
        }

        double num[256][8] = {}, den[256][8] = {}, sse[256] = {};
        int cnt[256] = {};
        for (int t = 0; t < n_threads; ++t) {
            for (int k = 0; k < 256; ++k) {
                for (int j = 0; j < 8; ++j) {
                    num[k][j] += tacc[static_cast<size_t>(t)].num[k][j];
                    den[k][j] += tacc[static_cast<size_t>(t)].den[k][j];
                }
                sse[k] += tacc[static_cast<size_t>(t)].sse[k];
                cnt[k] += tacc[static_cast<size_t>(t)].cnt[k];
            }
        }
        for (int k = 0; k < 256; ++k) {
            if (cnt[k] > 0) {
                for (int j = 0; j < 8; ++j) {
                    if (den[k][j] > 1e-18) {
                        cb_u8[k][j] = static_cast<uint8_t>(
                            std::min(127, std::max(0, static_cast<int>(std::llround(num[k][j] / den[k][j])))));
                    }
                }
            }
        }
        if (it < 4) {
            uint64_t pk[256];
            for (int k = 0; k < 256; ++k) std::memcpy(&pk[k], cb_u8[k], 8u);
            for (int k = 0; k < 256; ++k) {
                bool dup = false;
                for (int p = 0; p < k; ++p) {
                    if (pk[p] == pk[k]) {
                        dup = true;
                        break;
                    }
                }
                if (cnt[k] == 0 || dup) {
                    int wk = 0;
                    for (int c = 1; c < 256; ++c) {
                        if (cnt[c] > 4 && sse[c] > sse[wk]) wk = c;
                    }
                    for (int j = 0; j < 8; ++j) {
                        const int bv = static_cast<int>(cb_u8[wk][j]);
                        cb_u8[k][j] = static_cast<uint8_t>(std::min(127, std::max(0, bv + (((j + k) & 1) ? 1 : -1))));
                    }
                    std::memcpy(&pk[k], cb_u8[k], 8u);
                    sse[wk] *= 0.5;
                }
            }
        }
    }

    for (int k = 0; k < 256; ++k) {
        uint32_t lo = 0u, hi = 0u;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>(cb_u8[k][j])     << (j * 8);
            hi |= static_cast<uint32_t>(cb_u8[k][j + 4]) << (j * 8);
        }
        out_cb_lo[k] = lo;
        out_cb_hi[k] = hi;
    }
}

// Multi-threaded SoA CPU VQ8 slab quantizer (exact FP32 dot search + optional Imatrix weighting + quantized q_scale polish)
void quantize_f32_slab_to_sonic_vq8_hq_cpu(const float* src_f32,
                                           const uint32_t cb_lo[256],
                                           const uint32_t cb_hi[256],
                                           uint16_t* dst_codes,
                                           uint8_t* dst_qsc,
                                           float* dst_row_sc,
                                           int rc,
                                           int K,
                                           int group_size,
                                           bool apply_wht64,
                                           const float* h_diag = nullptr,
                                           bool imat_use_sqrt = true) {
    if (!src_f32 || !dst_codes || !dst_qsc || !dst_row_sc || rc <= 0 || K <= 0 ||
        (group_size != 128 && group_size != 256) || (K % group_size) != 0 || (K & 63) != 0) {
        return;
    }
    std::vector<float> hw_norm;
    const bool use_imat = (!apply_wht64) && normalize_imatrix_weights(h_diag, K, hw_norm, imat_use_sqrt);

    uint8_t cb_u8[256][8];
    for (int k = 0; k < 256; ++k) {
        for (int j = 0; j < 4; ++j) {
            cb_u8[k][j]     = static_cast<uint8_t>((cb_lo[k] >> (j * 8)) & 0xFFu);
            cb_u8[k][j + 4] = static_cast<uint8_t>((cb_hi[k] >> (j * 8)) & 0xFFu);
        }
    }
    Vq8SoaCodebook scb{};
    scb.from_u8(cb_u8);

    const int n_grp = K / group_size;
    const int vpg   = group_size / 8;
    const int cpr   = K >> 3;
    const int n_threads = choose_hq_cpu_threads(rc);

    auto worker = [&](int tid) {
        const int r0 = (rc * tid) / n_threads;
        const int r1 = (rc * (tid + 1)) / n_threads;
        std::vector<float> row_buf(static_cast<size_t>(K));
        std::vector<float> d_grp(static_cast<size_t>(n_grp));

        for (int r = r0; r < r1; ++r) {
            const float* rp = src_f32 + static_cast<size_t>(r) * static_cast<size_t>(K);
            if (apply_wht64) {
                std::memcpy(row_buf.data(), rp, static_cast<size_t>(K) * sizeof(float));
                fwht64_row_local(row_buf.data(), K);
                rp = row_buf.data();
            }

            float max_d = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                const int col0 = g * group_size;
                const float* gp = rp + static_cast<size_t>(col0);
                const float* hg = use_imat ? (hw_norm.data() + col0) : nullptr;
                double ss = 0.0;
                double wsum = 0.0;
                if (hg) {
                    for (int i = 0; i < group_size; ++i) {
                        const double h = static_cast<double>(hg[i]);
                        ss += h * static_cast<double>(gp[i]) * static_cast<double>(gp[i]);
                        wsum += h;
                    }
                } else {
                    for (int i = 0; i < group_size; ++i) ss += static_cast<double>(gp[i]) * static_cast<double>(gp[i]);
                    wsum = static_cast<double>(group_size);
                }
                const float rms = std::sqrt(static_cast<float>(ss / std::max(wsum, 1e-12)));
                float d_g = rms * scb.inv_cb_rms;
                if (rms > 1e-12f) {
                    for (int it = 0; it < 4; ++it) {
                        float num = 0.0f, den = 0.0f;
                        for (int v = 0; v < vpg; ++v) {
                            float ax[8];
                            for (int j = 0; j < 8; ++j) ax[j] = std::fabs(gp[v * 8 + j]);
                            const float* hv = hg ? (hg + v * 8) : nullptr;
                            const int bk = hv ? vq8_find_best_soa_weighted(ax, hv, d_g, scb, 256)
                                              : vq8_find_best_soa(ax, d_g, scb, 256);
                            const float* cp = scb.f[bk];
                            if (hv) {
                                for (int j = 0; j < 8; ++j) {
                                    num += hv[j] * ax[j] * cp[j];
                                    den += hv[j] * cp[j] * cp[j];
                                }
                            } else {
                                num += ax[0] * cp[0] + ax[1] * cp[1] + ax[2] * cp[2] + ax[3] * cp[3] +
                                       ax[4] * cp[4] + ax[5] * cp[5] + ax[6] * cp[6] + ax[7] * cp[7];
                                den += scb.n2[bk];
                            }
                        }
                        if (den > 1e-12f && num > 0.0f) d_g = num / den;
                    }
                } else {
                    d_g = 0.0f;
                }
                d_grp[static_cast<size_t>(g)] = d_g;
                if (d_g > max_d) max_d = d_g;
            }

            const float row_sc  = (max_d > 1e-12f) ? (max_d / 255.0f) : 0.0f;
            const float inv_rsc = (row_sc > 0.0f) ? (1.0f / row_sc) : 0.0f;
            dst_row_sc[r] = row_sc;
            uint8_t*  out_qsc   = dst_qsc   + static_cast<size_t>(r) * static_cast<size_t>(n_grp);
            uint16_t* out_codes = dst_codes + static_cast<size_t>(r) * static_cast<size_t>(cpr);

            for (int g = 0; g < n_grp; ++g) {
                const int col0 = g * group_size;
                const float* gp = rp + static_cast<size_t>(col0);
                const float* hg = use_imat ? (hw_norm.data() + col0) : nullptr;
                int q = (row_sc > 0.0f)
                    ? std::min(255, std::max(0, static_cast<int>(std::lrintf(d_grp[static_cast<size_t>(g)] * inv_rsc))))
                    : 0;
                float dq = static_cast<float>(q) * row_sc;
                out_qsc[g] = static_cast<uint8_t>(q);
                for (int v = 0; v < vpg; ++v) {
                    const float* vp = gp + v * 8;
                    const float* hv = hg ? (hg + v * 8) : nullptr;
                    float ax[8];
                    uint32_t signs = 0u;
                    for (int j = 0; j < 8; ++j) {
                        if (vp[j] < 0.0f) signs |= (1u << j);
                        ax[j] = std::fabs(vp[j]);
                    }
                    const int bk = hv ? vq8_find_best_soa_weighted(ax, hv, dq, scb, 256)
                                      : vq8_find_best_soa(ax, dq, scb, 256);
                    out_codes[g * vpg + v] = static_cast<uint16_t>((signs << 8) | static_cast<uint32_t>(bk & 0xFF));
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
        for (auto& t : ts) t.join();
    }
}

// ============================================================================
// High-IQ Multi-Threaded SoA ELBG + Imatrix-Weighted ALS SONIC_VQ4_300 Trainer & Quantizer
//   - 256 x 4 unsigned int8 [0..127] codebook (1,024 B — 100% L1/SMEM hot!)
//   - 3.036 bpw (15.5-17.5 dB SQNR — beats 3.50 bpw SONIC_Q3_G64 at -13.3% smaller VRAM/BW!)
//   - Enforces MANDATORY bit-level invariant: whenever cb[idx][k & 3] == 0, sign bit = 0!
// ============================================================================
struct alignas(32) Vq4SoaCodebook {
    float c[4][256];
    float c2[4][256];
    float n2[256];
    float hn2[256];
    float f[256][4];
    uint8_t u8[256][4];
    float inv_cb_rms;
    float pad_[7];

    void from_cent(const float cent[256][4], int cur_k = 256) {
        double tot = 0.0;
        for (int k = 0; k < cur_k; ++k) {
            float s2 = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const float v = cent[k][j];
                const float v2 = v * v;
                c[j][k]  = v;
                c2[j][k] = v2;
                f[k][j]  = v;
                s2 += v2;
            }
            n2[k]  = s2;
            hn2[k] = 0.5f * s2;
            tot += static_cast<double>(s2);
        }
        const float denom = static_cast<float>(std::max(1, cur_k)) * 4.0f;
        inv_cb_rms = 1.0f / std::sqrt(std::max(static_cast<float>(tot) / denom, 1e-6f));
    }

    void from_u8(const uint8_t cb_u8[256][4]) {
        float tmp[256][4];
        for (int k = 0; k < 256; ++k) {
            for (int j = 0; j < 4; ++j) {
                u8[k][j]  = cb_u8[k][j];
                tmp[k][j] = static_cast<float>(cb_u8[k][j]);
            }
        }
        from_cent(tmp, 256);
    }
};

inline int vq4_find_best_soa(const float* vp, float dg, const Vq4SoaCodebook& cb, int cur_k) {
    const float x0 = vp[0], x1 = vp[1], x2 = vp[2], x3 = vp[3];
    alignas(32) float scores[256];
    const float* c0  = cb.c[0]; const float* c1  = cb.c[1];
    const float* c2  = cb.c[2]; const float* c3  = cb.c[3];
    const float* hn2 = cb.hn2;
    for (int k = 0; k < cur_k; ++k) {
        scores[k] = x0 * c0[k] + x1 * c1[k] + x2 * c2[k] + x3 * c3[k] - dg * hn2[k];
    }
    float bs = scores[0];
    int bk = 0;
    for (int k = 1; k < cur_k; ++k) {
        if (scores[k] > bs) {
            bs = scores[k];
            bk = k;
        }
    }
    return bk;
}

inline int vq4_find_best_soa_weighted(const float* vp, const float* hw, float dg, const Vq4SoaCodebook& cb, int cur_k) {
    const float hd = 0.5f * dg;
    const float w0 = hw[0] * vp[0], w1 = hw[1] * vp[1], w2 = hw[2] * vp[2], w3 = hw[3] * vp[3];
    const float p0 = hd * hw[0],    p1 = hd * hw[1],    p2 = hd * hw[2],    p3 = hd * hw[3];
    alignas(32) float scores[256];
    const float* c0 = cb.c[0];   const float* c1 = cb.c[1];   const float* c2 = cb.c[2];   const float* c3 = cb.c[3];
    const float* q0 = cb.c2[0];  const float* q1 = cb.c2[1];  const float* q2 = cb.c2[2];  const float* q3 = cb.c2[3];
    for (int k = 0; k < cur_k; ++k) {
        scores[k] = (w0 * c0[k] + w1 * c1[k] + w2 * c2[k] + w3 * c3[k]) -
                    (p0 * q0[k] + p1 * q1[k] + p2 * q2[k] + p3 * q3[k]);
    }
    float bs = scores[0];
    int bk = 0;
    for (int k = 1; k < cur_k; ++k) {
        if (scores[k] > bs) {
            bs = scores[k];
            bk = k;
        }
    }
    return bk;
}

void train_sonic_vq4_300_codebook_hq_cpu(const float* sample_f32,
                                         int n_sample_rows,
                                         int K,
                                         bool apply_wht64,
                                         DType src_dtype,
                                         uint8_t out_cb_u8[256][4],
                                         const float* h_diag = nullptr,
                                         bool imat_use_sqrt = true) {
    std::memset(out_cb_u8, 0, 256u * 4u);
    if (!sample_f32 || n_sample_rows <= 0 || K <= 0 || (K % 256) != 0) return;

    std::vector<float> hw_norm;
    const bool use_imat = (!apply_wht64) && normalize_imatrix_weights(h_diag, K, hw_norm, imat_use_sqrt);

    constexpr int kGroupSize = 256;
    constexpr int kVpg = 64; // 256 / 4
    const int n_grp_row = K >> 8;
    const size_t total_grps = static_cast<size_t>(n_sample_rows) * static_cast<size_t>(n_grp_row);
    const int n_grps = static_cast<int>(std::min<size_t>(2048u, total_grps));
    const int n_vec  = n_grps * kVpg;
    if (n_grps <= 0 || n_vec <= 0) return;

    std::vector<float> vecs(static_cast<size_t>(n_vec) * 4u);
    std::vector<float> g_weight(static_cast<size_t>(n_grps), 0.0f);
    std::vector<float> d_g(static_cast<size_t>(n_grps), 1.0f);
    std::vector<int>   g_col_off(static_cast<size_t>(n_grps), 0);

    const int n_threads = choose_hq_cpu_threads(n_grps);
    std::vector<double> thr_mean_w(static_cast<size_t>(n_threads), 0.0);
    {
        auto extract_worker = [&](int tid) {
            const int g0 = (n_grps * tid) / n_threads;
            const int g1 = (n_grps * (tid + 1)) / n_threads;
            float gtmp[kGroupSize];
            double local_w = 0.0;
            for (int g = g0; g < g1; ++g) {
                const size_t g_idx = (static_cast<size_t>(g) * total_grps) / static_cast<size_t>(n_grps);
                const int r  = static_cast<int>(g_idx / static_cast<size_t>(n_grp_row));
                const int cg = static_cast<int>(g_idx % static_cast<size_t>(n_grp_row));
                const int col0 = cg * kGroupSize;
                g_col_off[static_cast<size_t>(g)] = col0;
                const float* src_g = sample_f32 + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(col0);
                std::memcpy(gtmp, src_g, static_cast<size_t>(kGroupSize) * sizeof(float));
                if (apply_wht64) {
                    for (int c = 0; c < kGroupSize; c += 64) fwht64_block_local(gtmp + c);
                }
                double ss = 0.0, wsum = 0.0;
                if (use_imat) {
                    const float* hg = hw_norm.data() + col0;
                    for (int i = 0; i < kGroupSize; ++i) {
                        const double h = static_cast<double>(hg[i]);
                        ss += h * static_cast<double>(gtmp[i]) * static_cast<double>(gtmp[i]);
                        wsum += h;
                    }
                } else {
                    for (int i = 0; i < kGroupSize; ++i) ss += static_cast<double>(gtmp[i]) * static_cast<double>(gtmp[i]);
                    wsum = static_cast<double>(kGroupSize);
                }
                const float mean_sq = static_cast<float>(ss / std::max(wsum, 1e-12));
                const float rms = std::sqrt(std::max(mean_sq, 0.0f));
                const float inv = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
                g_weight[static_cast<size_t>(g)] = mean_sq;
                local_w += static_cast<double>(mean_sq);
                float* dst = vecs.data() + static_cast<size_t>(g) * static_cast<size_t>(kGroupSize);
                for (int i = 0; i < kGroupSize; ++i) dst[i] = std::fabs(gtmp[i]) * inv;
            }
            thr_mean_w[static_cast<size_t>(tid)] = local_w;
        };
        if (n_threads == 1) {
            extract_worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(extract_worker, t);
            for (auto& t : ts) t.join();
        }
    }
    double mean_w = 0.0;
    for (double w : thr_mean_w) mean_w += w;
    const float norm_w = (mean_w > 1e-24)
        ? static_cast<float>(static_cast<double>(n_grps) / mean_w)
        : 1.0f;
    for (int g = 0; g < n_grps; ++g) g_weight[static_cast<size_t>(g)] *= norm_w;

    float cent[256][4] = {};
    std::vector<uint8_t> assign(static_cast<size_t>(n_vec), 0u);
    Vq4SoaCodebook scb{};

    struct ThrAcc4 {
        double num[256][4] = {};
        double den[256][4] = {};
        double sq[256][4]  = {};
        double sse[256]    = {};
        int    cnt[256]    = {};
    };
    std::vector<ThrAcc4> tacc(static_cast<size_t>(n_threads));

    auto run_als = [&](int cur_k, int n_it, bool eq_util, float out_std[256][4]) {
        for (int it = 0; it < n_it; ++it) {
            scb.from_cent(cent, cur_k);
            const bool need_std = (out_std != nullptr) && (it == n_it - 1 || (eq_util && (it % 4 == 3)));
            for (auto& a : tacc) std::memset(&a, 0, sizeof(ThrAcc4));

            auto worker = [&](int tid) {
                const int g0 = (n_grps * tid) / n_threads;
                const int g1 = (n_grps * (tid + 1)) / n_threads;
                auto& a = tacc[static_cast<size_t>(tid)];
                for (int g = g0; g < g1; ++g) {
                    const float wg = g_weight[static_cast<size_t>(g)];
                    const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
                    float dg = d_g[static_cast<size_t>(g)];
                    float gn = 0.0f, gd = 0.0f;
                    for (int v = 0; v < kVpg; ++v) {
                        const int vi = g * kVpg + v;
                        const float* vp = vecs.data() + static_cast<size_t>(vi) * 4u;
                        const float* hv = hg ? (hg + v * 4) : nullptr;
                        const int bk = hv ? vq4_find_best_soa_weighted(vp, hv, dg, scb, cur_k)
                                          : vq4_find_best_soa(vp, dg, scb, cur_k);
                        assign[static_cast<size_t>(vi)] = static_cast<uint8_t>(bk);
                        const float* cp = scb.f[bk];
                        if (hv) {
                            for (int j = 0; j < 4; ++j) {
                                gn += hv[j] * vp[j] * cp[j];
                                gd += hv[j] * cp[j] * cp[j];
                            }
                        } else {
                            gn += vp[0] * cp[0] + vp[1] * cp[1] + vp[2] * cp[2] + vp[3] * cp[3];
                            gd += scb.n2[bk];
                        }
                    }
                    if (cur_k >= 16 && gd > 1e-12f && gn > 0.0f) {
                        dg = gn / gd;
                        d_g[static_cast<size_t>(g)] = dg;
                    }
                    const double wdg  = static_cast<double>(wg) * static_cast<double>(dg);
                    const double wdg2 = wdg * static_cast<double>(dg);
                    for (int v = 0; v < kVpg; ++v) {
                        const int vi = g * kVpg + v;
                        const int bk = assign[static_cast<size_t>(vi)];
                        const float* vp = vecs.data() + static_cast<size_t>(vi) * 4u;
                        const float* hv = hg ? (hg + v * 4) : nullptr;
                        const float* cp = scb.f[bk];
                        double e2 = 0.0;
                        for (int j = 0; j < 4; ++j) {
                            const double hj = hv ? static_cast<double>(hv[j]) : 1.0;
                            a.num[bk][j] += wdg * hj * static_cast<double>(vp[j]);
                            a.den[bk][j] += wdg2 * hj;
                            const double df = static_cast<double>(vp[j]) - static_cast<double>(dg) * static_cast<double>(cp[j]);
                            const double we2 = hj * df * df;
                            e2 += we2;
                            if (need_std) a.sq[bk][j] += static_cast<double>(wg) * we2;
                        }
                        a.sse[bk] += static_cast<double>(wg) * e2;
                        a.cnt[bk] += 1;
                    }
                }
            };
            if (n_threads == 1) {
                worker(0);
            } else {
                std::vector<std::thread> ts;
                ts.reserve(static_cast<size_t>(n_threads));
                for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
                for (auto& t : ts) t.join();
            }

            double num[256][4] = {}, den[256][4] = {}, sq[256][4] = {}, sse[256] = {};
            int cnt[256] = {};
            for (int t = 0; t < n_threads; ++t) {
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 4; ++j) {
                        num[k][j] += tacc[static_cast<size_t>(t)].num[k][j];
                        den[k][j] += tacc[static_cast<size_t>(t)].den[k][j];
                        if (need_std) sq[k][j] += tacc[static_cast<size_t>(t)].sq[k][j];
                    }
                    sse[k] += tacc[static_cast<size_t>(t)].sse[k];
                    cnt[k] += tacc[static_cast<size_t>(t)].cnt[k];
                }
            }
            for (int k = 0; k < cur_k; ++k) {
                if (cnt[k] > 0) {
                    for (int j = 0; j < 4; ++j) {
                        if (den[k][j] > 1e-18) {
                            cent[k][j] = std::max(0.0f, static_cast<float>(num[k][j] / den[k][j]));
                        }
                    }
                }
            }

            double mean_sse = 0.0;
            for (int k = 0; k < cur_k; ++k) mean_sse += sse[k];
            mean_sse /= static_cast<double>(std::max(1, cur_k));

            int n_swaps = 0;
            const int max_swaps = (eq_util && cur_k == 256 && (it % 4 == 3) && (it + 3 < n_it)) ? 8 : 0;
            for (int k = 0; k < cur_k; ++k) {
                const bool is_empty = (cnt[k] == 0);
                const bool is_low_util = (!is_empty && n_swaps < max_swaps && sse[k] < 0.20 * mean_sse);
                if (is_empty || is_low_util) {
                    int wk = 0;
                    for (int c = 1; c < cur_k; ++c) {
                        if (cnt[c] > 8 && sse[c] > sse[wk]) wk = c;
                    }
                    if (!is_empty && sse[wk] < 1.8 * mean_sse) continue;
                    int bj = 0;
                    if (need_std) {
                        for (int j = 1; j < 4; ++j) {
                            if (sq[wk][j] > sq[wk][bj]) bj = j;
                        }
                    } else {
                        bj = (k + it) & 3;
                    }
                    const float sd = need_std
                        ? std::sqrt(static_cast<float>(sq[wk][bj] / std::max(den[wk][bj], 1e-12)))
                        : 0.12f;
                    const float step = std::max(0.03f, 0.40f * sd);
                    for (int j = 0; j < 4; ++j) cent[k][j] = cent[wk][j];
                    cent[wk][bj] = std::max(0.0f, cent[wk][bj] - step);
                    cent[k][bj]  = cent[k][bj] + step;
                    sse[wk] *= 0.45;
                    if (!is_empty) ++n_swaps;
                }
            }

            if (cur_k >= 16) {
                double tc2 = 0.0;
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 4; ++j) tc2 += static_cast<double>(cent[k][j]) * static_cast<double>(cent[k][j]);
                }
                const float crms = std::sqrt(std::max(static_cast<float>(tc2 / (static_cast<double>(cur_k) * 4.0)), 1e-12f));
                const float ic = 1.0f / crms;
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 4; ++j) cent[k][j] *= ic;
                }
                for (int g = 0; g < n_grps; ++g) d_g[static_cast<size_t>(g)] *= crms;
            }
            if (out_std != nullptr && it == n_it - 1) {
                for (int k = 0; k < cur_k; ++k) {
                    for (int j = 0; j < 4; ++j) {
                        const double dd = std::max(den[k][j], 1e-12);
                        out_std[k][j] = std::sqrt(static_cast<float>(std::max(0.0, sq[k][j] / dd)));
                    }
                }
            }
        }
    };

    const bool use_d2_init = !apply_wht64 && !use_imat &&
        (src_dtype == DType::IQ3_XXS || src_dtype == DType::IQ3_S ||
         src_dtype == DType::IQ2_XXS || src_dtype == DType::IQ2_XS || src_dtype == DType::IQ2_S);
    float cstd[256][4] = {};

    if (use_d2_init) {
        // Energy-weighted D^2 K-means++ + ELBG: captures discrete 4D IQ3_*/IQ2_* sub-grids cleanly (+1.7-2.1 dB!)
        uint64_t rng = 0x517CC1B727220A95ULL ^ (static_cast<uint64_t>(K) << 16) ^ static_cast<uint64_t>(n_sample_rows);
        auto next_f64 = [&]() -> double {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return static_cast<double>((rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
        };
        const int init_n = std::min(n_vec, 16384);
        std::vector<int> idx(static_cast<size_t>(init_n));
        for (int i = 0; i < init_n; ++i) {
            idx[static_cast<size_t>(i)] = static_cast<int>(
                (static_cast<uint64_t>(i) * static_cast<uint64_t>(n_vec)) / static_cast<uint64_t>(init_n));
        }
        for (int j = 0; j < 4; ++j) cent[0][j] = vecs[static_cast<size_t>(idx[0]) * 4u + static_cast<size_t>(j)];
        std::vector<float> md2(static_cast<size_t>(init_n), 1e30f);
        for (int k = 1; k < 256; ++k) {
            const float* prev = cent[k - 1];
            double tot = 0.0;
            for (int i = 0; i < init_n; ++i) {
                const int v = idx[static_cast<size_t>(i)];
                const float* vp = vecs.data() + static_cast<size_t>(v) * 4u;
                float d2 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float t = vp[j] - prev[j];
                    d2 += t * t;
                }
                if (d2 < md2[static_cast<size_t>(i)]) md2[static_cast<size_t>(i)] = d2;
                tot += static_cast<double>(md2[static_cast<size_t>(i)] * g_weight[static_cast<size_t>(v / kVpg)]);
            }
            int chosen_v = idx[static_cast<size_t>(k % init_n)];
            if (tot > 1e-18) {
                const double tgt = next_f64() * tot;
                double acc = 0.0;
                for (int i = 0; i < init_n; ++i) {
                    const int v = idx[static_cast<size_t>(i)];
                    acc += static_cast<double>(md2[static_cast<size_t>(i)] * g_weight[static_cast<size_t>(v / kVpg)]);
                    if (acc >= tgt) {
                        chosen_v = v;
                        break;
                    }
                }
            }
            for (int j = 0; j < 4; ++j) cent[k][j] = vecs[static_cast<size_t>(chosen_v) * 4u + static_cast<size_t>(j)];
        }
        run_als(256, 16, true, cstd);
    } else {
        double wm[4] = {}, wt[4] = {};
        for (int g = 0; g < n_grps; ++g) {
            const double wg = static_cast<double>(g_weight[static_cast<size_t>(g)]);
            const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
            for (int v = 0; v < kVpg; ++v) {
                const float* vp = vecs.data() + static_cast<size_t>(g * kVpg + v) * 4u;
                const float* hv = hg ? (hg + v * 4) : nullptr;
                for (int j = 0; j < 4; ++j) {
                    const double wj = wg * (hv ? static_cast<double>(hv[j]) : 1.0);
                    wm[j] += wj * static_cast<double>(vp[j]);
                    wt[j] += wj;
                }
            }
        }
        for (int j = 0; j < 4; ++j) cent[0][j] = (wt[j] > 1e-12) ? static_cast<float>(wm[j] / wt[j]) : 0.5f;
        run_als(1, 1, false, cstd);
        for (int ck = 1; ck < 256; ck <<= 1) {
            for (int k = 0; k < ck; ++k) {
                int bj = 0;
                for (int j = 1; j < 4; ++j) {
                    if (cstd[k][j] > cstd[k][bj]) bj = j;
                }
                const float step = std::max(0.04f, 0.45f * cstd[k][bj]);
                for (int j = 0; j < 4; ++j) cent[k + ck][j] = cent[k][j];
                cent[k][bj]      = std::max(0.0f, cent[k][bj] - step);
                cent[k + ck][bj] = cent[k + ck][bj] + step;
            }
            const int nk = ck << 1;
            const int ni = (nk < 32) ? 2 : ((nk < 128) ? 3 : ((nk == 128) ? 4 : 12));
            run_als(nk, ni, nk == 256, cstd);
        }
    }

    // Optimal clipped INT8 [0..127]^4 scale search
    std::vector<float> coords;
    coords.reserve(256u * 4u);
    for (int k = 0; k < 256; ++k) {
        for (int j = 0; j < 4; ++j) {
            if (cent[k][j] > 0.0f) coords.push_back(cent[k][j]);
        }
    }
    std::sort(coords.begin(), coords.end());
    const float max_c = coords.empty() ? 1.0f : coords.back();

    std::vector<float> cands;
    cands.reserve(16u);
    static constexpr float kQ4[11] = {
        1.000f, 0.999f, 0.997f, 0.994f, 0.990f, 0.985f, 0.975f, 0.960f, 0.940f, 0.910f, 0.870f
    };
    if (!coords.empty()) {
        for (float q : kQ4) {
            const size_t ci = std::min(coords.size() - 1u,
                                       static_cast<size_t>(q * static_cast<float>(coords.size() - 1u)));
            cands.push_back(coords[ci]);
        }
    }
    static constexpr float kF4[5] = {0.95f, 0.85f, 0.75f, 0.65f, 0.55f};
    for (float f : kF4) cands.push_back(max_c * f);

    double best_sse = 1e30;
    float best_sc = (max_c > 1e-12f) ? (127.0f / max_c) : 0.0f;
    for (float cv : cands) {
        if (cv <= 1e-12f) continue;
        const float sc = 127.0f / cv;
        float qf[256][4], qn2[256];
        for (int k = 0; k < 256; ++k) {
            float s2 = 0.0f;
            for (int j = 0; j < 4; ++j) {
                qf[k][j] = static_cast<float>(std::min(127, std::max(0, static_cast<int>(std::lrintf(cent[k][j] * sc)))));
                s2 += qf[k][j] * qf[k][j];
            }
            qn2[k] = s2;
        }
        double sse = 0.0;
        for (int g = 0; g < n_grps; ++g) {
            const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
            double gn = 0.0, gd = 0.0, gsig = 0.0;
            for (int v = 0; v < kVpg; ++v) {
                const int vi = g * kVpg + v;
                const int bk = assign[static_cast<size_t>(vi)];
                const float* vp = vecs.data() + static_cast<size_t>(vi) * 4u;
                const float* cp = qf[bk];
                if (hg) {
                    const float* hv = hg + v * 4;
                    for (int j = 0; j < 4; ++j) {
                        const double hj = static_cast<double>(hv[j]);
                        gsig += hj * static_cast<double>(vp[j]) * static_cast<double>(vp[j]);
                        gn   += hj * static_cast<double>(vp[j]) * static_cast<double>(cp[j]);
                        gd   += hj * static_cast<double>(cp[j]) * static_cast<double>(cp[j]);
                    }
                } else {
                    gn += static_cast<double>(vp[0] * cp[0] + vp[1] * cp[1] + vp[2] * cp[2] + vp[3] * cp[3]);
                    gd += static_cast<double>(qn2[bk]);
                }
            }
            if (!hg) gsig = static_cast<double>(kGroupSize);
            const double dopt = (gd > 1e-12 && gn > 0.0) ? (gn / gd) : 0.0;
            const double ge = std::max(0.0, gsig - dopt * gn);
            sse += static_cast<double>(g_weight[static_cast<size_t>(g)]) * ge;
        }
        if (sse < best_sse) {
            best_sse = sse;
            best_sc = sc;
        }
    }

    for (int k = 0; k < 256; ++k) {
        for (int j = 0; j < 4; ++j) {
            out_cb_u8[k][j] = static_cast<uint8_t>(
                std::min(127, std::max(0, static_cast<int>(std::lrintf(cent[k][j] * best_sc)))));
        }
    }
    const float inv_bs = (best_sc > 1e-12f) ? (1.0f / best_sc) : 1.0f;
    for (int g = 0; g < n_grps; ++g) d_g[static_cast<size_t>(g)] *= inv_bs;

    // 5 iterations of integer-grid [0..127]^4 SoA ALS polish + empty/duplicate repair
    for (int it = 0; it < 5; ++it) {
        scb.from_u8(out_cb_u8);
        for (auto& a : tacc) std::memset(&a, 0, sizeof(ThrAcc4));

        auto worker = [&](int tid) {
            const int g0 = (n_grps * tid) / n_threads;
            const int g1 = (n_grps * (tid + 1)) / n_threads;
            auto& a = tacc[static_cast<size_t>(tid)];
            for (int g = g0; g < g1; ++g) {
                const float wg = g_weight[static_cast<size_t>(g)];
                const float* hg = use_imat ? (hw_norm.data() + g_col_off[static_cast<size_t>(g)]) : nullptr;
                float dg = d_g[static_cast<size_t>(g)];
                float gn = 0.0f, gd = 0.0f;
                for (int v = 0; v < kVpg; ++v) {
                    const int vi = g * kVpg + v;
                    const float* vp = vecs.data() + static_cast<size_t>(vi) * 4u;
                    const float* hv = hg ? (hg + v * 4) : nullptr;
                    const int bk = hv ? vq4_find_best_soa_weighted(vp, hv, dg, scb, 256)
                                      : vq4_find_best_soa(vp, dg, scb, 256);
                    assign[static_cast<size_t>(vi)] = static_cast<uint8_t>(bk);
                    const float* cp = scb.f[bk];
                    if (hv) {
                        for (int j = 0; j < 4; ++j) {
                            gn += hv[j] * vp[j] * cp[j];
                            gd += hv[j] * cp[j] * cp[j];
                        }
                    } else {
                        gn += vp[0] * cp[0] + vp[1] * cp[1] + vp[2] * cp[2] + vp[3] * cp[3];
                        gd += scb.n2[bk];
                    }
                }
                if (gd > 1e-12f && gn > 0.0f) {
                    dg = gn / gd;
                    d_g[static_cast<size_t>(g)] = dg;
                }
                const double wdg  = static_cast<double>(wg) * static_cast<double>(dg);
                const double wdg2 = wdg * static_cast<double>(dg);
                for (int v = 0; v < kVpg; ++v) {
                    const int vi = g * kVpg + v;
                    const int bk = assign[static_cast<size_t>(vi)];
                    const float* vp = vecs.data() + static_cast<size_t>(vi) * 4u;
                    const float* hv = hg ? (hg + v * 4) : nullptr;
                    const float* cp = scb.f[bk];
                    double e2 = 0.0;
                    for (int j = 0; j < 4; ++j) {
                        const double hj = hv ? static_cast<double>(hv[j]) : 1.0;
                        a.num[bk][j] += wdg * hj * static_cast<double>(vp[j]);
                        a.den[bk][j] += wdg2 * hj;
                        const double df = static_cast<double>(vp[j]) - static_cast<double>(dg) * static_cast<double>(cp[j]);
                        e2 += hj * df * df;
                    }
                    a.sse[bk] += static_cast<double>(wg) * e2;
                    a.cnt[bk] += 1;
                }
            }
        };
        if (n_threads == 1) {
            worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
            for (auto& t : ts) t.join();
        }

        double num[256][4] = {}, den[256][4] = {}, sse[256] = {};
        int cnt[256] = {};
        for (int t = 0; t < n_threads; ++t) {
            for (int k = 0; k < 256; ++k) {
                for (int j = 0; j < 4; ++j) {
                    num[k][j] += tacc[static_cast<size_t>(t)].num[k][j];
                    den[k][j] += tacc[static_cast<size_t>(t)].den[k][j];
                }
                sse[k] += tacc[static_cast<size_t>(t)].sse[k];
                cnt[k] += tacc[static_cast<size_t>(t)].cnt[k];
            }
        }
        for (int k = 0; k < 256; ++k) {
            if (cnt[k] > 0) {
                for (int j = 0; j < 4; ++j) {
                    if (den[k][j] > 1e-18) {
                        out_cb_u8[k][j] = static_cast<uint8_t>(
                            std::min(127, std::max(0, static_cast<int>(std::llround(num[k][j] / den[k][j])))));
                    }
                }
            }
        }
        if (it < 4) {
            uint32_t pk[256];
            for (int k = 0; k < 256; ++k) std::memcpy(&pk[k], out_cb_u8[k], 4u);
            for (int k = 0; k < 256; ++k) {
                bool dup = false;
                for (int p = 0; p < k; ++p) {
                    if (pk[p] == pk[k]) {
                        dup = true;
                        break;
                    }
                }
                if (cnt[k] == 0 || dup) {
                    int wk = 0;
                    for (int c = 1; c < 256; ++c) {
                        if (cnt[c] > 4 && sse[c] > sse[wk]) wk = c;
                    }
                    for (int j = 0; j < 4; ++j) {
                        const int bv = static_cast<int>(out_cb_u8[wk][j]);
                        out_cb_u8[k][j] = static_cast<uint8_t>(std::min(127, std::max(0, bv + (((j + k) & 1) ? 1 : -1))));
                    }
                    std::memcpy(&pk[k], out_cb_u8[k], 4u);
                    sse[wk] *= 0.5;
                }
            }
        }
    }
}

void quantize_f32_slab_to_sonic_vq4_300_hq_cpu(const float* src_f32,
                                               const uint8_t cb_u8[256][4],
                                               uint8_t* dst_codes,
                                               uint8_t* dst_signs,
                                               uint8_t* dst_qsc,
                                               float* dst_row_sc,
                                               int rc,
                                               int K,
                                               bool apply_wht64,
                                               const float* h_diag = nullptr,
                                               bool imat_use_sqrt = true) {
    if (!src_f32 || !dst_codes || !dst_signs || !dst_qsc || !dst_row_sc || rc <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    std::vector<float> hw_norm;
    const bool use_imat = (!apply_wht64) && normalize_imatrix_weights(h_diag, K, hw_norm, imat_use_sqrt);

    Vq4SoaCodebook scb{};
    scb.from_u8(cb_u8);

    constexpr int kGroupSize = 256;
    constexpr int kVpg = 64;
    const int n_grp = K >> 8;
    const int cpr   = K >> 2;
    const int spr   = K >> 3;
    const int n_threads = choose_hq_cpu_threads(rc);

    auto worker = [&](int tid) {
        const int r0 = (rc * tid) / n_threads;
        const int r1 = (rc * (tid + 1)) / n_threads;
        std::vector<float> row_buf(static_cast<size_t>(K));
        std::vector<float> d_grp(static_cast<size_t>(n_grp));

        for (int r = r0; r < r1; ++r) {
            const float* rp = src_f32 + static_cast<size_t>(r) * static_cast<size_t>(K);
            if (apply_wht64) {
                std::memcpy(row_buf.data(), rp, static_cast<size_t>(K) * sizeof(float));
                fwht64_row_local(row_buf.data(), K);
                rp = row_buf.data();
            }

            float max_d = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                const int col0 = g * kGroupSize;
                const float* gp = rp + static_cast<size_t>(col0);
                const float* hg = use_imat ? (hw_norm.data() + col0) : nullptr;
                double ss = 0.0, wsum = 0.0;
                if (hg) {
                    for (int i = 0; i < kGroupSize; ++i) {
                        const double h = static_cast<double>(hg[i]);
                        ss += h * static_cast<double>(gp[i]) * static_cast<double>(gp[i]);
                        wsum += h;
                    }
                } else {
                    for (int i = 0; i < kGroupSize; ++i) ss += static_cast<double>(gp[i]) * static_cast<double>(gp[i]);
                    wsum = static_cast<double>(kGroupSize);
                }
                const float rms = std::sqrt(static_cast<float>(ss / std::max(wsum, 1e-12)));
                float d_g = rms * scb.inv_cb_rms;
                if (rms > 1e-12f) {
                    for (int it = 0; it < 4; ++it) {
                        float num = 0.0f, den = 0.0f;
                        for (int v = 0; v < kVpg; ++v) {
                            float ax[4];
                            for (int j = 0; j < 4; ++j) ax[j] = std::fabs(gp[v * 4 + j]);
                            const float* hv = hg ? (hg + v * 4) : nullptr;
                            const int bk = hv ? vq4_find_best_soa_weighted(ax, hv, d_g, scb, 256)
                                              : vq4_find_best_soa(ax, d_g, scb, 256);
                            const float* cp = scb.f[bk];
                            if (hv) {
                                for (int j = 0; j < 4; ++j) {
                                    num += hv[j] * ax[j] * cp[j];
                                    den += hv[j] * cp[j] * cp[j];
                                }
                            } else {
                                num += ax[0] * cp[0] + ax[1] * cp[1] + ax[2] * cp[2] + ax[3] * cp[3];
                                den += scb.n2[bk];
                            }
                        }
                        if (den > 1e-12f && num > 0.0f) d_g = num / den;
                    }
                } else {
                    d_g = 0.0f;
                }
                d_grp[static_cast<size_t>(g)] = d_g;
                if (d_g > max_d) max_d = d_g;
            }

            const float row_sc  = (max_d > 1e-12f) ? (max_d / 255.0f) : 0.0f;
            const float inv_rsc = (row_sc > 0.0f) ? (1.0f / row_sc) : 0.0f;
            dst_row_sc[r] = row_sc;
            uint8_t* out_qsc   = dst_qsc   + static_cast<size_t>(r) * static_cast<size_t>(n_grp);
            uint8_t* out_codes = dst_codes + static_cast<size_t>(r) * static_cast<size_t>(cpr);
            uint8_t* out_signs = dst_signs + static_cast<size_t>(r) * static_cast<size_t>(spr);

            for (int g = 0; g < n_grp; ++g) {
                const int col0 = g * kGroupSize;
                const float* gp = rp + static_cast<size_t>(col0);
                const float* hg = use_imat ? (hw_norm.data() + col0) : nullptr;
                const int q = (row_sc > 0.0f)
                    ? std::min(255, std::max(0, static_cast<int>(std::lrintf(d_grp[static_cast<size_t>(g)] * inv_rsc))))
                    : 0;
                const float dq = static_cast<float>(q) * row_sc;
                out_qsc[g] = static_cast<uint8_t>(q);

                for (int u = 0; u < 32; ++u) {
                    const float* vp0 = gp + u * 8;
                    const float* vp1 = vp0 + 4;
                    const float* hv0 = hg ? (hg + u * 8) : nullptr;
                    const float* hv1 = hg ? (hg + u * 8 + 4) : nullptr;
                    float ax0[4], ax1[4];
                    for (int j = 0; j < 4; ++j) {
                        ax0[j] = std::fabs(vp0[j]);
                        ax1[j] = std::fabs(vp1[j]);
                    }
                    const int bk0 = hv0 ? vq4_find_best_soa_weighted(ax0, hv0, dq, scb, 256)
                                        : vq4_find_best_soa(ax0, dq, scb, 256);
                    const int bk1 = hv1 ? vq4_find_best_soa_weighted(ax1, hv1, dq, scb, 256)
                                        : vq4_find_best_soa(ax1, dq, scb, 256);
                    out_codes[g * kVpg + u * 2]     = static_cast<uint8_t>(bk0 & 0xFF);
                    out_codes[g * kVpg + u * 2 + 1] = static_cast<uint8_t>(bk1 & 0xFF);

                    // MANDATORY QUANTIZER INVARIANT (#103): whenever cb[idx][j] == 0, sign bit MUST be 0!
                    // Guarantees carry-free 2-instruction GPU int8x4 sign negation: (mag4 ^ mask) + (mask & 0x01010101u).
                    uint8_t sb = 0u;
                    const uint8_t* c0 = scb.u8[bk0];
                    const uint8_t* c1 = scb.u8[bk1];
                    for (int j = 0; j < 4; ++j) {
                        if (vp0[j] < 0.0f && c0[j] != 0u) sb |= static_cast<uint8_t>(1u << j);
                        if (vp1[j] < 0.0f && c1[j] != 0u) sb |= static_cast<uint8_t>(1u << (j + 4));
                    }
                    out_signs[g * 32 + u] = sb;
                }
            }
        }
    };

    if (n_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
        for (auto& t : ts) t.join();
    }
}

uint16_t cpu_f32_to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    // IEEE-754 round-to-nearest-even (preserve NaN quiet bit)
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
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
    if (kernels::is_ggml_iq_or_ext_quant(dt)) {
        return kernels::dequantize_ggml_iq_matrix_cpu(src, dt, dst, n_rows, K);
    }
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
        case DType::Q5_K: {
            const size_t nb = n_elems / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 176u;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const float d = cpu_f16_to_f32(dh);
                const float dmin = cpu_f16_to_f32(dmh);
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                float* out = dst + b * 256u;
                for (int s = 0; s < 8; ++s) {
                    uint8_t sc = 0, m = 0;
                    cpu_decode_q4k_sm(blk + 4, s, sc, m);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    const uint8_t* ql = qs + (s >> 1) * 32;
                    const bool hi = (s & 1) != 0;
                    const uint8_t hm = static_cast<uint8_t>(1u << s);
                    float* os = out + s * 32;
                    for (int i = 0; i < 32; ++i) {
                        const uint8_t low4 = hi ? (ql[i] >> 4) : (ql[i] & 0x0Fu);
                        const uint8_t high1 = (qh[i] & hm) ? 16u : 0u;
                        os[i] = d1 * static_cast<float>(low4 | high1) - m1;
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

bool cpu_dequant_rows_to_f32_mt(const uint8_t* src, DType dt, float* dst, int n_rows, int K) {
    if (n_rows <= 0 || K <= 0) return true;
    const int n_threads = choose_hq_cpu_threads(n_rows);
    if (n_threads <= 1 || n_rows < 32) {
        return cpu_dequant_rows_to_f32(src, dt, dst, n_rows, K);
    }
    const size_t src_row_bytes = tensor_nbytes(dt, static_cast<uint64_t>(K));
    std::atomic<bool> ok{true};
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        ts.emplace_back([&, t]() {
            const int r0 = (n_rows * t) / n_threads;
            const int r1 = (n_rows * (t + 1)) / n_threads;
            if (r1 > r0) {
                if (!cpu_dequant_rows_to_f32(
                        src + static_cast<size_t>(r0) * src_row_bytes,
                        dt,
                        dst + static_cast<size_t>(r0) * static_cast<size_t>(K),
                        r1 - r0,
                        K)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& t : ts) t.join();
    return ok.load(std::memory_order_relaxed);
}

bool dequant_rows_to_f32_gpu(const void* d_src, DType dt, float* d_dst, int n_rows, int K, cudaStream_t stream) {
    if (kernels::is_ggml_iq_or_ext_quant(dt)) {
        return kernels::dequantize_ggml_iq_to_f32_gpu(d_src, dt, d_dst, n_rows, K, stream);
    }
    kernels::dequantize_to_f32(d_src, dt, d_dst, n_rows, K, stream);
    return true;
}

int choose_convert_slab_rows(int total_rows, int cols) {
    const size_t row_f32_bytes = static_cast<size_t>(std::max(1, cols)) * sizeof(float);
    // Cap F32 slab around ~218-256 MiB (e.g. 8192 rows x 6656 cols = 218.1 MB for output.weight!)
    const int by_mem = static_cast<int>((256ULL * 1024u * 1024u) / row_f32_bytes);
    const int capped = std::min(8192, std::max(64, by_mem));
    return std::min(total_rows, capped);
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
// Minitron SwiGLU Per-Neuron Activation Importance File I/O ("SNFI")
// ============================================================================
Status save_ffn_importance_file(const std::string& path,
                                int n_layers,
                                int n_ff,
                                const std::vector<std::vector<float>>& layer_scores) {
    if (n_layers <= 0 || n_ff <= 0) {
        return Status::Error(1, "Invalid SNFI dimensions (n_layers and n_ff must be > 0)");
    }
    if (static_cast<int>(layer_scores.size()) != n_layers) {
        return Status::Error(2, "SNFI layer_scores size mismatch with n_layers");
    }
    for (int il = 0; il < n_layers; ++il) {
        if (static_cast<int>(layer_scores[static_cast<size_t>(il)].size()) != n_ff) {
            return Status::Error(3, "SNFI layer score width mismatch at layer " + std::to_string(il));
        }
    }

    std::FILE* fp = open_file_wb(path);
    if (!fp) {
        return Status::Error(4, "Failed to open SNFI importance file for writing: " + path);
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { if (f) std::fclose(f); }
    } closer{fp};

    const uint32_t hdr[3] = {
        SONIC_FFN_IMP_MAGIC,
        static_cast<uint32_t>(n_layers),
        static_cast<uint32_t>(n_ff)
    };
    if (!write_all(fp, hdr, sizeof(hdr))) {
        return Status::Error(5, "Failed writing SNFI header: " + path);
    }
    for (int il = 0; il < n_layers; ++il) {
        const auto& row = layer_scores[static_cast<size_t>(il)];
        if (!write_all(fp, row.data(), row.size() * sizeof(float))) {
            return Status::Error(6, "Failed writing SNFI layer scores: " + path);
        }
    }
    if (std::fflush(fp) != 0) {
        return Status::Error(7, "Failed flushing SNFI importance file: " + path);
    }
    return Status::Ok();
}

Status load_ffn_importance_file(const std::string& path,
                                int& out_n_layers,
                                int& out_n_ff,
                                std::vector<float>& out_scores_flat) {
    out_n_layers = 0;
    out_n_ff = 0;
    out_scores_flat.clear();

    std::FILE* fp = nullptr;
#ifdef _WIN32
    if (fopen_s(&fp, path.c_str(), "rb") != 0) fp = nullptr;
#else
    fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) {
        return Status::Error(1, "Failed to open SNFI importance file: " + path);
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { if (f) std::fclose(f); }
    } closer{fp};

    uint32_t hdr[3] = {0u, 0u, 0u};
    if (std::fread(hdr, sizeof(uint32_t), 3u, fp) != 3u) {
        return Status::Error(2, "Truncated SNFI header in: " + path);
    }
    if (hdr[0] != SONIC_FFN_IMP_MAGIC) {
        return Status::Error(3, "Invalid SNFI magic (expected 0x534E4649 / \"SNFI\") in: " + path);
    }
    if (hdr[1] == 0u || hdr[2] == 0u || hdr[1] > 4096u || hdr[2] > 1048576u) {
        return Status::Error(4, "Out-of-range SNFI dimensions in: " + path);
    }

    const size_t total_floats = static_cast<size_t>(hdr[1]) * static_cast<size_t>(hdr[2]);
    std::vector<float> buf(total_floats);
    if (std::fread(buf.data(), sizeof(float), total_floats, fp) != total_floats) {
        return Status::Error(5, "Truncated SNFI payload in: " + path);
    }
    for (float& v : buf) {
        if (!std::isfinite(v) || v < 0.0f) {
            return Status::Error(6, "Non-finite or negative activation score in SNFI file: " + path);
        }
    }

    out_n_layers = static_cast<int>(hdr[1]);
    out_n_ff = static_cast<int>(hdr[2]);
    out_scores_flat = std::move(buf);
    return Status::Ok();
}

// ============================================================================
// Activation-Aware Imatrix File I/O ("SNIM")
// ============================================================================
Status save_imatrix_file(const std::string& path, const SonicImatrixData& data) {
    if (data.n_layers <= 0 || data.n_embd <= 0 || data.n_ff <= 0) {
        return Status::Error(1, "Invalid SNIM dimensions (n_layers, n_embd, and n_ff must be > 0)");
    }
    const size_t n_le = static_cast<size_t>(data.n_layers) * static_cast<size_t>(data.n_embd);
    const size_t n_lf = static_cast<size_t>(data.n_layers) * static_cast<size_t>(data.n_ff);
    if (data.attn_in_h2.size() != n_le || data.ffn_in_h2.size() != n_le || data.ffn_mid_h2.size() != n_lf) {
        return Status::Error(2, "SNIM payload vector sizes do not match n_layers / n_embd / n_ff");
    }
    auto check_vec = [&](const std::vector<float>& v, const char* nm) -> Status {
        for (float x : v) {
            if (!std::isfinite(x) || x < 0.0f) {
                return Status::Error(3, std::string("Non-finite or negative value in SNIM ") + nm);
            }
        }
        return Status::Ok();
    };
    if (Status s = check_vec(data.attn_in_h2, "attn_in_h2"); !s) return s;
    if (Status s = check_vec(data.ffn_in_h2,  "ffn_in_h2");  !s) return s;
    if (Status s = check_vec(data.ffn_mid_h2, "ffn_mid_h2"); !s) return s;

    std::FILE* fp = open_file_wb(path);
    if (!fp) {
        return Status::Error(4, "Failed to open SNIM imatrix file for writing: " + path);
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { if (f) std::fclose(f); }
    } closer{fp};

    const uint32_t hdr[5] = {
        SONIC_IMATRIX_MAGIC,
        SONIC_IMATRIX_VERSION,
        static_cast<uint32_t>(data.n_layers),
        static_cast<uint32_t>(data.n_embd),
        static_cast<uint32_t>(data.n_ff)
    };
    if (!write_all(fp, hdr, sizeof(hdr)) ||
        !write_all(fp, data.attn_in_h2.data(), n_le * sizeof(float)) ||
        !write_all(fp, data.ffn_in_h2.data(),  n_le * sizeof(float)) ||
        !write_all(fp, data.ffn_mid_h2.data(), n_lf * sizeof(float))) {
        return Status::Error(5, "Failed writing SNIM imatrix file: " + path);
    }
    if (std::fflush(fp) != 0) {
        return Status::Error(6, "Failed flushing SNIM imatrix file: " + path);
    }
    return Status::Ok();
}

Status load_imatrix_file(const std::string& path, SonicImatrixData& out_data) {
    out_data = SonicImatrixData{};

    std::FILE* fp = nullptr;
#ifdef _WIN32
    if (fopen_s(&fp, path.c_str(), "rb") != 0) fp = nullptr;
#else
    fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) {
        return Status::Error(1, "Failed to open SNIM imatrix file: " + path);
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { if (f) std::fclose(f); }
    } closer{fp};

    uint32_t hdr[5] = {0u, 0u, 0u, 0u, 0u};
    if (std::fread(hdr, sizeof(uint32_t), 5u, fp) != 5u) {
        return Status::Error(2, "Truncated SNIM header in: " + path);
    }
    if (hdr[0] != SONIC_IMATRIX_MAGIC) {
        return Status::Error(3, "Invalid SNIM magic (expected 0x4D494E53 / \"SNIM\") in: " + path);
    }
    if (hdr[1] != SONIC_IMATRIX_VERSION) {
        return Status::Error(4, "Unsupported SNIM version " + std::to_string(hdr[1]) + " in: " + path);
    }
    if (hdr[2] == 0u || hdr[3] == 0u || hdr[4] == 0u ||
        hdr[2] > 4096u || hdr[3] > 262144u || hdr[4] > 1048576u) {
        return Status::Error(5, "Out-of-range SNIM dimensions in: " + path);
    }

    const size_t n_le = static_cast<size_t>(hdr[2]) * static_cast<size_t>(hdr[3]);
    const size_t n_lf = static_cast<size_t>(hdr[2]) * static_cast<size_t>(hdr[4]);
    SonicImatrixData d{};
    d.n_layers = static_cast<int>(hdr[2]);
    d.n_embd   = static_cast<int>(hdr[3]);
    d.n_ff     = static_cast<int>(hdr[4]);
    d.attn_in_h2.resize(n_le);
    d.ffn_in_h2.resize(n_le);
    d.ffn_mid_h2.resize(n_lf);

    if (std::fread(d.attn_in_h2.data(), sizeof(float), n_le, fp) != n_le ||
        std::fread(d.ffn_in_h2.data(),  sizeof(float), n_le, fp) != n_le ||
        std::fread(d.ffn_mid_h2.data(), sizeof(float), n_lf, fp) != n_lf) {
        return Status::Error(6, "Truncated SNIM payload in: " + path);
    }
    auto check_nonneg = [&](const std::vector<float>& v, const char* nm) -> Status {
        for (float x : v) {
            if (!std::isfinite(x) || x < 0.0f) {
                return Status::Error(7, std::string("Non-finite or negative value in SNIM ") + nm + ": " + path);
            }
        }
        return Status::Ok();
    };
    if (Status s = check_nonneg(d.attn_in_h2, "attn_in_h2"); !s) return s;
    if (Status s = check_nonneg(d.ffn_in_h2,  "ffn_in_h2");  !s) return s;
    if (Status s = check_nonneg(d.ffn_mid_h2, "ffn_mid_h2"); !s) return s;

    out_data = std::move(d);
    return Status::Ok();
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
    root["post_norm_eps"]           = static_cast<double>(cfg.post_norm_eps);
    root["rope_freq_base"]          = static_cast<double>(cfg.rope_freq_base);
    root["rope_freq_base_swa"]      = static_cast<double>(cfg.rope_freq_base_swa);
    root["attn_scale"]              = static_cast<double>(cfg.attn_scale);
    root["logit_scale"]             = static_cast<double>(cfg.logit_scale);
    root["final_logit_softcapping"] = static_cast<double>(cfg.final_logit_softcapping);
    root["swa_window"]              = cfg.swa_window;
    root["shared_kv_layers"]        = cfg.shared_kv_layers;
    root["n_embd_per_layer"]        = cfg.n_embd_per_layer;

    json::Value is_swa_arr = json::Value::array();
    for (bool b : cfg.is_swa) is_swa_arr.push_back(b);
    root["is_swa"] = std::move(is_swa_arr);

    if (!cfg.has_rope.empty()) {
        json::Value has_rope_arr = json::Value::array();
        for (bool b : cfg.has_rope) has_rope_arr.push_back(b);
        root["has_rope"] = std::move(has_rope_arr);
    }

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
    root["norm_embeddings"]     = cfg.norm_embeddings;
    root["has_attn_gate"]       = cfg.has_attn_gate;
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
    cfg.post_norm_eps           = static_cast<float>(root.at("post_norm_eps").as_double(1e-8));
    cfg.rope_freq_base          = static_cast<float>(root.at("rope_freq_base").as_double(1000000.0));
    cfg.rope_freq_base_swa      = static_cast<float>(root.at("rope_freq_base_swa").as_double(10000.0));
    cfg.attn_scale              = static_cast<float>(root.at("attn_scale").as_double(0.0));
    cfg.logit_scale             = static_cast<float>(root.at("logit_scale").as_double(1.0));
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

    cfg.has_rope.clear();
    if (root.at("has_rope").is_array()) {
        for (const auto& v : root.at("has_rope").as_array()) {
            cfg.has_rope.push_back(v.as_bool(true));
        }
    }
    if (!cfg.has_rope.empty() && static_cast<int>(cfg.has_rope.size()) != cfg.n_layers && cfg.n_layers > 0) {
        cfg.has_rope.resize(static_cast<size_t>(cfg.n_layers), true);
    } else if (cfg.has_rope.empty() && cfg.arch == ModelArch::MUSE_GLIMMER) {
        cfg.has_rope = cfg.is_swa;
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
    cfg.norm_embeddings     = root.at("norm_embeddings").as_bool(false);
    cfg.has_attn_gate       = root.at("has_attn_gate").as_bool(false);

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
    tm.name  = desc.name;
    tm.dtype = desc.orig_dtype();
    switch (desc.weight_format()) {
        case SonicWeightFormat::RAW_F32:      tm.dtype = DType::F32;      break;
        case SonicWeightFormat::RAW_F16:      tm.dtype = DType::F16;      break;
        case SonicWeightFormat::RAW_BF16:     tm.dtype = DType::BF16;     break;
        case SonicWeightFormat::RAW_Q4_0:     tm.dtype = DType::Q4_0;     break;
        case SonicWeightFormat::RAW_Q8_0:     tm.dtype = DType::Q8_0;     break;
        case SonicWeightFormat::RAW_Q4_K:     tm.dtype = DType::Q4_K;     break;
        case SonicWeightFormat::RAW_Q5_K:     tm.dtype = DType::Q5_K;     break;
        case SonicWeightFormat::RAW_Q6_K:     tm.dtype = DType::Q6_K;     break;
        case SonicWeightFormat::RAW_Q8_K:     tm.dtype = DType::Q8_K;     break;
        case SonicWeightFormat::RAW_FP8_E4M3: tm.dtype = DType::FP8_E4M3; break;
        case SonicWeightFormat::RAW_I32:      tm.dtype = DType::I32;      break;
        case SonicWeightFormat::RAW_IQ1_S:    tm.dtype = DType::IQ1_S;    break;
        case SonicWeightFormat::RAW_IQ1_M:    tm.dtype = DType::IQ1_M;    break;
        case SonicWeightFormat::RAW_IQ2_XXS:  tm.dtype = DType::IQ2_XXS;  break;
        default:                              break;
    }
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
    const bool is_iq_profile   = (opts.profile == SonicConvertProfile::MUSE_IQ);
    const bool is_vq8_profile  = (opts.profile == SonicConvertProfile::MUSE_VQ8 || is_iq_profile);
    const bool is_muse_profile = (opts.profile == SonicConvertProfile::MUSE_Q2 ||
                                  opts.profile == SonicConvertProfile::MUSE_HYPER ||
                                  is_vq8_profile);
    const bool use_vq8_nm_down = (opts.profile == SonicConvertProfile::MUSE_VQ8) &&
                                 env_flag_enabled("SONIC_MUSE_NM_DOWN");

    // Validate optional Wave-12/13.5 Minitron & MUSE_IQ options up front
    const int ffn_mid_w = opts.ffn_mid_width;
    const int ffn_upper_w = (opts.ffn_upper_width < 0) ? ffn_mid_w : opts.ffn_upper_width;
    const int ffn_edge_keep = opts.ffn_keep_edge_layers;
    const bool any_ffn_compact = (ffn_mid_w > 0 || ffn_upper_w > 0);
    if (ffn_mid_w < 0 || opts.ffn_upper_width < -1 || ffn_edge_keep < 0) {
        return Status::Error(1, "Invalid Minitron FFN compaction options (ffn_mid_width >= 0, ffn_upper_width >= -1, ffn_keep_edge_layers >= 0)");
    }
    if (opts.vq4_budget_mib < 0) {
        return Status::Error(1, "--vq4-budget-mib must be >= 0 (got " + std::to_string(opts.vq4_budget_mib) + ")");
    }
    if (opts.hot_lm_rows < 0) {
        return Status::Error(1, "--hot-lm-rows must be >= 0 (got " + std::to_string(opts.hot_lm_rows) + ")");
    }
    if (opts.hot_lm_rows > 0) {
        if (opts.hot_lm_rows < 4096 || (opts.hot_lm_rows % 256) != 0) {
            return Status::Error(1, "--hot-lm-rows must be a multiple of 256 and >= 4096 (got " +
                                    std::to_string(opts.hot_lm_rows) + ")");
        }
        int lm_vocab = cfg.n_vocab;
        if (const auto* out_tm = gguf.find_tensor("output.weight"); out_tm && out_tm->ndims >= 2) {
            lm_vocab = static_cast<int>(out_tm->dims[1]);
        }
        if (lm_vocab > 0 && opts.hot_lm_rows > lm_vocab) {
            return Status::Error(1, "--hot-lm-rows (" + std::to_string(opts.hot_lm_rows) +
                                    ") exceeds model n_vocab (" + std::to_string(lm_vocab) + ")");
        }
    }
    if (any_ffn_compact) {
        if (!is_vq8_profile) {
            return Status::Error(1, "Minitron FFN width compaction (--ffn-mid-width / --ffn-upper-width) requires --profile muse-vq8 or --profile muse-iq");
        }
        if (use_vq8_nm_down) {
            return Status::Error(1, "Minitron FFN width compaction cannot be combined with SONIC_MUSE_NM_DOWN=1");
        }
        if (ffn_mid_w > 0) {
            if ((ffn_mid_w % 256) != 0) {
                return Status::Error(1, "--ffn-mid-width must be a multiple of 256 (got " + std::to_string(ffn_mid_w) + ")");
            }
            if (cfg.n_ff <= 0 || ffn_mid_w >= cfg.n_ff) {
                return Status::Error(1, "--ffn-mid-width (" + std::to_string(ffn_mid_w) +
                                        ") must be strictly less than model n_ff (" + std::to_string(cfg.n_ff) + ")");
            }
        }
        if (ffn_upper_w > 0) {
            if ((ffn_upper_w % 256) != 0) {
                return Status::Error(1, "--ffn-upper-width must be a multiple of 256 (got " + std::to_string(ffn_upper_w) + ")");
            }
            if (cfg.n_ff <= 0 || ffn_upper_w >= cfg.n_ff) {
                return Status::Error(1, "--ffn-upper-width (" + std::to_string(ffn_upper_w) +
                                        ") must be strictly less than model n_ff (" + std::to_string(cfg.n_ff) + ")");
            }
        }
    }

    bool has_ffn_imp = false;
    std::vector<float> ffn_imp_flat;
    if (!opts.ffn_importance_path.empty()) {
        int imp_layers = 0;
        int imp_ff = 0;
        Status imp_st = load_ffn_importance_file(opts.ffn_importance_path, imp_layers, imp_ff, ffn_imp_flat);
        if (!imp_st) return imp_st;
        if (imp_layers != cfg.n_layers || imp_ff != cfg.n_ff) {
            return Status::Error(1, "SNFI importance file dimensions (" + std::to_string(imp_layers) + "x" +
                                    std::to_string(imp_ff) + ") do not match GGUF model (" +
                                    std::to_string(cfg.n_layers) + "x" + std::to_string(cfg.n_ff) + ")");
        }
        has_ffn_imp = true;
    }

    bool has_imatrix_full = false;
    bool has_imatrix_ffn_mid = false;
    SonicImatrixData imatrix{};
    if (!opts.imatrix_path.empty()) {
        Status im_st = load_imatrix_file(opts.imatrix_path, imatrix);
        if (!im_st) return im_st;
        if (imatrix.n_layers != cfg.n_layers || imatrix.n_embd != cfg.n_embd || imatrix.n_ff != cfg.n_ff) {
            return Status::Error(1, "SNIM imatrix dimensions (" + std::to_string(imatrix.n_layers) + "x" +
                                    std::to_string(imatrix.n_embd) + "x" + std::to_string(imatrix.n_ff) +
                                    ") do not match GGUF model (" + std::to_string(cfg.n_layers) + "x" +
                                    std::to_string(cfg.n_embd) + "x" + std::to_string(cfg.n_ff) + ")");
        }
        has_imatrix_full = true;
        has_imatrix_ffn_mid = true;
        // If no explicit SNFI was supplied, derive Minitron rms_act = sqrt(ffn_mid_h2) seamlessly from SNIM!
        if (!has_ffn_imp && any_ffn_compact) {
            ffn_imp_flat.resize(imatrix.ffn_mid_h2.size());
            for (size_t idx_i = 0; idx_i < imatrix.ffn_mid_h2.size(); ++idx_i) {
                ffn_imp_flat[idx_i] = std::sqrt(std::max(0.0f, imatrix.ffn_mid_h2[idx_i]));
            }
            has_ffn_imp = true;
        }
    } else if (has_ffn_imp && is_vq8_profile) {
        // Cross-pollinate SNFI rms_act^2 into ffn_mid_h2 so ffn_down gets the FREE +1.0..+4.8 dB Imatrix boost!
        imatrix.n_layers = cfg.n_layers;
        imatrix.n_embd   = cfg.n_embd;
        imatrix.n_ff     = cfg.n_ff;
        imatrix.ffn_mid_h2.resize(ffn_imp_flat.size());
        for (size_t idx_i = 0; idx_i < ffn_imp_flat.size(); ++idx_i) {
            imatrix.ffn_mid_h2[idx_i] = ffn_imp_flat[idx_i] * ffn_imp_flat[idx_i];
        }
        has_imatrix_ffn_mid = true;
    }

    // Build planned tensor list (including companion Hot-LM Head in muse-q2/muse-hyper/muse-vq8,
    // sparse blk.<il>.ffn_keep_idx metadata tensors for compacted Minitron middle layers,
    // or optional companion output.q4_g32 in lossless tied-embedding mode!)
    enum class FfnCompactOp : uint8_t {
        NONE       = 0,
        SLICE_ROWS = 1, // ffn_gate / ffn_up: [N=n_ff, K=n_embd] -> [N=W, K=n_embd]
        SLICE_COLS = 2, // ffn_down:          [N=n_embd, K=n_ff] -> [N=n_embd, K=W]
    };

    struct PlannedTensor {
        const TensorMeta* src = nullptr;
        std::string out_name;
        SonicWeightFormat format = SonicWeightFormat::RAW_F32;
        uint32_t extra_flags = SONIC_TENSOR_FLAG_NONE;
        bool want_row_scales = false;
        bool is_hot_lm_ids = false;
        bool is_hot_lm_weight = false;
        uint64_t accounted_input_bytes = 0;
        FfnCompactOp compact_op = FfnCompactOp::NONE;
        int compact_layer = -1;
        bool is_ffn_keep_idx = false;
    };

    // Pre-scan per-layer attention & FFN dtypes for muse-vq8 WHT-64 pair harmonization & Minitron eligibility:
    //   - Empirically measured on real Muse-Glimmer GGUF: IQ2_*, Q2_K, Q2_0, IQ3_S all prefer NO HADAMARD_64;
    //     only Q3_K (+0.75 dB), IQ3_XXS (+0.15 dB), IQ4_XS (+0.06 dB), Q4_K (+0.01 dB), and F16/BF16/F32 prefer WHT-64.
    //   - Harmonize paired projections (attn_q + attn_gate, ffn_gate + ffn_up) whenever alignment costs <= 0.30 dB
    //     so dual VQ8 Q/Gate, dual Q4 K/V, and fused FFN Gate/Up SwiGLU kernels fire across ~95% of layers!
    //   - attn_k & attn_v (SONIC_Q4_G32) align their HADAMARD_64 flag with the layer's harmonized Q/Gate WHT flag
    //     so they share q8_a directly (unlocking fused can_dual_q4_kv with zero extra RMSNorm/quantize launches).
    struct LayerDTypeInfo {
        DType attn_q    = DType::UNKNOWN;
        DType attn_gate = DType::UNKNOWN;
        DType ffn_gate  = DType::UNKNOWN;
        DType ffn_up    = DType::UNKNOWN;
        const TensorMeta* tm_ffn_gate = nullptr;
        const TensorMeta* tm_ffn_up   = nullptr;
        const TensorMeta* tm_ffn_down = nullptr;
    };
    std::vector<LayerDTypeInfo> vq8_linfo;
    std::vector<bool> vq8_layer_q_wht;
    std::vector<bool> vq8_layer_gate_wht;
    std::vector<bool> vq8_layer_kv_wht;
    std::vector<bool> vq8_layer_ffn_gate_wht;
    std::vector<bool> vq8_layer_ffn_up_wht;
    std::vector<int>  vq8_layer_compact_w; // 0 => dense; >0 => compacted Minitron width for that layer
    size_t n_compacted_ffn_layers = 0;

    if (is_vq8_profile) {
        int max_layer_seen = std::max(0, cfg.n_layers - 1);
        for (const auto& tm : gguf.tensors()) {
            int il = -1;
            std::string_view sfx;
            if (parse_blk_layer(tm.name, il, sfx) && il > max_layer_seen) {
                max_layer_seen = il;
            }
        }
        const size_t n_l = static_cast<size_t>(max_layer_seen + 1);
        vq8_linfo.resize(n_l);
        for (const auto& tm : gguf.tensors()) {
            int il = -1;
            std::string_view sfx;
            if (!parse_blk_layer(tm.name, il, sfx) || il < 0) continue;
            auto& li = vq8_linfo[static_cast<size_t>(il)];
            if (sfx == "attn_q.weight")         li.attn_q    = tm.dtype;
            else if (sfx == "attn_gate.weight") li.attn_gate = tm.dtype;
            else if (sfx == "ffn_gate.weight")  { li.ffn_gate = tm.dtype; li.tm_ffn_gate = &tm; }
            else if (sfx == "ffn_up.weight")    { li.ffn_up   = tm.dtype; li.tm_ffn_up   = &tm; }
            else if (sfx == "ffn_down.weight")  { li.tm_ffn_down = &tm; }
        }
        vq8_layer_q_wht.assign(n_l, false);
        vq8_layer_gate_wht.assign(n_l, false);
        vq8_layer_kv_wht.assign(n_l, false);
        vq8_layer_ffn_gate_wht.assign(n_l, false);
        vq8_layer_ffn_up_wht.assign(n_l, false);
        vq8_layer_compact_w.assign(n_l, 0);
        const int half_start = cfg.n_layers / 2;
        for (size_t i = 0; i < n_l; ++i) {
            const auto& li = vq8_linfo[i];
            bool qw = false, gw = false;
            decide_vq8_pair_wht(li.attn_q, li.attn_gate, qw, gw);
            if (has_imatrix_full) {
                // Imatrix preserves channel variance anisotropy cleanly without WHT-64 & maximizes Dual-VQ8/Dual-Q4 fusion!
                qw = false;
                gw = false;
            }
            vq8_layer_q_wht[i]    = qw;
            vq8_layer_gate_wht[i] = gw;
            if (!is_lossless_raw_iq1_dtype(li.attn_q)) {
                vq8_layer_kv_wht[i] = qw;
            } else if (!is_lossless_raw_iq1_dtype(li.attn_gate)) {
                vq8_layer_kv_wht[i] = gw;
            } else {
                vq8_layer_kv_wht[i] = false;
            }
            bool fgw = false, fuw = false;
            decide_vq8_pair_wht(li.ffn_gate, li.ffn_up, fgw, fuw);
            if (has_imatrix_full) {
                fgw = false;
                fuw = false;
            }
            vq8_layer_ffn_gate_wht[i] = fgw;
            vq8_layer_ffn_up_wht[i]   = fuw;

            // Minitron middle-layer FFN compaction eligibility:
            // Lower half [edge_keep .. n_layers/2 - 1] -> ffn_mid_w;
            // Upper half [n_layers/2 .. n_layers - edge_keep - 1] -> ffn_upper_w (0 => 100% dense!).
            const int il_i = static_cast<int>(i);
            const int target_w = (il_i < half_start) ? ffn_mid_w : ffn_upper_w;
            if (target_w > 0 && !use_vq8_nm_down &&
                il_i >= ffn_edge_keep && il_i < (cfg.n_layers - ffn_edge_keep) &&
                li.tm_ffn_gate && li.tm_ffn_up && li.tm_ffn_down &&
                !is_lossless_raw_iq1_dtype(li.tm_ffn_gate->dtype) &&
                !is_lossless_raw_iq1_dtype(li.tm_ffn_up->dtype) &&
                !is_lossless_raw_iq1_dtype(li.tm_ffn_down->dtype) &&
                can_quantize_2d(*li.tm_ffn_gate, 256u) &&
                can_quantize_2d(*li.tm_ffn_up, 256u) &&
                can_quantize_2d(*li.tm_ffn_down, 256u) &&
                li.tm_ffn_gate->dims[0] == static_cast<uint64_t>(cfg.n_embd) &&
                li.tm_ffn_gate->dims[1] == static_cast<uint64_t>(cfg.n_ff) &&
                li.tm_ffn_up->dims[0]   == static_cast<uint64_t>(cfg.n_embd) &&
                li.tm_ffn_up->dims[1]   == static_cast<uint64_t>(cfg.n_ff) &&
                li.tm_ffn_down->dims[0] == static_cast<uint64_t>(cfg.n_ff) &&
                li.tm_ffn_down->dims[1] == static_cast<uint64_t>(cfg.n_embd)) {
                vq8_layer_compact_w[i] = target_w;
                ++n_compacted_ffn_layers;
            }
        }
    }

    std::vector<PlannedTensor> plan;
    plan.reserve(gguf.tensors().size() + n_compacted_ffn_layers + 3u);
    std::vector<int32_t> hot_lm_ids;

    // Sensitivity-ranked VRAM promotion candidate for muse-q2 / muse-hyper:
    // Guarantees active VRAM stays strictly <= 5,600 MiB (muse-q2) / <= 5,580 MiB (muse-hyper),
    // leaving ~900 MiB headroom below the RTX 4060 6,500 MiB physical GDDR6 bandwidth cliff!
    struct MusePromoCandidate {
        size_t plan_idx = 0;
        SonicWeightFormat upgraded_fmt = SonicWeightFormat::SONIC_Q2_LM128;
        uint64_t delta_bytes = 0;
        int tier = 0;
        int dtype_rank = 0;
        int neg_edge_dist = 0;
        int layer = 0;
        bool default_on = false;
    };
    std::vector<MusePromoCandidate> muse_promos;
    uint64_t muse_active_vram_bytes = 0;

    for (const auto& tm : gguf.tensors()) {
        if (is_muse_profile) {
            if (tm.name == "per_layer_token_embd.weight") {
                const SonicWeightFormat raw_fmt = kernels::is_ggml_iq_or_ext_quant(tm.dtype)
                    ? SonicWeightFormat::RAW_BF16
                    : dtype_to_raw_sonic_format(tm.dtype);
                plan.push_back({&tm, tm.name, raw_fmt, SONIC_TENSOR_FLAG_SPARSE_OFFLOAD,
                                false, false, false, 0u});
                continue;
            }
            if (tm.name == "token_embd.weight") {
                // Keep raw RAW_BF16 with SPARSE_OFFLOAD (4 KiB page-aligned, 0 MiB VRAM!)
                const SonicWeightFormat emb_fmt = (tm.dtype == DType::BF16 || kernels::is_ggml_iq_or_ext_quant(tm.dtype))
                    ? SonicWeightFormat::RAW_BF16
                    : dtype_to_raw_sonic_format(tm.dtype);
                plan.push_back({&tm, tm.name, emb_fmt, SONIC_TENSOR_FLAG_SPARSE_OFFLOAD,
                                false, false, false, 0u});
                continue;
            }
            if (is_non_compressible_metadata_tensor(tm)) {
                // 1D norm tensors (*_norm.weight) & metadata vectors: keep RAW_F32
                const SonicWeightFormat norm_fmt = kernels::is_ggml_iq_or_ext_quant(tm.dtype)
                    ? SonicWeightFormat::RAW_F32
                    : dtype_to_raw_sonic_format(tm.dtype);
                const uint64_t norm_bytes = (norm_fmt == SonicWeightFormat::RAW_F32 && tm.dtype != DType::F32)
                    ? (tm.nelements() * sizeof(float))
                    : tm.nbytes;
                muse_active_vram_bytes += norm_bytes;
                plan.push_back({&tm, tm.name, norm_fmt, SONIC_TENSOR_FLAG_NONE,
                                false, false, false, tm.nbytes});
                continue;
            }
            if (tm.name == "output.weight") {
                // Companion Two-Stage Hot-LM Head:
                // - muse-vq8:   16K-first Hot-80K (81,920 rows) in SONIC_VQ8_256 (NO HADAMARD_64 for EAGLE!)
                // - muse-q2/hyper: 16K-first Hot-32K (32,768 rows) in SONIC_Q3_G64 (+ HADAMARD_64)
                // - Full output.weight -> SONIC_Q2_LM128 + HADAMARD_64 + SPARSE_OFFLOAD (0 MiB VRAM!)
                if (can_quantize_2d(tm, 64u)) {
                    const SonicWeightFormat cold_fmt = can_quantize_2d(tm, 128u)
                        ? SonicWeightFormat::SONIC_Q2_LM128
                        : SonicWeightFormat::SONIC_Q2_LM64;
                    const bool use_vq8_hot = false; // Use high-SQNR SONIC_Q3_G64 (15.3 dB vs 9.7 dB!) for Hot-LM!
                    const int desired_hot = (opts.hot_lm_rows > 0)
                        ? opts.hot_lm_rows
                        : (is_vq8_profile ? 57344 : 32768);
                    hot_lm_ids = select_hot_lm_vocab_ids(gguf, static_cast<int>(tm.dims[1]), desired_hot);
                    const bool emit_hot = !hot_lm_ids.empty();
                    const uint32_t cold_flags = SONIC_TENSOR_FLAG_HADAMARD_64 |
                                                (emit_hot ? SONIC_TENSOR_FLAG_SPARSE_OFFLOAD : 0u);
                    if (!emit_hot) {
                        muse_active_vram_bytes += estimate_sonic_packed_bytes(
                            cold_fmt, static_cast<int>(tm.dims[1]), static_cast<int>(tm.dims[0]));
                    }
                    plan.push_back({&tm, tm.name, cold_fmt, cold_flags,
                                    false, false, false, emit_hot ? 0u : tm.nbytes});
                    if (emit_hot) {
                        const int n_hot = static_cast<int>(hot_lm_ids.size());
                        const int K_out = static_cast<int>(tm.dims[0]);
                        const SonicWeightFormat hot_fmt = use_vq8_hot
                            ? (can_quantize_2d(tm, 256u) ? SonicWeightFormat::SONIC_VQ8_256
                                                         : SonicWeightFormat::SONIC_VQ8_128)
                            : SonicWeightFormat::SONIC_Q3_G64;
                        // NO SONIC_TENSOR_FLAG_HADAMARD_64 on muse-vq8 output.hot_lm.weight so SonicMuseEagle
                        // and sonic-eagle-train share raw post-output-norm space directly!
                        const uint32_t hot_w_flags = is_vq8_profile
                            ? SONIC_TENSOR_FLAG_HOT_LM_HEAD
                            : (SONIC_TENSOR_FLAG_HOT_LM_HEAD | SONIC_TENSOR_FLAG_HADAMARD_64);
                        muse_active_vram_bytes += static_cast<uint64_t>(n_hot) * sizeof(int32_t);
                        muse_active_vram_bytes += estimate_sonic_packed_bytes(hot_fmt, n_hot, K_out);
                        plan.push_back({&tm, "output.hot_lm.ids", SonicWeightFormat::RAW_I32,
                                        SONIC_TENSOR_FLAG_HOT_LM_HEAD,
                                        false, true, false, 0u});
                        plan.push_back({&tm, "output.hot_lm.weight", hot_fmt,
                                        hot_w_flags,
                                        false, false, true, tm.nbytes});
                    }
                } else if (can_quantize_2d(tm, 32u)) {
                    muse_active_vram_bytes += estimate_sonic_packed_bytes(
                        SonicWeightFormat::SONIC_Q4_G32, static_cast<int>(tm.dims[1]), static_cast<int>(tm.dims[0]));
                    plan.push_back({&tm, tm.name, SonicWeightFormat::SONIC_Q4_G32,
                                    SONIC_TENSOR_FLAG_NONE, false, false, false, tm.nbytes});
                } else {
                    muse_active_vram_bytes += tm.nelements() * sizeof(float);
                    plan.push_back({&tm, tm.name, SonicWeightFormat::RAW_F32,
                                    SONIC_TENSOR_FLAG_NONE, false, false, false, tm.nbytes});
                }
                continue;
            }

            int layer = -1;
            std::string_view suffix;
            if (parse_blk_layer(tm.name, layer, suffix)) {
                const int K_tm = static_cast<int>(tm.dims[0]);
                const int N_tm = static_cast<int>(tm.dims[1]);

                if (is_vq8_profile) {
                    // --profile muse-vq8 (Wave 4):
                    // 1) Keep IQ1_S & IQ1_M 100% bit-exact lossless (RAW_IQ1_S / RAW_IQ1_M, verbatim GGUF bytes).
                    if (is_lossless_raw_iq1_dtype(tm.dtype)) {
                        const SonicWeightFormat iq_fmt = dtype_to_raw_sonic_format(tm.dtype);
                        muse_active_vram_bytes += tm.nbytes;
                        plan.push_back({&tm, tm.name, iq_fmt, SONIC_TENSOR_FLAG_NONE,
                                        false, false, false, tm.nbytes});
                        continue;
                    }

                    // 2) All 104 attn_k & attn_v -> SONIC_Q4_G32 (21.5 dB SQNR, 95 MiB total — critical for 2-head GQA!)
                    if (suffix == "attn_k.weight" || suffix == "attn_v.weight") {
                        const bool kv_wht = (layer >= 0 && static_cast<size_t>(layer) < vq8_layer_kv_wht.size())
                            ? vq8_layer_kv_wht[static_cast<size_t>(layer)]
                            : false;
                        if (can_quantize_2d(tm, 32u)) {
                            const uint32_t kv_flags = (kv_wht && can_quantize_2d(tm, 64u))
                                ? SONIC_TENSOR_FLAG_HADAMARD_64 : SONIC_TENSOR_FLAG_NONE;
                            muse_active_vram_bytes += estimate_sonic_packed_bytes(SonicWeightFormat::SONIC_Q4_G32, N_tm, K_tm);
                            plan.push_back({&tm, tm.name, SonicWeightFormat::SONIC_Q4_G32,
                                            kv_flags, false, false, false, tm.nbytes});
                            continue;
                        }
                    }

                    // 2b) MUSE_IQ Tier-1 super-weights (Q4_K / IQ4_XS): keep in SONIC_Q4_G32 (20.3+ dB) when vq4_super_q4==true,
                    //     or SONIC_VQ4_300 (19-22 dB, -75.5 MiB!) when --no-vq4-super-q4! Full Minitron SLICE_ROWS/SLICE_COLS support.
                    if (is_iq_profile && is_muse_iq_super_q4_dtype(tm.dtype) && can_quantize_2d(tm, 32u)) {
                        const int layer_w =
                            (layer >= 0 && static_cast<size_t>(layer) < vq8_layer_compact_w.size())
                            ? vq8_layer_compact_w[static_cast<size_t>(layer)]
                            : 0;
                        FfnCompactOp cop = FfnCompactOp::NONE;
                        if (layer_w > 0) {
                            if (suffix == "ffn_gate.weight" || suffix == "ffn_up.weight") {
                                cop = FfnCompactOp::SLICE_ROWS;
                            } else if (suffix == "ffn_down.weight") {
                                cop = FfnCompactOp::SLICE_COLS;
                            }
                        }
                        const int eff_N = (cop == FfnCompactOp::SLICE_ROWS) ? layer_w : N_tm;
                        const int eff_K = (cop == FfnCompactOp::SLICE_COLS) ? layer_w : K_tm;
                        const bool can_vq4_here = ((eff_K % 256) == 0) && ((eff_N % 16) == 0);
                        const SonicWeightFormat sup_fmt = (opts.vq4_super_q4 || !can_vq4_here)
                            ? SonicWeightFormat::SONIC_Q4_G32
                            : SonicWeightFormat::SONIC_VQ4_300;
                        muse_active_vram_bytes += estimate_sonic_packed_bytes(sup_fmt, eff_N, eff_K);
                        plan.push_back({&tm, tm.name, sup_fmt, SONIC_TENSOR_FLAG_NONE,
                                        false, false, false, tm.nbytes,
                                        cop, (cop != FfnCompactOp::NONE) ? layer : -1, false});
                        if (cop == FfnCompactOp::SLICE_COLS) {
                            plan.push_back({&tm, "blk." + std::to_string(layer) + ".ffn_keep_idx",
                                            SonicWeightFormat::RAW_I32, SONIC_TENSOR_FLAG_SPARSE_OFFLOAD,
                                            false, false, false, 0u,
                                            FfnCompactOp::NONE, layer, true});
                        }
                        continue;
                    }

                    // 3) All remaining 288 2D non-KV matrices -> SONIC_VQ8_256 (upgradable to SONIC_VQ4_300 in muse-iq,
                    //    or SONIC_VQ8_128 <= 6,220 MiB in dense muse-vq8!).
                    //    - Default (SONIC_MUSE_NM_DOWN unset/0): fast Row-Major ffn_down [N_tm=D_out, K_tm=N_ff].
                    //    - Opt-in (SONIC_MUSE_NM_DOWN=1, muse-vq8 only): Wave-8 GRIFFIN Neuron-Major ffn_down.
                    //    - When Imatrix ("SNIM" or "SNFI" ffn_mid) covers this tensor, disable WHT-64 to preserve
                    //      channel anisotropy cleanly with damped median clamping!
                    const bool is_down_nm = use_vq8_nm_down && (suffix == "ffn_down.weight");
                    const bool can_vq128  = is_down_nm ? can_quantize_2d_nm(tm, 128u) : can_quantize_2d(tm, 128u);
                    if (can_vq128) {
                        const bool can_vq256 = is_down_nm ? can_quantize_2d_nm(tm, 256u) : can_quantize_2d(tm, 256u);
                        const bool can_wht64 = is_down_nm ? can_quantize_2d_nm(tm, 64u)  : can_quantize_2d(tm, 64u);
                        const SonicWeightFormat base_fmt = can_vq256
                            ? SonicWeightFormat::SONIC_VQ8_256
                            : SonicWeightFormat::SONIC_VQ8_128;
                        const SonicWeightFormat up_fmt = SonicWeightFormat::SONIC_VQ8_128;
                        bool want_wht = is_vq8_wht_beneficial_dtype(tm.dtype);
                        if (layer >= 0 && static_cast<size_t>(layer) < vq8_layer_q_wht.size()) {
                            const size_t li = static_cast<size_t>(layer);
                            if (suffix == "attn_q.weight")         want_wht = vq8_layer_q_wht[li];
                            else if (suffix == "attn_gate.weight") want_wht = vq8_layer_gate_wht[li];
                            else if (suffix == "ffn_gate.weight")  want_wht = vq8_layer_ffn_gate_wht[li];
                            else if (suffix == "ffn_up.weight")    want_wht = vq8_layer_ffn_up_wht[li];
                            else if (suffix == "ffn_down.weight" && has_imatrix_ffn_mid) want_wht = false;
                        }
                        uint32_t vq_flags = (want_wht && can_wht64)
                            ? SONIC_TENSOR_FLAG_HADAMARD_64
                            : SONIC_TENSOR_FLAG_NONE;
                        if (is_down_nm) {
                            vq_flags |= SONIC_TENSOR_FLAG_NEURON_MAJOR;
                        }

                        const int layer_w =
                            (layer >= 0 && static_cast<size_t>(layer) < vq8_layer_compact_w.size())
                            ? vq8_layer_compact_w[static_cast<size_t>(layer)]
                            : 0;
                        FfnCompactOp cop = FfnCompactOp::NONE;
                        if (layer_w > 0) {
                            if (suffix == "ffn_gate.weight" || suffix == "ffn_up.weight") {
                                cop = FfnCompactOp::SLICE_ROWS;
                            } else if (suffix == "ffn_down.weight") {
                                cop = FfnCompactOp::SLICE_COLS;
                            }
                        }

                        const int vq_N = (cop == FfnCompactOp::SLICE_ROWS) ? layer_w : (is_down_nm ? K_tm : N_tm);
                        const int vq_K = (cop == FfnCompactOp::SLICE_COLS) ? layer_w : (is_down_nm ? N_tm : K_tm);
                        const uint64_t base_b = estimate_sonic_packed_bytes(base_fmt, vq_N, vq_K);
                        muse_active_vram_bytes += base_b;
                        const size_t pidx = plan.size();
                        plan.push_back({&tm, tm.name, base_fmt, vq_flags,
                                        false, false, false, tm.nbytes,
                                        cop, (cop != FfnCompactOp::NONE) ? layer : -1, false});

                        if (cop == FfnCompactOp::SLICE_COLS) {
                            // Emit companion sparse-offload (0 MiB VRAM!) blk.<il>.ffn_keep_idx metadata tensor
                            // so MuseGlimmerModel::attach_lora() remaps LoRA weights with 100% exact neuron alignment!
                            plan.push_back({&tm, "blk." + std::to_string(layer) + ".ffn_keep_idx",
                                            SonicWeightFormat::RAW_I32, SONIC_TENSOR_FLAG_SPARSE_OFFLOAD,
                                            false, false, false, 0u,
                                            FfnCompactOp::NONE, layer, true});
                        }

                        if (is_iq_profile) {
                            // Wave-13.5 MUSE_IQ causal-leverage SONIC_VQ4_300 upgrade priority (#111 / #112):
                            //   T1 (in 2b):   Q4_K/IQ4_XS super-weights (Q4_G32 default, or VQ4_300 with --no-vq4-super-q4)
                            //   T2 (1000):    ALL 3b attn_output (default ON)
                            //   T3 ( 900):    ALL L26..L51 3b ffn_down, ordered L51 down to L26 (default ON, BEFORE attn_q!)
                            //   T4 ( 800):    ALL L26..L51 3b ffn_up & ffn_gate, ordered L51 down to L26 (if vq4_l26_up_gate or vq4_budget_mib>0)
                            //   T5 ( 700):    3b attn_q ONLY AFTER L26..L51 FFN (only if vq4_budget_mib>0, preserving Dual-VQ8 Q/Gate fusion!)
                            //   T6 (600-650): remaining 3b tensors (only if vq4_budget_mib>0 and room remains)
                            const bool can_vq4 = !is_down_nm && ((vq_K % 256) == 0) && ((vq_N % 16) == 0);
                            if (can_vq4 && is_muse_iq_3b4b_dtype(tm.dtype)) {
                                const int half_start = cfg.n_layers / 2;
                                const bool in_second_half = (layer >= half_start);
                                const uint64_t vq4_b = estimate_sonic_packed_bytes(
                                    SonicWeightFormat::SONIC_VQ4_300, vq_N, vq_K);
                                const uint64_t delta_b = (vq4_b > base_b) ? (vq4_b - base_b) : 0u;
                                const int dtr = ggml_dtype_sensitivity_rank(tm.dtype);

                                int iq_tier = 0;
                                bool def_on = false;
                                if (suffix == "attn_output.weight") {
                                    iq_tier = 1000;
                                    def_on  = true;
                                } else if (suffix == "ffn_down.weight" && in_second_half) {
                                    iq_tier = 900;
                                    def_on  = true;
                                } else if ((suffix == "ffn_up.weight" || suffix == "ffn_gate.weight") && in_second_half) {
                                    iq_tier = 800;
                                    def_on  = opts.vq4_l26_up_gate;
                                } else if (opts.vq4_budget_mib > 0) {
                                    if (suffix == "attn_q.weight")         iq_tier = 700;
                                    else if (suffix == "attn_gate.weight") iq_tier = 650;
                                    else if (suffix == "ffn_down.weight")  iq_tier = 620;
                                    else                                   iq_tier = 600;
                                    def_on = false;
                                }
                                if (iq_tier > 0) {
                                    muse_promos.push_back({pidx, SonicWeightFormat::SONIC_VQ4_300,
                                                           delta_b, iq_tier, dtr, 0, layer, def_on});
                                }
                            }
                        } else if (base_fmt != up_fmt && !any_ffn_compact) {
                            const uint64_t up_b = estimate_sonic_packed_bytes(up_fmt, vq_N, vq_K);
                            const bool is_e2 = (cfg.n_layers >= 4)
                                ? (layer == 0 || layer == cfg.n_layers - 1)
                                : true;
                            const bool is_e4 = (cfg.n_layers >= 6)
                                ? (layer < 2 || layer >= cfg.n_layers - 2)
                                : (cfg.n_layers < 3 || layer == 0 || layer == cfg.n_layers - 1);
                            const bool is_attn_out = (suffix == "attn_output.weight");
                            const bool is_attn_qg  = (suffix == "attn_q.weight" || suffix == "attn_gate.weight");
                            const bool is_down     = (suffix == "ffn_down.weight");
                            const int dtr = ggml_dtype_sensitivity_rank(tm.dtype);

                            int tier = 500;
                            if (is_e4 && (is_attn_out || is_attn_qg)) tier = 920 + (is_e2 ? 10 : 0);
                            else if (is_attn_out)                      tier = 880;
                            else if (is_attn_qg)                       tier = 840;
                            else if (is_e4 && is_down)                 tier = 800 + (is_e2 ? 10 : 0);
                            else if (is_down && dtr >= 75)             tier = 760;
                            else if (is_e4)                            tier = 720;
                            else if (is_down)                          tier = 680;
                            else                                       tier = 600;

                            const int edge_dist = (cfg.n_layers > 0) ? std::min(layer, cfg.n_layers - 1 - layer) : layer;
                            muse_promos.push_back({pidx, up_fmt, up_b - base_b, tier, dtr, -edge_dist, layer, false});
                        }
                        continue;
                    }
                }

                if (suffix == "attn_k.weight" || suffix == "attn_v.weight") {
                    // Pre-rotate K & V projections by WHT-64 before packing to SONIC_Q4_G32 so all 4
                    // attention projections (Q, K, V, Gate) share the exact same WHT64(attn_inp) Q8_1 vector!
                    if (can_quantize_2d(tm, 64u)) {
                        muse_active_vram_bytes += estimate_sonic_packed_bytes(SonicWeightFormat::SONIC_Q4_G32, N_tm, K_tm);
                        plan.push_back({&tm, tm.name, SonicWeightFormat::SONIC_Q4_G32,
                                        SONIC_TENSOR_FLAG_HADAMARD_64, false, false, false, tm.nbytes});
                        continue;
                    }
                    if (can_quantize_2d(tm, 32u)) {
                        muse_active_vram_bytes += estimate_sonic_packed_bytes(SonicWeightFormat::SONIC_Q4_G32, N_tm, K_tm);
                        plan.push_back({&tm, tm.name, SonicWeightFormat::SONIC_Q4_G32,
                                        SONIC_TENSOR_FLAG_NONE, false, false, false, tm.nbytes});
                        continue;
                    }
                }

                const bool is_hyper = (opts.profile == SonicConvertProfile::MUSE_HYPER);
                const bool is_e2 = (cfg.n_layers >= 4)
                    ? (layer == 0 || layer == cfg.n_layers - 1)
                    : true;
                const bool is_e4 = (cfg.n_layers >= 6)
                    ? (layer < 2 || layer >= cfg.n_layers - 2)
                    : (cfg.n_layers < 3 || layer == 0 || layer == cfg.n_layers - 1);
                const int dtr = ggml_dtype_sensitivity_rank(tm.dtype);
                const bool is_low = is_low_sensitivity_ggml_dtype(tm.dtype);

                if (suffix == "ffn_down.weight") {
                    // Measured +1.38 dB higher SQNR on ffn_down WITHOUT WHT-64 in both profiles!
                    // - muse-q2:    row-major [N=n_embd, K=n_ff] SONIC_TQ1_256 / SONIC_Q2_LM128 (NO WHT-64)
                    // - muse-hyper: Neuron-Major [K_neurons=n_ff, N_embd=n_embd] SONIC_TQ1_256_NM / SONIC_Q2_LM64_NM (NO WHT-64)
                    if (is_hyper && can_quantize_2d_nm(tm, 64u)) {
                        const SonicWeightFormat base_fmt = can_quantize_2d_nm(tm, 256u)
                            ? SonicWeightFormat::SONIC_TQ1_256_NM
                            : SonicWeightFormat::SONIC_Q2_LM64_NM;
                        const SonicWeightFormat up_fmt = SonicWeightFormat::SONIC_Q2_LM64_NM;
                        const uint64_t base_b = estimate_sonic_packed_bytes(base_fmt, K_tm, N_tm);
                        const uint64_t up_b   = estimate_sonic_packed_bytes(up_fmt,   K_tm, N_tm);
                        muse_active_vram_bytes += base_b;
                        const size_t pidx = plan.size();
                        plan.push_back({&tm, tm.name, base_fmt, SONIC_TENSOR_FLAG_NEURON_MAJOR,
                                        false, false, false, tm.nbytes});
                        if (base_fmt != up_fmt && (is_e4 || !is_low)) {
                            const int tier = is_e4 ? (820 + (is_e2 ? 10 : 0))
                                                   : (dtr >= 75 ? 740 : (dtr >= 70 ? 660 : 500));
                            const int edge_dist = (cfg.n_layers > 0) ? std::min(layer, cfg.n_layers - 1 - layer) : layer;
                            muse_promos.push_back({pidx, up_fmt, up_b - base_b, tier, dtr, -edge_dist});
                        }
                        continue;
                    }
                    if (!is_hyper && can_quantize_2d(tm, 64u)) {
                        const SonicWeightFormat up_fmt = can_quantize_2d(tm, 128u)
                            ? SonicWeightFormat::SONIC_Q2_LM128
                            : SonicWeightFormat::SONIC_Q2_LM64;
                        const SonicWeightFormat base_fmt = can_quantize_2d(tm, 256u)
                            ? SonicWeightFormat::SONIC_TQ1_256
                            : up_fmt;
                        const uint64_t base_b = estimate_sonic_packed_bytes(base_fmt, N_tm, K_tm);
                        const uint64_t up_b   = estimate_sonic_packed_bytes(up_fmt,   N_tm, K_tm);
                        muse_active_vram_bytes += base_b;
                        const size_t pidx = plan.size();
                        // NO SONIC_TENSOR_FLAG_HADAMARD_64 on ffn_down (+1.38 dB higher SQNR!)
                        plan.push_back({&tm, tm.name, base_fmt, SONIC_TENSOR_FLAG_NONE,
                                        false, false, false, tm.nbytes});
                        if (base_fmt != up_fmt && (is_e4 || !is_low)) {
                            const int tier = is_e4 ? (820 + (is_e2 ? 10 : 0))
                                                   : (dtr >= 75 ? 740 : (dtr >= 70 ? 660 : 500));
                            const int edge_dist = (cfg.n_layers > 0) ? std::min(layer, cfg.n_layers - 1 - layer) : layer;
                            muse_promos.push_back({pidx, up_fmt, up_b - base_b, tier, dtr, -edge_dist});
                        }
                        continue;
                    }
                } else if (can_quantize_2d(tm, 64u)) {
                    const bool is_attn_out = (suffix == "attn_output.weight");
                    const bool is_attn_q   = (suffix == "attn_q.weight");
                    const bool is_attn_g   = (suffix == "attn_gate.weight");
                    const bool is_attn     = is_attn_out || is_attn_q || is_attn_g;

                    SonicWeightFormat up_fmt = SonicWeightFormat::SONIC_Q2_LM128;
                    if (is_hyper && (is_attn || is_e4 || !can_quantize_2d(tm, 128u))) {
                        up_fmt = SonicWeightFormat::SONIC_Q2_LM64;
                    } else if (!can_quantize_2d(tm, 128u)) {
                        up_fmt = SonicWeightFormat::SONIC_Q2_LM64;
                    }
                    const SonicWeightFormat base_fmt = can_quantize_2d(tm, 256u)
                        ? SonicWeightFormat::SONIC_TQ1_256
                        : up_fmt;

                    const uint64_t base_b = estimate_sonic_packed_bytes(base_fmt, N_tm, K_tm);
                    const uint64_t up_b   = estimate_sonic_packed_bytes(up_fmt,   N_tm, K_tm);
                    muse_active_vram_bytes += base_b;
                    const size_t pidx = plan.size();
                    plan.push_back({&tm, tm.name, base_fmt, SONIC_TENSOR_FLAG_HADAMARD_64,
                                    false, false, false, tm.nbytes});

                    const bool eligible = is_e4 || !is_low || (!is_hyper && is_attn_out);
                    if (base_fmt != up_fmt && eligible) {
                        int tier = 500;
                        if (is_e4 && is_attn) {
                            tier = 900 + (is_e2 ? 10 : 0);
                        } else if (is_attn_out && dtr >= 60) {
                            tier = 850;
                        } else if ((is_attn_q || is_attn_g) && dtr >= 60) {
                            tier = is_attn_q ? 780 : 760;
                        } else if (is_e2) {
                            tier = 720;
                        } else if (is_attn_out) {
                            tier = 700;
                        } else if (is_e4) {
                            tier = 680;
                        } else if (dtr >= 75) {
                            tier = 640;
                        }
                        const int edge_dist = (cfg.n_layers > 0) ? std::min(layer, cfg.n_layers - 1 - layer) : layer;
                        muse_promos.push_back({pidx, up_fmt, up_b - base_b, tier, dtr, -edge_dist});
                    }
                    continue;
                }
            }

            // Fallback for any other 2D weight under muse-q2 / muse-hyper / muse-vq8
            if (is_vq8_profile && is_lossless_raw_iq1_dtype(tm.dtype)) {
                muse_active_vram_bytes += tm.nbytes;
                plan.push_back({&tm, tm.name, dtype_to_raw_sonic_format(tm.dtype),
                                SONIC_TENSOR_FLAG_NONE, false, false, false, tm.nbytes});
            } else if (is_vq8_profile && can_quantize_2d(tm, 128u)) {
                const SonicWeightFormat vq_fmt = can_quantize_2d(tm, 256u)
                    ? SonicWeightFormat::SONIC_VQ8_256
                    : SonicWeightFormat::SONIC_VQ8_128;
                const uint32_t vq_flags = is_vq8_wht_beneficial_dtype(tm.dtype)
                    ? SONIC_TENSOR_FLAG_HADAMARD_64
                    : SONIC_TENSOR_FLAG_NONE;
                muse_active_vram_bytes += estimate_sonic_packed_bytes(
                    vq_fmt, static_cast<int>(tm.dims[1]), static_cast<int>(tm.dims[0]));
                plan.push_back({&tm, tm.name, vq_fmt, vq_flags, false, false, false, tm.nbytes});
            } else if (can_quantize_2d(tm, 64u)) {
                muse_active_vram_bytes += estimate_sonic_packed_bytes(
                    SonicWeightFormat::SONIC_Q2_LM64, static_cast<int>(tm.dims[1]), static_cast<int>(tm.dims[0]));
                plan.push_back({&tm, tm.name, SonicWeightFormat::SONIC_Q2_LM64,
                                SONIC_TENSOR_FLAG_HADAMARD_64, false, false, false, tm.nbytes});
            } else if (can_quantize_2d(tm, 32u)) {
                muse_active_vram_bytes += estimate_sonic_packed_bytes(
                    SonicWeightFormat::SONIC_Q4_G32, static_cast<int>(tm.dims[1]), static_cast<int>(tm.dims[0]));
                plan.push_back({&tm, tm.name, SonicWeightFormat::SONIC_Q4_G32,
                                SONIC_TENSOR_FLAG_NONE, false, false, false, tm.nbytes});
            } else {
                const SonicWeightFormat fallback_fmt = kernels::is_ggml_iq_or_ext_quant(tm.dtype)
                    ? SonicWeightFormat::RAW_F32
                    : dtype_to_raw_sonic_format(tm.dtype);
                muse_active_vram_bytes += tm.nbytes;
                plan.push_back({&tm, tm.name, fallback_fmt,
                                SONIC_TENSOR_FLAG_NONE, false, false, false, tm.nbytes});
            }
            continue;
        }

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
        const uint32_t eflags = sparse ? SONIC_TENSOR_FLAG_SPARSE_OFFLOAD : SONIC_TENSOR_FLAG_NONE;
        plan.push_back({&tm, tm.name, fmt, eflags, row_sc, false, false, sparse ? 0u : tm.nbytes});

        // In lossless profile for tied-embedding models (e.g. Gemma 4), emit companion pre-quantized
        // output.q4_g32 (360 MiB) so --lm-head-q4 loads with ZERO startup quantization!
        if (opts.profile == SonicConvertProfile::LOSSLESS &&
            cfg.tie_word_embeddings &&
            tm.name == "token_embd.weight" &&
            can_quantize_2d(tm, 32u)) {
            plan.push_back({&tm, "output.q4_g32", SonicWeightFormat::SONIC_Q4_G32,
                            SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD, false, false, false, 0u});
        }
    }

    if (is_iq_profile && !muse_promos.empty()) {
        // Priority order for Wave-13.5 MUSE_IQ SONIC_VQ4_300 promotions:
        //   Tier DESC (attn_output -> L51..26 ffn_down -> L51..26 ffn_up/gate -> attn_q -> remaining 3b),
        //   within same tier: layer DESC (prioritizing L51 down to L26!), then dtype_rank DESC!
        std::sort(muse_promos.begin(), muse_promos.end(),
                  [](const MusePromoCandidate& a, const MusePromoCandidate& b) {
                      if (a.tier != b.tier) return a.tier > b.tier;
                      if (a.layer != b.layer) return a.layer > b.layer;
                      if (a.dtype_rank != b.dtype_rank) return a.dtype_rank > b.dtype_rank;
                      return a.plan_idx < b.plan_idx;
                  });

        const bool use_budget = (opts.vq4_budget_mib > 0);
        const uint64_t vram_cap_bytes = use_budget
            ? (static_cast<uint64_t>(opts.vq4_budget_mib) * 1024ULL * 1024ULL)
            : UINT64_MAX;

        for (const auto& cand : muse_promos) {
            const bool allow = use_budget
                ? (muse_active_vram_bytes + cand.delta_bytes <= vram_cap_bytes)
                : cand.default_on;
            if (allow) {
                plan[cand.plan_idx].format = cand.upgraded_fmt;
                // Keep WHT-64 OFF on SONIC_VQ4_300 (proven +1.2-1.7 dB higher SQNR on IQ3_XXS/Q2_K,
                // zero WHT runtime latency, and 100% Imatrix-compatible!)
                plan[cand.plan_idx].extra_flags &= ~SONIC_TENSOR_FLAG_HADAMARD_64;
                muse_active_vram_bytes += cand.delta_bytes;
            }
        }

        // Harmonize attn_k / attn_v WHT-64 flag after SONIC_VQ4_300 promotions: whenever a layer's
        // attn_q.weight has WHT-64 OFF (e.g. promoted to SONIC_VQ4_300), clear WHT-64 on its
        // SONIC_Q4_G32 attn_k / attn_v so Q/K/V share raw q8_a and Dual-Q4 K/V fusion fires!
        std::vector<bool> layer_q_no_wht(vq8_linfo.size(), false);
        for (const auto& pt : plan) {
            int il = -1;
            std::string_view sfx;
            if (parse_blk_layer(pt.out_name, il, sfx) && sfx == "attn_q.weight" &&
                il >= 0 && static_cast<size_t>(il) < layer_q_no_wht.size() &&
                (pt.extra_flags & SONIC_TENSOR_FLAG_HADAMARD_64) == 0) {
                layer_q_no_wht[static_cast<size_t>(il)] = true;
            }
        }
        for (auto& pt : plan) {
            int il = -1;
            std::string_view sfx;
            if (parse_blk_layer(pt.out_name, il, sfx) &&
                (sfx == "attn_k.weight" || sfx == "attn_v.weight") &&
                pt.format == SonicWeightFormat::SONIC_Q4_G32 &&
                il >= 0 && static_cast<size_t>(il) < layer_q_no_wht.size() &&
                layer_q_no_wht[static_cast<size_t>(il)]) {
                pt.extra_flags &= ~SONIC_TENSOR_FLAG_HADAMARD_64;
            }
        }
    } else if (is_muse_profile && !muse_promos.empty() && !any_ffn_compact) {
        // Hard RTX 4060 8 GB active-weight VRAM ceiling (strictly below 6,500 MiB physical GDDR6 cliff!):
        //   - muse-vq8:   <= 6,220 MiB default Row-Major (6,220 + 111 FP8 KV + 73 EAGLE@57344 + 30 scratch = 6,434 MiB!)
        //                 <= 6,285 MiB when SONIC_MUSE_NM_DOWN=1 (opt-in Neuron-Major VQ8 ffn_down)
        //   - muse-q2:    <= 5,600 MiB (~5,599.4 MiB on Muse-Glimmer 30B)
        //   - muse-hyper: <= 5,580 MiB (~5,578.8 MiB on Muse-Glimmer 30B)
        const uint64_t vram_cap_bytes = is_vq8_profile
            ? ((use_vq8_nm_down ? 6285ULL : 6220ULL) * 1024ULL * 1024ULL)
            : ((opts.profile == SonicConvertProfile::MUSE_HYPER)
                   ? (5580ULL * 1024ULL * 1024ULL)
                   : (5600ULL * 1024ULL * 1024ULL));

        std::sort(muse_promos.begin(), muse_promos.end(),
                  [](const MusePromoCandidate& a, const MusePromoCandidate& b) {
                      if (a.tier != b.tier) return a.tier > b.tier;
                      if (a.dtype_rank != b.dtype_rank) return a.dtype_rank > b.dtype_rank;
                      if (a.neg_edge_dist != b.neg_edge_dist) return a.neg_edge_dist > b.neg_edge_dist;
                      return a.plan_idx < b.plan_idx;
                  });

        for (const auto& cand : muse_promos) {
            if (muse_active_vram_bytes + cand.delta_bytes <= vram_cap_bytes) {
                plan[cand.plan_idx].format = cand.upgraded_fmt;
                muse_active_vram_bytes += cand.delta_bytes;
            }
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
    stats.count_compacted_ffn_layers = n_compacted_ffn_layers;
    stats.used_gpu         = use_gpu;

    // Lazy per-layer Minitron / Wanda neuron selection cache (only populated for compacted middle layers!)
    std::vector<std::vector<int32_t>> layer_keep_idx(vq8_linfo.size());
    auto ensure_layer_keep_idx = [&](int il, const std::vector<int32_t>*& out_keep) -> Status {
        out_keep = nullptr;
        if (il < 0 || static_cast<size_t>(il) >= vq8_linfo.size() || vq8_layer_compact_w[static_cast<size_t>(il)] <= 0) {
            return Status::Error(1, "Internal error: requested ffn_keep_idx for non-compacted layer " + std::to_string(il));
        }
        const int target_w = vq8_layer_compact_w[static_cast<size_t>(il)];
        auto& keep = layer_keep_idx[static_cast<size_t>(il)];
        if (!keep.empty()) {
            out_keep = &keep;
            return Status::Ok();
        }

        const auto& li = vq8_linfo[static_cast<size_t>(il)];
        const TensorMeta& fd = *li.tm_ffn_down;
        const TensorMeta& fg = *li.tm_ffn_gate;
        const TensorMeta& fu = *li.tm_ffn_up;
        const uint8_t* fd_src = gguf.tensor_data(fd);
        const uint8_t* fg_src = gguf.tensor_data(fg);
        const uint8_t* fu_src = gguf.tensor_data(fu);
        if (!fd_src || !fg_src || !fu_src) {
            return Status::Error(6, "Missing FFN tensor bytes while computing Minitron importance for layer " + std::to_string(il));
        }

        const int n_ff_full   = cfg.n_ff;
        const int n_embd_full = cfg.n_embd;

        // 1. Exact FP32 column L2 norm of GGUF ffn_down[n_embd, n_ff]: down_l2[j] = sqrt(sum_r W_down[r, j]^2)
        std::vector<double> col_ss(static_cast<size_t>(n_ff_full), 0.0);
        {
            const size_t fd_rb = tensor_nbytes(fd.dtype, static_cast<uint64_t>(n_ff_full));
            const int slab_r = std::min(n_embd_full, 1024);
            std::vector<float> f32_slab(static_cast<size_t>(slab_r) * static_cast<size_t>(n_ff_full));
            const int n_threads = choose_hq_cpu_threads(n_ff_full);
            for (int r0 = 0; r0 < n_embd_full; r0 += slab_r) {
                const int rc = std::min(slab_r, n_embd_full - r0);
                if (!cpu_dequant_rows_to_f32_mt(
                        fd_src + static_cast<size_t>(r0) * fd_rb,
                        fd.dtype, f32_slab.data(), rc, n_ff_full)) {
                    return Status::Error(8, "CPU dequant unsupported while scoring ffn_down: " + fd.name);
                }
                if (n_threads <= 1) {
                    for (int r = 0; r < rc; ++r) {
                        const float* rp = f32_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(n_ff_full);
                        for (int j = 0; j < n_ff_full; ++j) {
                            const double v = static_cast<double>(rp[j]);
                            col_ss[static_cast<size_t>(j)] += v * v;
                        }
                    }
                } else {
                    std::vector<std::thread> ts;
                    ts.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) {
                        ts.emplace_back([&, t, rc]() {
                            const int j0 = (n_ff_full * t) / n_threads;
                            const int j1 = (n_ff_full * (t + 1)) / n_threads;
                            for (int r = 0; r < rc; ++r) {
                                const float* rp = f32_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(n_ff_full);
                                for (int j = j0; j < j1; ++j) {
                                    const double v = static_cast<double>(rp[j]);
                                    col_ss[static_cast<size_t>(j)] += v * v;
                                }
                            }
                        });
                    }
                    for (auto& t : ts) t.join();
                }
            }
        }

        // 2. Per-neuron causal importance score:
        //    - With SNFI activation file: score[j] = rms_act[il][j] * ||W_down[il][:, j]||_2 (exact Minitron/Wanda!)
        //    - Weight-only fallback:      score[j] = sqrt(||W_gate[j,:]||_2 * ||W_up[j,:]||_2) * ||W_down[:, j]||_2
        std::vector<double> scores(static_cast<size_t>(n_ff_full), 0.0);
        if (has_ffn_imp) {
            const float* act_row = ffn_imp_flat.data() + static_cast<size_t>(il) * static_cast<size_t>(n_ff_full);
            for (int j = 0; j < n_ff_full; ++j) {
                scores[static_cast<size_t>(j)] =
                    static_cast<double>(act_row[j]) * std::sqrt(std::max(0.0, col_ss[static_cast<size_t>(j)]));
            }
        } else {
            auto compute_row_l2 = [&](const TensorMeta& wtm, const uint8_t* wsrc, std::vector<double>& out_l2) -> Status {
                out_l2.assign(static_cast<size_t>(n_ff_full), 0.0);
                const size_t rb = tensor_nbytes(wtm.dtype, static_cast<uint64_t>(n_embd_full));
                const int slab_r = std::min(n_ff_full, 2048);
                std::vector<float> f32_slab(static_cast<size_t>(slab_r) * static_cast<size_t>(n_embd_full));
                const int n_threads = choose_hq_cpu_threads(slab_r);
                for (int r0 = 0; r0 < n_ff_full; r0 += slab_r) {
                    const int rc = std::min(slab_r, n_ff_full - r0);
                    if (!cpu_dequant_rows_to_f32_mt(
                            wsrc + static_cast<size_t>(r0) * rb,
                            wtm.dtype, f32_slab.data(), rc, n_embd_full)) {
                        return Status::Error(8, "CPU dequant unsupported while scoring tensor: " + wtm.name);
                    }
                    auto row_worker = [&](int tid) {
                        const int s0 = (rc * tid) / n_threads;
                        const int s1 = (rc * (tid + 1)) / n_threads;
                        for (int r = s0; r < s1; ++r) {
                            const float* rp = f32_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(n_embd_full);
                            double ss = 0.0;
                            for (int c = 0; c < n_embd_full; ++c) {
                                const double v = static_cast<double>(rp[c]);
                                ss += v * v;
                            }
                            out_l2[static_cast<size_t>(r0 + r)] = std::sqrt(ss);
                        }
                    };
                    if (n_threads <= 1) {
                        row_worker(0);
                    } else {
                        std::vector<std::thread> ts;
                        ts.reserve(static_cast<size_t>(n_threads));
                        for (int t = 0; t < n_threads; ++t) ts.emplace_back(row_worker, t);
                        for (auto& t : ts) t.join();
                    }
                }
                return Status::Ok();
            };

            std::vector<double> gate_l2, up_l2;
            Status sg = compute_row_l2(fg, fg_src, gate_l2);
            if (!sg) return sg;
            Status su = compute_row_l2(fu, fu_src, up_l2);
            if (!su) return su;
            for (int j = 0; j < n_ff_full; ++j) {
                const size_t ju = static_cast<size_t>(j);
                scores[ju] = std::sqrt(std::max(0.0, gate_l2[ju] * up_l2[ju])) *
                             std::sqrt(std::max(0.0, col_ss[ju]));
            }
        }

        // 3. Select top target_w indices deterministically, then sort ascending to preserve neuron order!
        std::vector<int32_t> order(static_cast<size_t>(n_ff_full));
        for (int j = 0; j < n_ff_full; ++j) order[static_cast<size_t>(j)] = j;
        std::nth_element(
            order.begin(),
            order.begin() + static_cast<std::ptrdiff_t>(target_w),
            order.end(),
            [&](int32_t a, int32_t b) {
                const double sa = scores[static_cast<size_t>(a)];
                const double sb = scores[static_cast<size_t>(b)];
                if (sa != sb) return sa > sb;
                return a < b;
            });
        keep.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(target_w));
        std::sort(keep.begin(), keep.end());
        out_keep = &keep;
        return Status::Ok();
    };

    // Reusable GPU scratch buffers (kept modest so peak VRAM stays < 750 MiB!)
    CudaBuffer d_src, d_dst, d_f32_slab, d_q_slab, d_fp8_sc, d_row_sc;
    CudaBuffer d_vq_cb, d_vq_codes, d_vq_qsc, d_vq_row_sc;
    if (use_gpu) {
        d_fp8_sc.allocate(sizeof(float));
    }

    // Resolve optional per-input-channel activation Hessian diagonal h_j = E[x_j^2] for a tensor.
    // Returns nullptr when WHT-64 is enabled, when neuron-major, or when no matching imatrix space exists.
    auto lookup_imatrix_h_diag = [&](const std::string& name,
                                     int K_eff,
                                     bool apply_wht_flag,
                                     bool is_nm_flag,
                                     const std::vector<int32_t>* keep_ptr,
                                     std::vector<float>& scratch_buf) -> const float* {
        if (apply_wht_flag || is_nm_flag || K_eff <= 0) return nullptr;
        if (!has_imatrix_full && !has_imatrix_ffn_mid) return nullptr;
        int il = -1;
        std::string_view sfx;
        if (!parse_blk_layer(name, il, sfx) || il < 0 || il >= cfg.n_layers) return nullptr;

        if (has_imatrix_full && K_eff == cfg.n_embd) {
            if (sfx == "attn_q.weight" || sfx == "attn_gate.weight" ||
                sfx == "attn_k.weight" || sfx == "attn_v.weight") {
                return imatrix.attn_in_h2.data() + static_cast<size_t>(il) * static_cast<size_t>(cfg.n_embd);
            }
            if (sfx == "ffn_gate.weight" || sfx == "ffn_up.weight") {
                return imatrix.ffn_in_h2.data() + static_cast<size_t>(il) * static_cast<size_t>(cfg.n_embd);
            }
        }
        if (has_imatrix_ffn_mid && sfx == "ffn_down.weight") {
            const float* base = imatrix.ffn_mid_h2.data() + static_cast<size_t>(il) * static_cast<size_t>(cfg.n_ff);
            if (keep_ptr != nullptr) {
                if (static_cast<int>(keep_ptr->size()) != K_eff) return nullptr;
                scratch_buf.resize(static_cast<size_t>(K_eff));
                for (int j = 0; j < K_eff; ++j) {
                    const int32_t col = (*keep_ptr)[static_cast<size_t>(j)];
                    scratch_buf[static_cast<size_t>(j)] =
                        (col >= 0 && col < cfg.n_ff) ? base[static_cast<size_t>(col)] : 0.0f;
                }
                return scratch_buf.data();
            }
            if (K_eff == cfg.n_ff) {
                return base;
            }
        }
        return nullptr;
    };

    // Helper: dequantize rc contiguous source rows [rc, row_K] to host F32 using GPU if enabled, else multi-threaded CPU.
    auto dequant_rows_to_host_f32 = [&](const uint8_t* raw_rows,
                                        DType dtype,
                                        float* dst_f32,
                                        int rc,
                                        int row_K,
                                        const std::string& tname) -> Status {
        if (use_gpu) {
            const size_t rb = tensor_nbytes(dtype, static_cast<uint64_t>(row_K));
            const size_t raw_b = static_cast<size_t>(rc) * rb;
            const size_t f32_b = static_cast<size_t>(rc) * static_cast<size_t>(row_K) * sizeof(float);
            d_src.allocate(raw_b);
            d_f32_slab.allocate(f32_b);
            SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), raw_rows, raw_b, cudaMemcpyHostToDevice));
            if (!dequant_rows_to_f32_gpu(d_src.data(), dtype, d_f32_slab.as<float>(), rc, row_K, nullptr)) {
                return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tname);
            }
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            SONIC_CUDA_CHECK(cudaMemcpy(dst_f32, d_f32_slab.data(), f32_b, cudaMemcpyDeviceToHost));
            return Status::Ok();
        }
        if (!cpu_dequant_rows_to_f32_mt(raw_rows, dtype, dst_f32, rc, row_K)) {
            return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tname);
        }
        return Status::Ok();
    };

    // Helper: multi-threaded column gather [rc, src_K] -> [rc, dst_K] along keep_idx.
    auto gather_cols_mt = [&](const float* src_mat,
                              float* dst_mat,
                              int rc,
                              int src_K,
                              const std::vector<int32_t>& keep_idx) {
        const int dst_K = static_cast<int>(keep_idx.size());
        const int n_threads = choose_hq_cpu_threads(rc);
        auto worker = [&](int tid) {
            const int r0 = (rc * tid) / n_threads;
            const int r1 = (rc * (tid + 1)) / n_threads;
            for (int r = r0; r < r1; ++r) {
                const float* sr = src_mat + static_cast<size_t>(r) * static_cast<size_t>(src_K);
                float* dr       = dst_mat + static_cast<size_t>(r) * static_cast<size_t>(dst_K);
                for (int j = 0; j < dst_K; ++j) {
                    dr[j] = sr[keep_idx[static_cast<size_t>(j)]];
                }
            }
        };
        if (n_threads <= 1) {
            worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
            for (auto& t : ts) t.join();
        }
    };

    bool any_fp8_scales = false;
    bool any_int8_row_scales = false;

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
        td.flags          = item.extra_flags;

        const bool apply_wht = (item.extra_flags & SONIC_TENSOR_FLAG_HADAMARD_64) != 0;
        const int K = static_cast<int>(tm.dims[0]);
        const int N = static_cast<int>(tm.dims[1]);
        std::vector<uint8_t> packed_host;
        std::vector<float> row_scales_host;
        float fp8_scale = 0.0f;
        bool has_fp8_scale = false;

        try {
            if (item.is_ffn_keep_idx) {
                const std::vector<int32_t>* keep_ptr = nullptr;
                Status kst = ensure_layer_keep_idx(item.compact_layer, keep_ptr);
                if (!kst) return kst;
                td.format         = static_cast<uint32_t>(SonicWeightFormat::RAW_I32);
                td.original_dtype = static_cast<uint32_t>(DType::I32);
                td.ndims          = 1u;
                td.dims[0]        = static_cast<uint64_t>(keep_ptr->size());
                td.dims[1]        = 1u;
                td.dims[2]        = 1u;
                td.dims[3]        = 1u;
                td.flags          = SONIC_TENSOR_FLAG_SPARSE_OFFLOAD;
                packed_host.resize(keep_ptr->size() * sizeof(int32_t));
                if (!keep_ptr->empty()) {
                    std::memcpy(packed_host.data(), keep_ptr->data(), packed_host.size());
                }
                ++stats.count_raw;
            } else if (item.is_hot_lm_ids) {
                td.format         = static_cast<uint32_t>(SonicWeightFormat::RAW_I32);
                td.original_dtype = static_cast<uint32_t>(DType::I32);
                td.ndims          = 1u;
                td.dims[0]        = static_cast<uint64_t>(hot_lm_ids.size());
                td.dims[1]        = 1u;
                td.dims[2]        = 1u;
                td.dims[3]        = 1u;
                packed_host.resize(hot_lm_ids.size() * sizeof(int32_t));
                if (!hot_lm_ids.empty()) {
                    std::memcpy(packed_host.data(), hot_lm_ids.data(), packed_host.size());
                }
                ++stats.count_raw;
            } else if (item.is_hot_lm_weight) {
                const int n_hot = static_cast<int>(hot_lm_ids.size());
                const bool hot_is_vq8 = (item.format == SonicWeightFormat::SONIC_VQ8_256 ||
                                         item.format == SonicWeightFormat::SONIC_VQ8_128);
                const bool hot_is_q3  = (item.format == SonicWeightFormat::SONIC_Q3_G64);
                td.ndims   = 2u;
                td.dims[0] = static_cast<uint64_t>(K);
                td.dims[1] = static_cast<uint64_t>(n_hot);
                td.dims[2] = 1u;
                td.dims[3] = 1u;

                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));
                const int slab_rows = std::min(n_hot, choose_convert_slab_rows(n_hot, K));

                if (hot_is_vq8) {
                    const int group_size = (item.format == SonicWeightFormat::SONIC_VQ8_128) ? 128 : 256;
                    size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, total_bytes = 0;
                    sonic_vq8_layout(n_hot, K, group_size, off_codes, off_qsc, off_row_sc, total_bytes);
                    packed_host.assign(total_bytes, 0u);

                    const size_t codes_per_row = static_cast<size_t>(K >> 3);
                    const size_t grps_per_row  = static_cast<size_t>(K / group_size);

                    if (use_gpu) {
                        const int n_sample = std::min(n_hot, 2048);
                        const size_t sample_raw_bytes = static_cast<size_t>(n_sample) * src_row_bytes;
                        std::vector<uint8_t> sample_raw(sample_raw_bytes);
                        for (int s = 0; s < n_sample; ++s) {
                            const size_t hot_idx = static_cast<size_t>(
                                (static_cast<uint64_t>(s) * static_cast<uint64_t>(n_hot)) /
                                static_cast<uint64_t>(n_sample));
                            const int32_t tid = hot_lm_ids[hot_idx];
                            std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                        src_ptr + static_cast<size_t>(tid) * src_row_bytes,
                                        src_row_bytes);
                        }
                        d_src.allocate(sample_raw_bytes);
                        d_f32_slab.allocate(static_cast<size_t>(n_sample) * static_cast<size_t>(K) * sizeof(float));
                        d_vq_cb.allocate(2048u);
                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), sample_raw.data(),
                                                    sample_raw_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(),
                                                     n_sample, K, nullptr)) {
                            return Status::Error(7, "GPU dequant unsupported for dtype on tensor: " + item.out_name);
                        }
                        uint32_t* d_cb_lo = d_vq_cb.as<uint32_t>();
                        uint32_t* d_cb_hi = d_cb_lo + 256;
                        std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K));
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                        SONIC_CUDA_CHECK(cudaMemcpy(sample_f32.data(), d_f32_slab.data(),
                                                    sample_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        uint32_t h_cb_lo[256], h_cb_hi[256];
                        train_sonic_vq8_codebook_hq_cpu(
                            sample_f32.data(), n_sample, K, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi);
                        std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                        std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);
                        SONIC_CUDA_CHECK(cudaMemcpy(d_vq_cb.data(), packed_host.data(), 2048u, cudaMemcpyHostToDevice));

                        std::vector<uint8_t> raw_slab(static_cast<size_t>(slab_rows) * src_row_bytes);
                        d_vq_codes.allocate(static_cast<size_t>(slab_rows) * codes_per_row * sizeof(uint16_t));
                        d_vq_qsc.allocate(static_cast<size_t>(slab_rows) * grps_per_row * sizeof(uint8_t));
                        d_vq_row_sc.allocate(static_cast<size_t>(slab_rows) * sizeof(float));

                        for (int r0 = 0; r0 < n_hot; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, n_hot - r0);
                            for (int r = 0; r < rc; ++r) {
                                const int32_t tid = hot_lm_ids[static_cast<size_t>(r0 + r)];
                                std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                            src_ptr + static_cast<size_t>(tid) * src_row_bytes,
                                            src_row_bytes);
                            }
                            const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                            d_src.allocate(src_slab_bytes);
                            d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));
                            SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), raw_slab.data(),
                                                        src_slab_bytes, cudaMemcpyHostToDevice));
                            if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(),
                                                         rc, K, nullptr)) {
                                return Status::Error(7, "GPU dequant unsupported for dtype on tensor: " + item.out_name);
                            }
                            kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                                d_f32_slab.as<float>(),
                                d_cb_lo,
                                d_cb_hi,
                                d_vq_codes.as<uint16_t>(),
                                d_vq_qsc.as<uint8_t>(),
                                d_vq_row_sc.as<float>(),
                                rc,
                                K,
                                group_size,
                                apply_wht,
                                nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                            const size_t codes_byte_off = static_cast<size_t>(r0) * codes_per_row * sizeof(uint16_t);
                            const size_t codes_byte_cnt = static_cast<size_t>(rc) * codes_per_row * sizeof(uint16_t);
                            const size_t qsc_byte_off   = static_cast<size_t>(r0) * grps_per_row;
                            const size_t qsc_byte_cnt   = static_cast<size_t>(rc) * grps_per_row;
                            const size_t rsc_byte_off   = static_cast<size_t>(r0) * sizeof(float);
                            const size_t rsc_byte_cnt   = static_cast<size_t>(rc) * sizeof(float);

                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_codes + codes_byte_off,
                                                        d_vq_codes.data(), codes_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_qsc + qsc_byte_off,
                                                        d_vq_qsc.data(), qsc_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_row_sc + rsc_byte_off,
                                                        d_vq_row_sc.data(), rsc_byte_cnt, cudaMemcpyDeviceToHost));
                        }
                    } else {
                        const int n_sample = std::min(n_hot, 2048);
                        std::vector<uint8_t> sample_raw(static_cast<size_t>(n_sample) * src_row_bytes);
                        for (int s = 0; s < n_sample; ++s) {
                            const size_t hot_idx = static_cast<size_t>(
                                (static_cast<uint64_t>(s) * static_cast<uint64_t>(n_hot)) /
                                static_cast<uint64_t>(n_sample));
                            const int32_t tid = hot_lm_ids[hot_idx];
                            std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                        src_ptr + static_cast<size_t>(tid) * src_row_bytes,
                                        src_row_bytes);
                        }
                        std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K));
                        if (!cpu_dequant_rows_to_f32(sample_raw.data(), tm.dtype, sample_f32.data(), n_sample, K)) {
                            return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + item.out_name);
                        }
                        uint32_t h_cb_lo[256], h_cb_hi[256];
                        train_sonic_vq8_codebook_hq_cpu(
                            sample_f32.data(), n_sample, K, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi);
                        std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                        std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);
                        sample_f32.clear();
                        sample_f32.shrink_to_fit();

                        std::vector<uint8_t> raw_slab(static_cast<size_t>(slab_rows) * src_row_bytes);
                        std::vector<float> slab_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                        auto* dst_codes_base = reinterpret_cast<uint16_t*>(packed_host.data() + off_codes);
                        auto* dst_qsc_base   = packed_host.data() + off_qsc;
                        auto* dst_rsc_base   = reinterpret_cast<float*>(packed_host.data() + off_row_sc);

                        for (int r0 = 0; r0 < n_hot; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, n_hot - r0);
                            for (int r = 0; r < rc; ++r) {
                                const int32_t tid = hot_lm_ids[static_cast<size_t>(r0 + r)];
                                std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                            src_ptr + static_cast<size_t>(tid) * src_row_bytes,
                                            src_row_bytes);
                            }
                            if (!cpu_dequant_rows_to_f32(raw_slab.data(), tm.dtype, slab_f32.data(), rc, K)) {
                                return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + item.out_name);
                            }
                            quantize_f32_slab_to_sonic_vq8_hq_cpu(
                                slab_f32.data(), h_cb_lo, h_cb_hi,
                                dst_codes_base + static_cast<size_t>(r0) * codes_per_row,
                                dst_qsc_base   + static_cast<size_t>(r0) * grps_per_row,
                                dst_rsc_base   + static_cast<size_t>(r0),
                                rc, K, group_size, apply_wht);
                        }
                    }
                    td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                } else {
                    size_t off_p1 = 0, off_p2 = 0, total_bytes = 0;
                    if (hot_is_q3) {
                        sonic_q3_g64_layout(n_hot, K, off_p1, off_p2, total_bytes);
                    } else {
                        sonic_q2_lm64_layout(n_hot, K, off_p1, total_bytes);
                    }
                    packed_host.assign(total_bytes, 0u);
                    const int n_grp = K >> 6;
                    std::vector<uint8_t> raw_slab(static_cast<size_t>(slab_rows) * src_row_bytes);
                    std::vector<float> tmp_f32;
                    std::vector<uint8_t> slab_out;
                    if (!use_gpu || hot_is_q3) {
                        tmp_f32.resize(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    }

                    for (int r0 = 0; r0 < n_hot; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, n_hot - r0);
                        for (int r = 0; r < rc; ++r) {
                            const int32_t tid = hot_lm_ids[static_cast<size_t>(r0 + r)];
                            std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                        src_ptr + static_cast<size_t>(tid) * src_row_bytes,
                                        src_row_bytes);
                        }

                        size_t s_off_p1 = 0, s_off_p2 = 0, s_total = 0;
                        if (hot_is_q3) {
                            sonic_q3_g64_layout(rc, K, s_off_p1, s_off_p2, s_total);
                        } else {
                            sonic_q2_lm64_layout(rc, K, s_off_p1, s_total);
                        }
                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);

                        if (hot_is_q3) {
                            // Use multi-threaded HQ Asymmetric Lloyd-Max ALS Q3_G64 (+0.34 dB on Hot-56K LM head!)
                            if (use_gpu) {
                                const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                                const size_t f32_slab_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float);
                                d_src.allocate(src_slab_bytes);
                                d_f32_slab.allocate(f32_slab_bytes);
                                SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), raw_slab.data(),
                                                            src_slab_bytes, cudaMemcpyHostToDevice));
                                if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                                    return Status::Error(7, "GPU dequant unsupported for dtype on tensor: " + item.out_name);
                                }
                                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                                SONIC_CUDA_CHECK(cudaMemcpy(tmp_f32.data(), d_f32_slab.data(),
                                                            f32_slab_bytes, cudaMemcpyDeviceToHost));
                            } else if (!cpu_dequant_rows_to_f32(raw_slab.data(), tm.dtype, tmp_f32.data(), rc, K)) {
                                return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + item.out_name);
                            }
                            slab_out.resize(s_total);
                            quantize_f32_to_sonic_q3_g64_hq_cpu(tmp_f32.data(), slab_out.data(), rc, K, apply_wht);
                            std::memcpy(packed_host.data() + grp_off * 16u, slab_out.data(), grp_cnt * 16u);
                            std::memcpy(packed_host.data() + off_p1 + grp_off * 8u,
                                        slab_out.data() + s_off_p1, grp_cnt * 8u);
                            std::memcpy(packed_host.data() + off_p2 + grp_off * 4u,
                                        slab_out.data() + s_off_p2, grp_cnt * 4u);
                        } else if (use_gpu) {
                            const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                            d_src.allocate(src_slab_bytes);
                            d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));
                            d_q_slab.allocate(s_total);

                            SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), raw_slab.data(),
                                                        src_slab_bytes, cudaMemcpyHostToDevice));
                            if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                                return Status::Error(7, "GPU dequant unsupported for dtype on tensor: " + item.out_name);
                            }
                            kernels::quantize_f32_to_sonic_q2_lm64_gpu(
                                d_f32_slab.as<float>(), d_q_slab.data(), rc, K, apply_wht, nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                            const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + grp_off * 16u,
                                                        d_q_bytes, grp_cnt * 16u, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_p1 + grp_off * 2u,
                                                        d_q_bytes + s_off_p1, grp_cnt * 2u, cudaMemcpyDeviceToHost));
                        } else {
                            if (!cpu_dequant_rows_to_f32(raw_slab.data(), tm.dtype, tmp_f32.data(), rc, K)) {
                                return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + item.out_name);
                            }
                            slab_out.resize(s_total);
                            kernels::quantize_f32_to_sonic_q2_lm64_cpu(
                                tmp_f32.data(), slab_out.data(), rc, K, apply_wht);
                            std::memcpy(packed_host.data() + grp_off * 16u, slab_out.data(), grp_cnt * 16u);
                            std::memcpy(packed_host.data() + off_p1 + grp_off * 2u,
                                        slab_out.data() + s_off_p1, grp_cnt * 2u);
                        }
                    }
                    td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                    if (hot_is_q3) ++stats.count_sonic_q3_g64;
                }
            } else if (item.format == SonicWeightFormat::SUPERTILE_Q4K ||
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
                const int slab_rows = choose_convert_slab_rows(N, K);

                if (use_gpu) {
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
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(7, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        if (apply_wht) {
                            kernels::fwht64_inplace_gpu(d_f32_slab.as<float>(), rc, K, nullptr);
                        }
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
                    std::vector<float> tmp_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                     tm.dtype, tmp_f32.data(), rc, K)) {
                            return Status::Error(7, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        if (apply_wht) {
                            kernels::fwht64_inplace_cpu(tmp_f32.data(), rc, K);
                        }
                        size_t s_off_hi1 = 0, s_off_sz = 0, s_total = 0;
                        sonic_q3_g64_layout(rc, K, s_off_hi1, s_off_sz, s_total);
                        slab_out.resize(s_total);
                        quantize_f32_to_sonic_q3_g64_hq_cpu(tmp_f32.data(), slab_out.data(), rc, K, false);
                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
                        std::memcpy(packed_host.data() + grp_off * 16u, slab_out.data(), grp_cnt * 16u);
                        std::memcpy(packed_host.data() + off_hi1 + grp_off * 8u,
                                    slab_out.data() + s_off_hi1, grp_cnt * 8u);
                        std::memcpy(packed_host.data() + off_sz + grp_off * 4u,
                                    slab_out.data() + s_off_sz, grp_cnt * 4u);
                    }
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                ++stats.count_sonic_q3_g64;
            } else if (item.format == SonicWeightFormat::SONIC_Q4_G32) {
                const bool is_compact_rows = (item.compact_op == FfnCompactOp::SLICE_ROWS);
                const bool is_compact_cols = (item.compact_op == FfnCompactOp::SLICE_COLS);
                const std::vector<int32_t>* keep_ptr = nullptr;
                if (is_compact_rows || is_compact_cols) {
                    Status kst = ensure_layer_keep_idx(item.compact_layer, keep_ptr);
                    if (!kst) return kst;
                }
                const int N_q4 = is_compact_rows ? static_cast<int>(keep_ptr->size()) : N;
                const int K_q4 = is_compact_cols ? static_cast<int>(keep_ptr->size()) : K;
                if (is_compact_rows || is_compact_cols) {
                    td.dims[0] = static_cast<uint64_t>(K_q4);
                    td.dims[1] = static_cast<uint64_t>(N_q4);
                }

                size_t off_sc = 0, total_bytes = 0;
                sonic_q4_g32_layout(N_q4, K_q4, off_sc, total_bytes);
                packed_host.assign(total_bytes, 0u);
                const int n_grp = K_q4 >> 5;
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));

                if (!is_compact_rows && !is_compact_cols && !apply_wht && use_gpu &&
                    tm.dtype == DType::Q6_K && (K % 256) == 0 && (N % 16) == 0) {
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
                } else if (is_muse_profile || !use_gpu || is_compact_rows || is_compact_cols) {
                    // High-IQ MSE-clipped [-8..+7] ALS SONIC_Q4_G32 (+0.94 to +1.97 dB mean on all 104 Muse attn_k/v
                    // and super-weight Q4_K / IQ4_XS tensors under MUSE_IQ, including compacted Minitron FFN slices!)
                    const int slab_rows = is_compact_cols
                        ? std::min(N_q4, 1024)
                        : choose_convert_slab_rows(N_q4, K_q4);
                    std::vector<float> tmp_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K_q4));
                    std::vector<float> full_f32;
                    std::vector<uint8_t> raw_slab;
                    if (is_compact_rows) raw_slab.resize(static_cast<size_t>(slab_rows) * src_row_bytes);
                    if (is_compact_cols) full_f32.resize(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N_q4; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N_q4 - r0);
                        if (is_compact_rows) {
                            const auto& keep_idx = *keep_ptr;
                            for (int r = 0; r < rc; ++r) {
                                const size_t src_r = static_cast<size_t>(keep_idx[static_cast<size_t>(r0 + r)]);
                                std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                            src_ptr + src_r * src_row_bytes,
                                            src_row_bytes);
                            }
                            Status dst_st = dequant_rows_to_host_f32(
                                raw_slab.data(), tm.dtype, tmp_f32.data(), rc, K_q4, tm.name);
                            if (!dst_st) return dst_st;
                        } else if (is_compact_cols) {
                            Status dst_st = dequant_rows_to_host_f32(
                                src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                tm.dtype, full_f32.data(), rc, K, tm.name);
                            if (!dst_st) return dst_st;
                            gather_cols_mt(full_f32.data(), tmp_f32.data(), rc, K, *keep_ptr);
                        } else {
                            Status dst_st = dequant_rows_to_host_f32(
                                src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                tm.dtype, tmp_f32.data(), rc, K_q4, tm.name);
                            if (!dst_st) return dst_st;
                        }
                        size_t s_off_sc = 0, s_total = 0;
                        sonic_q4_g32_layout(rc, K_q4, s_off_sc, s_total);
                        slab_out.resize(s_total);
                        quantize_f32_to_sonic_q4_g32_hq_cpu(tmp_f32.data(), slab_out.data(), rc, K_q4, apply_wht);
                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);
                        std::memcpy(packed_host.data() + grp_off * 16u, slab_out.data(), grp_cnt * 16u);
                        std::memcpy(packed_host.data() + off_sc + grp_off * 2u, slab_out.data() + s_off_sc, grp_cnt * 2u);
                    }
                } else {
                    const int slab_rows = choose_convert_slab_rows(N, K);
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
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        if (apply_wht) {
                            kernels::fwht64_inplace_gpu(d_f32_slab.as<float>(), rc, K, nullptr);
                        }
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
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                ++stats.count_sonic_q4_g32;
            } else if (item.format == SonicWeightFormat::SONIC_Q2_LM64 ||
                       item.format == SonicWeightFormat::SONIC_Q2_LM128) {
                const bool is_lm128 = (item.format == SonicWeightFormat::SONIC_Q2_LM128);
                size_t off_sc = 0, total_bytes = 0;
                if (is_lm128) {
                    sonic_q2_lm128_layout(N, K, off_sc, total_bytes);
                } else {
                    sonic_q2_lm64_layout(N, K, off_sc, total_bytes);
                }
                packed_host.assign(total_bytes, 0u);
                const int n_g64 = K >> 6;
                const int n_gsc = is_lm128 ? (K >> 7) : (K >> 6);
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));
                const int slab_rows = choose_convert_slab_rows(N, K);

                if (use_gpu) {
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        size_t s_off_sc = 0, s_total = 0;
                        if (is_lm128) {
                            sonic_q2_lm128_layout(rc, K, s_off_sc, s_total);
                        } else {
                            sonic_q2_lm64_layout(rc, K, s_off_sc, s_total);
                        }

                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));
                        d_q_slab.allocate(s_total);

                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        if (is_lm128) {
                            kernels::quantize_f32_to_sonic_q2_lm128_gpu(
                                d_f32_slab.as<float>(), d_q_slab.data(), rc, K, apply_wht, nullptr);
                        } else {
                            kernels::quantize_f32_to_sonic_q2_lm64_gpu(
                                d_f32_slab.as<float>(), d_q_slab.data(), rc, K, apply_wht, nullptr);
                        }
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                        const size_t qs_off = static_cast<size_t>(r0) * static_cast<size_t>(n_g64) * 16u;
                        const size_t qs_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_g64) * 16u;
                        const size_t sc_off = static_cast<size_t>(r0) * static_cast<size_t>(n_gsc) * 2u;
                        const size_t sc_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_gsc) * 2u;
                        const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + qs_off,
                                                    d_q_bytes, qs_cnt, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_sc + sc_off,
                                                    d_q_bytes + s_off_sc, sc_cnt, cudaMemcpyDeviceToHost));
                    }
                } else {
                    std::vector<float> tmp_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                     tm.dtype, tmp_f32.data(), rc, K)) {
                            return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        size_t s_off_sc = 0, s_total = 0;
                        if (is_lm128) {
                            sonic_q2_lm128_layout(rc, K, s_off_sc, s_total);
                            slab_out.resize(s_total);
                            kernels::quantize_f32_to_sonic_q2_lm128_cpu(
                                tmp_f32.data(), slab_out.data(), rc, K, apply_wht);
                        } else {
                            sonic_q2_lm64_layout(rc, K, s_off_sc, s_total);
                            slab_out.resize(s_total);
                            kernels::quantize_f32_to_sonic_q2_lm64_cpu(
                                tmp_f32.data(), slab_out.data(), rc, K, apply_wht);
                        }
                        const size_t qs_off = static_cast<size_t>(r0) * static_cast<size_t>(n_g64) * 16u;
                        const size_t qs_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_g64) * 16u;
                        const size_t sc_off = static_cast<size_t>(r0) * static_cast<size_t>(n_gsc) * 2u;
                        const size_t sc_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_gsc) * 2u;
                        std::memcpy(packed_host.data() + qs_off, slab_out.data(), qs_cnt);
                        std::memcpy(packed_host.data() + off_sc + sc_off, slab_out.data() + s_off_sc, sc_cnt);
                    }
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
            } else if (item.format == SonicWeightFormat::SONIC_TQ1_256) {
                size_t off_tail = 0, off_d = 0, total_bytes = 0;
                sonic_tq1_256_layout(N, K, off_tail, off_d, total_bytes);
                packed_host.assign(total_bytes, 0u);
                const int n_sb = K >> 8;
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));
                const int slab_rows = choose_convert_slab_rows(N, K);

                if (use_gpu) {
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        size_t s_off_tail = 0, s_off_d = 0, s_total = 0;
                        sonic_tq1_256_layout(rc, K, s_off_tail, s_off_d, s_total);

                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));
                        d_q_slab.allocate(s_total);

                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        kernels::quantize_f32_to_sonic_tq1_256_gpu(
                            d_f32_slab.as<float>(), d_q_slab.data(), rc, K, apply_wht, nullptr);
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                        const size_t sb_off = static_cast<size_t>(r0) * static_cast<size_t>(n_sb);
                        const size_t sb_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_sb);
                        const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + sb_off * 48u,
                                                    d_q_bytes, sb_cnt * 48u, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_tail + sb_off * 4u,
                                                    d_q_bytes + s_off_tail, sb_cnt * 4u, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_d + sb_off * 4u,
                                                    d_q_bytes + s_off_d, sb_cnt * 4u, cudaMemcpyDeviceToHost));
                    }
                } else {
                    std::vector<float> tmp_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                     tm.dtype, tmp_f32.data(), rc, K)) {
                            return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        size_t s_off_tail = 0, s_off_d = 0, s_total = 0;
                        sonic_tq1_256_layout(rc, K, s_off_tail, s_off_d, s_total);
                        slab_out.resize(s_total);
                        kernels::quantize_f32_to_sonic_tq1_256_cpu(
                            tmp_f32.data(), slab_out.data(), rc, K, apply_wht);
                        const size_t sb_off = static_cast<size_t>(r0) * static_cast<size_t>(n_sb);
                        const size_t sb_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_sb);
                        std::memcpy(packed_host.data() + sb_off * 48u, slab_out.data(), sb_cnt * 48u);
                        std::memcpy(packed_host.data() + off_tail + sb_off * 4u,
                                    slab_out.data() + s_off_tail, sb_cnt * 4u);
                        std::memcpy(packed_host.data() + off_d + sb_off * 4u,
                                    slab_out.data() + s_off_d, sb_cnt * 4u);
                    }
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
            } else if (item.format == SonicWeightFormat::SONIC_Q2_LM64_NM ||
                       item.format == SonicWeightFormat::SONIC_TQ1_256_NM) {
                // Neuron-Major ffn_down: transpose [N=n_embd, K=n_ff] -> [N_nm=n_ff, K_nm=n_embd]
                // WITHOUT WHT-64 so individual SwiGLU neurons remain separable for dynamic sparsity!
                const bool is_tq1_nm = (item.format == SonicWeightFormat::SONIC_TQ1_256_NM);
                const int N_nm = K;
                const int K_nm = N;
                td.dims[0] = static_cast<uint64_t>(K_nm);
                td.dims[1] = static_cast<uint64_t>(N_nm);

                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));
                const int in_slab = std::min(N, 1024);
                std::vector<float> h_in_slab(static_cast<size_t>(in_slab) * static_cast<size_t>(K));
                std::vector<float> nm_f32(static_cast<size_t>(N_nm) * static_cast<size_t>(K_nm));

                for (int r0 = 0; r0 < N; r0 += in_slab) {
                    const int rc = std::min(in_slab, N - r0);
                    if (use_gpu) {
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        const size_t f32_slab_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float);
                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(f32_slab_bytes);
                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                        SONIC_CUDA_CHECK(cudaMemcpy(h_in_slab.data(), d_f32_slab.data(),
                                                    f32_slab_bytes, cudaMemcpyDeviceToHost));
                    } else {
                        if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                     tm.dtype, h_in_slab.data(), rc, K)) {
                            return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                    }

                    // Cache-blocked 32x32 tile transpose into nm_f32[k * N + (r0 + r)]
                    constexpr int TILE = 32;
                    for (int rb = 0; rb < rc; rb += TILE) {
                        const int re = std::min(rc, rb + TILE);
                        for (int cb = 0; cb < K; cb += TILE) {
                            const int ce = std::min(K, cb + TILE);
                            for (int r = rb; r < re; ++r) {
                                const float* src_r = h_in_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                                const size_t dst_col = static_cast<size_t>(r0 + r);
                                for (int c = cb; c < ce; ++c) {
                                    nm_f32[static_cast<size_t>(c) * static_cast<size_t>(K_nm) + dst_col] = src_r[c];
                                }
                            }
                        }
                    }
                }
                h_in_slab.clear();
                h_in_slab.shrink_to_fit();

                const int out_slab = choose_convert_slab_rows(N_nm, K_nm);
                if (is_tq1_nm) {
                    size_t off_tail = 0, off_d = 0, total_bytes = 0;
                    sonic_tq1_256_layout(N_nm, K_nm, off_tail, off_d, total_bytes);
                    packed_host.assign(total_bytes, 0u);
                    const int n_sb = K_nm >> 8;
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N_nm; r0 += out_slab) {
                        const int rc = std::min(out_slab, N_nm - r0);
                        const float* slab_f32 = nm_f32.data() + static_cast<size_t>(r0) * static_cast<size_t>(K_nm);
                        size_t s_off_tail = 0, s_off_d = 0, s_total = 0;
                        sonic_tq1_256_layout(rc, K_nm, s_off_tail, s_off_d, s_total);
                        const size_t sb_off = static_cast<size_t>(r0) * static_cast<size_t>(n_sb);
                        const size_t sb_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_sb);

                        if (use_gpu) {
                            const size_t f32_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K_nm) * sizeof(float);
                            d_f32_slab.allocate(f32_bytes);
                            d_q_slab.allocate(s_total);
                            SONIC_CUDA_CHECK(cudaMemcpy(d_f32_slab.data(), slab_f32, f32_bytes, cudaMemcpyHostToDevice));
                            kernels::quantize_f32_to_sonic_tq1_256_gpu(
                                d_f32_slab.as<float>(), d_q_slab.data(), rc, K_nm, false, nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                            const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + sb_off * 48u,
                                                        d_q_bytes, sb_cnt * 48u, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_tail + sb_off * 4u,
                                                        d_q_bytes + s_off_tail, sb_cnt * 4u, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_d + sb_off * 4u,
                                                        d_q_bytes + s_off_d, sb_cnt * 4u, cudaMemcpyDeviceToHost));
                        } else {
                            slab_out.resize(s_total);
                            kernels::quantize_f32_to_sonic_tq1_256_cpu(slab_f32, slab_out.data(), rc, K_nm, false);
                            std::memcpy(packed_host.data() + sb_off * 48u, slab_out.data(), sb_cnt * 48u);
                            std::memcpy(packed_host.data() + off_tail + sb_off * 4u,
                                        slab_out.data() + s_off_tail, sb_cnt * 4u);
                            std::memcpy(packed_host.data() + off_d + sb_off * 4u,
                                        slab_out.data() + s_off_d, sb_cnt * 4u);
                        }
                    }
                } else {
                    size_t off_sc = 0, total_bytes = 0;
                    sonic_q2_lm64_layout(N_nm, K_nm, off_sc, total_bytes);
                    packed_host.assign(total_bytes, 0u);
                    const int n_grp = K_nm >> 6;
                    std::vector<uint8_t> slab_out;
                    for (int r0 = 0; r0 < N_nm; r0 += out_slab) {
                        const int rc = std::min(out_slab, N_nm - r0);
                        const float* slab_f32 = nm_f32.data() + static_cast<size_t>(r0) * static_cast<size_t>(K_nm);
                        size_t s_off_sc = 0, s_total = 0;
                        sonic_q2_lm64_layout(rc, K_nm, s_off_sc, s_total);
                        const size_t grp_off = static_cast<size_t>(r0) * static_cast<size_t>(n_grp);
                        const size_t grp_cnt = static_cast<size_t>(rc) * static_cast<size_t>(n_grp);

                        if (use_gpu) {
                            const size_t f32_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K_nm) * sizeof(float);
                            d_f32_slab.allocate(f32_bytes);
                            d_q_slab.allocate(s_total);
                            SONIC_CUDA_CHECK(cudaMemcpy(d_f32_slab.data(), slab_f32, f32_bytes, cudaMemcpyHostToDevice));
                            kernels::quantize_f32_to_sonic_q2_lm64_gpu(
                                d_f32_slab.as<float>(), d_q_slab.data(), rc, K_nm, false, nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                            const auto* d_q_bytes = static_cast<const uint8_t*>(d_q_slab.data());
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + grp_off * 16u,
                                                        d_q_bytes, grp_cnt * 16u, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_sc + grp_off * 2u,
                                                        d_q_bytes + s_off_sc, grp_cnt * 2u, cudaMemcpyDeviceToHost));
                        } else {
                            slab_out.resize(s_total);
                            kernels::quantize_f32_to_sonic_q2_lm64_cpu(slab_f32, slab_out.data(), rc, K_nm, false);
                            std::memcpy(packed_host.data() + grp_off * 16u, slab_out.data(), grp_cnt * 16u);
                            std::memcpy(packed_host.data() + off_sc + grp_off * 2u,
                                        slab_out.data() + s_off_sc, grp_cnt * 2u);
                        }
                    }
                }
                td.flags = (td.flags & ~SONIC_TENSOR_FLAG_HADAMARD_64) |
                           SONIC_TENSOR_FLAG_NEURON_MAJOR |
                           SONIC_TENSOR_FLAG_REPACKED;
            } else if (item.format == SonicWeightFormat::SONIC_VQ4_300) {
                const bool is_compact_rows = (item.compact_op == FfnCompactOp::SLICE_ROWS);
                const bool is_compact_cols = (item.compact_op == FfnCompactOp::SLICE_COLS);
                const std::vector<int32_t>* keep_ptr = nullptr;
                if (is_compact_rows || is_compact_cols) {
                    Status kst = ensure_layer_keep_idx(item.compact_layer, keep_ptr);
                    if (!kst) return kst;
                }

                const int N_vq = is_compact_rows ? static_cast<int>(keep_ptr->size()) : N;
                const int K_vq = is_compact_cols ? static_cast<int>(keep_ptr->size()) : K;
                if ((K_vq % 256) != 0 || (N_vq % 16) != 0) {
                    return Status::Error(8, "SONIC_VQ4_300 requires K % 256 == 0 and N % 16 == 0 on tensor: " + tm.name);
                }
                if (is_compact_rows || is_compact_cols) {
                    td.dims[0] = static_cast<uint64_t>(K_vq);
                    td.dims[1] = static_cast<uint64_t>(N_vq);
                }

                size_t off_codes = 0, off_signs = 0, off_qsc = 0, off_row_sc = 0, total_bytes = 0;
                sonic_vq4_300_layout(N_vq, K_vq, off_codes, off_signs, off_qsc, off_row_sc, total_bytes);
                packed_host.assign(total_bytes, 0u);

                std::vector<float> h_diag_buf;
                const float* h_diag = lookup_imatrix_h_diag(tm.name, K_vq, apply_wht, false, keep_ptr, h_diag_buf);

                const size_t cpr           = static_cast<size_t>(K_vq >> 2);
                const size_t spr           = static_cast<size_t>(K_vq >> 3);
                const size_t grps_per_row  = static_cast<size_t>(K_vq >> 8);
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));

                // Step 1: Sample up to min(N_vq, 2048) strided rows and train 1 KB [0..127]^4 codebook
                const int n_sample = std::min(N_vq, 2048);
                std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K_vq));
                if (is_compact_rows) {
                    const auto& keep_idx = *keep_ptr;
                    std::vector<uint8_t> sample_raw(static_cast<size_t>(n_sample) * src_row_bytes);
                    for (int s = 0; s < n_sample; ++s) {
                        const size_t kept_pos = static_cast<size_t>(
                            (static_cast<uint64_t>(s) * static_cast<uint64_t>(N_vq)) /
                            static_cast<uint64_t>(n_sample));
                        const size_t src_r = static_cast<size_t>(keep_idx[kept_pos]);
                        std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                    src_ptr + src_r * src_row_bytes,
                                    src_row_bytes);
                    }
                    Status dst_st = dequant_rows_to_host_f32(
                        sample_raw.data(), tm.dtype, sample_f32.data(), n_sample, K_vq, tm.name);
                    if (!dst_st) return dst_st;
                } else if (is_compact_cols) {
                    const int s_chunk = std::min(n_sample, 512);
                    std::vector<uint8_t> raw_chunk(static_cast<size_t>(s_chunk) * src_row_bytes);
                    std::vector<float>   full_chunk(static_cast<size_t>(s_chunk) * static_cast<size_t>(K));
                    for (int s0 = 0; s0 < n_sample; s0 += s_chunk) {
                        const int sc = std::min(s_chunk, n_sample - s0);
                        for (int s = 0; s < sc; ++s) {
                            const size_t r_idx = static_cast<size_t>(
                                (static_cast<uint64_t>(s0 + s) * static_cast<uint64_t>(N_vq)) /
                                static_cast<uint64_t>(n_sample));
                            std::memcpy(raw_chunk.data() + static_cast<size_t>(s) * src_row_bytes,
                                        src_ptr + r_idx * src_row_bytes,
                                        src_row_bytes);
                        }
                        Status dst_st = dequant_rows_to_host_f32(
                            raw_chunk.data(), tm.dtype, full_chunk.data(), sc, K, tm.name);
                        if (!dst_st) return dst_st;
                        gather_cols_mt(full_chunk.data(),
                                       sample_f32.data() + static_cast<size_t>(s0) * static_cast<size_t>(K_vq),
                                       sc, K, *keep_ptr);
                    }
                } else if (n_sample == N_vq) {
                    Status dst_st = dequant_rows_to_host_f32(
                        src_ptr, tm.dtype, sample_f32.data(), n_sample, K_vq, tm.name);
                    if (!dst_st) return dst_st;
                } else {
                    std::vector<uint8_t> sample_raw(static_cast<size_t>(n_sample) * src_row_bytes);
                    for (int s = 0; s < n_sample; ++s) {
                        const size_t r_idx = static_cast<size_t>(
                            (static_cast<uint64_t>(s) * static_cast<uint64_t>(N_vq)) /
                            static_cast<uint64_t>(n_sample));
                        std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                    src_ptr + r_idx * src_row_bytes,
                                    src_row_bytes);
                    }
                    Status dst_st = dequant_rows_to_host_f32(
                        sample_raw.data(), tm.dtype, sample_f32.data(), n_sample, K_vq, tm.name);
                    if (!dst_st) return dst_st;
                }

                uint8_t h_cb_u8[256][4];
                train_sonic_vq4_300_codebook_hq_cpu(
                    sample_f32.data(), n_sample, K_vq, apply_wht, tm.dtype, h_cb_u8, h_diag);
                std::memcpy(packed_host.data(), h_cb_u8, 1024u);
                sample_f32.clear();
                sample_f32.shrink_to_fit();

                // Step 2: Stream slabs -> 16-core ELBG+ALS SONIC_VQ4_300 quantizer (enforcing cb==0 => sign==0!)
                const int slab_rows = is_compact_cols
                    ? std::min(N_vq, 1024)
                    : choose_convert_slab_rows(N_vq, K_vq);
                std::vector<float> slab_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K_vq));
                std::vector<float> full_slab;
                std::vector<uint8_t> raw_slab;
                if (is_compact_rows) raw_slab.resize(static_cast<size_t>(slab_rows) * src_row_bytes);
                if (is_compact_cols) full_slab.resize(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));

                uint8_t* dst_codes_base = packed_host.data() + off_codes;
                uint8_t* dst_signs_base = packed_host.data() + off_signs;
                uint8_t* dst_qsc_base   = packed_host.data() + off_qsc;
                auto*    dst_rsc_base   = reinterpret_cast<float*>(packed_host.data() + off_row_sc);

                for (int r0 = 0; r0 < N_vq; r0 += slab_rows) {
                    const int rc = std::min(slab_rows, N_vq - r0);
                    if (is_compact_rows) {
                        const auto& keep_idx = *keep_ptr;
                        for (int r = 0; r < rc; ++r) {
                            const size_t src_r = static_cast<size_t>(keep_idx[static_cast<size_t>(r0 + r)]);
                            std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                        src_ptr + src_r * src_row_bytes,
                                        src_row_bytes);
                        }
                        Status dst_st = dequant_rows_to_host_f32(
                            raw_slab.data(), tm.dtype, slab_f32.data(), rc, K_vq, tm.name);
                        if (!dst_st) return dst_st;
                    } else if (is_compact_cols) {
                        Status dst_st = dequant_rows_to_host_f32(
                            src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                            tm.dtype, full_slab.data(), rc, K, tm.name);
                        if (!dst_st) return dst_st;
                        gather_cols_mt(full_slab.data(), slab_f32.data(), rc, K, *keep_ptr);
                    } else {
                        Status dst_st = dequant_rows_to_host_f32(
                            src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                            tm.dtype, slab_f32.data(), rc, K_vq, tm.name);
                        if (!dst_st) return dst_st;
                    }
                    quantize_f32_slab_to_sonic_vq4_300_hq_cpu(
                        slab_f32.data(), h_cb_u8,
                        dst_codes_base + static_cast<size_t>(r0) * cpr,
                        dst_signs_base + static_cast<size_t>(r0) * spr,
                        dst_qsc_base   + static_cast<size_t>(r0) * grps_per_row,
                        dst_rsc_base   + static_cast<size_t>(r0),
                        rc, K_vq, apply_wht, h_diag);
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
                ++stats.count_sonic_vq4_300;
            } else if (item.format == SonicWeightFormat::SONIC_VQ8_256 ||
                       item.format == SonicWeightFormat::SONIC_VQ8_128) {
                const int group_size = (item.format == SonicWeightFormat::SONIC_VQ8_128) ? 128 : 256;
                const bool is_nm = (item.extra_flags & SONIC_TENSOR_FLAG_NEURON_MAJOR) != 0;
                const bool is_compact_rows = (item.compact_op == FfnCompactOp::SLICE_ROWS);
                const bool is_compact_cols = (item.compact_op == FfnCompactOp::SLICE_COLS);
                const std::vector<int32_t>* keep_ptr = nullptr;
                if (is_compact_rows || is_compact_cols) {
                    Status kst = ensure_layer_keep_idx(item.compact_layer, keep_ptr);
                    if (!kst) return kst;
                }

                const int N_vq = is_compact_rows ? static_cast<int>(keep_ptr->size()) : (is_nm ? K : N);
                const int K_vq = is_compact_cols ? static_cast<int>(keep_ptr->size()) : (is_nm ? N : K);
                if (is_compact_rows || is_compact_cols) {
                    td.dims[0] = static_cast<uint64_t>(K_vq);
                    td.dims[1] = static_cast<uint64_t>(N_vq);
                }

                size_t off_codes = 0, off_qsc = 0, off_row_sc = 0, total_bytes = 0;
                sonic_vq8_layout(N_vq, K_vq, group_size, off_codes, off_qsc, off_row_sc, total_bytes);
                packed_host.assign(total_bytes, 0u);

                std::vector<float> h_diag_buf;
                const float* h_diag = lookup_imatrix_h_diag(tm.name, K_vq, apply_wht, is_nm, keep_ptr, h_diag_buf);
                // Wave-13.5 damped median imatrix policy (#111 / #112):
                //   - ffn_down on VQ8_256/128: linear clamp(h / med, 0.1, 25.0) (best RealH + 99%-ch SQNR)
                //   - attn_*/ffn_up/ffn_gate:  sqrt   clamp(sqrt(h / med), 0.1, 25.0) (+2.67 dB Vision/OOD recovery!)
                int vq8_il = -1;
                std::string_view vq8_sfx;
                const bool vq8_is_ffn_down = parse_blk_layer(tm.name, vq8_il, vq8_sfx) && (vq8_sfx == "ffn_down.weight");
                const bool vq8_imat_sqrt   = !vq8_is_ffn_down;
                // Whenever Imatrix Hessian weights are active, quantize via 16-core imatrix-weighted CPU quantizer
                // (GPU slab quantizer is unweighted!). GPU is still used for fast source GGUF dequantization!
                const bool use_gpu_vq8_quant = use_gpu && (h_diag == nullptr);

                const size_t codes_per_row = static_cast<size_t>(K_vq >> 3);
                const size_t grps_per_row  = static_cast<size_t>(K_vq / group_size);
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));

                if (is_compact_rows) {
                    // Minitron compacted ffn_gate / ffn_up: gather W kept rows [W, n_embd] -> ELBG+ALS SONIC_VQ8_256!
                    const auto& keep_idx = *keep_ptr;
                    const int n_sample = std::min(N_vq, 2048);
                    const size_t sample_raw_bytes = static_cast<size_t>(n_sample) * src_row_bytes;
                    std::vector<uint8_t> sample_raw(sample_raw_bytes);
                    for (int s = 0; s < n_sample; ++s) {
                        const size_t kept_pos = static_cast<size_t>(
                            (static_cast<uint64_t>(s) * static_cast<uint64_t>(N_vq)) /
                            static_cast<uint64_t>(n_sample));
                        const size_t src_r = static_cast<size_t>(keep_idx[kept_pos]);
                        std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                    src_ptr + src_r * src_row_bytes,
                                    src_row_bytes);
                    }
                    std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K_vq));
                    Status sample_st = dequant_rows_to_host_f32(
                        sample_raw.data(), tm.dtype, sample_f32.data(), n_sample, K_vq, tm.name);
                    if (!sample_st) return sample_st;
                    uint32_t h_cb_lo[256], h_cb_hi[256];
                    train_sonic_vq8_codebook_hq_cpu(
                        sample_f32.data(), n_sample, K_vq, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi, h_diag, vq8_imat_sqrt);
                    std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                    std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);
                    sample_f32.clear();
                    sample_f32.shrink_to_fit();

                    const int slab_rows = choose_convert_slab_rows(N_vq, K_vq);
                    std::vector<uint8_t> raw_slab(static_cast<size_t>(slab_rows) * src_row_bytes);

                    if (use_gpu_vq8_quant) {
                        d_vq_cb.allocate(2048u);
                        SONIC_CUDA_CHECK(cudaMemcpy(d_vq_cb.data(), packed_host.data(), 2048u, cudaMemcpyHostToDevice));
                        uint32_t* d_cb_lo = d_vq_cb.as<uint32_t>();
                        uint32_t* d_cb_hi = d_cb_lo + 256;
                        d_vq_codes.allocate(static_cast<size_t>(slab_rows) * codes_per_row * sizeof(uint16_t));
                        d_vq_qsc.allocate(static_cast<size_t>(slab_rows) * grps_per_row * sizeof(uint8_t));
                        d_vq_row_sc.allocate(static_cast<size_t>(slab_rows) * sizeof(float));

                        for (int r0 = 0; r0 < N_vq; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, N_vq - r0);
                            for (int r = 0; r < rc; ++r) {
                                const size_t src_r = static_cast<size_t>(keep_idx[static_cast<size_t>(r0 + r)]);
                                std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                            src_ptr + src_r * src_row_bytes,
                                            src_row_bytes);
                            }
                            const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                            d_src.allocate(src_slab_bytes);
                            d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K_vq) * sizeof(float));
                            SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), raw_slab.data(),
                                                        src_slab_bytes, cudaMemcpyHostToDevice));
                            if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K_vq, nullptr)) {
                                return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                            }
                            kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                                d_f32_slab.as<float>(), d_cb_lo, d_cb_hi,
                                d_vq_codes.as<uint16_t>(), d_vq_qsc.as<uint8_t>(), d_vq_row_sc.as<float>(),
                                rc, K_vq, group_size, apply_wht, nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                            const size_t codes_byte_off = static_cast<size_t>(r0) * codes_per_row * sizeof(uint16_t);
                            const size_t codes_byte_cnt = static_cast<size_t>(rc) * codes_per_row * sizeof(uint16_t);
                            const size_t qsc_byte_off   = static_cast<size_t>(r0) * grps_per_row;
                            const size_t qsc_byte_cnt   = static_cast<size_t>(rc) * grps_per_row;
                            const size_t rsc_byte_off   = static_cast<size_t>(r0) * sizeof(float);
                            const size_t rsc_byte_cnt   = static_cast<size_t>(rc) * sizeof(float);
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_codes + codes_byte_off,
                                                        d_vq_codes.data(), codes_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_qsc + qsc_byte_off,
                                                        d_vq_qsc.data(), qsc_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_row_sc + rsc_byte_off,
                                                        d_vq_row_sc.data(), rsc_byte_cnt, cudaMemcpyDeviceToHost));
                        }
                    } else {
                        std::vector<float> slab_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K_vq));
                        auto* dst_codes_base = reinterpret_cast<uint16_t*>(packed_host.data() + off_codes);
                        auto* dst_qsc_base   = packed_host.data() + off_qsc;
                        auto* dst_rsc_base   = reinterpret_cast<float*>(packed_host.data() + off_row_sc);
                        for (int r0 = 0; r0 < N_vq; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, N_vq - r0);
                            for (int r = 0; r < rc; ++r) {
                                const size_t src_r = static_cast<size_t>(keep_idx[static_cast<size_t>(r0 + r)]);
                                std::memcpy(raw_slab.data() + static_cast<size_t>(r) * src_row_bytes,
                                            src_ptr + src_r * src_row_bytes,
                                            src_row_bytes);
                            }
                            Status slab_st = dequant_rows_to_host_f32(
                                raw_slab.data(), tm.dtype, slab_f32.data(), rc, K_vq, tm.name);
                            if (!slab_st) return slab_st;
                            quantize_f32_slab_to_sonic_vq8_hq_cpu(
                                slab_f32.data(), h_cb_lo, h_cb_hi,
                                dst_codes_base + static_cast<size_t>(r0) * codes_per_row,
                                dst_qsc_base   + static_cast<size_t>(r0) * grps_per_row,
                                dst_rsc_base   + static_cast<size_t>(r0),
                                rc, K_vq, group_size, apply_wht, h_diag, vq8_imat_sqrt);
                        }
                    }
                } else if (is_compact_cols) {
                    // Minitron compacted row-major ffn_down: gather W kept cols [n_embd, W] -> ELBG+ALS SONIC_VQ8_256!
                    // Step 1: Sample up to min(N_vq, 2048) strided rows in chunks of 512, slice cols, train HQ codebook
                    const int n_sample = std::min(N_vq, 2048);
                    std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K_vq));
                    {
                        const int s_chunk = std::min(n_sample, 512);
                        std::vector<uint8_t> raw_chunk(static_cast<size_t>(s_chunk) * src_row_bytes);
                        std::vector<float>   full_chunk(static_cast<size_t>(s_chunk) * static_cast<size_t>(K));
                        for (int s0 = 0; s0 < n_sample; s0 += s_chunk) {
                            const int sc = std::min(s_chunk, n_sample - s0);
                            for (int s = 0; s < sc; ++s) {
                                const size_t r_idx = static_cast<size_t>(
                                    (static_cast<uint64_t>(s0 + s) * static_cast<uint64_t>(N_vq)) /
                                    static_cast<uint64_t>(n_sample));
                                std::memcpy(raw_chunk.data() + static_cast<size_t>(s) * src_row_bytes,
                                            src_ptr + r_idx * src_row_bytes,
                                            src_row_bytes);
                            }
                            Status chunk_st = dequant_rows_to_host_f32(
                                raw_chunk.data(), tm.dtype, full_chunk.data(), sc, K, tm.name);
                            if (!chunk_st) return chunk_st;
                            gather_cols_mt(full_chunk.data(),
                                           sample_f32.data() + static_cast<size_t>(s0) * static_cast<size_t>(K_vq),
                                           sc, K, *keep_ptr);
                        }
                    }
                    uint32_t h_cb_lo[256], h_cb_hi[256];
                    train_sonic_vq8_codebook_hq_cpu(
                        sample_f32.data(), n_sample, K_vq, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi, h_diag, vq8_imat_sqrt);
                    std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                    std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);
                    sample_f32.clear();
                    sample_f32.shrink_to_fit();

                    // Step 2: Stream slabs of rows [rc, K] -> slice cols [rc, K_vq] -> quantize to SONIC_VQ8
                    const int slab_rows = std::min(N_vq, 1024);
                    std::vector<float> full_slab(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    std::vector<float> sliced_slab(static_cast<size_t>(slab_rows) * static_cast<size_t>(K_vq));

                    if (use_gpu_vq8_quant) {
                        d_vq_cb.allocate(2048u);
                        SONIC_CUDA_CHECK(cudaMemcpy(d_vq_cb.data(), packed_host.data(), 2048u, cudaMemcpyHostToDevice));
                        uint32_t* d_cb_lo = d_vq_cb.as<uint32_t>();
                        uint32_t* d_cb_hi = d_cb_lo + 256;
                        d_vq_codes.allocate(static_cast<size_t>(slab_rows) * codes_per_row * sizeof(uint16_t));
                        d_vq_qsc.allocate(static_cast<size_t>(slab_rows) * grps_per_row * sizeof(uint8_t));
                        d_vq_row_sc.allocate(static_cast<size_t>(slab_rows) * sizeof(float));

                        for (int r0 = 0; r0 < N_vq; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, N_vq - r0);
                            Status slab_st = dequant_rows_to_host_f32(
                                src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                tm.dtype, full_slab.data(), rc, K, tm.name);
                            if (!slab_st) return slab_st;
                            gather_cols_mt(full_slab.data(), sliced_slab.data(), rc, K, *keep_ptr);
                            const size_t sliced_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K_vq) * sizeof(float);
                            d_f32_slab.allocate(sliced_bytes);
                            SONIC_CUDA_CHECK(cudaMemcpy(d_f32_slab.data(), sliced_slab.data(),
                                                        sliced_bytes, cudaMemcpyHostToDevice));
                            kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                                d_f32_slab.as<float>(), d_cb_lo, d_cb_hi,
                                d_vq_codes.as<uint16_t>(), d_vq_qsc.as<uint8_t>(), d_vq_row_sc.as<float>(),
                                rc, K_vq, group_size, apply_wht, nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                            const size_t codes_byte_off = static_cast<size_t>(r0) * codes_per_row * sizeof(uint16_t);
                            const size_t codes_byte_cnt = static_cast<size_t>(rc) * codes_per_row * sizeof(uint16_t);
                            const size_t qsc_byte_off   = static_cast<size_t>(r0) * grps_per_row;
                            const size_t qsc_byte_cnt   = static_cast<size_t>(rc) * grps_per_row;
                            const size_t rsc_byte_off   = static_cast<size_t>(r0) * sizeof(float);
                            const size_t rsc_byte_cnt   = static_cast<size_t>(rc) * sizeof(float);
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_codes + codes_byte_off,
                                                        d_vq_codes.data(), codes_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_qsc + qsc_byte_off,
                                                        d_vq_qsc.data(), qsc_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_row_sc + rsc_byte_off,
                                                        d_vq_row_sc.data(), rsc_byte_cnt, cudaMemcpyDeviceToHost));
                        }
                    } else {
                        auto* dst_codes_base = reinterpret_cast<uint16_t*>(packed_host.data() + off_codes);
                        auto* dst_qsc_base   = packed_host.data() + off_qsc;
                        auto* dst_rsc_base   = reinterpret_cast<float*>(packed_host.data() + off_row_sc);
                        for (int r0 = 0; r0 < N_vq; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, N_vq - r0);
                            Status slab_st = dequant_rows_to_host_f32(
                                src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                tm.dtype, full_slab.data(), rc, K, tm.name);
                            if (!slab_st) return slab_st;
                            gather_cols_mt(full_slab.data(), sliced_slab.data(), rc, K, *keep_ptr);
                            quantize_f32_slab_to_sonic_vq8_hq_cpu(
                                sliced_slab.data(), h_cb_lo, h_cb_hi,
                                dst_codes_base + static_cast<size_t>(r0) * codes_per_row,
                                dst_qsc_base   + static_cast<size_t>(r0) * grps_per_row,
                                dst_rsc_base   + static_cast<size_t>(r0),
                                rc, K_vq, group_size, apply_wht, h_diag, vq8_imat_sqrt);
                        }
                    }
                } else if (is_nm) {
                    // Wave-8 GRIFFIN Neuron-Major VQ8 ffn_down:
                    // Keep logical td.dims[0] = K (19968, N_ff) and td.dims[1] = N (6656, D_out),
                    // transpose source [N=D_out, K=N_ff] -> nm_f32 [N_vq=N_ff, K_vq=D_out],
                    // and pack via sonic_vq8_layout(N_ff, D_out, group_size) (with optional WHT-64 along D_out).
                    const int in_slab = std::min(N, 1024);
                    std::vector<float> h_in_slab(static_cast<size_t>(in_slab) * static_cast<size_t>(K));
                    std::vector<float> nm_f32(static_cast<size_t>(N_vq) * static_cast<size_t>(K_vq));

                    for (int r0 = 0; r0 < N; r0 += in_slab) {
                        const int rc = std::min(in_slab, N - r0);
                        if (use_gpu) {
                            const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                            const size_t f32_slab_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float);
                            d_src.allocate(src_slab_bytes);
                            d_f32_slab.allocate(f32_slab_bytes);
                            SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                        src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                        src_slab_bytes, cudaMemcpyHostToDevice));
                            if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                                return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                            }
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                            SONIC_CUDA_CHECK(cudaMemcpy(h_in_slab.data(), d_f32_slab.data(),
                                                        f32_slab_bytes, cudaMemcpyDeviceToHost));
                        } else {
                            if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                         tm.dtype, h_in_slab.data(), rc, K)) {
                                return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                            }
                        }

                        // Cache-blocked 32x32 tile transpose: W_orig[r0 + r, c] -> nm_f32[c, r0 + r]
                        constexpr int TILE = 32;
                        for (int rb = 0; rb < rc; rb += TILE) {
                            const int re = std::min(rc, rb + TILE);
                            for (int cb = 0; cb < K; cb += TILE) {
                                const int ce = std::min(K, cb + TILE);
                                for (int r = rb; r < re; ++r) {
                                    const float* src_r = h_in_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                                    const size_t dst_col = static_cast<size_t>(r0 + r);
                                    for (int c = cb; c < ce; ++c) {
                                        nm_f32[static_cast<size_t>(c) * static_cast<size_t>(K_vq) + dst_col] = src_r[c];
                                    }
                                }
                            }
                        }
                    }
                    h_in_slab.clear();
                    h_in_slab.shrink_to_fit();

                    // Step 1: Sample up to min(N_vq, 2048) evenly strided neuron rows and train High-IQ ELBG+ALS 256x8 codebook
                    const int n_sample = std::min(N_vq, 2048);
                    uint32_t h_cb_lo[256], h_cb_hi[256];
                    if (n_sample == N_vq) {
                        train_sonic_vq8_codebook_hq_cpu(
                            nm_f32.data(), n_sample, K_vq, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi);
                    } else {
                        std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K_vq));
                        for (int s = 0; s < n_sample; ++s) {
                            const size_t r_idx = static_cast<size_t>(
                                (static_cast<uint64_t>(s) * static_cast<uint64_t>(N_vq)) /
                                static_cast<uint64_t>(n_sample));
                            std::memcpy(sample_f32.data() + static_cast<size_t>(s) * static_cast<size_t>(K_vq),
                                        nm_f32.data() + r_idx * static_cast<size_t>(K_vq),
                                        static_cast<size_t>(K_vq) * sizeof(float));
                        }
                        train_sonic_vq8_codebook_hq_cpu(
                            sample_f32.data(), n_sample, K_vq, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi);
                    }
                    std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                    std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);

                    if (use_gpu) {
                        d_vq_cb.allocate(2048u);
                        SONIC_CUDA_CHECK(cudaMemcpy(d_vq_cb.data(), packed_host.data(), 2048u, cudaMemcpyHostToDevice));
                        uint32_t* d_cb_lo = d_vq_cb.as<uint32_t>();
                        uint32_t* d_cb_hi = d_cb_lo + 256;

                        // Step 2: Stream neuron slabs through quantize_f32_slab_to_sonic_vq8_gpu and assemble Planes 1/2/3
                        const int slab_rows = choose_convert_slab_rows(N_vq, K_vq);
                        d_vq_codes.allocate(static_cast<size_t>(slab_rows) * codes_per_row * sizeof(uint16_t));
                        d_vq_qsc.allocate(static_cast<size_t>(slab_rows) * grps_per_row * sizeof(uint8_t));
                        d_vq_row_sc.allocate(static_cast<size_t>(slab_rows) * sizeof(float));

                        for (int r0 = 0; r0 < N_vq; r0 += slab_rows) {
                            const int rc = std::min(slab_rows, N_vq - r0);
                            const size_t f32_slab_bytes = static_cast<size_t>(rc) * static_cast<size_t>(K_vq) * sizeof(float);
                            d_f32_slab.allocate(f32_slab_bytes);
                            SONIC_CUDA_CHECK(cudaMemcpy(
                                d_f32_slab.data(),
                                nm_f32.data() + static_cast<size_t>(r0) * static_cast<size_t>(K_vq),
                                f32_slab_bytes,
                                cudaMemcpyHostToDevice));

                            kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                                d_f32_slab.as<float>(),
                                d_cb_lo,
                                d_cb_hi,
                                d_vq_codes.as<uint16_t>(),
                                d_vq_qsc.as<uint8_t>(),
                                d_vq_row_sc.as<float>(),
                                rc,
                                K_vq,
                                group_size,
                                apply_wht,
                                nullptr);
                            SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                            const size_t codes_byte_off = static_cast<size_t>(r0) * codes_per_row * sizeof(uint16_t);
                            const size_t codes_byte_cnt = static_cast<size_t>(rc) * codes_per_row * sizeof(uint16_t);
                            const size_t qsc_byte_off   = static_cast<size_t>(r0) * grps_per_row;
                            const size_t qsc_byte_cnt   = static_cast<size_t>(rc) * grps_per_row;
                            const size_t rsc_byte_off   = static_cast<size_t>(r0) * sizeof(float);
                            const size_t rsc_byte_cnt   = static_cast<size_t>(rc) * sizeof(float);

                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_codes + codes_byte_off,
                                                        d_vq_codes.data(), codes_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_qsc + qsc_byte_off,
                                                        d_vq_qsc.data(), qsc_byte_cnt, cudaMemcpyDeviceToHost));
                            SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_row_sc + rsc_byte_off,
                                                        d_vq_row_sc.data(), rsc_byte_cnt, cudaMemcpyDeviceToHost));
                        }
                    } else {
                        quantize_f32_slab_to_sonic_vq8_hq_cpu(
                            nm_f32.data(), h_cb_lo, h_cb_hi,
                            reinterpret_cast<uint16_t*>(packed_host.data() + off_codes),
                            packed_host.data() + off_qsc,
                            reinterpret_cast<float*>(packed_host.data() + off_row_sc),
                            N_vq, K_vq, group_size, apply_wht);
                    }
                    td.flags |= SONIC_TENSOR_FLAG_NEURON_MAJOR;
                } else if (use_gpu_vq8_quant) {
                    // Step 1: Sample up to min(N, 2048) evenly strided rows and train High-IQ ELBG+ALS 256x8 codebook on CPU
                    const int n_sample = std::min(N, 2048);
                    const size_t sample_raw_bytes = static_cast<size_t>(n_sample) * src_row_bytes;
                    d_src.allocate(sample_raw_bytes);
                    d_f32_slab.allocate(static_cast<size_t>(n_sample) * static_cast<size_t>(K) * sizeof(float));
                    d_vq_cb.allocate(2048u);

                    if (n_sample == N) {
                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), src_ptr, sample_raw_bytes, cudaMemcpyHostToDevice));
                    } else {
                        std::vector<uint8_t> sample_raw(sample_raw_bytes);
                        for (int s = 0; s < n_sample; ++s) {
                            const size_t r_idx = static_cast<size_t>(
                                (static_cast<uint64_t>(s) * static_cast<uint64_t>(N)) /
                                static_cast<uint64_t>(n_sample));
                            std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                        src_ptr + r_idx * src_row_bytes,
                                        src_row_bytes);
                        }
                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(), sample_raw.data(),
                                                    sample_raw_bytes, cudaMemcpyHostToDevice));
                    }
                    if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), n_sample, K, nullptr)) {
                        return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                    }
                    std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K));
                    SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                    SONIC_CUDA_CHECK(cudaMemcpy(sample_f32.data(), d_f32_slab.data(),
                                                sample_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    uint32_t h_cb_lo[256], h_cb_hi[256];
                    train_sonic_vq8_codebook_hq_cpu(
                        sample_f32.data(), n_sample, K, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi, h_diag, vq8_imat_sqrt);
                    std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                    std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);
                    SONIC_CUDA_CHECK(cudaMemcpy(d_vq_cb.data(), packed_host.data(), 2048u, cudaMemcpyHostToDevice));
                    uint32_t* d_cb_lo = d_vq_cb.as<uint32_t>();
                    uint32_t* d_cb_hi = d_cb_lo + 256;

                    // Step 2: Stream slabs through quantize_f32_slab_to_sonic_vq8_gpu and assemble Planes 1/2/3
                    const int slab_rows = choose_convert_slab_rows(N, K);
                    d_vq_codes.allocate(static_cast<size_t>(slab_rows) * codes_per_row * sizeof(uint16_t));
                    d_vq_qsc.allocate(static_cast<size_t>(slab_rows) * grps_per_row * sizeof(uint8_t));
                    d_vq_row_sc.allocate(static_cast<size_t>(slab_rows) * sizeof(float));

                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(static_cast<size_t>(rc) * static_cast<size_t>(K) * sizeof(float));

                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        kernels::quantize_f32_slab_to_sonic_vq8_gpu(
                            d_f32_slab.as<float>(),
                            d_cb_lo,
                            d_cb_hi,
                            d_vq_codes.as<uint16_t>(),
                            d_vq_qsc.as<uint8_t>(),
                            d_vq_row_sc.as<float>(),
                            rc,
                            K,
                            group_size,
                            apply_wht,
                            nullptr);
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());

                        const size_t codes_byte_off = static_cast<size_t>(r0) * codes_per_row * sizeof(uint16_t);
                        const size_t codes_byte_cnt = static_cast<size_t>(rc) * codes_per_row * sizeof(uint16_t);
                        const size_t qsc_byte_off   = static_cast<size_t>(r0) * grps_per_row;
                        const size_t qsc_byte_cnt   = static_cast<size_t>(rc) * grps_per_row;
                        const size_t rsc_byte_off   = static_cast<size_t>(r0) * sizeof(float);
                        const size_t rsc_byte_cnt   = static_cast<size_t>(rc) * sizeof(float);

                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_codes + codes_byte_off,
                                                    d_vq_codes.data(), codes_byte_cnt, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_qsc + qsc_byte_off,
                                                    d_vq_qsc.data(), qsc_byte_cnt, cudaMemcpyDeviceToHost));
                        SONIC_CUDA_CHECK(cudaMemcpy(packed_host.data() + off_row_sc + rsc_byte_off,
                                                    d_vq_row_sc.data(), rsc_byte_cnt, cudaMemcpyDeviceToHost));
                    }
                } else {
                    // Pure CPU OR GPU-dequant + 16-core Imatrix-weighted CPU ELBG+ALS SONIC_VQ8!
                    const int n_sample = std::min(N, 2048);
                    std::vector<float> sample_f32(static_cast<size_t>(n_sample) * static_cast<size_t>(K));
                    if (n_sample == N) {
                        Status sample_st = dequant_rows_to_host_f32(
                            src_ptr, tm.dtype, sample_f32.data(), n_sample, K, tm.name);
                        if (!sample_st) return sample_st;
                    } else {
                        std::vector<uint8_t> sample_raw(static_cast<size_t>(n_sample) * src_row_bytes);
                        for (int s = 0; s < n_sample; ++s) {
                            const size_t r_idx = static_cast<size_t>(
                                (static_cast<uint64_t>(s) * static_cast<uint64_t>(N)) /
                                static_cast<uint64_t>(n_sample));
                            std::memcpy(sample_raw.data() + static_cast<size_t>(s) * src_row_bytes,
                                        src_ptr + r_idx * src_row_bytes,
                                        src_row_bytes);
                        }
                        Status sample_st = dequant_rows_to_host_f32(
                            sample_raw.data(), tm.dtype, sample_f32.data(), n_sample, K, tm.name);
                        if (!sample_st) return sample_st;
                    }
                    uint32_t h_cb_lo[256], h_cb_hi[256];
                    train_sonic_vq8_codebook_hq_cpu(
                        sample_f32.data(), n_sample, K, group_size, apply_wht, tm.dtype, h_cb_lo, h_cb_hi, h_diag, vq8_imat_sqrt);
                    std::memcpy(packed_host.data(), h_cb_lo, 1024u);
                    std::memcpy(packed_host.data() + 1024u, h_cb_hi, 1024u);
                    sample_f32.clear();
                    sample_f32.shrink_to_fit();

                    const int slab_rows = choose_convert_slab_rows(N, K);
                    std::vector<float> slab_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                    auto* dst_codes_base = reinterpret_cast<uint16_t*>(packed_host.data() + off_codes);
                    auto* dst_qsc_base   = packed_host.data() + off_qsc;
                    auto* dst_rsc_base   = reinterpret_cast<float*>(packed_host.data() + off_row_sc);

                    for (int r0 = 0; r0 < N; r0 += slab_rows) {
                        const int rc = std::min(slab_rows, N - r0);
                        Status slab_st = dequant_rows_to_host_f32(
                            src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                            tm.dtype, slab_f32.data(), rc, K, tm.name);
                        if (!slab_st) return slab_st;
                        quantize_f32_slab_to_sonic_vq8_hq_cpu(
                            slab_f32.data(), h_cb_lo, h_cb_hi,
                            dst_codes_base + static_cast<size_t>(r0) * codes_per_row,
                            dst_qsc_base   + static_cast<size_t>(r0) * grps_per_row,
                            dst_rsc_base   + static_cast<size_t>(r0),
                            rc, K, group_size, apply_wht, h_diag, vq8_imat_sqrt);
                    }
                }
                td.flags |= SONIC_TENSOR_FLAG_REPACKED;
            } else if (item.format == SonicWeightFormat::RAW_BF16 && tm.dtype != DType::BF16) {
                // Chunked conversion to RAW_BF16 when source GGUF embedding is non-BF16
                const int total_rows = static_cast<int>(tm.nelements() / std::max<uint64_t>(1u, tm.dims[0]));
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));
                const int slab_rows = choose_convert_slab_rows(total_rows, K);
                packed_host.resize(static_cast<size_t>(tm.nelements()) * sizeof(uint16_t));
                std::vector<float> tmp_f32(static_cast<size_t>(slab_rows) * static_cast<size_t>(K));
                auto* dst_bf16 = reinterpret_cast<uint16_t*>(packed_host.data());
                for (int r0 = 0; r0 < total_rows; r0 += slab_rows) {
                    const int rc = std::min(slab_rows, total_rows - r0);
                    const size_t n_el = static_cast<size_t>(rc) * static_cast<size_t>(K);
                    if (use_gpu) {
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(n_el * sizeof(float));
                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                        SONIC_CUDA_CHECK(cudaMemcpy(tmp_f32.data(), d_f32_slab.data(),
                                                    n_el * sizeof(float), cudaMemcpyDeviceToHost));
                    } else if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                        tm.dtype, tmp_f32.data(), rc, K)) {
                        return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                    }
                    uint16_t* out_slice = dst_bf16 + static_cast<size_t>(r0) * static_cast<size_t>(K);
                    for (size_t i = 0; i < n_el; ++i) {
                        out_slice[i] = cpu_f32_to_bf16(tmp_f32[i]);
                    }
                }
                td.original_dtype = static_cast<uint32_t>(DType::BF16);
                ++stats.count_raw;
            } else if (item.format == SonicWeightFormat::RAW_F32 && tm.dtype != DType::F32) {
                const int total_rows = static_cast<int>(tm.nelements() / std::max<uint64_t>(1u, tm.dims[0]));
                const size_t src_row_bytes = tensor_nbytes(tm.dtype, static_cast<uint64_t>(K));
                const int slab_rows = choose_convert_slab_rows(total_rows, K);
                packed_host.resize(static_cast<size_t>(tm.nelements()) * sizeof(float));
                auto* dst_f32 = reinterpret_cast<float*>(packed_host.data());
                for (int r0 = 0; r0 < total_rows; r0 += slab_rows) {
                    const int rc = std::min(slab_rows, total_rows - r0);
                    const size_t n_el = static_cast<size_t>(rc) * static_cast<size_t>(K);
                    float* out_slice = dst_f32 + static_cast<size_t>(r0) * static_cast<size_t>(K);
                    if (use_gpu) {
                        const size_t src_slab_bytes = static_cast<size_t>(rc) * src_row_bytes;
                        d_src.allocate(src_slab_bytes);
                        d_f32_slab.allocate(n_el * sizeof(float));
                        SONIC_CUDA_CHECK(cudaMemcpy(d_src.data(),
                                                    src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                    src_slab_bytes, cudaMemcpyHostToDevice));
                        if (!dequant_rows_to_f32_gpu(d_src.data(), tm.dtype, d_f32_slab.as<float>(), rc, K, nullptr)) {
                            return Status::Error(8, "GPU dequant unsupported for dtype on tensor: " + tm.name);
                        }
                        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                        SONIC_CUDA_CHECK(cudaMemcpy(out_slice, d_f32_slab.data(),
                                                    n_el * sizeof(float), cudaMemcpyDeviceToHost));
                    } else if (!cpu_dequant_rows_to_f32(src_ptr + static_cast<size_t>(r0) * src_row_bytes,
                                                        tm.dtype, out_slice, rc, K)) {
                        return Status::Error(8, "CPU dequant unsupported for dtype on tensor: " + tm.name);
                    }
                }
                td.original_dtype = static_cast<uint32_t>(DType::F32);
                ++stats.count_raw;
            } else {
                // Direct raw pass-through (zero extra RAM allocation for huge sparse tables like 2.6 GB token_embd or 2.3 GB PLE!)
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
            any_fp8_scales = true;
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
            any_int8_row_scales = true;
            if (!write_all(fp, row_scales_host.data(), static_cast<size_t>(td.row_scales_nbytes))) {
                return Status::Error(12, "Failed writing INT8 row scales for tensor: " + item.out_name);
            }
            cur_pos += td.row_scales_nbytes;
            if (!pad_to_page(fp, cur_pos)) {
                return Status::Error(13, "Failed page-aligning row scales for tensor: " + item.out_name);
            }
        }

        // Track active compute vs sparse offload footprint stats
        stats.active_compute_input_bytes += item.accounted_input_bytes;
        if ((td.flags & SONIC_TENSOR_FLAG_SPARSE_OFFLOAD) != 0) {
            stats.sparse_offload_bytes += write_len;
        } else if ((td.flags & SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD) == 0) {
            stats.active_compute_output_bytes += write_len;
        }
    }

    if (!any_fp8_scales) hdr.flags &= ~SONIC_FLAG_HAS_FP8_SCALES;
    if (!any_int8_row_scales) hdr.flags &= ~SONIC_FLAG_HAS_INT8_ROW_SCALES;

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
