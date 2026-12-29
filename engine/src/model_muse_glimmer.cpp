#include "sonic/model.h"
#include "sonic/ggml_iq_dequant.h"
#include "sonic/muse_kernels.h"
#include "sonic/sonic_format.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sonic {

const SonicFormatFile* get_pending_sonic_file(const InferenceModel* model);
void bind_pending_sonic_file(const InferenceModel* model, const SonicFormatFile* sf);

namespace {

constexpr int kMusePrefillChunk = 256;
constexpr int kMuseMaxVerifyM   = 32;
constexpr int kMuseMaxBatchB    = 128;

std::string env_str_mg(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    std::string out;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        out = buf;
    }
    if (buf) std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

bool env_flag_set_mg(const char* name) {
    const std::string s = env_str_mg(name);
    return !s.empty() && s[0] != '0';
}

float env_float_or_mg(const char* name, float def_val) {
    const std::string s = env_str_mg(name);
    return !s.empty() ? static_cast<float>(std::atof(s.c_str())) : def_val;
}

float fp16_to_fp32_cpu(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

float bf16_to_fp32_cpu(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

Status decode_gguf_tensor_to_host_f32(const GGUFFile& gguf,
                                      const TensorMeta& tm,
                                      std::vector<float>& out_f32) {
    const uint8_t* raw = gguf.tensor_data(tm);
    if (!raw) {
        return Status::Error(2, "Null tensor payload in LoRA GGUF: " + tm.name);
    }
    const uint64_t ne = tm.nelements();
    out_f32.resize(static_cast<size_t>(ne));
    if (ne == 0) return Status::Ok();

    if (tm.dtype == DType::F32) {
        std::memcpy(out_f32.data(), raw, static_cast<size_t>(ne) * sizeof(float));
        return Status::Ok();
    }
    if (tm.dtype == DType::F16) {
        for (uint64_t i = 0; i < ne; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw + i * 2, sizeof(uint16_t));
            out_f32[static_cast<size_t>(i)] = fp16_to_fp32_cpu(h);
        }
        return Status::Ok();
    }
    if (tm.dtype == DType::BF16) {
        for (uint64_t i = 0; i < ne; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + i * 2, sizeof(uint16_t));
            out_f32[static_cast<size_t>(i)] = bf16_to_fp32_cpu(b);
        }
        return Status::Ok();
    }

    const int K = static_cast<int>(tm.dims[0]);
    const int N = static_cast<int>(tm.dims[1] * tm.dims[2] * tm.dims[3]);
    if (kernels::is_ggml_iq_or_ext_quant(tm.dtype)) {
        if (!kernels::dequantize_ggml_iq_matrix_cpu(raw, tm.dtype, out_f32.data(), N, K)) {
            return Status::Error(3, "Failed to dequantize extended LoRA tensor: " + tm.name);
        }
        return Status::Ok();
    }

    // Standard GGML block quant fallback via GPU dequantize_to_f32
    CudaBuffer d_raw(static_cast<size_t>(tm.nbytes));
    CudaBuffer d_f32(static_cast<size_t>(ne) * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpy(d_raw.data(), raw, static_cast<size_t>(tm.nbytes), cudaMemcpyHostToDevice));
    kernels::dequantize_to_f32(d_raw.data(), tm.dtype, d_f32.as<float>(), N, K, nullptr);
    SONIC_CUDA_CHECK(cudaMemcpy(out_f32.data(), d_f32.data(),
                                static_cast<size_t>(ne) * sizeof(float), cudaMemcpyDeviceToHost));
    return Status::Ok();
}

struct DraftLayerOp {
    int  il = 0;
    bool run_attn = true;
    bool run_ffn  = true;
};

std::vector<int> parse_layer_subset_str(const std::string& spec, int n_layers, bool& out_disabled) {
    out_disabled = false;
    std::vector<int> out;
    if (n_layers <= 0 || spec.empty()) return out;

    std::string lower = spec;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "0" || lower == "off" || lower == "none" || lower == "false" || lower == "disable") {
        out_disabled = true;
        return out;
    }
    if (lower.rfind("stride:", 0) == 0 || lower.rfind("stride=", 0) == 0) {
        const int stride = std::max(1, std::atoi(lower.c_str() + 7));
        if (stride <= 1) {
            for (int i = 0; i < n_layers; ++i) out.push_back(i);
            return out;
        }
        out.push_back(0);
        for (int il = stride; il < n_layers - 1; il += stride) {
            out.push_back(il);
        }
        if (n_layers > 1) out.push_back(n_layers - 1);
    } else {
        size_t pos = 0;
        while (pos < spec.size()) {
            while (pos < spec.size() && (spec[pos] == ',' || std::isspace(static_cast<unsigned char>(spec[pos])))) {
                ++pos;
            }
            if (pos >= spec.size()) break;
            size_t end = pos;
            while (end < spec.size() && spec[end] != ',' && !std::isspace(static_cast<unsigned char>(spec[end]))) {
                ++end;
            }
            const int il = std::atoi(spec.substr(pos, end - pos).c_str());
            if (il >= 0 && il < n_layers) out.push_back(il);
            pos = end;
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<DraftLayerOp> parse_draft_layer_ops(int n_layers, const std::vector<bool>& is_swa) {
    std::vector<DraftLayerOp> ops;
    if (n_layers <= 0) return ops;

    std::vector<int> base_layers;
    const std::string base_spec = env_str_mg("SONIC_MUSE_SELF_SPEC_LAYERS");
    if (!base_spec.empty()) {
        bool dis = false;
        base_layers = parse_layer_subset_str(base_spec, n_layers, dis);
        if (dis) return ops;
    } else if (n_layers == 52) {
        // Default 6 evenly-spaced full layers (~3.0 ms/draft covering edge, SWA, and Global NoPE anchors)
        base_layers = {0, 10, 20, 31, 41, 51};
    } else {
        base_layers.push_back(0);
        for (int il = 1; il < n_layers - 1; ++il) {
            const bool global_anchor = (il < static_cast<int>(is_swa.size()) && !is_swa[il]);
            if (global_anchor || (n_layers <= 8 && (il % 2) == 1)) {
                base_layers.push_back(il);
            }
        }
        if (n_layers > 1) base_layers.push_back(n_layers - 1);
        std::sort(base_layers.begin(), base_layers.end());
        base_layers.erase(std::unique(base_layers.begin(), base_layers.end()), base_layers.end());
    }

    const std::string attn_spec = env_str_mg("SONIC_MUSE_DRAFT_ATTN_LAYERS");
    const std::string ffn_spec  = env_str_mg("SONIC_MUSE_DRAFT_FFN_LAYERS");

    std::vector<int> attn_layers = base_layers;
    std::vector<int> ffn_layers  = base_layers;
    if (!attn_spec.empty()) {
        bool dis = false;
        attn_layers = parse_layer_subset_str(attn_spec, n_layers, dis);
        if (dis) attn_layers.clear();
    }
    if (!ffn_spec.empty()) {
        bool dis = false;
        ffn_layers = parse_layer_subset_str(ffn_spec, n_layers, dis);
        if (dis) ffn_layers.clear();
    }

    for (int il = 0; il < n_layers; ++il) {
        const bool ra = std::binary_search(attn_layers.begin(), attn_layers.end(), il);
        const bool rf = std::binary_search(ffn_layers.begin(), ffn_layers.end(), il);
        if (ra || rf) {
            ops.push_back({il, ra, rf});
        }
    }
    return ops;
}

inline bool is_q2_or_tq1_rowmajor(SonicWeightFormat fmt) {
    return fmt == SonicWeightFormat::SONIC_Q2_LM64 ||
           fmt == SonicWeightFormat::SONIC_Q2_LM128 ||
           fmt == SonicWeightFormat::SONIC_TQ1_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_128;
}

inline bool is_vq8_rowmajor_fmt(SonicWeightFormat fmt) {
    return fmt == SonicWeightFormat::SONIC_VQ8_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_128;
}

inline bool can_fuse_gate_up_swiglu(SonicWeightFormat fmt_fg, SonicWeightFormat fmt_fu) {
    return (is_q2_or_tq1_rowmajor(fmt_fg) && is_q2_or_tq1_rowmajor(fmt_fu)) ||
           (fmt_fg == SonicWeightFormat::SONIC_VQ4_300 && fmt_fu == SonicWeightFormat::SONIC_VQ4_300);
}

inline bool is_neuron_major_fmt(SonicWeightFormat fmt) {
    return fmt == SonicWeightFormat::SONIC_Q2_LM64_NM ||
           fmt == SonicWeightFormat::SONIC_TQ1_256_NM;
}

inline bool is_sonic_q8_input_fmt(SonicWeightFormat fmt) {
    return fmt == SonicWeightFormat::SONIC_Q2_LM64 ||
           fmt == SonicWeightFormat::SONIC_Q2_LM128 ||
           fmt == SonicWeightFormat::SONIC_TQ1_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_128 ||
           fmt == SonicWeightFormat::SONIC_VQ4_300 ||
           fmt == SonicWeightFormat::SONIC_Q4_G32 ||
           fmt == SonicWeightFormat::SONIC_Q3_G64 ||
           fmt == SonicWeightFormat::SUPERTILE_Q4K;
}

inline bool is_muse_qkvg_m1_fmt(SonicWeightFormat fmt) {
    return fmt == SonicWeightFormat::SONIC_Q2_LM64 ||
           fmt == SonicWeightFormat::SONIC_Q2_LM128 ||
           fmt == SonicWeightFormat::SONIC_TQ1_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_128 ||
           fmt == SonicWeightFormat::SONIC_VQ4_300 ||
           fmt == SonicWeightFormat::SONIC_Q4_G32 ||
           fmt == SonicWeightFormat::SONIC_Q3_G64;
}

inline bool is_hot_lm_supported_fmt(SonicWeightFormat fmt) {
    return fmt == SonicWeightFormat::SONIC_Q2_LM64 ||
           fmt == SonicWeightFormat::SONIC_Q2_LM128 ||
           fmt == SonicWeightFormat::SONIC_TQ1_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_256 ||
           fmt == SonicWeightFormat::SONIC_VQ8_128 ||
           fmt == SonicWeightFormat::SONIC_Q3_G64;
}

} // namespace

// ============================================================================
// MuseGlimmerModel::Impl
// ============================================================================

struct MuseGlimmerModel::Impl {
    enum class KvExecMode : uint8_t {
        SINGLE_GPU  = 0, // M == 1, KV pos in d_positions_[0], len in kv.d_seq_len()
        VERIFY_GPU  = 1, // M == 2..32, KV base pos in *d_kv_base_pos_, tree mask in d_tree_mask_
        BATCHED_GPU = 2, // B == 2..128, independent sequences in d_batch_kv_*
        PREFILL_HOST = 3 // General M >= 1 prefill or offloaded weights
    };

    struct GpuSlice {
        void*  ptr_   = nullptr;
        size_t bytes_ = 0;
        void*  data() const { return ptr_; }
        size_t size() const { return bytes_; }
        explicit operator bool() const { return ptr_ != nullptr; }
        template <typename T>
        T* as() const { return static_cast<T*>(ptr_); }
        void bind(void* p, size_t n) { ptr_ = p; bytes_ = n; }
        void reset() { ptr_ = nullptr; bytes_ = 0; }
    };

    struct LinearLoRA {
        GpuSlice d_a; // GGML [K, R] (C [R, K]) backed by d_lora_arena
        GpuSlice d_b; // GGML [R, N] (C [N, R]) backed by d_lora_arena
        int rank = 0;
        float scale = 0.0f;

        bool active() const { return rank > 0 && static_cast<bool>(d_a) && static_cast<bool>(d_b); }
        void clear() {
            d_a.reset();
            d_b.reset();
            rank = 0;
            scale = 0.0f;
        }
    };

    struct TensorSonicInfo {
        SonicWeightFormat fmt = SonicWeightFormat::RAW_F32;
        uint32_t flags = 0;
    };

    // Pure-CPU exact LoRA remapping helpers for Minitron-compacted FFN layers:
    // - lora_a is stored [R, K_orig]; gather kept input neuron indices -> [R, K_new].
    // - lora_b is stored [N_orig, R]; gather kept output neuron indices -> [N_new, R].
    static Status remap_lora_a_cols(const std::vector<float>& src,
                                    int rank,
                                    int k_orig,
                                    const std::vector<int32_t>& keep_idx,
                                    std::vector<float>& dst) {
        const int k_new = static_cast<int>(keep_idx.size());
        if (rank <= 0 || k_orig <= 0 || k_new <= 0 ||
            src.size() != static_cast<size_t>(rank) * static_cast<size_t>(k_orig)) {
            return Status::Error(5, "Invalid LoRA A tensor dimensions for Minitron K-remapping");
        }
        dst.resize(static_cast<size_t>(rank) * static_cast<size_t>(k_new));
        for (int r = 0; r < rank; ++r) {
            const float* src_r = src.data() + static_cast<size_t>(r) * static_cast<size_t>(k_orig);
            float* dst_r = dst.data() + static_cast<size_t>(r) * static_cast<size_t>(k_new);
            for (int i = 0; i < k_new; ++i) {
                const int32_t orig_k = keep_idx[static_cast<size_t>(i)];
                if (orig_k < 0 || orig_k >= k_orig) {
                    return Status::Error(5, "Out-of-range ffn_keep_idx entry during LoRA A K-remapping");
                }
                dst_r[static_cast<size_t>(i)] = src_r[static_cast<size_t>(orig_k)];
            }
        }
        return Status::Ok();
    }

    static Status remap_lora_b_rows(const std::vector<float>& src,
                                    int n_orig,
                                    int rank,
                                    const std::vector<int32_t>& keep_idx,
                                    std::vector<float>& dst) {
        const int n_new = static_cast<int>(keep_idx.size());
        if (rank <= 0 || n_orig <= 0 || n_new <= 0 ||
            src.size() != static_cast<size_t>(n_orig) * static_cast<size_t>(rank)) {
            return Status::Error(5, "Invalid LoRA B tensor dimensions for Minitron N-remapping");
        }
        dst.resize(static_cast<size_t>(n_new) * static_cast<size_t>(rank));
        for (int i = 0; i < n_new; ++i) {
            const int32_t orig_n = keep_idx[static_cast<size_t>(i)];
            if (orig_n < 0 || orig_n >= n_orig) {
                return Status::Error(5, "Out-of-range ffn_keep_idx entry during LoRA B N-remapping");
            }
            const float* src_row = src.data() + static_cast<size_t>(orig_n) * static_cast<size_t>(rank);
            float* dst_row = dst.data() + static_cast<size_t>(i) * static_cast<size_t>(rank);
            std::memcpy(dst_row, src_row, static_cast<size_t>(rank) * sizeof(float));
        }
        return Status::Ok();
    }

    struct LayerWeights {
        ManagedTensor* attn_norm = nullptr;
        ManagedTensor* wq = nullptr;
        ManagedTensor* wk = nullptr;
        ManagedTensor* wv = nullptr;
        ManagedTensor* wgate = nullptr;
        ManagedTensor* wo = nullptr;
        ManagedTensor* q_norm = nullptr;
        ManagedTensor* k_norm = nullptr;
        ManagedTensor* post_attn_norm = nullptr;

        ManagedTensor* ffn_norm = nullptr;
        ManagedTensor* ffn_gate = nullptr;
        ManagedTensor* ffn_up = nullptr;
        ManagedTensor* ffn_down = nullptr;
        ManagedTensor* post_ffw_norm = nullptr;

        // Wave-12 Minitron per-layer FFN width (== cfg.n_ff on dense layers; compacted multiple of 64 on middle layers)
        int n_ff = 0;
        // Host-only (0 B VRAM, 0 B pinned RAM) ascending kept neuron indices [0..cfg.n_ff) for exact LoRA remapping
        std::vector<int32_t> ffn_keep_idx;

        LinearLoRA lora_wq;
        LinearLoRA lora_wk;
        LinearLoRA lora_wv;
        LinearLoRA lora_wgate;
        LinearLoRA lora_wo;
        LinearLoRA lora_ffn_gate;
        LinearLoRA lora_ffn_up;
        LinearLoRA lora_ffn_down;

        bool has_any_qkvg_lora() const {
            return lora_wq.active() || lora_wk.active() || lora_wv.active() || lora_wgate.active();
        }
        bool has_any_ffn_in_lora() const {
            return lora_ffn_gate.active() || lora_ffn_up.active();
        }
        void clear_lora() {
            lora_wq.clear();
            lora_wk.clear();
            lora_wv.clear();
            lora_wgate.clear();
            lora_wo.clear();
            lora_ffn_gate.clear();
            lora_ffn_up.clear();
            lora_ffn_down.clear();
        }
    };

    CublasHandle cublas;
    ManagedTensor* w_output_norm = nullptr;
    ManagedTensor* w_output = nullptr;
    ManagedTensor* w_hot_lm_ids = nullptr;
    ManagedTensor* w_hot_lm_weight = nullptr;
    std::vector<int32_t> h_hot_lm_ids;
    int n_hot_lm = 0;

    std::vector<LayerWeights> layers;
    std::unordered_map<const ManagedTensor*, TensorSonicInfo> sonic_info;

    // Optional LoRA on token_embd.weight, output.weight, and layer weights (1 contiguous GPU arena!)
    std::vector<float> tok_lora_a; // [n_vocab, R] on host
    CudaBuffer d_lora_arena;       // Single 256B-aligned VRAM slab for all LoRA A/B tensors
    GpuSlice d_tok_lora_b_T;       // [R, n_embd] slice inside d_lora_arena
    int tok_lora_rank = 0;
    float tok_lora_scale = 0.0f;
    LinearLoRA lora_output;
    int max_lora_rank = 0;

    bool is_sonic_loaded = false;
    bool all_layers_on_vram = false;
    bool full_output_on_vram = false;
    bool hot_lm_on_vram = false;
    bool disable_hot_lm = false;
    float hot_margin_thresh = 0.0f;
    float ffn_sparsity_thresh = 0.0f;
    float draft_ffn_sparsity_thresh = 0.0f;
    float draft_min_margin = 0.0f;

    std::vector<DraftLayerOp> full_layer_ops;
    std::vector<DraftLayerOp> draft_ops;
    bool draft_is_proper_subset = false;

    // Wave-8 GRIFFIN / Dynamic CATS Sparse FFN (100% static CUDA Graph safe!)
    bool griffin_enabled = false;
    bool cats_dynamic_mode = false; // true => live per-step top-K |silu(W_gate @ x)| (CATS!)
    bool griffin_scores_dirty = false;
    float griffin_keep_ratio = 1.0f;
    std::vector<int> griffin_k;          // [n_layers] active neurons (multiple of 256 in [256..n_ff])
    std::vector<size_t> griffin_idx_off; // [n_layers] element offset into d_griffin_idx
    CudaBuffer d_griffin_scores;         // [n_layers, n_ff] float L2 flocking energy
    CudaBuffer d_griffin_idx;            // [sum(griffin_k)] ascending-sorted active neuron indices
    CudaBuffer d_griffin_scratch;        // 256 KiB workspace for muse_griffin_select_top_k_gpu

    // Scratch buffers (packed into 2 contiguous 256B-aligned arenas to eliminate WDDM slab waste!)
    int scratch_max_tok = 0;
    int scratch_max_h_out = 0;
    int scratch_max_out = 0;
    int scratch_max_hot_out = 0;
    CudaBuffer d_tok_arena;
    CudaBuffer d_h_arena;
    GpuSlice d_tok_ids;
    GpuSlice d_positions;
    GpuSlice d_kv_base_pos;
    GpuSlice d_tree_mask;
    GpuSlice d_batch_kv_starts;
    GpuSlice d_batch_kv_slots;
    GpuSlice d_batch_kv_lens;
    GpuSlice d_embd_raw;
    GpuSlice d_hidden;
    GpuSlice d_norm;
    GpuSlice d_q;
    GpuSlice d_k;
    GpuSlice d_v;
    GpuSlice d_attn_gate;
    GpuSlice d_attn_out;
    GpuSlice d_proj_out;
    GpuSlice d_ffn_gate;
    GpuSlice d_ffn_up;
    GpuSlice d_q8_a;
    GpuSlice d_q8_b;
    GpuSlice d_sparse_idx;
    GpuSlice d_sparse_silu;
    GpuSlice d_sparse_vals;
    GpuSlice d_sparse_cnt;
    CudaBuffer d_lora_tmp;
    CudaBuffer d_lora_scalar;
    static constexpr int kTokLoraRing = 8;
    PinnedBuffer h_tok_lora_ring[kTokLoraRing];
    CudaEvent    tok_lora_done[kTokLoraRing];
    bool         tok_lora_pending[kTokLoraRing]{};
    int          tok_lora_slot = 0;
    PinnedBuffer h_nvme_out_stage;
    GpuSlice d_h_nextn;
    GpuSlice d_h_low;
    GpuSlice d_h_mid;
    CudaBuffer d_logits;
    CudaBuffer d_hot_logits;
    GpuSlice d_greedy_ids;
    GpuSlice d_hot_top2;
    GpuSlice d_hot_margins;
    PinnedBuffer h_hot_margins;
    PinnedBuffer h_draft_step;
    GpuSlice d_lm_argmax_scratch;
    GpuSlice d_split_kv;
    CudaBuffer d_f16_w_scratch;
    CudaBuffer d_f16_x_scratch;
    CudaBuffer d_f16_y_scratch;

    // Captured CUDA Graphs: M=1 (greedy + full/body), M=2..32 verify (greedy + full/body), and Self-Spec Draft
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    cudaGraph_t decode_graph_greedy = nullptr;
    cudaGraphExec_t decode_graph_greedy_exec = nullptr;
    cudaGraph_t verify_graphs[kMuseMaxVerifyM + 1]{};
    cudaGraphExec_t verify_graph_execs[kMuseMaxVerifyM + 1]{};
    cudaGraph_t verify_graphs_greedy[kMuseMaxVerifyM + 1]{};
    cudaGraphExec_t verify_graph_greedy_execs[kMuseMaxVerifyM + 1]{};
    cudaGraph_t self_spec_graph = nullptr;
    cudaGraphExec_t self_spec_graph_exec = nullptr;
    const PagedKVCache* graph_kv_ptr = nullptr;
    uint32_t graph_hits = 0;
    int consecutive_m1_steps = 0;

    SonicWeightFormat fmt_of(const ManagedTensor* t) const {
        if (!t) return SonicWeightFormat::RAW_F32;
        auto it = sonic_info.find(t);
        if (it != sonic_info.end()) return it->second.fmt;
        return dtype_to_raw_sonic_format(t->meta.dtype);
    }

    uint32_t flags_of(const ManagedTensor* t) const {
        if (!t) return 0u;
        auto it = sonic_info.find(t);
        return (it != sonic_info.end()) ? it->second.flags : 0u;
    }

    bool has_wht64(const ManagedTensor* t) const {
        return (flags_of(t) & SONIC_TENSOR_FLAG_HADAMARD_64) != 0u;
    }

    bool is_neuron_major(const ManagedTensor* t) const {
        const SonicWeightFormat f = fmt_of(t);
        return is_neuron_major_fmt(f) || ((flags_of(t) & SONIC_TENSOR_FLAG_NEURON_MAJOR) != 0u);
    }

    bool can_use_hot_lm_greedy() const {
        return hot_lm_on_vram && !disable_hot_lm && n_hot_lm > 0 &&
               !lora_output.active() && is_hot_lm_supported_fmt(fmt_of(w_hot_lm_weight));
    }

    bool can_use_hot_lm_logits() const {
        return hot_lm_on_vram && !disable_hot_lm && n_hot_lm > 0 &&
               hot_margin_thresh <= 0.0f && !lora_output.active() &&
               is_hot_lm_supported_fmt(fmt_of(w_hot_lm_weight));
    }

    void populate_eagle_h_result(ForwardResult& out, int n_out) const {
        out.d_h_nextn = d_h_nextn.as<float>();
        out.d_h_low   = d_h_low.as<float>();
        out.d_h_mid   = d_h_mid.as<float>();
        out.n_out     = n_out;
    }

    void populate_hot_logits_result(ForwardResult& out, int n_out) const {
        out.d_logits     = nullptr;
        out.d_greedy_ids = nullptr;
        out.d_hot_logits = d_hot_logits.as<float>();
        out.d_hot_ids    = static_cast<const int32_t*>(w_hot_lm_ids->gpu_ptr);
        out.h_hot_ids    = h_hot_lm_ids.empty() ? nullptr : h_hot_lm_ids.data();
        out.n_hot        = n_hot_lm;
        populate_eagle_h_result(out, n_out);
    }

    void refresh_griffin_indices(const ModelConfig& cfg, cudaStream_t stream) {
        if (!griffin_enabled || !griffin_scores_dirty) return;
        for (int il = 0; il < cfg.n_layers; ++il) {
            const int l_ff = (layers[static_cast<size_t>(il)].n_ff > 0)
                                 ? layers[static_cast<size_t>(il)].n_ff
                                 : cfg.n_ff;
            const int k = griffin_k[static_cast<size_t>(il)];
            if (k < l_ff) {
                const float* d_sc = d_griffin_scores.as<float>() +
                                    static_cast<size_t>(il) * static_cast<size_t>(cfg.n_ff);
                int32_t* d_out = d_griffin_idx.as<int32_t>() + griffin_idx_off[static_cast<size_t>(il)];
                kernels::muse_griffin_select_top_k_gpu(
                    d_sc, l_ff, k, d_out, d_griffin_scratch.data(), stream);
            }
        }
        griffin_scores_dirty = false;
    }

    void destroy_cuda_graphs() {
        auto kill = [](cudaGraphExec_t& ex, cudaGraph_t& gr) {
            if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
            if (gr) { cudaGraphDestroy(gr); gr = nullptr; }
        };
        kill(decode_graph_exec, decode_graph);
        kill(decode_graph_greedy_exec, decode_graph_greedy);
        for (int m = 0; m <= kMuseMaxVerifyM; ++m) {
            kill(verify_graph_execs[m], verify_graphs[m]);
            kill(verify_graph_greedy_execs[m], verify_graphs_greedy[m]);
        }
        kill(self_spec_graph_exec, self_spec_graph);
        graph_kv_ptr = nullptr;
        consecutive_m1_steps = 0;
    }

    void clear_all_lora() {
        destroy_cuda_graphs();
        tok_lora_a.clear();
        d_tok_lora_b_T.reset();
        tok_lora_rank = 0;
        tok_lora_scale = 0.0f;
        lora_output.clear();
        for (auto& lw : layers) lw.clear_lora();
        d_lora_arena.free();
        max_lora_rank = 0;
    }

    void ensure_scratch(const ModelConfig& cfg,
                        const ManagedTensor* w_tok_embd,
                        int max_tokens,
                        int max_h_out,
                        int max_full_logits_out,
                        int max_hot_logits_out = 0) {
        const int padded_tok = std::max(32, (max_tokens + 15) & ~15);
        const int padded_h_out = std::max(kMuseMaxVerifyM, max_h_out);
        const int padded_full_out = std::max(1, max_full_logits_out);
        const int padded_hot_out = (max_hot_logits_out <= 0)
                                       ? 0
                                       : ((max_hot_logits_out == 1) ? 1 : std::max(16, max_hot_logits_out));
        const int rank_cap = std::max(16, max_lora_rank);

        const bool need_tok_grow  = (padded_tok > scratch_max_tok);
        const bool need_h_grow    = (padded_h_out > scratch_max_h_out);
        const bool need_full_grow = (padded_full_out > scratch_max_out);
        const bool need_hot_grow  = (n_hot_lm > 0 && padded_hot_out > scratch_max_hot_out);

        const int eff_tok = std::max(scratch_max_tok, padded_tok);
        const size_t need_lora_bytes = static_cast<size_t>(eff_tok) *
                                       static_cast<size_t>(rank_cap) * sizeof(float);
        const bool need_lora_grow = (d_lora_tmp.size() < need_lora_bytes);

        if (!need_tok_grow && !need_h_grow && !need_full_grow && !need_hot_grow && !need_lora_grow) {
            return;
        }

        destroy_cuda_graphs();

        auto align256 = [](size_t n) -> size_t {
            return (n + 255u) & ~size_t(255u);
        };

        if (need_tok_grow) {
            scratch_max_tok = padded_tok;
            const size_t M = static_cast<size_t>(scratch_max_tok);
            const int hd = std::max(cfg.head_dim, cfg.head_dim_swa);
            const size_t q_dim  = static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(hd);
            const size_t kv_dim = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(hd);
            const size_t norm_dim = std::max(static_cast<size_t>(cfg.n_embd), q_dim);
            const size_t tok_row_bytes = w_tok_embd
                                             ? tensor_nbytes(w_tok_embd->meta.dtype, w_tok_embd->meta.dims[0])
                                             : static_cast<size_t>(cfg.n_embd) * sizeof(uint16_t);
            const size_t max_ff_dim = std::max({static_cast<size_t>(cfg.n_ff), static_cast<size_t>(cfg.n_embd), q_dim});
            const size_t q8_a_blocks = (norm_dim + 31u) / 32u;
            const size_t q8_b_blocks = (std::max(norm_dim, static_cast<size_t>(cfg.n_ff)) + 31u) / 32u;

            const size_t sz_tok_ids    = M * sizeof(int32_t);
            const size_t sz_positions  = M * sizeof(int32_t);
            const size_t sz_kv_base    = sizeof(int32_t);
            const size_t sz_tree_mask  = static_cast<size_t>(kMuseMaxVerifyM) * sizeof(uint32_t);
            const size_t sz_b_starts   = static_cast<size_t>(kMuseMaxBatchB) * sizeof(int32_t);
            const size_t sz_b_slots    = static_cast<size_t>(kMuseMaxBatchB) * sizeof(int32_t);
            const size_t sz_b_lens     = static_cast<size_t>(kMuseMaxBatchB) * sizeof(int32_t);
            const size_t sz_embd_raw   = M * std::max<size_t>(tok_row_bytes, 16u);
            const size_t sz_hidden     = M * static_cast<size_t>(cfg.n_embd) * sizeof(float);
            const size_t sz_norm       = M * norm_dim * sizeof(float);
            const size_t sz_q          = M * q_dim * sizeof(float);
            const size_t sz_k          = M * kv_dim * sizeof(float);
            const size_t sz_v          = M * kv_dim * sizeof(float);
            const size_t sz_attn_gate  = M * q_dim * sizeof(float);
            const size_t sz_attn_out   = M * q_dim * sizeof(float);
            const size_t sz_proj_out   = M * static_cast<size_t>(cfg.n_embd) * sizeof(float);
            const size_t sz_ffn_gate   = M * static_cast<size_t>(cfg.n_ff) * sizeof(float);
            const size_t sz_ffn_up     = M * max_ff_dim * sizeof(float);
            const size_t sz_q8_a       = M * q8_a_blocks * sizeof(kernels::BlockQ8_1);
            const size_t sz_q8_b       = M * q8_b_blocks * sizeof(kernels::BlockQ8_1);
            const size_t sz_sp_idx     = static_cast<size_t>(cfg.n_ff) * sizeof(int32_t);
            const size_t sz_sp_silu    = static_cast<size_t>(cfg.n_ff) * sizeof(float);
            const size_t sz_sp_vals    = static_cast<size_t>(cfg.n_ff) * sizeof(float);
            const size_t sz_sp_cnt     = sizeof(int32_t);
            const size_t sz_lm_argm    = 512ULL * 1024;
            const size_t sz_split_kv   = static_cast<size_t>(cfg.n_heads) * 16u *
                                         static_cast<size_t>(hd + 2) * sizeof(float);

            // Attention-only buffers (d_q, d_k, d_v, d_attn_gate, d_attn_out) and FFN-only d_ffn_gate
            // have strictly disjoint lifetimes; overlay them in the same sub-arena to save ~6 MiB @ M=64!
            const size_t attn_sub_bytes =
                align256(sz_q) + align256(sz_k) + align256(sz_v) +
                align256(sz_attn_gate) + align256(sz_attn_out);
            const size_t shared_attn_ffn_bytes = std::max(attn_sub_bytes, align256(sz_ffn_gate));

            const size_t total_tok_arena =
                align256(sz_tok_ids) + align256(sz_positions) + align256(sz_kv_base) +
                align256(sz_tree_mask) + align256(sz_b_starts) + align256(sz_b_slots) + align256(sz_b_lens) +
                align256(sz_embd_raw) + align256(sz_hidden) + align256(sz_norm) +
                shared_attn_ffn_bytes +
                align256(sz_proj_out) + align256(sz_ffn_up) +
                align256(sz_q8_a) + align256(sz_q8_b) +
                align256(sz_sp_idx) + align256(sz_sp_silu) + align256(sz_sp_vals) + align256(sz_sp_cnt) +
                align256(sz_lm_argm) + align256(sz_split_kv);
            d_tok_arena.allocate(total_tok_arena);
            uint8_t* p = d_tok_arena.as<uint8_t>();
            auto carve = [&](GpuSlice& s, size_t n) {
                s.bind(p, n);
                p += align256(n);
            };
            carve(d_tok_ids, sz_tok_ids);
            carve(d_positions, sz_positions);
            carve(d_kv_base_pos, sz_kv_base);
            carve(d_tree_mask, sz_tree_mask);
            carve(d_batch_kv_starts, sz_b_starts);
            carve(d_batch_kv_slots, sz_b_slots);
            carve(d_batch_kv_lens, sz_b_lens);
            carve(d_embd_raw, sz_embd_raw);
            carve(d_hidden, sz_hidden);
            carve(d_norm, sz_norm);
            uint8_t* shared_base = p;
            carve(d_q, sz_q);
            carve(d_k, sz_k);
            carve(d_v, sz_v);
            carve(d_attn_gate, sz_attn_gate);
            carve(d_attn_out, sz_attn_out);
            d_ffn_gate.bind(shared_base, sz_ffn_gate);
            p = shared_base + shared_attn_ffn_bytes;
            carve(d_proj_out, sz_proj_out);
            carve(d_ffn_up, sz_ffn_up);
            carve(d_q8_a, sz_q8_a);
            carve(d_q8_b, sz_q8_b);
            carve(d_sparse_idx, sz_sp_idx);
            carve(d_sparse_silu, sz_sp_silu);
            carve(d_sparse_vals, sz_sp_vals);
            carve(d_sparse_cnt, sz_sp_cnt);
            carve(d_lm_argmax_scratch, sz_lm_argm);
            carve(d_split_kv, sz_split_kv);

            h_draft_step.allocate(sizeof(SelfSpecDraftStep));
            const size_t need_scalar_bytes = (std::max<size_t>(M, static_cast<size_t>(kMusePrefillChunk)) + 32u) * sizeof(float);
            if (d_lora_scalar.size() < need_scalar_bytes) {
                d_lora_scalar.allocate(need_scalar_bytes);
            }
        }

        if (need_lora_grow) {
            d_lora_tmp.allocate(need_lora_bytes);
        }

        if (need_h_grow) {
            scratch_max_h_out = padded_h_out;
            const size_t Hout = static_cast<size_t>(scratch_max_h_out);
            const size_t id_cap = std::max<size_t>(Hout, static_cast<size_t>(kMuseMaxBatchB));
            const size_t h_bytes  = Hout * static_cast<size_t>(cfg.n_embd) * sizeof(float);
            const size_t id_bytes = id_cap * sizeof(int32_t);
            const size_t fm_bytes = id_cap * sizeof(float);

            const size_t total_h_arena =
                3u * align256(h_bytes) + 2u * align256(id_bytes) + align256(fm_bytes);
            d_h_arena.allocate(total_h_arena);
            uint8_t* p = d_h_arena.as<uint8_t>();
            auto carve = [&](GpuSlice& s, size_t n) {
                s.bind(p, n);
                p += align256(n);
            };
            carve(d_h_nextn, h_bytes);
            carve(d_h_low, h_bytes);
            carve(d_h_mid, h_bytes);
            carve(d_greedy_ids, id_bytes);
            carve(d_hot_top2, id_bytes);
            carve(d_hot_margins, fm_bytes);
            h_hot_margins.allocate(fm_bytes);
        }

        if (need_full_grow) {
            scratch_max_out = padded_full_out;
            d_logits.allocate(static_cast<size_t>(scratch_max_out) *
                              static_cast<size_t>(cfg.n_vocab) * sizeof(float));
        }

        if (need_hot_grow) {
            scratch_max_hot_out = padded_hot_out;
            d_hot_logits.allocate(static_cast<size_t>(scratch_max_hot_out) *
                                  static_cast<size_t>(n_hot_lm) * sizeof(float));
        }
    }

    kernels::MatmulWorkspace make_ws() const {
        kernels::MatmulWorkspace ws{};
        ws.cublas = cublas.get();
        ws.f16_weight_scratch = d_f16_w_scratch.data();
        ws.f16_weight_scratch_bytes = d_f16_w_scratch.size();
        ws.f16_input_scratch = d_f16_x_scratch.data();
        ws.f16_input_scratch_bytes = d_f16_x_scratch.size();
        ws.f16_output_scratch = d_f16_y_scratch.data();
        ws.f16_output_scratch_bytes = d_f16_y_scratch.size();
        ws.q8_1_scratch = d_q8_b.as<kernels::BlockQ8_1>();
        ws.q8_1_scratch_blocks = d_q8_b.size() / sizeof(kernels::BlockQ8_1);
        return ws;
    }

    void ensure_cublas() {
        if (!cublas.get()) {
            cublas.create();
        }
    }

    void ensure_f16_scratch() {
        if (!d_f16_w_scratch) d_f16_w_scratch.allocate(12ULL * 1024 * 1024);
        if (!d_f16_x_scratch) d_f16_x_scratch.allocate(6ULL * 1024 * 1024);
        if (!d_f16_y_scratch) d_f16_y_scratch.allocate(4ULL * 1024 * 1024);
    }

    int acquire_tok_lora_slot(size_t need_bytes, float*& out_stage) {
        const int slot = tok_lora_slot;
        tok_lora_slot = (tok_lora_slot + 1) % kTokLoraRing;
        if (tok_lora_pending[slot]) {
            tok_lora_done[slot].synchronize();
            tok_lora_pending[slot] = false;
        }
        if (h_tok_lora_ring[slot].size() < need_bytes) {
            h_tok_lora_ring[slot].allocate(std::max<size_t>(need_bytes, 4096u));
        }
        if (!tok_lora_done[slot].get()) {
            tok_lora_done[slot].create(cudaEventDisableTiming);
        }
        out_stage = h_tok_lora_ring[slot].as<float>();
        return slot;
    }

    void release_tok_lora_ring() {
        for (int i = 0; i < kTokLoraRing; ++i) {
            if (tok_lora_pending[i]) {
                tok_lora_done[i].synchronize();
                tok_lora_pending[i] = false;
            }
            tok_lora_done[i].destroy();
            h_tok_lora_ring[i].free();
        }
        tok_lora_slot = 0;
    }

    // Gathers token_embd rows (zero VRAM footprint!) + adds optional token_embd LoRA delta into d_hidden.
    // Parameter-free RMSNorm runs right after (inside CUDA Graph on graph paths).
    Status gather_embeddings_and_lora(const ModelConfig& cfg,
                                      TieredMemoryManager* mem,
                                      ManagedTensor* w_tok_embd,
                                      const int32_t* tokens,
                                      const float* d_raw_embeddings,
                                      const uint8_t* is_raw_embd_mask,
                                      int M,
                                      cudaStream_t stream) {
        if (d_raw_embeddings && !tokens) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_hidden.data(), d_raw_embeddings,
                                             static_cast<size_t>(M) * static_cast<size_t>(cfg.n_embd) * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream));
            return Status::Ok();
        }
        if (!tokens) {
            return Status::Error(1, "ForwardRequest has neither tokens nor d_raw_embeddings");
        }

        if (w_tok_embd->tier == TensorTier::VRAM && w_tok_embd->gpu_ptr) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids.data(), tokens,
                                             static_cast<size_t>(M) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            kernels::get_rows_f32(w_tok_embd->gpu_ptr, w_tok_embd->meta.dtype,
                                  d_tok_ids.as<int32_t>(), d_hidden.as<float>(),
                                  M, cfg.n_embd, 1.0f, stream);
        } else {
            Status gs = mem->gather_raw_rows_to_gpu(w_tok_embd, tokens, M, d_embd_raw.data(), stream);
            if (!gs) return gs;
            kernels::dequant_rows_f32(d_embd_raw.data(), w_tok_embd->meta.dtype,
                                      d_hidden.as<float>(), M, cfg.n_embd, 1.0f, stream);
        }

        // Apply token_embd LoRA delta BEFORE parameter-free embedding RMSNorm (matches llama.cpp build_inp_embd).
        // Uses 8-slot event-synchronized pinned ring buffer so multi-chunk prefill NEVER clobbers in-flight H2D DMA!
        if (tok_lora_rank > 0 && !tok_lora_a.empty() && d_tok_lora_b_T) {
            const int R = tok_lora_rank;
            const size_t nbytes = static_cast<size_t>(M) * static_cast<size_t>(R) * sizeof(float);
            float* stage = nullptr;
            const int slot = acquire_tok_lora_slot(nbytes, stage);
            for (int m = 0; m < M; ++m) {
                const bool is_raw = (d_raw_embeddings && is_raw_embd_mask && is_raw_embd_mask[m] != 0);
                const int32_t tid = tokens[m];
                if (is_raw || tid < 0 || tid >= cfg.n_vocab) {
                    for (int r = 0; r < R; ++r) stage[static_cast<size_t>(m) * R + r] = 0.0f;
                } else {
                    const float* src = tok_lora_a.data() + static_cast<size_t>(tid) * R;
                    for (int r = 0; r < R; ++r) {
                        stage[static_cast<size_t>(m) * R + r] = tok_lora_scale * src[r];
                    }
                }
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_lora_tmp.data(), stage, nbytes,
                                             cudaMemcpyHostToDevice, stream));
            tok_lora_done[slot].record(stream);
            tok_lora_pending[slot] = true;
            kernels::muse_add_tok_lora_f32(d_lora_tmp.as<float>(),
                                           d_tok_lora_b_T.as<float>(),
                                           d_hidden.as<float>(),
                                           M, cfg.n_embd, R, stream);
        }

        if (d_raw_embeddings && is_raw_embd_mask) {
            for (int m = 0; m < M; ++m) {
                if (is_raw_embd_mask[m]) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(
                        d_hidden.as<float>() + static_cast<size_t>(m) * cfg.n_embd,
                        d_raw_embeddings + static_cast<size_t>(m) * cfg.n_embd,
                        static_cast<size_t>(cfg.n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        return Status::Ok();
    }

    // Dispatches a GPU-resident weight matrix W (in Sonic Q2/TQ1/Q4/Q3/SuperTile or raw GGML format)
    void run_sonic_q8_kernel(SonicWeightFormat fmt,
                             const void* w_ptr,
                             const kernels::BlockQ8_1* x_q8,
                             float* y_f32,
                             int M,
                             int N,
                             int K,
                             cudaStream_t stream) const {
        const int q8_stride = K >> 5;
        switch (fmt) {
            case SonicWeightFormat::SONIC_Q2_LM64:
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::matmul_sonic_q2_lm64_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, stream);
                }
                return;
            case SonicWeightFormat::SONIC_Q2_LM128:
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::matmul_sonic_q2_lm128_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, stream);
                }
                return;
            case SonicWeightFormat::SONIC_TQ1_256:
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::matmul_sonic_tq1_256_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, stream);
                }
                return;
            case SonicWeightFormat::SONIC_VQ8_256:
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::matmul_sonic_vq8_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, 256, stream);
                }
                return;
            case SonicWeightFormat::SONIC_VQ8_128:
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::matmul_sonic_vq8_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, 128, stream);
                }
                return;
            case SonicWeightFormat::SONIC_VQ4_300:
                kernels::matmul_sonic_vq4_300_q8_1(w_ptr, x_q8, y_f32, M, N, K, stream);
                return;
            case SonicWeightFormat::SONIC_Q4_G32:
                for (int m0 = 0; m0 < M; m0 += 16) {
                    const int bm = std::min(16, M - m0);
                    kernels::matmul_sonic_q4_g32_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, 0.0f, stream);
                }
                return;
            case SonicWeightFormat::SONIC_Q3_G64:
                for (int m0 = 0; m0 < M; m0 += 16) {
                    const int bm = std::min(16, M - m0);
                    kernels::matmul_sonic_q3_g64_q8_1_m1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, bm, N, K, stream);
                }
                return;
            case SonicWeightFormat::SUPERTILE_Q4K:
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::matmul_repacked_q4_k_q8_1(
                        w_ptr, x_q8 + static_cast<size_t>(m0) * q8_stride,
                        y_f32 + static_cast<size_t>(m0) * N, false, bm, N, K, stream);
                }
                return;
            default:
                break;
        }
    }

    void dispatch_linear(ManagedTensor* t,
                         TieredMemoryManager* mem,
                         bool direct_vram,
                         const kernels::BlockQ8_1* x_q8,
                         bool x_q8_has_wht64,
                         const float* x_f32_unrotated,
                         float* y_f32,
                         int M,
                         int N,
                         int K,
                         const LinearLoRA& lora,
                         const kernels::MatmulWorkspace& ws,
                         cudaStream_t stream) {
        const void* w_ptr = direct_vram ? t->gpu_ptr : mem->get_gpu_ptr(t, stream);
        const SonicWeightFormat fmt = fmt_of(t);
        const bool w_wht = has_wht64(t);

        if (is_sonic_q8_input_fmt(fmt)) {
            const kernels::BlockQ8_1* q8_use = x_q8;
            if (!q8_use || x_q8_has_wht64 != w_wht) {
                auto* q8_alt = d_q8_b.as<kernels::BlockQ8_1>();
                if (w_wht) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), x_f32_unrotated,
                                                     static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                    kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), M, K, stream);
                    kernels::quantize_f32_to_q8_1(d_ffn_up.as<float>(), q8_alt, M, K, stream);
                } else {
                    kernels::quantize_f32_to_q8_1(x_f32_unrotated, q8_alt, M, K, stream);
                }
                q8_use = q8_alt;
            }
            run_sonic_q8_kernel(fmt, w_ptr, q8_use, y_f32, M, N, K, stream);
        } else if (fmt == SonicWeightFormat::SUPERTILE_Q6K) {
            if (M == 1 && x_q8 && x_q8_has_wht64 == w_wht) {
                kernels::matmul_repacked_q6_k_q8_1_m1(w_ptr, x_q8, y_f32, N, K, 0.0f, stream);
            } else {
                const float* src_f32 = x_f32_unrotated;
                if (w_wht) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), x_f32_unrotated,
                                                     static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                    kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), M, K, stream);
                    src_f32 = d_ffn_up.as<float>();
                }
                ensure_f16_scratch();
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    kernels::cast_f32_to_f16(src_f32 + static_cast<size_t>(m0) * K,
                                             d_f16_x_scratch.data(),
                                             static_cast<int64_t>(bm) * K, stream);
                    kernels::matmul_repacked_q6_k_f16(w_ptr, d_f16_x_scratch.data(),
                                                      y_f32 + static_cast<size_t>(m0) * N,
                                                      false, bm, N, K, 0.0f, stream);
                }
            }
        } else {
            const float* src_f32 = x_f32_unrotated;
            if (w_wht) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), x_f32_unrotated,
                                                 static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
                kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), M, K, stream);
                src_f32 = d_ffn_up.as<float>();
            }
            // Direct smem-staged IQ1_S / IQ1_M / IQ2_XXS / IQ* TC/GEMV for ALL M (zero FP16 scratch, zero cuBLAS, bit-exact across M!)
            if (kernels::is_ggml_iq_or_ext_quant(t->meta.dtype)) {
                bool ok = true;
                for (int m0 = 0; m0 < M; m0 += 16) {
                    const int bm = std::min(16, M - m0);
                    if (!kernels::matmul_ggml_iq_f32_gpu(
                            w_ptr, t->meta.dtype,
                            src_f32 + static_cast<size_t>(m0) * static_cast<size_t>(K),
                            y_f32 + static_cast<size_t>(m0) * static_cast<size_t>(N),
                            bm, N, K, stream)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    ensure_f16_scratch();
                    ensure_cublas();
                    const kernels::MatmulWorkspace fb_ws = make_ws();
                    kernels::matmul(w_ptr, t->meta.dtype, src_f32, y_f32, M, N, K, fb_ws, stream);
                }
            } else {
                ensure_f16_scratch();
                ensure_cublas();
                const kernels::MatmulWorkspace fb_ws = (ws.cublas && ws.f16_weight_scratch) ? ws : make_ws();
                kernels::matmul(w_ptr, t->meta.dtype, src_f32, y_f32, M, N, K, fb_ws, stream);
            }
        }

        if (lora.active()) {
            kernels::apply_lora_f32(x_f32_unrotated,
                                    lora.d_a.as<float>(),
                                    lora.d_b.as<float>(),
                                    y_f32,
                                    d_lora_tmp.as<float>(),
                                    lora.scale,
                                    M, N, K, lora.rank, stream);
        }
    }

    // Tiled 60 TFLOP/s cuBLAS Tensor Core GEMM for Neuron-Major ffn_down [N_ff, N_embd]
    // Uses 512-neuron tiles (0.91 MiB packed + 6.50 MiB F16 = 7.41 MiB <= 12 MiB d_f16_w_scratch!)
    void run_neuron_major_down_gemm(const void* w_down_nm,
                                    SonicWeightFormat fmt_nm,
                                    const float* h_f32, // [M, N_ff] unrotated SwiGLU activations
                                    float* y_out,       // [M, N_embd]
                                    int M,
                                    int N_ff,
                                    int N_embd,
                                    cudaStream_t stream) {
        ensure_f16_scratch();
        ensure_cublas();
        constexpr int kTileNeurons = 512;
        // Partition 12 MiB d_f16_w_scratch: [0 .. 2 MiB) sub-packed planar slice, [2 MiB .. 12 MiB) F16 dequant tile
        uint8_t* d_sub_packed = static_cast<uint8_t*>(d_f16_w_scratch.data());
        void* d_w_f16 = d_sub_packed + 2ULL * 1024 * 1024;

        const int max_m_slice = std::max(1, static_cast<int>(
            d_f16_x_scratch.size() / (static_cast<size_t>(N_ff) * sizeof(uint16_t))));
        const uint8_t* base = static_cast<const uint8_t*>(w_down_nm);

        SONIC_CUBLAS_CHECK(cublasSetStream(cublas.get(), stream));
        const float alpha = 1.0f;

        size_t full_off1 = 0, full_off2 = 0, full_tot = 0;
        if (fmt_nm == SonicWeightFormat::SONIC_Q2_LM64_NM) {
            sonic_q2_lm64_layout(N_ff, N_embd, full_off1, full_tot);
        } else {
            sonic_tq1_256_layout(N_ff, N_embd, full_off1, full_off2, full_tot);
        }

        for (int m0 = 0; m0 < M; m0 += max_m_slice) {
            const int bm = std::min(max_m_slice, M - m0);
            kernels::cast_f32_to_f16(h_f32 + static_cast<size_t>(m0) * N_ff,
                                     d_f16_x_scratch.data(),
                                     static_cast<int64_t>(bm) * N_ff, stream);
            const uint16_t* d_h_f16 = static_cast<const uint16_t*>(d_f16_x_scratch.data());
            float* y_slice = y_out + static_cast<size_t>(m0) * N_embd;

            for (int k0 = 0; k0 < N_ff; k0 += kTileNeurons) {
                const int bk = std::min(kTileNeurons, N_ff - k0);
                if (fmt_nm == SonicWeightFormat::SONIC_Q2_LM64_NM) {
                    size_t sub_off_sc = 0, sub_tot = 0;
                    sonic_q2_lm64_layout(bk, N_embd, sub_off_sc, sub_tot);
                    const size_t qs_row = static_cast<size_t>(N_embd >> 6) * 16u;
                    const size_t sc_row = static_cast<size_t>(N_embd >> 6) * 2u;
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_sub_packed,
                                                     base + static_cast<size_t>(k0) * qs_row,
                                                     static_cast<size_t>(bk) * qs_row,
                                                     cudaMemcpyDeviceToDevice, stream));
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_sub_packed + sub_off_sc,
                                                     base + full_off1 + static_cast<size_t>(k0) * sc_row,
                                                     static_cast<size_t>(bk) * sc_row,
                                                     cudaMemcpyDeviceToDevice, stream));
                    kernels::dequant_sonic_q2_lm64_to_f16_gpu(d_sub_packed, d_w_f16, bk, N_embd, stream);
                } else {
                    size_t sub_off_tail = 0, sub_off_d = 0, sub_tot = 0;
                    sonic_tq1_256_layout(bk, N_embd, sub_off_tail, sub_off_d, sub_tot);
                    const size_t qs5_row  = static_cast<size_t>(N_embd >> 8) * 48u;
                    const size_t tail_row = static_cast<size_t>(N_embd >> 8) * 4u;
                    const size_t d_row    = static_cast<size_t>(N_embd >> 8) * 4u;
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_sub_packed,
                                                     base + static_cast<size_t>(k0) * qs5_row,
                                                     static_cast<size_t>(bk) * qs5_row,
                                                     cudaMemcpyDeviceToDevice, stream));
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_sub_packed + sub_off_tail,
                                                     base + full_off1 + static_cast<size_t>(k0) * tail_row,
                                                     static_cast<size_t>(bk) * tail_row,
                                                     cudaMemcpyDeviceToDevice, stream));
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_sub_packed + sub_off_d,
                                                     base + full_off2 + static_cast<size_t>(k0) * d_row,
                                                     static_cast<size_t>(bk) * d_row,
                                                     cudaMemcpyDeviceToDevice, stream));
                    kernels::dequant_sonic_tq1_256_to_f16_gpu(d_sub_packed, d_w_f16, bk, N_embd, stream);
                }

                const float beta = (k0 == 0) ? 0.0f : 1.0f;
                SONIC_CUBLAS_CHECK(cublasGemmEx(
                    cublas.get(),
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    N_embd, bm, bk,
                    &alpha,
                    d_w_f16, CUDA_R_16F, N_embd,
                    d_h_f16 + k0, CUDA_R_16F, N_ff,
                    &beta,
                    y_slice, CUDA_R_32F, N_embd,
                    CUBLAS_COMPUTE_32F_FAST_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }

    // Helper checking whether op's entry sub-block (Attention or SWIFT FFN-only) can accept a primed Q8_1 input directly
    bool op_entry_can_fuse_q8(const DraftLayerOp& op, bool direct_vram,
                              TieredMemoryManager* mem, cudaStream_t stream,
                              const float*& out_norm_w, bool& out_wht, bool& out_need_f32) const {
        const auto& lw = layers[static_cast<size_t>(op.il)];
        out_need_f32 = false;
        if (op.run_attn) {
            const SonicWeightFormat fmt_wq = fmt_of(lw.wq);
            const SonicWeightFormat fmt_wg = fmt_of(lw.wgate);
            const SonicWeightFormat fmt_wk = fmt_of(lw.wk);
            const SonicWeightFormat fmt_wv = fmt_of(lw.wv);
            const bool wht = has_wht64(lw.wq);
            const bool qg_ok = is_sonic_q8_input_fmt(fmt_wq) &&
                               is_sonic_q8_input_fmt(fmt_wg) &&
                               (has_wht64(lw.wgate) == wht) &&
                               !lw.lora_wq.active() &&
                               !lw.lora_wgate.active();
            const bool kv_same_wht_ok = is_sonic_q8_input_fmt(fmt_wk) &&
                                        is_sonic_q8_input_fmt(fmt_wv) &&
                                        (has_wht64(lw.wk) == wht) &&
                                        (has_wht64(lw.wv) == wht) &&
                                        !lw.lora_wk.active() &&
                                        !lw.lora_wv.active();
            const bool kv_dual_q4_ok = (fmt_wk == SonicWeightFormat::SONIC_Q4_G32) &&
                                       (fmt_wv == SonicWeightFormat::SONIC_Q4_G32) &&
                                       !has_wht64(lw.wk) &&
                                       !has_wht64(lw.wv) &&
                                       !lw.lora_wk.active() &&
                                       !lw.lora_wv.active();
            const bool ok = qg_ok && (kv_same_wht_ok || kv_dual_q4_ok);
            if (!ok) return false;
            out_norm_w = static_cast<const float*>(
                direct_vram ? lw.attn_norm->gpu_ptr : mem->get_gpu_ptr(lw.attn_norm, stream));
            out_wht = wht;
            // When Q/Gate uses WHT=1 and K/V uses WHT=0, emit unrotated d_norm in the same launch for 24-SM Q8_1 quantize!
            out_need_f32 = !kv_same_wht_ok;
            return true;
        }
        if (op.run_ffn) {
            const bool wht = has_wht64(lw.ffn_gate);
            const bool ok = is_sonic_q8_input_fmt(fmt_of(lw.ffn_gate)) &&
                            is_sonic_q8_input_fmt(fmt_of(lw.ffn_up)) &&
                            (has_wht64(lw.ffn_up) == wht) &&
                            !lw.has_any_ffn_in_lora();
            if (!ok) return false;
            out_norm_w = static_cast<const float*>(
                direct_vram ? lw.ffn_norm->gpu_ptr : mem->get_gpu_ptr(lw.ffn_norm, stream));
            out_wht = wht;
            return true;
        }
        return false;
    }

    // Unified Muse-Glimmer layer execution (powers 52L decode, 52L verify, 6L/SWIFT self-spec draft, batched, and prefill!)
    void run_layers_body(const ModelConfig& cfg,
                         TieredMemoryManager* mem,
                         PagedKVCache& kv,
                         int M,
                         int cur_start_pos,
                         KvExecMode kv_mode,
                         const DraftLayerOp* ops,
                         int n_exec_ops,
                         float active_sparsity_thresh,
                         cudaStream_t stream,
                         float* dst_h_low = nullptr,
                         float* dst_h_mid = nullptr,
                         int capture_h_rows = 0,
                         int capture_src_row = 0,
                         bool accum_griffin = false,
                         float* d_calib_ffn_scores = nullptr,
                         float* d_calib_attn_in_h2 = nullptr,
                         float* d_calib_ffn_in_h2 = nullptr) {
        const bool direct_vram = (kv_mode != KvExecMode::PREFILL_HOST) && all_layers_on_vram;
        const kernels::MatmulWorkspace ws = make_ws();
        auto* q8_a = d_q8_a.as<kernels::BlockQ8_1>();
        auto* q8_b = d_q8_b.as<kernels::BlockQ8_1>();

        const int hd = cfg.head_dim;
        const int q_dim = cfg.n_heads * hd;
        const int kv_dim = cfg.n_kv_heads * hd;
        const float attn_scale = (cfg.attn_scale > 0.0f)
                                     ? cfg.attn_scale
                                     : (1.0f / std::sqrt(static_cast<float>(hd)));

        const bool capture_multi_h = (n_exec_ops == cfg.n_layers && cfg.n_layers > 0 &&
                                      capture_h_rows > 0 && (dst_h_low != nullptr || dst_h_mid != nullptr));
        const int eagle_low_il = capture_multi_h ? std::min(2, cfg.n_layers - 1) : -1;
        const int eagle_mid_il = capture_multi_h ? ((cfg.n_layers - 1) / 2) : -1;
        const size_t capture_src_off = static_cast<size_t>(capture_src_row) * static_cast<size_t>(cfg.n_embd);
        const size_t capture_nbytes  = static_cast<size_t>(capture_h_rows) * static_cast<size_t>(cfg.n_embd) * sizeof(float);

        // Parameter-free embedding RMSNorm (muse-glimmer.cpp:72)
        if (cfg.norm_embeddings) {
            kernels::rms_norm(d_hidden.as<float>(), nullptr, d_hidden.as<float>(),
                              M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);
        }

        bool entry_q8_primed = false;
        bool entry_q8_wht = false;
        bool entry_f32_primed = false;

        for (int step_idx = 0; step_idx < n_exec_ops; ++step_idx) {
            const DraftLayerOp op = ops[step_idx];
            const int il = op.il;
            const DraftLayerOp* next_op = (step_idx + 1 < n_exec_ops) ? &ops[step_idx + 1] : nullptr;
            auto& lw = layers[static_cast<size_t>(il)];

            if (!direct_vram && next_op != nullptr) {
                ManagedTensor* next_first = next_op->run_attn
                                                ? layers[static_cast<size_t>(next_op->il)].wq
                                                : layers[static_cast<size_t>(next_op->il)].ffn_gate;
                if (next_first && next_first->tier != TensorTier::VRAM) {
                    mem->prefetch_async(next_first);
                }
            }

            if (op.run_attn) {
                const SonicWeightFormat fmt_wq = fmt_of(lw.wq);
                const SonicWeightFormat fmt_wg = fmt_of(lw.wgate);
                const SonicWeightFormat fmt_wk = fmt_of(lw.wk);
                const SonicWeightFormat fmt_wv = fmt_of(lw.wv);
                const bool wq_q8 = is_sonic_q8_input_fmt(fmt_wq);
                const bool wg_q8 = is_sonic_q8_input_fmt(fmt_wg);
                const bool wk_q8 = is_sonic_q8_input_fmt(fmt_wk);
                const bool wv_q8 = is_sonic_q8_input_fmt(fmt_wv);
                const bool wq_wht = has_wht64(lw.wq);
                const bool wg_wht = has_wht64(lw.wgate);
                const bool wk_wht = has_wht64(lw.wk);
                const bool wv_wht = has_wht64(lw.wv);

                const bool wq_vram = direct_vram || (lw.wq->tier == TensorTier::VRAM);
                const bool wg_vram = direct_vram || (lw.wgate->tier == TensorTier::VRAM);
                const bool wk_vram = direct_vram || (lw.wk->tier == TensorTier::VRAM);
                const bool wv_vram = direct_vram || (lw.wv->tier == TensorTier::VRAM);

                // Dual Q+Gate and Dual K+V only require 2 live weight tensors (<= STAGING_SLOTS=2),
                // so running them identically for VRAM & PINNED_RAM guarantees bit-exact offload parity!
                const bool can_dual_vq8_qg = is_vq8_rowmajor_fmt(fmt_wq) &&
                                             is_vq8_rowmajor_fmt(fmt_wg) &&
                                             (wq_wht == wg_wht) &&
                                             !lw.lora_wq.active() &&
                                             !lw.lora_wgate.active();
                const bool can_dual_vq4_qg = (fmt_wq == SonicWeightFormat::SONIC_VQ4_300) &&
                                             (fmt_wg == SonicWeightFormat::SONIC_VQ4_300) &&
                                             (wq_wht == wg_wht) &&
                                             !lw.lora_wq.active() &&
                                             !lw.lora_wgate.active();
                const bool can_dual_qg = can_dual_vq8_qg || can_dual_vq4_qg;

                const bool can_dual_q4_kv = (fmt_wk == SonicWeightFormat::SONIC_Q4_G32) &&
                                            (fmt_wv == SonicWeightFormat::SONIC_Q4_G32) &&
                                            !wk_wht && !wv_wht &&
                                            !lw.lora_wk.active() &&
                                            !lw.lora_wv.active();

                const bool qg_any_q8 = wq_q8 || wg_q8;
                const bool kv_any_q8 = wk_q8 || wv_q8;
                const bool need_q8_a = qg_any_q8 || (!can_dual_q4_kv && kv_any_q8);
                const bool qkv_wht = wq_q8 ? wq_wht
                                           : (wg_q8 ? wg_wht
                                                    : (wk_q8 ? wk_wht : wv_wht));
                if (entry_q8_primed && can_dual_qg && entry_q8_wht != wq_wht) {
                    entry_q8_primed = false;
                    entry_f32_primed = false;
                }
                const bool cur_q8_wht = entry_q8_primed ? entry_q8_wht : qkv_wht;
                const bool q8_a_valid = entry_q8_primed || need_q8_a;

                const bool dual_kv_needs_d_norm = can_dual_q4_kv && !(q8_a_valid && !cur_q8_wht);
                const bool qg_need_unrot_f32 = !can_dual_qg &&
                                               (!wq_q8 || !wg_q8 ||
                                                (wq_wht != cur_q8_wht) ||
                                                (wg_wht != cur_q8_wht) ||
                                                lw.lora_wq.active() ||
                                                lw.lora_wgate.active());
                const bool kv_need_unrot_f32 = !can_dual_q4_kv &&
                                               (!wk_q8 || !wv_q8 ||
                                                (wk_wht != cur_q8_wht) ||
                                                (wv_wht != cur_q8_wht) ||
                                                lw.lora_wk.active() ||
                                                lw.lora_wv.active());
                const bool want_d_norm = dual_kv_needs_d_norm || qg_need_unrot_f32 || kv_need_unrot_f32 ||
                                         (d_calib_attn_in_h2 != nullptr);

                // 1. Pre-Attention RMSNorm (eps = cfg.rms_eps): fuse d_norm + q8_a in 1 launch when unprimed!
                if (!entry_q8_primed) {
                    const float* attn_norm_w = static_cast<const float*>(
                        direct_vram ? lw.attn_norm->gpu_ptr : mem->get_gpu_ptr(lw.attn_norm, stream));
                    if (need_q8_a) {
                        kernels::rms_norm_wht64_to_q8_1(
                            d_hidden.as<float>(), attn_norm_w,
                            want_d_norm ? d_norm.as<float>() : nullptr,
                            q8_a, M, cfg.n_embd, cfg.rms_eps, cur_q8_wht, stream);
                    } else if (want_d_norm) {
                        kernels::rms_norm(d_hidden.as<float>(), attn_norm_w, d_norm.as<float>(),
                                          M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);
                    }
                } else if (want_d_norm && !entry_f32_primed) {
                    const float* attn_norm_w = static_cast<const float*>(
                        direct_vram ? lw.attn_norm->gpu_ptr : mem->get_gpu_ptr(lw.attn_norm, stream));
                    kernels::rms_norm(d_hidden.as<float>(), attn_norm_w, d_norm.as<float>(),
                                      M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);
                }
                const bool eff_q8_a_wht = cur_q8_wht;
                entry_q8_primed = false;
                entry_f32_primed = false;

                if (d_calib_attn_in_h2 != nullptr) {
                    float* d_dst = d_calib_attn_in_h2 +
                                   static_cast<size_t>(il) * static_cast<size_t>(cfg.n_embd);
                    const bool skip_bos = (cur_start_pos == 0 && M > 1);
                    const float* act_src = skip_bos
                                               ? (d_norm.as<float>() + static_cast<size_t>(cfg.n_embd))
                                               : d_norm.as<float>();
                    const int act_m = skip_bos ? (M - 1) : M;
                    kernels::muse_griffin_accum_scores_gpu(
                        act_src, d_dst, act_m, cfg.n_embd, /*reset=*/false, stream);
                }

                const kernels::BlockQ8_1* attn_q8_ptr = q8_a_valid ? q8_a : nullptr;
                const int q8_embd_stride = cfg.n_embd >> 5;

                // 2. Q, K, V, and Attention Gate projections
                const bool qkv_all_q8_same_wht = wq_q8 && wg_q8 && wk_q8 && wv_q8 &&
                                                 (wq_wht == eff_q8_a_wht) &&
                                                 (wg_wht == eff_q8_a_wht) &&
                                                 (wk_wht == eff_q8_a_wht) &&
                                                 (wv_wht == eff_q8_a_wht);
                const bool can_fuse_qkvg_m1 = (M == 1 && q8_a_valid && qkv_all_q8_same_wht &&
                                               is_muse_qkvg_m1_fmt(fmt_wq) &&
                                               is_muse_qkvg_m1_fmt(fmt_wg) &&
                                               is_muse_qkvg_m1_fmt(fmt_wk) &&
                                               is_muse_qkvg_m1_fmt(fmt_wv) &&
                                               !lw.has_any_qkvg_lora() &&
                                               wq_vram && wg_vram && wk_vram && wv_vram);
                if (can_fuse_qkvg_m1) {
                    kernels::matmul_muse_qkvg_m1(
                        lw.wq->gpu_ptr,    fmt_wq, d_q.as<float>(),         q_dim,
                        lw.wgate->gpu_ptr, fmt_wg, d_attn_gate.as<float>(), q_dim,
                        lw.wk->gpu_ptr,    fmt_wk, d_k.as<float>(),         kv_dim,
                        lw.wv->gpu_ptr,    fmt_wv, d_v.as<float>(),         kv_dim,
                        q8_a, cfg.n_embd, stream);
                } else {
                    // 2a. Q + Attention Gate (single-launch fused dual VQ4_300 / VQ8 across M = 1..64!)
                    if (can_dual_vq4_qg) {
                        const void* wq_ptr = direct_vram ? lw.wq->gpu_ptr : mem->get_gpu_ptr(lw.wq, stream);
                        const void* wg_ptr = direct_vram ? lw.wgate->gpu_ptr : mem->get_gpu_ptr(lw.wgate, stream);
                        kernels::matmul_sonic_vq4_300_dual_q8_1(
                            wq_ptr,
                            wg_ptr,
                            q8_a,
                            d_q.as<float>(),
                            d_attn_gate.as<float>(),
                            M, q_dim, cfg.n_embd, stream);
                    } else if (can_dual_vq8_qg) {
                        const void* wq_ptr = direct_vram ? lw.wq->gpu_ptr : mem->get_gpu_ptr(lw.wq, stream);
                        const void* wg_ptr = direct_vram ? lw.wgate->gpu_ptr : mem->get_gpu_ptr(lw.wgate, stream);
                        for (int m0 = 0; m0 < M; m0 += 64) {
                            const int bm = std::min(64, M - m0);
                            kernels::matmul_sonic_vq8_dual_q8_1(
                                wq_ptr, fmt_wq,
                                wg_ptr, fmt_wg,
                                q8_a + static_cast<size_t>(m0) * q8_embd_stride,
                                d_q.as<float>() + static_cast<size_t>(m0) * q_dim,
                                d_attn_gate.as<float>() + static_cast<size_t>(m0) * q_dim,
                                bm, q_dim, cfg.n_embd, stream);
                        }
                    } else {
                        dispatch_linear(lw.wq, mem, direct_vram, attn_q8_ptr, eff_q8_a_wht,
                                        d_norm.as<float>(), d_q.as<float>(), M, q_dim, cfg.n_embd,
                                        lw.lora_wq, ws, stream);
                        dispatch_linear(lw.wgate, mem, direct_vram, attn_q8_ptr, eff_q8_a_wht,
                                        d_norm.as<float>(), d_attn_gate.as<float>(), M, q_dim, cfg.n_embd,
                                        lw.lora_wgate, ws, stream);
                    }

                    // 2b. K + V (single-launch fused dual Q4_G32 + 24-SM-wide L2-hot quantize_f32_to_q8_1!)
                    if (can_dual_q4_kv) {
                        const kernels::BlockQ8_1* q8_kv = nullptr;
                        if (q8_a_valid && !eff_q8_a_wht) {
                            q8_kv = q8_a;
                        } else {
                            kernels::quantize_f32_to_q8_1(d_norm.as<float>(), q8_b, M, cfg.n_embd, stream);
                            q8_kv = q8_b;
                        }
                        const void* wk_ptr = direct_vram ? lw.wk->gpu_ptr : mem->get_gpu_ptr(lw.wk, stream);
                        const void* wv_ptr = direct_vram ? lw.wv->gpu_ptr : mem->get_gpu_ptr(lw.wv, stream);
                        for (int m0 = 0; m0 < M; m0 += 64) {
                            const int bm = std::min(64, M - m0);
                            kernels::matmul_sonic_q4_g32_dual_q8_1(
                                wk_ptr,
                                wv_ptr,
                                q8_kv + static_cast<size_t>(m0) * q8_embd_stride,
                                d_k.as<float>() + static_cast<size_t>(m0) * kv_dim,
                                d_v.as<float>() + static_cast<size_t>(m0) * kv_dim,
                                bm, kv_dim, cfg.n_embd, stream);
                        }
                    } else {
                        dispatch_linear(lw.wk, mem, direct_vram, attn_q8_ptr, eff_q8_a_wht,
                                        d_norm.as<float>(), d_k.as<float>(), M, kv_dim, cfg.n_embd,
                                        lw.lora_wk, ws, stream);
                        dispatch_linear(lw.wv, mem, direct_vram, attn_q8_ptr, eff_q8_a_wht,
                                        d_norm.as<float>(), d_v.as<float>(), M, kv_dim, cfg.n_embd,
                                        lw.lora_wv, ws, stream);
                    }
                }

                // 3. QK-Norm (V is NOT normed in Muse-Glimmer!)
                const float* q_norm_w = static_cast<const float*>(
                    direct_vram ? lw.q_norm->gpu_ptr : mem->get_gpu_ptr(lw.q_norm, stream));
                const float* k_norm_w = static_cast<const float*>(
                    direct_vram ? lw.k_norm->gpu_ptr : mem->get_gpu_ptr(lw.k_norm, stream));
                kernels::rms_norm(d_q.as<float>(), q_norm_w, d_q.as<float>(),
                                  M * cfg.n_heads, hd, cfg.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_k.as<float>(), k_norm_w, d_k.as<float>(),
                                  M * cfg.n_kv_heads, hd, cfg.rms_eps, 1.0f, stream);

                // 4. Hybrid RoPE / NoPE: RoPE ONLY when has_rope[il] is true (SWA layers); Global layers are NoPE!
                const bool is_swa = (il < static_cast<int>(cfg.is_swa.size())) ? cfg.is_swa[il] : false;
                const bool use_rope = (il < static_cast<int>(cfg.has_rope.size())) ? cfg.has_rope[il] : is_swa;
                if (use_rope) {
                    const int rdim = is_swa
                                         ? (cfg.rope_dim_swa > 0 ? cfg.rope_dim_swa : hd)
                                         : (cfg.rope_dim > 0 ? cfg.rope_dim : hd);
                    const float fbase = is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
                    kernels::rope_inplace(d_q.as<float>(), d_positions.as<int32_t>(), nullptr,
                                          M, cfg.n_heads, hd, rdim, fbase, cfg.neox_rope, 0, stream);
                    kernels::rope_inplace(d_k.as<float>(), d_positions.as<int32_t>(), nullptr,
                                          M, cfg.n_kv_heads, hd, rdim, fbase, cfg.neox_rope, 0, stream);
                }

                // 5. Append KV & Run Paged FlashAttention / FlashDecoding (with SWA window on SWA layers)
                if (kv_mode == KvExecMode::SINGLE_GPU) {
                    kv.append_kv_single_gpu(il, d_k.as<float>(), d_v.as<float>(),
                                            d_positions.as<int32_t>(), stream);
                    kernels::flash_decoding_step(d_q.as<float>(), kv, il, d_attn_out.as<float>(),
                                                 d_split_kv.as<float>(), kv.d_seq_len(),
                                                 cfg.n_heads, attn_scale, stream);
                } else if (kv_mode == KvExecMode::VERIFY_GPU) {
                    kv.append_kv_gpu_pos(il, d_k.as<float>(), d_v.as<float>(),
                                         d_kv_base_pos.as<int32_t>(), M, stream);
                    kernels::flash_attention_prefill(d_q.as<float>(), kv, il, d_attn_out.as<float>(),
                                                     0, M, cfg.n_heads, attn_scale, stream,
                                                     nullptr, d_kv_base_pos.as<int32_t>(),
                                                     d_tree_mask.as<uint32_t>());
                } else if (kv_mode == KvExecMode::BATCHED_GPU) {
                    kv.append_kv_batched_gpu(il, d_k.as<float>(), d_v.as<float>(),
                                             d_batch_kv_slots.as<int32_t>(), M, stream);
                    kernels::flash_decoding_batched(d_q.as<float>(), kv, il, d_attn_out.as<float>(),
                                                    d_batch_kv_starts.as<int32_t>(),
                                                    d_batch_kv_lens.as<int32_t>(),
                                                    M, cfg.n_heads, attn_scale, stream);
                } else {
                    kv.append_kv(il, d_k.as<float>(), d_v.as<float>(), cur_start_pos, M, stream);
                    if (M == 1) {
                        kernels::flash_decoding_step(d_q.as<float>(), kv, il, d_attn_out.as<float>(),
                                                     d_split_kv.as<float>(), kv.d_seq_len(),
                                                     cfg.n_heads, attn_scale, stream);
                    } else {
                        kernels::flash_attention_prefill(d_q.as<float>(), kv, il, d_attn_out.as<float>(),
                                                         cur_start_pos, M, cfg.n_heads, attn_scale, stream,
                                                         &ws, nullptr, nullptr);
                    }
                }

                // 6. Attention Output Sigmoid Gate: gated = attn_out * sigmoid(attn_gate), then wo (+ zero-cost fused Rank-1 lora_wo!)
                const SonicWeightFormat fmt_wo = fmt_of(lw.wo);
                const bool wo_uses_q8 = is_sonic_q8_input_fmt(fmt_wo);
                const bool wo_wht = has_wht64(lw.wo);
                const bool fuse_wo_rank1_lora =
                    wo_uses_q8 &&
                    lw.lora_wo.active() &&
                    (lw.lora_wo.rank == 1) &&
                    (static_cast<size_t>(M) * sizeof(float) <= d_lora_scalar.size());

                if (fuse_wo_rank1_lora) {
                    kernels::muse_attn_sigmoid_gate_to_q8_1(
                        d_attn_out.as<float>(), d_attn_gate.as<float>(),
                        /*out_f32=*/nullptr,
                        q8_a, M, q_dim, wo_wht, stream,
                        lw.lora_wo.d_a.as<float>(),
                        lw.lora_wo.scale,
                        d_lora_scalar.as<float>());
                    const void* w_wo_ptr = direct_vram ? lw.wo->gpu_ptr : mem->get_gpu_ptr(lw.wo, stream);
                    run_sonic_q8_kernel(fmt_wo, w_wo_ptr, q8_a, d_proj_out.as<float>(),
                                        M, cfg.n_embd, q_dim, stream);
                } else if (wo_uses_q8) {
                    kernels::muse_attn_sigmoid_gate_to_q8_1(
                        d_attn_out.as<float>(), d_attn_gate.as<float>(),
                        lw.lora_wo.active() ? d_norm.as<float>() : nullptr,
                        q8_a, M, q_dim, wo_wht, stream);
                    dispatch_linear(lw.wo, mem, direct_vram, q8_a, wo_wht,
                                    d_norm.as<float>(), d_proj_out.as<float>(),
                                    M, cfg.n_embd, q_dim, lw.lora_wo, ws, stream);
                } else {
                    kernels::muse_attn_sigmoid_gate_to_q8_1(d_attn_out.as<float>(), d_attn_gate.as<float>(),
                                                            d_attn_out.as<float>(), nullptr,
                                                            M, q_dim, false, stream);
                    dispatch_linear(lw.wo, mem, direct_vram, nullptr, false,
                                    d_attn_out.as<float>(), d_proj_out.as<float>(),
                                    M, cfg.n_embd, q_dim, lw.lora_wo, ws, stream);
                }

                const float* post_attn_w = static_cast<const float*>(
                    direct_vram ? lw.post_attn_norm->gpu_ptr : mem->get_gpu_ptr(lw.post_attn_norm, stream));
                const float* wo_lora_sc = fuse_wo_rank1_lora ? d_lora_scalar.as<float>() : nullptr;
                const float* wo_lora_b  = fuse_wo_rank1_lora ? lw.lora_wo.d_b.as<float>() : nullptr;

                if (!op.run_ffn) {
                    // SWIFT Attention-only op: fuse post_attn_norm + residual directly into next op's entry norm if eligible!
                    const float* next_norm_w = nullptr;
                    bool next_wht = false;
                    bool next_need_f32 = false;
                    if (next_op != nullptr && op_entry_can_fuse_q8(*next_op, direct_vram, mem, stream, next_norm_w, next_wht, next_need_f32)) {
                        kernels::muse_post_norm_res_next_norm_q8_1(
                            d_proj_out.as<float>(), post_attn_w, d_hidden.as<float>(),
                            next_norm_w, next_need_f32 ? d_norm.as<float>() : nullptr, q8_a,
                            M, cfg.n_embd, cfg.post_norm_eps, cfg.rms_eps, next_wht, stream,
                            wo_lora_sc, wo_lora_b);
                        entry_q8_primed = true;
                        entry_q8_wht = next_wht;
                        entry_f32_primed = next_need_f32;
                    } else if (fuse_wo_rank1_lora) {
                        kernels::muse_post_norm_res_next_norm_q8_1(
                            d_proj_out.as<float>(), post_attn_w, d_hidden.as<float>(),
                            /*next_norm_w=*/nullptr, nullptr, nullptr,
                            M, cfg.n_embd, cfg.post_norm_eps, cfg.rms_eps, false, stream,
                            wo_lora_sc, wo_lora_b);
                    } else {
                        kernels::rms_norm_residual_add(d_proj_out.as<float>(), post_attn_w,
                                                       d_hidden.as<float>(), nullptr,
                                                       M, cfg.n_embd, cfg.post_norm_eps, stream);
                    }
                    continue;
                }

                // 7a. Full layer: Post-Attention Norm (eps = 1e-8f!) + Residual Add + Pre-FFN Norm (eps = cfg.rms_eps!)
                const float* ffn_norm_w = static_cast<const float*>(
                    direct_vram ? lw.ffn_norm->gpu_ptr : mem->get_gpu_ptr(lw.ffn_norm, stream));

                const SonicWeightFormat fmt_fg = fmt_of(lw.ffn_gate);
                const SonicWeightFormat fmt_fu = fmt_of(lw.ffn_up);
                const bool fg_q8 = is_sonic_q8_input_fmt(fmt_fg);
                const bool fu_q8 = is_sonic_q8_input_fmt(fmt_fu);
                const bool ffn_both_q8 = fg_q8 && fu_q8 && (has_wht64(lw.ffn_gate) == has_wht64(lw.ffn_up));
                const bool ffn_any_q8 = fg_q8 || fu_q8;
                const bool ffn_q8_wht = fg_q8 ? has_wht64(lw.ffn_gate) : has_wht64(lw.ffn_up);
                const bool ffn_need_unrot_f32 = !ffn_both_q8 || lw.has_any_ffn_in_lora() ||
                                                (d_calib_ffn_in_h2 != nullptr);

                if (ffn_any_q8) {
                    kernels::muse_post_norm_res_next_norm_q8_1(
                        d_proj_out.as<float>(), post_attn_w, d_hidden.as<float>(),
                        ffn_norm_w,
                        ffn_need_unrot_f32 ? d_norm.as<float>() : nullptr,
                        q8_a,
                        M, cfg.n_embd, cfg.post_norm_eps, cfg.rms_eps, ffn_q8_wht, stream,
                        wo_lora_sc, wo_lora_b);
                } else {
                    if (fuse_wo_rank1_lora) {
                        kernels::muse_post_norm_res_next_norm_q8_1(
                            d_proj_out.as<float>(), post_attn_w, d_hidden.as<float>(),
                            /*next_norm_w=*/nullptr, nullptr, nullptr,
                            M, cfg.n_embd, cfg.post_norm_eps, cfg.rms_eps, false, stream,
                            wo_lora_sc, wo_lora_b);
                    } else {
                        kernels::rms_norm_residual_add(d_proj_out.as<float>(), post_attn_w,
                                                       d_hidden.as<float>(), nullptr,
                                                       M, cfg.n_embd, cfg.post_norm_eps, stream);
                    }
                    kernels::rms_norm(d_hidden.as<float>(), ffn_norm_w, d_norm.as<float>(),
                                      M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);
                }
            } else {
                // 7b. SWIFT FFN-only op: Pre-FFN RMSNorm directly on d_hidden (unless already primed!)
                const float* ffn_norm_w = static_cast<const float*>(
                    direct_vram ? lw.ffn_norm->gpu_ptr : mem->get_gpu_ptr(lw.ffn_norm, stream));
                const SonicWeightFormat fmt_fg = fmt_of(lw.ffn_gate);
                const SonicWeightFormat fmt_fu = fmt_of(lw.ffn_up);
                const bool fg_q8 = is_sonic_q8_input_fmt(fmt_fg);
                const bool fu_q8 = is_sonic_q8_input_fmt(fmt_fu);
                const bool ffn_both_q8 = fg_q8 && fu_q8 && (has_wht64(lw.ffn_gate) == has_wht64(lw.ffn_up));
                const bool ffn_any_q8 = fg_q8 || fu_q8;
                const bool ffn_q8_wht = fg_q8 ? has_wht64(lw.ffn_gate) : has_wht64(lw.ffn_up);
                const bool ffn_need_unrot_f32 = !ffn_both_q8 || lw.has_any_ffn_in_lora() ||
                                                (d_calib_ffn_in_h2 != nullptr);

                if (!entry_q8_primed) {
                    if (ffn_need_unrot_f32) {
                        kernels::rms_norm(d_hidden.as<float>(), ffn_norm_w, d_norm.as<float>(),
                                          M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);
                    }
                    if (ffn_any_q8) {
                        kernels::rms_norm_wht64_to_q8_1(d_hidden.as<float>(), ffn_norm_w,
                                                        nullptr, q8_a, M, cfg.n_embd,
                                                        cfg.rms_eps, ffn_q8_wht, stream);
                    }
                } else if (ffn_need_unrot_f32 && !entry_f32_primed) {
                    kernels::rms_norm(d_hidden.as<float>(), ffn_norm_w, d_norm.as<float>(),
                                      M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);
                }
                entry_q8_primed = false;
                entry_f32_primed = false;
            }

            // 8. SwiGLU Dense FFN (+ Minitron per-layer l_ff, Dynamic Sparsity on Neuron-Major ffn_down, WHT-64/VQ8/VQ4 fusion, and LoRA!)
            if (d_calib_ffn_in_h2 != nullptr) {
                float* d_dst = d_calib_ffn_in_h2 +
                               static_cast<size_t>(il) * static_cast<size_t>(cfg.n_embd);
                const bool skip_bos = (cur_start_pos == 0 && M > 1);
                const float* act_src = skip_bos
                                           ? (d_norm.as<float>() + static_cast<size_t>(cfg.n_embd))
                                           : d_norm.as<float>();
                const int act_m = skip_bos ? (M - 1) : M;
                kernels::muse_griffin_accum_scores_gpu(
                    act_src, d_dst, act_m, cfg.n_embd, /*reset=*/false, stream);
            }

            const int l_ff = (lw.n_ff > 0) ? lw.n_ff : cfg.n_ff;
            const SonicWeightFormat fmt_fg = fmt_of(lw.ffn_gate);
            const SonicWeightFormat fmt_fu = fmt_of(lw.ffn_up);
            const SonicWeightFormat fmt_fd = fmt_of(lw.ffn_down);
            const bool fg_q8 = is_sonic_q8_input_fmt(fmt_fg);
            const bool fu_q8 = is_sonic_q8_input_fmt(fmt_fu);
            const bool ffn_in_uses_q8 = fg_q8 && fu_q8 && (has_wht64(lw.ffn_gate) == has_wht64(lw.ffn_up));
            const bool ffn_any_q8 = fg_q8 || fu_q8;
            const bool ffn_in_wht = fg_q8 ? has_wht64(lw.ffn_gate) : has_wht64(lw.ffn_up);

            auto accum_calib_ffn = [&](const float* d_swiglu_f32) {
                if (!d_calib_ffn_scores || !d_swiglu_f32) return;
                float* d_calib_il = d_calib_ffn_scores +
                                    static_cast<size_t>(il) * static_cast<size_t>(cfg.n_ff);
                // Skip token 0 (<bos> attention sink has 50-100x outlier FFN norm!) when cur_start_pos == 0 && M > 1
                const bool skip_bos = (cur_start_pos == 0 && M > 1);
                const float* act_src = skip_bos ? (d_swiglu_f32 + static_cast<size_t>(l_ff)) : d_swiglu_f32;
                const int act_m = skip_bos ? (M - 1) : M;
                kernels::muse_griffin_accum_scores_gpu(
                    act_src, d_calib_il, act_m, l_ff, /*reset=*/false, stream);
            };

            bool fused_ffn_rank1_lora_pending = false;
            const bool down_is_nm = is_neuron_major(lw.ffn_down);
            if (down_is_nm && is_vq8_rowmajor_fmt(fmt_fd)) {
                // Wave-8 GRIFFIN Prompt-Flocking + Neuron-Major SONIC_VQ8 ffn_down (dense on prefill/batched, static-graph indexed on decode/verify!)
                const bool fg_vq8_vram = is_vq8_rowmajor_fmt(fmt_fg) &&
                                         (direct_vram || lw.ffn_gate->tier == TensorTier::VRAM);
                const bool fu_vq8_vram = is_vq8_rowmajor_fmt(fmt_fu) &&
                                         (direct_vram || lw.ffn_up->tier == TensorTier::VRAM);
                const bool fd_vram = direct_vram || (lw.ffn_down->tier == TensorTier::VRAM);

                const bool layer_can_griffin =
                    griffin_enabled &&
                    (il < static_cast<int>(griffin_k.size())) &&
                    (griffin_k[static_cast<size_t>(il)] < l_ff) &&
                    fu_vq8_vram && fd_vram &&
                    !lw.lora_ffn_up.active() &&
                    (!lw.lora_ffn_down.active() || lw.lora_ffn_down.rank == 1);

                const bool use_gr = layer_can_griffin &&
                                    (kv_mode == KvExecMode::SINGLE_GPU || kv_mode == KvExecMode::VERIFY_GPU);
                const bool use_cats = use_gr && cats_dynamic_mode;
                int32_t* idx_mut_ptr = use_gr
                                           ? (d_griffin_idx.as<int32_t>() + griffin_idx_off[static_cast<size_t>(il)])
                                           : nullptr;
                const int32_t* idx_ptr = idx_mut_ptr;
                const int k_act = use_gr ? griffin_k[static_cast<size_t>(il)] : l_ff;
                const int q8_embd_stride = cfg.n_embd >> 5;

                float* d_act_buf = nullptr;
                if (use_cats) {
                    // Live Dynamic CATS (100% CUDA Graph safe!): compute full W_gate -> live top-K |silu(gate)|
                    // -> sparse indexed W_up -> SwiGLU -> sparse Neuron-Major W_down (+ exact Rank-1 LoRA!)
                    const kernels::BlockQ8_1* fg_q8_ptr = fg_q8 ? q8_a : nullptr;
                    dispatch_linear(lw.ffn_gate, mem, direct_vram, fg_q8_ptr, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_gate.as<float>(),
                                    M, l_ff, cfg.n_embd, lw.lora_ffn_gate, ws, stream);

                    float* d_scores_il = d_griffin_scores.as<float>() +
                                         static_cast<size_t>(il) * static_cast<size_t>(cfg.n_ff);
                    kernels::muse_cats_silu_scores_gpu(d_ffn_gate.as<float>(), d_scores_il, M, l_ff, stream);
                    kernels::muse_griffin_select_top_k_gpu(
                        d_scores_il, l_ff, k_act, idx_mut_ptr, d_griffin_scratch.data(), stream);

                    const bool up_wht = has_wht64(lw.ffn_up);
                    const kernels::BlockQ8_1* up_q8_ptr = q8_a;
                    if (!ffn_any_q8 || ffn_in_wht != up_wht) {
                        if (up_wht) {
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), d_norm.data(),
                                                             static_cast<size_t>(M) * static_cast<size_t>(cfg.n_embd) * sizeof(float),
                                                             cudaMemcpyDeviceToDevice, stream));
                            kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), M, cfg.n_embd, stream);
                            kernels::quantize_f32_to_q8_1(d_ffn_up.as<float>(), q8_b, M, cfg.n_embd, stream);
                        } else {
                            kernels::quantize_f32_to_q8_1(d_norm.as<float>(), q8_b, M, cfg.n_embd, stream);
                        }
                        up_q8_ptr = q8_b;
                    }

                    for (int m0 = 0; m0 < M; m0 += 64) {
                        const int bm = std::min(64, M - m0);
                        kernels::matmul_sonic_vq8_indexed_q8_1(
                            lw.ffn_up->gpu_ptr, fmt_fu,
                            up_q8_ptr + static_cast<size_t>(m0) * q8_embd_stride,
                            idx_ptr, k_act,
                            d_ffn_up.as<float>() + static_cast<size_t>(m0) * static_cast<size_t>(k_act),
                            bm, l_ff, cfg.n_embd, stream);
                    }
                    kernels::muse_swiglu_indexed_gate_full_f32(
                        d_ffn_gate.as<float>(), d_ffn_up.as<float>(), idx_ptr,
                        d_ffn_up.as<float>(), M, l_ff, k_act, stream);
                    d_act_buf = d_ffn_up.as<float>();
                } else if (fg_vq8_vram && fu_vq8_vram && ffn_in_uses_q8 && !lw.has_any_ffn_in_lora()) {
                    // Case 1 (46 layers): Fused indexed SONIC_VQ8 Gate + Up + SwiGLU -> compact d_ffn_gate [M, k_act]
                    for (int m0 = 0; m0 < M; m0 += 64) {
                        const int bm = std::min(64, M - m0);
                        kernels::matmul_sonic_vq8_gate_up_swiglu_indexed(
                            lw.ffn_gate->gpu_ptr, fmt_fg,
                            lw.ffn_up->gpu_ptr, fmt_fu,
                            q8_a + static_cast<size_t>(m0) * q8_embd_stride,
                            idx_ptr, k_act,
                            d_ffn_gate.as<float>() + static_cast<size_t>(m0) * static_cast<size_t>(k_act),
                            bm, l_ff, cfg.n_embd, stream);
                    }
                    d_act_buf = d_ffn_gate.as<float>();
                } else if (fu_vq8_vram && !lw.lora_ffn_up.active()) {
                    // Case 2 (5 RAW_IQ1 ffn_gate layers): full gate [M, l_ff] + indexed VQ8 ffn_up [M, k_act] + gather SwiGLU
                    const kernels::BlockQ8_1* fg_q8_ptr = fg_q8 ? q8_a : nullptr;
                    dispatch_linear(lw.ffn_gate, mem, direct_vram, fg_q8_ptr, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_gate.as<float>(),
                                    M, l_ff, cfg.n_embd, lw.lora_ffn_gate, ws, stream);

                    const bool up_wht = has_wht64(lw.ffn_up);
                    const kernels::BlockQ8_1* up_q8_ptr = q8_a;
                    if (!ffn_any_q8 || ffn_in_wht != up_wht) {
                        if (up_wht) {
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), d_norm.data(),
                                                             static_cast<size_t>(M) * static_cast<size_t>(cfg.n_embd) * sizeof(float),
                                                             cudaMemcpyDeviceToDevice, stream));
                            kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), M, cfg.n_embd, stream);
                            kernels::quantize_f32_to_q8_1(d_ffn_up.as<float>(), q8_b, M, cfg.n_embd, stream);
                        } else {
                            kernels::quantize_f32_to_q8_1(d_norm.as<float>(), q8_b, M, cfg.n_embd, stream);
                        }
                        up_q8_ptr = q8_b;
                    }

                    for (int m0 = 0; m0 < M; m0 += 64) {
                        const int bm = std::min(64, M - m0);
                        kernels::matmul_sonic_vq8_indexed_q8_1(
                            lw.ffn_up->gpu_ptr, fmt_fu,
                            up_q8_ptr + static_cast<size_t>(m0) * q8_embd_stride,
                            idx_ptr, k_act,
                            d_ffn_up.as<float>() + static_cast<size_t>(m0) * static_cast<size_t>(k_act),
                            bm, l_ff, cfg.n_embd, stream);
                    }
                    kernels::muse_swiglu_indexed_gate_full_f32(
                        d_ffn_gate.as<float>(), d_ffn_up.as<float>(), idx_ptr,
                        d_ffn_up.as<float>(), M, l_ff, k_act, stream);
                    d_act_buf = d_ffn_up.as<float>();
                } else {
                    const kernels::BlockQ8_1* ffn_q8_ptr = ffn_any_q8 ? q8_a : nullptr;
                    dispatch_linear(lw.ffn_gate, mem, direct_vram, ffn_q8_ptr, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_gate.as<float>(),
                                    M, l_ff, cfg.n_embd, lw.lora_ffn_gate, ws, stream);
                    dispatch_linear(lw.ffn_up, mem, direct_vram, ffn_q8_ptr, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_up.as<float>(),
                                    M, l_ff, cfg.n_embd, lw.lora_ffn_up, ws, stream);
                    kernels::swiglu_f32(d_ffn_gate.as<float>(), d_ffn_up.as<float>(),
                                        d_ffn_gate.as<float>(), static_cast<int64_t>(M) * l_ff, stream);
                    d_act_buf = d_ffn_gate.as<float>();
                }

                if (accum_griffin && layer_can_griffin && kv_mode == KvExecMode::PREFILL_HOST) {
                    float* d_scores_il = d_griffin_scores.as<float>() +
                                         static_cast<size_t>(il) * static_cast<size_t>(cfg.n_ff);
                    // Skip token 0 (<bos> attention sink has 50-100x outlier FFN norm!) when cur_start_pos == 0 && M > 1
                    const bool skip_bos = (cur_start_pos == 0 && M > 1);
                    const float* act_src = skip_bos ? (d_act_buf + static_cast<size_t>(l_ff)) : d_act_buf;
                    const int act_m = skip_bos ? (M - 1) : M;
                    kernels::muse_griffin_accum_scores_gpu(
                        act_src, d_scores_il, act_m, l_ff,
                        /*reset=*/(cur_start_pos == 0), stream);
                    griffin_scores_dirty = true;
                }
                if (!use_gr) {
                    accum_calib_ffn(d_act_buf);
                }

                // Fetch w_dn_ptr AFTER ffn_gate/ffn_up complete so TieredMemoryManager's 2 staging slots never alias!
                const void* w_dn_ptr = direct_vram ? lw.ffn_down->gpu_ptr : mem->get_gpu_ptr(lw.ffn_down, stream);
                const bool down_out_wht = has_wht64(lw.ffn_down);
                for (int m0 = 0; m0 < M; m0 += 64) {
                    const int bm = std::min(64, M - m0);
                    kernels::matmul_sonic_vq8_nm_down_indexed(
                        w_dn_ptr, fmt_fd,
                        d_act_buf + static_cast<size_t>(m0) * static_cast<size_t>(k_act),
                        idx_ptr, k_act,
                        d_proj_out.as<float>() + static_cast<size_t>(m0) * static_cast<size_t>(cfg.n_embd),
                        bm, l_ff, cfg.n_embd, down_out_wht, stream);
                }

                if (lw.lora_ffn_down.active()) {
                    if (lw.lora_ffn_down.rank == 1) {
                        kernels::apply_lora_rank1_indexed_f32(
                            idx_ptr, d_act_buf, k_act,
                            lw.lora_ffn_down.d_a.as<float>(),
                            lw.lora_ffn_down.d_b.as<float>(),
                            d_proj_out.as<float>(),
                            lw.lora_ffn_down.scale,
                            M, cfg.n_embd, stream);
                    } else {
                        kernels::apply_lora_f32(
                            d_act_buf,
                            lw.lora_ffn_down.d_a.as<float>(),
                            lw.lora_ffn_down.d_b.as<float>(),
                            d_proj_out.as<float>(),
                            d_lora_tmp.as<float>(),
                            lw.lora_ffn_down.scale,
                            M, cfg.n_embd, l_ff, lw.lora_ffn_down.rank, stream);
                    }
                }
            } else if (down_is_nm) {
                const bool can_sparse_nm = (M == 1 && active_sparsity_thresh > 0.0f &&
                                            d_calib_ffn_scores == nullptr &&
                                            is_q2_or_tq1_rowmajor(fmt_fu) && ffn_in_uses_q8 &&
                                            !lw.lora_ffn_up.active() &&
                                            (!lw.lora_ffn_down.active() || lw.lora_ffn_down.rank == 1));
                if (can_sparse_nm) {
                    dispatch_linear(lw.ffn_gate, mem, direct_vram, q8_a, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_gate.as<float>(),
                                    1, l_ff, cfg.n_embd, lw.lora_ffn_gate, ws, stream);
                    kernels::muse_sparse_ffn_select_active(
                        d_ffn_gate.as<float>(),
                        d_sparse_idx.as<int32_t>(),
                        d_sparse_silu.as<float>(),
                        d_sparse_cnt.as<int32_t>(),
                        l_ff, active_sparsity_thresh, stream);
                    // Fetch w_up_ptr & w_dn_ptr AFTER ffn_gate completes (max 2 live staged tensors <= STAGING_SLOTS=2)
                    const void* w_up_ptr = direct_vram ? lw.ffn_up->gpu_ptr   : mem->get_gpu_ptr(lw.ffn_up, stream);
                    const void* w_dn_ptr = direct_vram ? lw.ffn_down->gpu_ptr : mem->get_gpu_ptr(lw.ffn_down, stream);
                    kernels::muse_sparse_ffn_up_and_down_m1(
                        w_up_ptr, fmt_fu,
                        w_dn_ptr, fmt_fd,
                        q8_a,
                        d_sparse_idx.as<int32_t>(),
                        d_sparse_silu.as<float>(),
                        d_sparse_cnt.as<int32_t>(),
                        d_sparse_vals.as<float>(),
                        d_proj_out.as<float>(),
                        l_ff, cfg.n_embd, stream);
                    if (lw.lora_ffn_down.active()) {
                        kernels::apply_lora_rank1_sparse_f32(
                            d_sparse_idx.as<int32_t>(),
                            d_sparse_vals.as<float>(),
                            d_sparse_cnt.as<int32_t>(),
                            lw.lora_ffn_down.d_a.as<float>(),
                            lw.lora_ffn_down.d_b.as<float>(),
                            d_proj_out.as<float>(),
                            lw.lora_ffn_down.scale,
                            cfg.n_embd, stream);
                    }
                } else {
                    const kernels::BlockQ8_1* ffn_q8_ptr = ffn_any_q8 ? q8_a : nullptr;
                    dispatch_linear(lw.ffn_gate, mem, direct_vram, ffn_q8_ptr, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_gate.as<float>(),
                                    M, l_ff, cfg.n_embd, lw.lora_ffn_gate, ws, stream);
                    dispatch_linear(lw.ffn_up, mem, direct_vram, ffn_q8_ptr, ffn_in_wht,
                                    d_norm.as<float>(), d_ffn_up.as<float>(),
                                    M, l_ff, cfg.n_embd, lw.lora_ffn_up, ws, stream);
                    kernels::swiglu_f32(d_ffn_gate.as<float>(), d_ffn_up.as<float>(),
                                        d_ffn_gate.as<float>(), static_cast<int64_t>(M) * l_ff, stream);
                    accum_calib_ffn(d_ffn_gate.as<float>());
                    // Fetch w_dn_ptr AFTER ffn_gate/ffn_up complete so TieredMemoryManager's 2 staging slots never alias!
                    const void* w_dn_ptr = direct_vram ? lw.ffn_down->gpu_ptr : mem->get_gpu_ptr(lw.ffn_down, stream);
                    run_neuron_major_down_gemm(w_dn_ptr, fmt_fd, d_ffn_gate.as<float>(),
                                               d_proj_out.as<float>(), M, l_ff, cfg.n_embd, stream);
                    if (lw.lora_ffn_down.active()) {
                        kernels::apply_lora_f32(d_ffn_gate.as<float>(),
                                                lw.lora_ffn_down.d_a.as<float>(),
                                                lw.lora_ffn_down.d_b.as<float>(),
                                                d_proj_out.as<float>(),
                                                d_lora_tmp.as<float>(),
                                                lw.lora_ffn_down.scale,
                                                M, cfg.n_embd, l_ff, lw.lora_ffn_down.rank, stream);
                    }
                }
            } else if (can_fuse_gate_up_swiglu(fmt_fg, fmt_fu) &&
                       ffn_in_uses_q8 && !lw.has_any_ffn_in_lora() && is_sonic_q8_input_fmt(fmt_fd)) {
                const void* w_gate_ptr = direct_vram ? lw.ffn_gate->gpu_ptr : mem->get_gpu_ptr(lw.ffn_gate, stream);
                const void* w_up_ptr   = direct_vram ? lw.ffn_up->gpu_ptr   : mem->get_gpu_ptr(lw.ffn_up, stream);
                const bool down_wht = has_wht64(lw.ffn_down);
                const bool fuse_ffn_rank1_lora =
                    lw.lora_ffn_down.active() &&
                    (lw.lora_ffn_down.rank == 1) &&
                    ((static_cast<size_t>(M) + 32u) * sizeof(float) <= d_lora_scalar.size());
                const bool want_lora_f32   = lw.lora_ffn_down.active() && !fuse_ffn_rank1_lora;
                const bool want_swiglu_f32 = want_lora_f32 || (d_calib_ffn_scores != nullptr);
                const int q8_embd_stride = cfg.n_embd >> 5;
                const int q8_ff_stride   = l_ff >> 5;

                // Zero-cost Rank-1 LoRA fuses scalar dot in-register (Y_f32 == nullptr -> saves 118 MB/step DRAM!)
                for (int m0 = 0; m0 < M; m0 += 32) {
                    const int bm = std::min(32, M - m0);
                    float* y_f32_chunk = want_swiglu_f32
                                             ? (d_ffn_gate.as<float>() + static_cast<size_t>(m0) * l_ff)
                                             : nullptr;
                    kernels::matmul_sonic_q2_gate_up_swiglu(
                        w_gate_ptr, fmt_fg, w_up_ptr, fmt_fu,
                        q8_a + static_cast<size_t>(m0) * q8_embd_stride,
                        y_f32_chunk,
                        q8_b + static_cast<size_t>(m0) * q8_ff_stride,
                        bm, l_ff, cfg.n_embd, down_wht, stream,
                        fuse_ffn_rank1_lora ? lw.lora_ffn_down.d_a.as<float>() : nullptr,
                        fuse_ffn_rank1_lora ? lw.lora_ffn_down.scale : 0.0f,
                        fuse_ffn_rank1_lora ? (d_lora_scalar.as<float>() + m0) : nullptr);
                }
                if (d_calib_ffn_scores != nullptr) {
                    accum_calib_ffn(d_ffn_gate.as<float>());
                }
                // Fetch w_dn_ptr AFTER matmul_sonic_q2_gate_up_swiglu completes (TieredMemoryManager has STAGING_SLOTS=2!)
                const void* w_dn_ptr = direct_vram ? lw.ffn_down->gpu_ptr : mem->get_gpu_ptr(lw.ffn_down, stream);
                run_sonic_q8_kernel(fmt_fd, w_dn_ptr, q8_b, d_proj_out.as<float>(),
                                    M, cfg.n_embd, l_ff, stream);
                if (fuse_ffn_rank1_lora) {
                    fused_ffn_rank1_lora_pending = true;
                } else if (want_lora_f32) {
                    kernels::apply_lora_f32(d_ffn_gate.as<float>(),
                                            lw.lora_ffn_down.d_a.as<float>(),
                                            lw.lora_ffn_down.d_b.as<float>(),
                                            d_proj_out.as<float>(),
                                            d_lora_tmp.as<float>(),
                                            lw.lora_ffn_down.scale,
                                            M, cfg.n_embd, l_ff, lw.lora_ffn_down.rank, stream);
                }
            } else {
                const kernels::BlockQ8_1* ffn_q8_ptr = ffn_any_q8 ? q8_a : nullptr;
                dispatch_linear(lw.ffn_gate, mem, direct_vram, ffn_q8_ptr, ffn_in_wht,
                                d_norm.as<float>(), d_ffn_gate.as<float>(),
                                M, l_ff, cfg.n_embd, lw.lora_ffn_gate, ws, stream);
                dispatch_linear(lw.ffn_up, mem, direct_vram, ffn_q8_ptr, ffn_in_wht,
                                d_norm.as<float>(), d_ffn_up.as<float>(),
                                M, l_ff, cfg.n_embd, lw.lora_ffn_up, ws, stream);
                if (is_sonic_q8_input_fmt(fmt_fd)) {
                    const bool down_wht = has_wht64(lw.ffn_down);
                    const bool has_dn_lora = lw.lora_ffn_down.active();
                    const bool want_f32 = has_dn_lora || (d_calib_ffn_scores != nullptr);
                    kernels::muse_swiglu_wht64_to_q8_1(
                        d_ffn_gate.as<float>(), d_ffn_up.as<float>(),
                        want_f32 ? d_ffn_gate.as<float>() : nullptr,
                        q8_b, M, l_ff, down_wht, stream);
                    if (d_calib_ffn_scores != nullptr) {
                        accum_calib_ffn(d_ffn_gate.as<float>());
                    }
                    const void* w_dn_ptr = direct_vram ? lw.ffn_down->gpu_ptr : mem->get_gpu_ptr(lw.ffn_down, stream);
                    run_sonic_q8_kernel(fmt_fd, w_dn_ptr, q8_b, d_proj_out.as<float>(),
                                        M, cfg.n_embd, l_ff, stream);
                    if (has_dn_lora) {
                        kernels::apply_lora_f32(d_ffn_gate.as<float>(),
                                                lw.lora_ffn_down.d_a.as<float>(),
                                                lw.lora_ffn_down.d_b.as<float>(),
                                                d_proj_out.as<float>(),
                                                d_lora_tmp.as<float>(),
                                                lw.lora_ffn_down.scale,
                                                M, cfg.n_embd, l_ff, lw.lora_ffn_down.rank, stream);
                    }
                } else {
                    kernels::swiglu_f32(d_ffn_gate.as<float>(), d_ffn_up.as<float>(),
                                        d_ffn_gate.as<float>(), static_cast<int64_t>(M) * l_ff, stream);
                    accum_calib_ffn(d_ffn_gate.as<float>());
                    dispatch_linear(lw.ffn_down, mem, direct_vram, nullptr, false,
                                    d_ffn_gate.as<float>(), d_proj_out.as<float>(),
                                    M, cfg.n_embd, l_ff, lw.lora_ffn_down, ws, stream);
                }
            }

            // 9. Post-FFN Norm (eps = 1e-8f!) + Residual Add (+ fused Rank-1 lora_ffn_down + fused next op entry norm!)
            const float* post_ffw_w = static_cast<const float*>(
                direct_vram ? lw.post_ffw_norm->gpu_ptr : mem->get_gpu_ptr(lw.post_ffw_norm, stream));
            const float* ffn_lora_sc = fused_ffn_rank1_lora_pending ? d_lora_scalar.as<float>() : nullptr;
            const float* ffn_lora_b  = fused_ffn_rank1_lora_pending ? lw.lora_ffn_down.d_b.as<float>() : nullptr;

            const float* next_norm_w = nullptr;
            bool next_wht = false;
            bool next_need_f32 = false;
            if (next_op != nullptr && op_entry_can_fuse_q8(*next_op, direct_vram, mem, stream, next_norm_w, next_wht, next_need_f32)) {
                if (d_calib_attn_in_h2 != nullptr && next_op->run_attn) {
                    next_need_f32 = true;
                }
                if (d_calib_ffn_in_h2 != nullptr && !next_op->run_attn && next_op->run_ffn) {
                    next_need_f32 = true;
                }
                kernels::muse_post_norm_res_next_norm_q8_1(
                    d_proj_out.as<float>(), post_ffw_w, d_hidden.as<float>(),
                    next_norm_w, next_need_f32 ? d_norm.as<float>() : nullptr, q8_a,
                    M, cfg.n_embd, cfg.post_norm_eps, cfg.rms_eps, next_wht, stream,
                    ffn_lora_sc, ffn_lora_b);
                entry_q8_primed = true;
                entry_q8_wht = next_wht;
                entry_f32_primed = next_need_f32;
            } else if (fused_ffn_rank1_lora_pending) {
                kernels::muse_post_norm_res_next_norm_q8_1(
                    d_proj_out.as<float>(), post_ffw_w, d_hidden.as<float>(),
                    /*next_norm_w=*/nullptr, nullptr, nullptr,
                    M, cfg.n_embd, cfg.post_norm_eps, cfg.rms_eps, false, stream,
                    ffn_lora_sc, ffn_lora_b);
            } else {
                kernels::rms_norm_residual_add(d_proj_out.as<float>(), post_ffw_w,
                                               d_hidden.as<float>(), nullptr,
                                               M, cfg.n_embd, cfg.post_norm_eps, stream);
            }

            // Capture EAGLE-3 intermediate hidden states (h_low = L2, h_mid = L25) on full-model forward
            if (capture_multi_h) {
                if (il == eagle_low_il && dst_h_low != nullptr) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_h_low,
                                                     d_hidden.as<float>() + capture_src_off,
                                                     capture_nbytes,
                                                     cudaMemcpyDeviceToDevice,
                                                     stream));
                }
                if (il == eagle_mid_il && dst_h_mid != nullptr) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_h_mid,
                                                     d_hidden.as<float>() + capture_src_off,
                                                     capture_nbytes,
                                                     cudaMemcpyDeviceToDevice,
                                                     stream));
                }
            }
        }
    }

    void apply_logit_scale_and_softcap(const ModelConfig& cfg, float* d_out_logits, int out_rows, cudaStream_t stream) {
        const int64_t total = static_cast<int64_t>(out_rows) * static_cast<int64_t>(cfg.n_vocab);
        if (cfg.final_logit_softcapping > 0.0f) {
            kernels::muse_scale_softcap_f32(d_out_logits, cfg.logit_scale,
                                            cfg.final_logit_softcapping, total, stream);
        } else if (cfg.logit_scale != 1.0f) {
            kernels::scale_f32(d_out_logits, d_out_logits, cfg.logit_scale, nullptr, total, stream);
        }
    }

    // Runs VRAM-resident Hot-Vocab LM head -> d_hot_logits_dst [out_rows, n_hot_lm] with fused logit_scale + softcap!
    void run_hot_lm_logits(const ModelConfig& cfg,
                           const float* final_in,
                           const float* d_x_unrotated,
                           const float* output_norm_w,
                           float* d_hot_logits_dst,
                           int out_rows,
                           cudaStream_t stream) {
        const bool hot_wht = has_wht64(w_hot_lm_weight);
        auto* q8_a = d_q8_a.as<kernels::BlockQ8_1>();
        if (hot_wht) {
            if (final_in != nullptr && output_norm_w != nullptr) {
                kernels::rms_norm_wht64_to_q8_1(final_in, output_norm_w, nullptr, q8_a,
                                                out_rows, cfg.n_embd, cfg.rms_eps, true, stream);
            } else {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), d_x_unrotated,
                                                 static_cast<size_t>(out_rows) *
                                                     static_cast<size_t>(cfg.n_embd) * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
                kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), out_rows, cfg.n_embd, stream);
                kernels::quantize_f32_to_q8_1(d_ffn_up.as<float>(), q8_a, out_rows, cfg.n_embd, stream);
            }
        } else {
            kernels::quantize_f32_to_q8_1(d_x_unrotated, q8_a, out_rows, cfg.n_embd, stream);
        }

        kernels::matmul_sonic_vq8_hot_logits(
            w_hot_lm_weight->gpu_ptr,
            fmt_of(w_hot_lm_weight),
            q8_a,
            d_hot_logits_dst,
            out_rows,
            n_hot_lm,
            cfg.n_embd,
            cfg.logit_scale,
            cfg.final_logit_softcapping,
            stream);
    }

    // Runs VRAM-resident full output.weight -> d_logits_dst + logit_scale + softcap
    void run_vram_full_lm_head(const ModelConfig& cfg,
                               const float* final_in,
                               const float* d_x_unrotated,
                               const float* output_norm_w,
                               float* d_logits_dst,
                               int out_rows,
                               cudaStream_t stream) {
        const kernels::MatmulWorkspace ws = make_ws();
        const SonicWeightFormat fmt_out = fmt_of(w_output);
        const bool out_wht = has_wht64(w_output);
        auto* q8_a = d_q8_a.as<kernels::BlockQ8_1>();

        if (is_sonic_q8_input_fmt(fmt_out)) {
            kernels::rms_norm_wht64_to_q8_1(final_in, output_norm_w, nullptr, q8_a,
                                            out_rows, cfg.n_embd, cfg.rms_eps, out_wht, stream);
            dispatch_linear(w_output, nullptr, true, q8_a, out_wht,
                            d_x_unrotated, d_logits_dst,
                            out_rows, cfg.n_vocab, cfg.n_embd, lora_output, ws, stream);
        } else {
            dispatch_linear(w_output, nullptr, true, nullptr, false,
                            d_x_unrotated, d_logits_dst,
                            out_rows, cfg.n_vocab, cfg.n_embd, lora_output, ws, stream);
        }
        apply_logit_scale_and_softcap(cfg, d_logits_dst, out_rows, stream);
    }

    // Zero-extra-VRAM chunked streamer for offloaded output.weight (PINNED_RAM or NVME, .sonic planar or raw GGUF!)
    void run_offloaded_full_lm_head(const ModelConfig& cfg,
                                    const float* d_x_unrotated, // [out_rows, n_embd] (e.g. d_h_nextn)
                                    float* d_out_logits,        // [out_rows, n_vocab]
                                    int out_rows,
                                    cudaStream_t stream) {
        ensure_f16_scratch();
        const int N = cfg.n_vocab;
        const int K = cfg.n_embd;
        const SonicWeightFormat fmt_out = fmt_of(w_output);
        const bool out_wht = has_wht64(w_output);
        auto* q8_a = d_q8_a.as<kernels::BlockQ8_1>();

        const bool has_pinned = (w_output->tier == TensorTier::PINNED_RAM && w_output->ram_ptr != nullptr);
        const uint8_t* host_base = has_pinned
                                       ? static_cast<const uint8_t*>(w_output->ram_ptr)
                                       : w_output->mmap_ptr;

        auto stage_h2d = [&](void* dst_gpu, const uint8_t* src_host, size_t nbytes) {
            if (has_pinned) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, src_host, nbytes, cudaMemcpyHostToDevice, stream));
            } else {
                if (h_nvme_out_stage.size() < nbytes) {
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    h_nvme_out_stage.allocate(std::max<size_t>(16ULL * 1024 * 1024, nbytes));
                }
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::memcpy(h_nvme_out_stage.data(), src_host, nbytes);
                SONIC_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, h_nvme_out_stage.data(), nbytes,
                                                 cudaMemcpyHostToDevice, stream));
            }
        };

        auto scatter_chunk = [&](const float* d_chunk_y, int n0, int bn) {
            if (out_rows == 1) {
                // Already written directly to d_out_logits + n0!
                return;
            }
            SONIC_CUDA_CHECK(cudaMemcpy2DAsync(
                d_out_logits + n0, static_cast<size_t>(N) * sizeof(float),
                d_chunk_y, static_cast<size_t>(bn) * sizeof(float),
                static_cast<size_t>(bn) * sizeof(float), static_cast<size_t>(out_rows),
                cudaMemcpyDeviceToDevice, stream));
        };

        if (is_sonic_q8_input_fmt(fmt_out) && fmt_out != SonicWeightFormat::SUPERTILE_Q4K) {
            // Prepare WHT-64 rotated (or unrotated) BlockQ8_1 once for all chunks
            if (out_wht) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), d_x_unrotated,
                                                 static_cast<size_t>(out_rows) * static_cast<size_t>(K) * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
                kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), out_rows, K, stream);
                kernels::quantize_f32_to_q8_1(d_ffn_up.as<float>(), q8_a, out_rows, K, stream);
            } else {
                kernels::quantize_f32_to_q8_1(d_x_unrotated, q8_a, out_rows, K, stream);
            }

            constexpr int kChunkRows = 2048; // <= 7.5 MiB in 12 MiB d_f16_w_scratch, <= 256 KiB in 4 MiB d_f16_y_scratch
            uint8_t* d_chunk_w = static_cast<uint8_t*>(d_f16_w_scratch.data());

            size_t full_off1 = 0, full_off2 = 0, full_off3 = 0, full_off4 = 0, full_tot = 0;
            const int vq_grp = (fmt_out == SonicWeightFormat::SONIC_VQ8_128) ? 128 : 256;
            if (fmt_out == SonicWeightFormat::SONIC_Q2_LM128) {
                sonic_q2_lm128_layout(N, K, full_off1, full_tot);
            } else if (fmt_out == SonicWeightFormat::SONIC_Q2_LM64) {
                sonic_q2_lm64_layout(N, K, full_off1, full_tot);
            } else if (fmt_out == SonicWeightFormat::SONIC_Q4_G32) {
                sonic_q4_g32_layout(N, K, full_off1, full_tot);
            } else if (fmt_out == SonicWeightFormat::SONIC_Q3_G64) {
                sonic_q3_g64_layout(N, K, full_off1, full_off2, full_tot);
            } else if (fmt_out == SonicWeightFormat::SONIC_TQ1_256) {
                sonic_tq1_256_layout(N, K, full_off1, full_off2, full_tot);
            } else if (fmt_out == SonicWeightFormat::SONIC_VQ8_256 || fmt_out == SonicWeightFormat::SONIC_VQ8_128) {
                sonic_vq8_layout(N, K, vq_grp, full_off1, full_off2, full_off3, full_tot);
                stage_h2d(d_chunk_w, host_base, 2048u); // Plane 0 shared 2 KB VQ8 codebook
            } else if (fmt_out == SonicWeightFormat::SONIC_VQ4_300) {
                sonic_vq4_300_layout(N, K, full_off1, full_off2, full_off3, full_off4, full_tot);
                stage_h2d(d_chunk_w, host_base, 1024u); // Plane 0 shared 1 KB VQ4_300 codebook
            }

            for (int n0 = 0; n0 < N; n0 += kChunkRows) {
                const int bn = std::min(kChunkRows, N - n0);
                if (fmt_out == SonicWeightFormat::SONIC_Q2_LM128) {
                    size_t sub_off1 = 0, sub_tot = 0;
                    sonic_q2_lm128_layout(bn, K, sub_off1, sub_tot);
                    const size_t qs_r = static_cast<size_t>(K >> 6) * 16u;
                    const size_t sc_r = static_cast<size_t>(K >> 7) * 2u;
                    stage_h2d(d_chunk_w, host_base + static_cast<size_t>(n0) * qs_r, static_cast<size_t>(bn) * qs_r);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * sc_r,
                              static_cast<size_t>(bn) * sc_r);
                } else if (fmt_out == SonicWeightFormat::SONIC_Q2_LM64) {
                    size_t sub_off1 = 0, sub_tot = 0;
                    sonic_q2_lm64_layout(bn, K, sub_off1, sub_tot);
                    const size_t qs_r = static_cast<size_t>(K >> 6) * 16u;
                    const size_t sc_r = static_cast<size_t>(K >> 6) * 2u;
                    stage_h2d(d_chunk_w, host_base + static_cast<size_t>(n0) * qs_r, static_cast<size_t>(bn) * qs_r);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * sc_r,
                              static_cast<size_t>(bn) * sc_r);
                } else if (fmt_out == SonicWeightFormat::SONIC_Q4_G32) {
                    size_t sub_off1 = 0, sub_tot = 0;
                    sonic_q4_g32_layout(bn, K, sub_off1, sub_tot);
                    const size_t qs_r = static_cast<size_t>(K >> 5) * 16u;
                    const size_t sc_r = static_cast<size_t>(K >> 5) * 2u;
                    stage_h2d(d_chunk_w, host_base + static_cast<size_t>(n0) * qs_r, static_cast<size_t>(bn) * qs_r);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * sc_r,
                              static_cast<size_t>(bn) * sc_r);
                } else if (fmt_out == SonicWeightFormat::SONIC_Q3_G64) {
                    size_t sub_off1 = 0, sub_off2 = 0, sub_tot = 0;
                    sonic_q3_g64_layout(bn, K, sub_off1, sub_off2, sub_tot);
                    const size_t p0_r = static_cast<size_t>(K >> 6) * 16u;
                    const size_t p1_r = static_cast<size_t>(K >> 6) * 8u;
                    const size_t p2_r = static_cast<size_t>(K >> 6) * 4u;
                    stage_h2d(d_chunk_w, host_base + static_cast<size_t>(n0) * p0_r, static_cast<size_t>(bn) * p0_r);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * p1_r,
                              static_cast<size_t>(bn) * p1_r);
                    stage_h2d(d_chunk_w + sub_off2, host_base + full_off2 + static_cast<size_t>(n0) * p2_r,
                              static_cast<size_t>(bn) * p2_r);
                } else if (fmt_out == SonicWeightFormat::SONIC_VQ8_256 || fmt_out == SonicWeightFormat::SONIC_VQ8_128) {
                    size_t sub_off1 = 0, sub_off2 = 0, sub_off3 = 0, sub_tot = 0;
                    sonic_vq8_layout(bn, K, vq_grp, sub_off1, sub_off2, sub_off3, sub_tot);
                    const size_t codes_r  = static_cast<size_t>(K >> 3) * 2u;
                    const size_t qsc_r    = static_cast<size_t>(K / vq_grp);
                    const size_t row_sc_r = sizeof(float);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * codes_r,
                              static_cast<size_t>(bn) * codes_r);
                    stage_h2d(d_chunk_w + sub_off2, host_base + full_off2 + static_cast<size_t>(n0) * qsc_r,
                              static_cast<size_t>(bn) * qsc_r);
                    stage_h2d(d_chunk_w + sub_off3, host_base + full_off3 + static_cast<size_t>(n0) * row_sc_r,
                              static_cast<size_t>(bn) * row_sc_r);
                } else if (fmt_out == SonicWeightFormat::SONIC_VQ4_300) {
                    size_t sub_off1 = 0, sub_off2 = 0, sub_off3 = 0, sub_off4 = 0, sub_tot = 0;
                    sonic_vq4_300_layout(bn, K, sub_off1, sub_off2, sub_off3, sub_off4, sub_tot);
                    const size_t codes_r  = static_cast<size_t>(K >> 2);
                    const size_t signs_r  = static_cast<size_t>(K >> 3);
                    const size_t qsc_r    = static_cast<size_t>(K >> 8);
                    const size_t row_sc_r = sizeof(float);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * codes_r,
                              static_cast<size_t>(bn) * codes_r);
                    stage_h2d(d_chunk_w + sub_off2, host_base + full_off2 + static_cast<size_t>(n0) * signs_r,
                              static_cast<size_t>(bn) * signs_r);
                    stage_h2d(d_chunk_w + sub_off3, host_base + full_off3 + static_cast<size_t>(n0) * qsc_r,
                              static_cast<size_t>(bn) * qsc_r);
                    stage_h2d(d_chunk_w + sub_off4, host_base + full_off4 + static_cast<size_t>(n0) * row_sc_r,
                              static_cast<size_t>(bn) * row_sc_r);
                } else {
                    size_t sub_off1 = 0, sub_off2 = 0, sub_tot = 0;
                    sonic_tq1_256_layout(bn, K, sub_off1, sub_off2, sub_tot);
                    const size_t p0_r = static_cast<size_t>(K >> 8) * 48u;
                    const size_t p1_r = static_cast<size_t>(K >> 8) * 4u;
                    const size_t p2_r = static_cast<size_t>(K >> 8) * 4u;
                    stage_h2d(d_chunk_w, host_base + static_cast<size_t>(n0) * p0_r, static_cast<size_t>(bn) * p0_r);
                    stage_h2d(d_chunk_w + sub_off1, host_base + full_off1 + static_cast<size_t>(n0) * p1_r,
                              static_cast<size_t>(bn) * p1_r);
                    stage_h2d(d_chunk_w + sub_off2, host_base + full_off2 + static_cast<size_t>(n0) * p2_r,
                              static_cast<size_t>(bn) * p2_r);
                }

                float* y_dst = (out_rows == 1) ? (d_out_logits + n0) : d_f16_y_scratch.as<float>();
                run_sonic_q8_kernel(fmt_out, d_chunk_w, q8_a, y_dst, out_rows, bn, K, stream);
                scatter_chunk(y_dst, n0, bn);
            }
        } else {
            // Raw GGUF contiguous-row streaming in 256-row slices (fits comfortably inside both 12 MiB and 36 MiB d_f16_w_scratch!)
            ensure_cublas();
            constexpr int kRawChunkRows = 256;
            const size_t row_bytes = tensor_nbytes(w_output->meta.dtype, static_cast<uint64_t>(K));
            uint8_t* d_raw_chunk = static_cast<uint8_t*>(d_f16_w_scratch.data());
            const size_t raw_part = std::min<size_t>(4ULL * 1024 * 1024, d_f16_w_scratch.size() / 2);
            kernels::MatmulWorkspace sub_ws = make_ws();
            sub_ws.f16_weight_scratch = d_raw_chunk + raw_part;
            sub_ws.f16_weight_scratch_bytes = d_f16_w_scratch.size() - raw_part;
            sub_ws.f16_output_scratch = nullptr;
            sub_ws.f16_output_scratch_bytes = 0;

            const float* x_in = d_x_unrotated;
            if (out_wht) {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), d_x_unrotated,
                                                 static_cast<size_t>(out_rows) * static_cast<size_t>(K) * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
                kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), out_rows, K, stream);
                x_in = d_ffn_up.as<float>();
            }

            for (int n0 = 0; n0 < N; n0 += kRawChunkRows) {
                const int bn = std::min(kRawChunkRows, N - n0);
                stage_h2d(d_raw_chunk, host_base + static_cast<size_t>(n0) * row_bytes,
                          static_cast<size_t>(bn) * row_bytes);
                float* y_dst = (out_rows == 1) ? (d_out_logits + n0) : d_f16_y_scratch.as<float>();
                kernels::matmul(d_raw_chunk, w_output->meta.dtype, x_in, y_dst, out_rows, bn, K, sub_ws, stream);
                scatter_chunk(y_dst, n0, bn);
            }
        }

        if (lora_output.active()) {
            kernels::apply_lora_f32(d_x_unrotated,
                                    lora_output.d_a.as<float>(),
                                    lora_output.d_b.as<float>(),
                                    d_out_logits,
                                    d_lora_tmp.as<float>(),
                                    lora_output.scale,
                                    out_rows, N, K, lora_output.rank, stream);
        }
        apply_logit_scale_and_softcap(cfg, d_out_logits, out_rows, stream);
    }

    // Checks Hot-32K margins on host and resolves any rare cold-vocab fallback row (<3%) losslessly!
    void resolve_hot_lm_cold_fallbacks(const ModelConfig& cfg, int out_rows, cudaStream_t stream,
                                       const float* h_base = nullptr) {
        if (hot_margin_thresh <= 0.0f) return;
        const float* h_src = h_base ? h_base : d_h_nextn.as<float>();
        float* hm = h_hot_margins.as<float>();
        SONIC_CUDA_CHECK(cudaMemcpyAsync(hm, d_hot_margins.data(),
                                         static_cast<size_t>(out_rows) * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int m = 0; m < out_rows; ++m) {
            if (hm[m] < hot_margin_thresh) {
                const float* row_h = h_src + static_cast<size_t>(m) * cfg.n_embd;
                if (full_output_on_vram) {
                    const kernels::MatmulWorkspace ws = make_ws();
                    const SonicWeightFormat fmt_out = fmt_of(w_output);
                    const bool out_wht = has_wht64(w_output);
                    auto* q8_a = d_q8_a.as<kernels::BlockQ8_1>();
                    if (is_sonic_q8_input_fmt(fmt_out)) {
                        if (out_wht) {
                            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ffn_up.data(), row_h,
                                                             static_cast<size_t>(cfg.n_embd) * sizeof(float),
                                                             cudaMemcpyDeviceToDevice, stream));
                            kernels::fwht64_inplace_gpu(d_ffn_up.as<float>(), 1, cfg.n_embd, stream);
                            kernels::quantize_f32_to_q8_1(d_ffn_up.as<float>(), q8_a, 1, cfg.n_embd, stream);
                        } else {
                            kernels::quantize_f32_to_q8_1(row_h, q8_a, 1, cfg.n_embd, stream);
                        }
                        dispatch_linear(w_output, nullptr, true, q8_a, out_wht,
                                        row_h, d_logits.as<float>(),
                                        1, cfg.n_vocab, cfg.n_embd, lora_output, ws, stream);
                    } else {
                        dispatch_linear(w_output, nullptr, true, nullptr, false,
                                        row_h, d_logits.as<float>(),
                                        1, cfg.n_vocab, cfg.n_embd, lora_output, ws, stream);
                    }
                    apply_logit_scale_and_softcap(cfg, d_logits.as<float>(), 1, stream);
                } else {
                    run_offloaded_full_lm_head(cfg, row_h, d_logits.as<float>(), 1, stream);
                }
                kernels::argmax_single_to_gpu(d_logits.as<float>(), cfg.n_vocab,
                                              d_lm_argmax_scratch.data(),
                                              d_greedy_ids.as<int32_t>() + m, nullptr, stream);
            }
        }
    }

    // CUDA Graph body for M=1..32 (single-token decode, multi-token linear/tree verify, Hot-80K logits, and SWIFT self-spec!)
    void run_captured_graph_body(const ModelConfig& cfg,
                                 PagedKVCache& kv,
                                 int M,
                                 KvExecMode kv_mode,
                                 const DraftLayerOp* ops,
                                 int n_exec_ops,
                                 float active_sparsity_thresh,
                                 bool graph_greedy,
                                 bool graph_hot_logits,
                                 bool emit_hot_top2,
                                 bool capture_eagle_h,
                                 cudaStream_t stream) {
        run_layers_body(cfg, nullptr, kv, M, 0, kv_mode, ops, n_exec_ops, active_sparsity_thresh, stream,
                        capture_eagle_h ? d_h_low.as<float>() : nullptr,
                        capture_eagle_h ? d_h_mid.as<float>() : nullptr,
                        capture_eagle_h ? M : 0,
                        0);

        const float* out_norm_w = static_cast<const float*>(w_output_norm->gpu_ptr);
        kernels::rms_norm(d_hidden.as<float>(), out_norm_w, d_h_nextn.as<float>(),
                          M, cfg.n_embd, cfg.rms_eps, 1.0f, stream);

        if (graph_greedy && can_use_hot_lm_greedy()) {
            const bool hot_wht = has_wht64(w_hot_lm_weight);
            auto* q8_a = d_q8_a.as<kernels::BlockQ8_1>();
            if (hot_wht) {
                kernels::rms_norm_wht64_to_q8_1(d_hidden.as<float>(), out_norm_w, nullptr, q8_a,
                                                M, cfg.n_embd, cfg.rms_eps, true, stream);
            } else {
                kernels::quantize_f32_to_q8_1(d_h_nextn.as<float>(), q8_a, M, cfg.n_embd, stream);
            }
            kernels::matmul_sonic_q2_lm_argmax(
                w_hot_lm_weight->gpu_ptr,
                fmt_of(w_hot_lm_weight),
                static_cast<const int32_t*>(w_hot_lm_ids->gpu_ptr),
                n_hot_lm,
                q8_a,
                d_greedy_ids.as<int32_t>(),
                d_hot_margins.as<float>(),
                d_lm_argmax_scratch.data(),
                M, cfg.n_embd, stream,
                emit_hot_top2 ? d_hot_top2.as<int32_t>() : nullptr);
        } else if (!graph_greedy && graph_hot_logits && can_use_hot_lm_logits()) {
            run_hot_lm_logits(cfg, d_hidden.as<float>(), d_h_nextn.as<float>(),
                              out_norm_w, d_hot_logits.as<float>(), M, stream);
        } else if (full_output_on_vram) {
            run_vram_full_lm_head(cfg, d_hidden.as<float>(), d_h_nextn.as<float>(),
                                  out_norm_w, d_logits.as<float>(), M, stream);
            if (graph_greedy) {
                kernels::argmax_batch_gpu(d_logits.as<float>(), M, cfg.n_vocab,
                                          d_greedy_ids.as<int32_t>(), d_lm_argmax_scratch.data(), stream);
            }
        }
    }
};

// ============================================================================
// MuseGlimmerModel Public Interface
// ============================================================================

MuseGlimmerModel::MuseGlimmerModel() : impl_(std::make_unique<Impl>()) {}

MuseGlimmerModel::~MuseGlimmerModel() {
    unload();
}

uint32_t MuseGlimmerModel::cuda_graph_hits() const {
    return impl_ ? impl_->graph_hits : 0u;
}

HotLmView MuseGlimmerModel::hot_lm_view() const {
    HotLmView v{};
    if (!impl_ || !impl_->hot_lm_on_vram || impl_->n_hot_lm <= 0 ||
        !impl_->w_hot_lm_weight || !impl_->w_hot_lm_ids) {
        return v;
    }
    v.d_weight    = impl_->w_hot_lm_weight->gpu_ptr;
    v.d_ids       = static_cast<const int32_t*>(impl_->w_hot_lm_ids->gpu_ptr);
    v.h_ids       = impl_->h_hot_lm_ids.empty() ? nullptr : impl_->h_hot_lm_ids.data();
    v.n_hot       = impl_->n_hot_lm;
    v.format      = static_cast<uint32_t>(impl_->fmt_of(impl_->w_hot_lm_weight));
    v.has_wht64   = impl_->has_wht64(impl_->w_hot_lm_weight);
    v.logit_scale = cfg_.logit_scale;
    v.softcap     = cfg_.final_logit_softcapping;
    return v;
}

Status MuseGlimmerModel::gather_normed_embeddings_gpu(const int32_t* h_tokens,
                                                      int n_tokens,
                                                      float* d_out_f32,
                                                      cudaStream_t stream) {
    if (n_tokens < 0) {
        return Status::Error(1, "gather_normed_embeddings_gpu called with n_tokens < 0");
    }
    if (n_tokens == 0) {
        return Status::Ok();
    }
    if (!h_tokens || !d_out_f32) {
        return Status::Error(1, "gather_normed_embeddings_gpu called with null buffer");
    }
    if (!impl_ || !mem_ || !w_tok_embd_) {
        return Status::Error(1, "MuseGlimmerModel is not loaded");
    }

    if (impl_->scratch_max_tok < 1) {
        impl_->ensure_scratch(cfg_, w_tok_embd_, 32, kMuseMaxVerifyM, 1, 0);
    }

    const int chunk_cap = std::max(1, impl_->scratch_max_tok);
    for (int off = 0; off < n_tokens; off += chunk_cap) {
        const int bm = std::min(chunk_cap, n_tokens - off);
        const int32_t* slice_toks = h_tokens + off;
        float* slice_dst = d_out_f32 + static_cast<size_t>(off) * static_cast<size_t>(cfg_.n_embd);

        if (w_tok_embd_->tier == TensorTier::VRAM && w_tok_embd_->gpu_ptr) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tok_ids.data(), slice_toks,
                                             static_cast<size_t>(bm) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            kernels::get_rows_f32(w_tok_embd_->gpu_ptr, w_tok_embd_->meta.dtype,
                                  impl_->d_tok_ids.as<int32_t>(), slice_dst,
                                  bm, cfg_.n_embd, 1.0f, stream);
        } else {
            Status gs = mem_->gather_raw_rows_to_gpu(w_tok_embd_, slice_toks, bm,
                                                     impl_->d_embd_raw.data(), stream);
            if (!gs) return gs;
            kernels::dequant_rows_f32(impl_->d_embd_raw.data(), w_tok_embd_->meta.dtype,
                                      slice_dst, bm, cfg_.n_embd, 1.0f, stream);
        }

        if (impl_->tok_lora_rank > 0 && !impl_->tok_lora_a.empty() && impl_->d_tok_lora_b_T) {
            const int R = impl_->tok_lora_rank;
            const size_t nbytes = static_cast<size_t>(bm) * static_cast<size_t>(R) * sizeof(float);
            float* stage = nullptr;
            const int slot = impl_->acquire_tok_lora_slot(nbytes, stage);
            for (int m = 0; m < bm; ++m) {
                const int32_t tid = slice_toks[m];
                if (tid < 0 || tid >= cfg_.n_vocab) {
                    for (int r = 0; r < R; ++r) stage[static_cast<size_t>(m) * R + r] = 0.0f;
                } else {
                    const float* src = impl_->tok_lora_a.data() + static_cast<size_t>(tid) * R;
                    for (int r = 0; r < R; ++r) {
                        stage[static_cast<size_t>(m) * R + r] = impl_->tok_lora_scale * src[r];
                    }
                }
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_lora_tmp.data(), stage, nbytes,
                                             cudaMemcpyHostToDevice, stream));
            impl_->tok_lora_done[slot].record(stream);
            impl_->tok_lora_pending[slot] = true;
            kernels::muse_add_tok_lora_f32(impl_->d_lora_tmp.as<float>(),
                                           impl_->d_tok_lora_b_T.as<float>(),
                                           slice_dst, bm, cfg_.n_embd, R, stream);
        }

        if (cfg_.norm_embeddings) {
            kernels::rms_norm(slice_dst, nullptr, slice_dst,
                              bm, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        }

        if (off + bm < n_tokens) {
            // Ensure d_embd_raw / d_tok_ids / h_tok_lora_stage are consumed before reusing on the next slice
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    return Status::Ok();
}

KVCacheConfig MuseGlimmerModel::build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const {
    KVCacheConfig kv;
    kv.n_layers = cfg_.n_layers;
    kv.n_kv_heads = cfg_.n_kv_heads;
    kv.head_dim_global = cfg_.head_dim;
    kv.head_dim_swa = (cfg_.head_dim_swa > 0) ? cfg_.head_dim_swa : cfg_.head_dim;
    kv.swa_window = cfg_.swa_window;
    kv.max_context = (cfg_.max_context > 0) ? std::min(max_ctx, cfg_.max_context) : max_ctx;
    kv.page_tokens = 16;
    kv.dtype = kv_dtype;
    kv.tier_mode = tier;
    kv.is_swa = cfg_.is_swa;
    if (static_cast<int>(kv.is_swa.size()) != cfg_.n_layers) {
        kv.is_swa.assign(cfg_.n_layers, false);
    }
    kv.kv_source.resize(cfg_.n_layers);
    for (int il = 0; il < cfg_.n_layers; ++il) {
        kv.kv_source[il] = il;
    }
    return kv;
}

void MuseGlimmerModel::unload() {
    if (impl_) {
        impl_->clear_all_lora();
        impl_->destroy_cuda_graphs();
        impl_->cublas.destroy();
        impl_->layers.clear();
        impl_->sonic_info.clear();
        impl_->w_output_norm = nullptr;
        impl_->w_output = nullptr;
        impl_->w_hot_lm_ids = nullptr;
        impl_->w_hot_lm_weight = nullptr;
        impl_->h_hot_lm_ids.clear();
        impl_->n_hot_lm = 0;
        impl_->is_sonic_loaded = false;
        impl_->all_layers_on_vram = false;
        impl_->full_output_on_vram = false;
        impl_->hot_lm_on_vram = false;
        impl_->full_layer_ops.clear();
        impl_->draft_ops.clear();
        impl_->draft_is_proper_subset = false;
        impl_->griffin_enabled = false;
        impl_->griffin_scores_dirty = false;
        impl_->griffin_keep_ratio = 1.0f;
        impl_->griffin_k.clear();
        impl_->griffin_idx_off.clear();
        impl_->d_griffin_scores.free();
        impl_->d_griffin_idx.free();
        impl_->d_griffin_scratch.free();

        impl_->d_tok_arena.free();
        impl_->d_h_arena.free();
        impl_->d_tok_ids.reset();
        impl_->d_positions.reset();
        impl_->d_kv_base_pos.reset();
        impl_->d_tree_mask.reset();
        impl_->d_batch_kv_starts.reset();
        impl_->d_batch_kv_slots.reset();
        impl_->d_batch_kv_lens.reset();
        impl_->d_embd_raw.reset();
        impl_->d_hidden.reset();
        impl_->d_norm.reset();
        impl_->d_q.reset();
        impl_->d_k.reset();
        impl_->d_v.reset();
        impl_->d_attn_gate.reset();
        impl_->d_attn_out.reset();
        impl_->d_proj_out.reset();
        impl_->d_ffn_gate.reset();
        impl_->d_ffn_up.reset();
        impl_->d_q8_a.reset();
        impl_->d_q8_b.reset();
        impl_->d_sparse_idx.reset();
        impl_->d_sparse_silu.reset();
        impl_->d_sparse_vals.reset();
        impl_->d_sparse_cnt.reset();
        impl_->d_lora_tmp.free();
        impl_->d_lora_scalar.free();
        impl_->release_tok_lora_ring();
        impl_->h_nvme_out_stage.free();
        impl_->d_h_nextn.reset();
        impl_->d_h_low.reset();
        impl_->d_h_mid.reset();
        impl_->d_logits.free();
        impl_->d_hot_logits.free();
        impl_->d_greedy_ids.reset();
        impl_->d_hot_top2.reset();
        impl_->d_hot_margins.reset();
        impl_->h_hot_margins.free();
        impl_->h_draft_step.free();
        impl_->d_lm_argmax_scratch.reset();
        impl_->d_split_kv.reset();
        impl_->d_f16_w_scratch.free();
        impl_->d_f16_x_scratch.free();
        impl_->d_f16_y_scratch.free();
        impl_->scratch_max_tok = 0;
        impl_->scratch_max_h_out = 0;
        impl_->scratch_max_out = 0;
        impl_->scratch_max_hot_out = 0;
        impl_->graph_hits = 0;
    }
    w_tok_embd_ = nullptr;
    mem_ = nullptr;
}

Status MuseGlimmerModel::load_safetensors(const SafetensorsModel& /*st*/, TieredMemoryManager& /*mem*/) {
    return Status::Error(1, "MuseGlimmerModel safetensors loading is not supported; use GGUF or .sonic");
}

Status MuseGlimmerModel::load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) {
    const SonicFormatFile* pending_sf = get_pending_sonic_file(this);
    bind_pending_sonic_file(this, nullptr);
    unload();

    impl_->disable_hot_lm = env_flag_set_mg("SONIC_DISABLE_HOT_LM");
    impl_->hot_margin_thresh = env_float_or_mg("SONIC_HOT_LM_THRESH", 0.0f);
    impl_->ffn_sparsity_thresh = std::max(0.0f, env_float_or_mg("SONIC_FFN_SPARSITY_THRESH", 0.0f));
    impl_->draft_ffn_sparsity_thresh = std::max(0.0f, env_float_or_mg("SONIC_DRAFT_FFN_SPARSITY", 0.0f));
    impl_->draft_min_margin = std::max(0.0f, env_float_or_mg("SONIC_DRAFT_MIN_MARGIN", 0.0f));

    if (pending_sf != nullptr) {
        const SonicFormatFile& sf = *pending_sf;
        cfg_ = sf.model_config();
        if (cfg_.arch != ModelArch::MUSE_GLIMMER) {
            return Status::Error(1, "MuseGlimmerModel received non-muse-glimmer .sonic: " + cfg_.arch_name);
        }
        if (cfg_.head_dim <= 0) cfg_.head_dim = cfg_.n_embd / std::max(1, cfg_.n_heads);
        if (cfg_.head_dim_swa <= 0) cfg_.head_dim_swa = cfg_.head_dim;
        if (cfg_.attn_scale <= 0.0f) cfg_.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        if (static_cast<int>(cfg_.is_swa.size()) != cfg_.n_layers) {
            cfg_.is_swa.resize(cfg_.n_layers);
            for (int il = 0; il < cfg_.n_layers; ++il) cfg_.is_swa[il] = ((il % 4) < 3);
        }
        if (static_cast<int>(cfg_.has_rope.size()) != cfg_.n_layers) {
            cfg_.has_rope = cfg_.is_swa;
        }
        cfg_.kv_source.resize(cfg_.n_layers);
        for (int il = 0; il < cfg_.n_layers; ++il) cfg_.kv_source[il] = il;

        mem_ = &mem;
        impl_->is_sonic_loaded = true;

        // Pre-reserve ONE contiguous VRAM arena for all active .sonic weights (eliminates ~1 GiB of
        // Windows WDDM CUDA sub-allocator fragmentation across 730 mixed-size tensor cudaMalloc calls!)
        {
            size_t exact_active_bytes = 0;
            for (const auto& td : sf.tensors()) {
                if (td.is_sparse_offload() || td.is_optional_lm_head()) continue;
                const std::string_view nm(td.name);
                if (nm == "token_embd.weight") continue;
                exact_active_bytes += (static_cast<size_t>(td.data_nbytes) + 255u) & ~size_t(255u);
            }
            if (exact_active_bytes > 0) {
                mem.reserve_vram_arena(exact_active_bytes);
            }
        }

        uint32_t file_id = 0;
        Status st = mem.register_file(sf.path(), file_id);
        if (!st) return st;

        auto load_s = [&](const std::string& name, bool required, bool force_sparse) -> ManagedTensor* {
            const SonicTensorDesc* desc = sf.find_tensor(name);
            if (!desc) {
                if (required) throw std::runtime_error("Missing required Muse-Glimmer .sonic tensor: " + name);
                return nullptr;
            }
            TensorMeta meta = SonicFormatFile::to_tensor_meta(*desc);
            if (desc->weight_format() == SonicWeightFormat::RAW_IQ1_S) {
                meta.dtype = DType::IQ1_S;
            } else if (desc->weight_format() == SonicWeightFormat::RAW_IQ1_M) {
                meta.dtype = DType::IQ1_M;
            } else if (desc->weight_format() == SonicWeightFormat::RAW_IQ2_XXS) {
                meta.dtype = DType::IQ2_XXS;
            }
            ManagedTensor* handle = nullptr;
            const bool sparse = force_sparse || desc->is_sparse_offload();
            Status s = mem.register_tensor(meta, file_id, sf.tensor_data(*desc), sparse, &handle);
            if (!s) throw std::runtime_error(s.message);
            handle->repacked = desc->is_repacked();
            handle->sonic_weight_fmt = static_cast<uint8_t>(desc->weight_format());
            impl_->sonic_info[handle] = {desc->weight_format(), desc->flags};
            return handle;
        };

        try {
            // 1. Register output_norm + Hot-80K LM head + all 52 compute layers FIRST for guaranteed VRAM residency!
            impl_->w_output_norm   = load_s("output_norm.weight", true, false);
            impl_->w_hot_lm_ids    = load_s("output.hot_lm.ids", false, false);
            impl_->w_hot_lm_weight = load_s("output.hot_lm.weight", false, false);
            if (impl_->w_hot_lm_ids && impl_->w_hot_lm_weight) {
                impl_->n_hot_lm = static_cast<int>(impl_->w_hot_lm_ids->meta.dims[0]);
                const SonicTensorDesc* desc_ids = sf.find_tensor("output.hot_lm.ids");
                if (desc_ids && impl_->n_hot_lm > 0) {
                    const uint8_t* raw_ids = sf.tensor_data(*desc_ids);
                    if (raw_ids) {
                        impl_->h_hot_lm_ids.resize(static_cast<size_t>(impl_->n_hot_lm));
                        std::memcpy(impl_->h_hot_lm_ids.data(), raw_ids,
                                    static_cast<size_t>(impl_->n_hot_lm) * sizeof(int32_t));
                    }
                }
            }

            impl_->layers.resize(static_cast<size_t>(cfg_.n_layers));
            for (int i = 0; i < cfg_.n_layers; ++i) {
                auto& lw = impl_->layers[static_cast<size_t>(i)];
                const std::string p = "blk." + std::to_string(i) + ".";
                lw.attn_norm      = load_s(p + "attn_norm.weight", true, false);
                lw.wq             = load_s(p + "attn_q.weight", true, false);
                lw.wk             = load_s(p + "attn_k.weight", true, false);
                lw.wv             = load_s(p + "attn_v.weight", true, false);
                lw.wgate          = load_s(p + "attn_gate.weight", true, false);
                lw.wo             = load_s(p + "attn_output.weight", true, false);
                lw.q_norm         = load_s(p + "attn_q_norm.weight", true, false);
                lw.k_norm         = load_s(p + "attn_k_norm.weight", true, false);
                lw.post_attn_norm = load_s(p + "post_attention_norm.weight", true, false);

                lw.ffn_norm       = load_s(p + "ffn_norm.weight", true, false);
                lw.ffn_gate       = load_s(p + "ffn_gate.weight", true, false);
                lw.ffn_up         = load_s(p + "ffn_up.weight", true, false);
                lw.ffn_down       = load_s(p + "ffn_down.weight", true, false);
                lw.post_ffw_norm  = load_s(p + "post_ffw_norm.weight", true, false);

                // Wave-12 Minitron per-layer FFN width & optional host-only ffn_keep_idx (0 B VRAM, 0 B pinned RAM!)
                lw.n_ff = (lw.ffn_gate && lw.ffn_gate->meta.dims[1] > 0)
                              ? static_cast<int>(lw.ffn_gate->meta.dims[1])
                              : cfg_.n_ff;
                if (lw.n_ff <= 0) {
                    throw std::runtime_error("Invalid per-layer n_ff on layer " + std::to_string(i));
                }
                if (static_cast<int>(lw.ffn_up->meta.dims[1]) != lw.n_ff) {
                    throw std::runtime_error("ffn_up dims[1] mismatch with ffn_gate on layer " + std::to_string(i));
                }
                const uint64_t down_ff_dim = impl_->is_neuron_major(lw.ffn_down)
                                                 ? lw.ffn_down->meta.dims[1]
                                                 : lw.ffn_down->meta.dims[0];
                if (static_cast<int>(down_ff_dim) != lw.n_ff) {
                    throw std::runtime_error("ffn_down FFN dim mismatch with ffn_gate on layer " + std::to_string(i));
                }
                if (lw.n_ff != cfg_.n_ff) {
                    const SonicWeightFormat fmt_fd = impl_->fmt_of(lw.ffn_down);
                    int required_align = 64;
                    if (!impl_->is_neuron_major(lw.ffn_down)) {
                        if (fmt_fd == SonicWeightFormat::SONIC_VQ8_256 ||
                            fmt_fd == SonicWeightFormat::SONIC_VQ4_300 ||
                            fmt_fd == SonicWeightFormat::SONIC_TQ1_256 ||
                            fmt_fd == SonicWeightFormat::SUPERTILE_Q4K ||
                            fmt_fd == SonicWeightFormat::SUPERTILE_Q6K ||
                            fmt_fd == SonicWeightFormat::RAW_Q4_K ||
                            fmt_fd == SonicWeightFormat::RAW_Q5_K ||
                            fmt_fd == SonicWeightFormat::RAW_Q6_K ||
                            fmt_fd == SonicWeightFormat::RAW_Q8_K ||
                            fmt_fd == SonicWeightFormat::RAW_IQ1_S ||
                            fmt_fd == SonicWeightFormat::RAW_IQ1_M ||
                            fmt_fd == SonicWeightFormat::RAW_IQ2_XXS) {
                            required_align = 256;
                        } else if (fmt_fd == SonicWeightFormat::SONIC_VQ8_128 ||
                                   fmt_fd == SonicWeightFormat::SONIC_Q2_LM128) {
                            required_align = 128;
                        }
                    }
                    if ((lw.n_ff % required_align) != 0) {
                        throw std::runtime_error(
                            "Compacted per-layer n_ff (" + std::to_string(lw.n_ff) +
                            ") must be a multiple of " + std::to_string(required_align) +
                            " on layer " + std::to_string(i));
                    }
                    if (lw.n_ff > cfg_.n_ff) {
                        cfg_.n_ff = lw.n_ff;
                    }
                }
                if (const SonicTensorDesc* keep_desc = sf.find_tensor(p + "ffn_keep_idx")) {
                    if (keep_desc->orig_dtype() != DType::I32) {
                        throw std::runtime_error("ffn_keep_idx must be DType::I32 on " + p + "ffn_keep_idx");
                    }
                    const size_t need_bytes = static_cast<size_t>(lw.n_ff) * sizeof(int32_t);
                    if (keep_desc->data_nbytes != need_bytes) {
                        throw std::runtime_error("ffn_keep_idx size mismatch on " + p + "ffn_keep_idx");
                    }
                    const uint8_t* raw_keep = sf.tensor_data(*keep_desc);
                    if (!raw_keep) {
                        throw std::runtime_error("Null payload on " + p + "ffn_keep_idx");
                    }
                    lw.ffn_keep_idx.resize(static_cast<size_t>(lw.n_ff));
                    std::memcpy(lw.ffn_keep_idx.data(), raw_keep, need_bytes);
                    for (int j = 0; j < lw.n_ff; ++j) {
                        const int32_t orig_idx = lw.ffn_keep_idx[static_cast<size_t>(j)];
                        if (orig_idx < 0 || orig_idx >= cfg_.n_ff) {
                            throw std::runtime_error("Out-of-range ffn_keep_idx on " + p + "ffn_keep_idx");
                        }
                    }
                }
            }

            // 2. Register full output.weight (honors SPARSE_OFFLOAD in MUSE_Q2 / MUSE_HYPER -> 0 MiB VRAM!)
            impl_->w_output = load_s("output.weight", false, false);
            // 3. ALWAYS register 2.69 GB token_embd.weight with force_sparse=true (0 MiB VRAM!)
            w_tok_embd_ = load_s("token_embd.weight", true, true);
            if (!impl_->w_output) impl_->w_output = w_tok_embd_;
        } catch (const std::exception& e) {
            unload();
            return Status::Error(2, e.what());
        }
    } else {
        cfg_ = parse_config_from_gguf(gguf);
        if (cfg_.arch != ModelArch::MUSE_GLIMMER) {
            return Status::Error(1, "MuseGlimmerModel received non-muse-glimmer GGUF: " + cfg_.arch_name);
        }
        mem_ = &mem;
        impl_->ensure_cublas();
        impl_->is_sonic_loaded = false;

        // Pre-reserve contiguous VRAM arena for GGUF compute weights (up to vram_budget)
        {
            size_t exact_active_bytes = 0;
            for (const auto& tm : gguf.tensors()) {
                if (tm.name == "token_embd.weight") continue;
                exact_active_bytes += (static_cast<size_t>(tm.nbytes) + 255u) & ~size_t(255u);
            }
            if (exact_active_bytes > 0) {
                mem.reserve_vram_arena(exact_active_bytes);
            }
        }

        uint32_t file_id = 0;
        Status st = mem.register_file(gguf.path(), file_id);
        if (!st) return st;

        auto load_t = [&](const std::string& name, bool required, bool sparse_offload) -> ManagedTensor* {
            const TensorMeta* tm = gguf.find_tensor(name);
            if (!tm) {
                if (required) throw std::runtime_error("Missing required Muse-Glimmer tensor: " + name);
                return nullptr;
            }
            ManagedTensor* handle = nullptr;
            Status s = mem.register_tensor(*tm, file_id, gguf.tensor_data(*tm), sparse_offload, &handle);
            if (!s) throw std::runtime_error(s.message);
            return handle;
        };

        try {
            // 1. Register ALL tiny 1D norms (5.6 MB total) FIRST so they stay permanently in VRAM!
            impl_->w_output_norm = load_t("output_norm.weight", true, false);
            impl_->layers.resize(static_cast<size_t>(cfg_.n_layers));
            for (int i = 0; i < cfg_.n_layers; ++i) {
                auto& lw = impl_->layers[static_cast<size_t>(i)];
                const std::string p = "blk." + std::to_string(i) + ".";
                lw.attn_norm      = load_t(p + "attn_norm.weight", true, false);
                lw.q_norm         = load_t(p + "attn_q_norm.weight", true, false);
                lw.k_norm         = load_t(p + "attn_k_norm.weight", true, false);
                lw.post_attn_norm = load_t(p + "post_attention_norm.weight", true, false);
                lw.ffn_norm       = load_t(p + "ffn_norm.weight", true, false);
                lw.post_ffw_norm  = load_t(p + "post_ffw_norm.weight", true, false);
            }
            for (int i = 0; i < cfg_.n_layers; ++i) {
                auto& lw = impl_->layers[static_cast<size_t>(i)];
                const std::string p = "blk." + std::to_string(i) + ".";
                lw.wq             = load_t(p + "attn_q.weight", true, false);
                lw.wk             = load_t(p + "attn_k.weight", true, false);
                lw.wv             = load_t(p + "attn_v.weight", true, false);
                lw.wgate          = load_t(p + "attn_gate.weight", true, false);
                lw.wo             = load_t(p + "attn_output.weight", true, false);
                lw.ffn_gate       = load_t(p + "ffn_gate.weight", true, false);
                lw.ffn_up         = load_t(p + "ffn_up.weight", true, false);
                lw.ffn_down       = load_t(p + "ffn_down.weight", true, false);
                lw.n_ff = (lw.ffn_gate && lw.ffn_gate->meta.dims[1] > 0)
                              ? static_cast<int>(lw.ffn_gate->meta.dims[1])
                              : cfg_.n_ff;
                if (lw.n_ff > cfg_.n_ff) cfg_.n_ff = lw.n_ff;
            }

            // 2. Register output.weight (lands in VRAM if budget allows, else PINNED_RAM)
            impl_->w_output = load_t("output.weight", false, false);
            // 3. ALWAYS register 2.69 GB token_embd.weight with prefer_sparse_offload=true (0 MiB VRAM!)
            w_tok_embd_ = load_t("token_embd.weight", true, true);
            if (!impl_->w_output) impl_->w_output = w_tok_embd_;
        } catch (const std::exception& e) {
            unload();
            return Status::Error(2, e.what());
        }
    }

    // Check VRAM residency flags for CUDA Graph capture
    impl_->all_layers_on_vram = (impl_->w_output_norm && impl_->w_output_norm->tier == TensorTier::VRAM);
    for (const auto& lw : impl_->layers) {
        if (lw.attn_norm->tier != TensorTier::VRAM ||
            lw.wq->tier != TensorTier::VRAM ||
            lw.wk->tier != TensorTier::VRAM ||
            lw.wv->tier != TensorTier::VRAM ||
            lw.wgate->tier != TensorTier::VRAM ||
            lw.wo->tier != TensorTier::VRAM ||
            lw.q_norm->tier != TensorTier::VRAM ||
            lw.k_norm->tier != TensorTier::VRAM ||
            lw.post_attn_norm->tier != TensorTier::VRAM ||
            lw.ffn_norm->tier != TensorTier::VRAM ||
            lw.ffn_gate->tier != TensorTier::VRAM ||
            lw.ffn_up->tier != TensorTier::VRAM ||
            lw.ffn_down->tier != TensorTier::VRAM ||
            lw.post_ffw_norm->tier != TensorTier::VRAM) {
            impl_->all_layers_on_vram = false;
            break;
        }
    }
    impl_->full_output_on_vram = (impl_->w_output && impl_->w_output->tier == TensorTier::VRAM);
    impl_->hot_lm_on_vram = (impl_->w_hot_lm_ids && impl_->w_hot_lm_weight &&
                             impl_->w_hot_lm_ids->tier == TensorTier::VRAM &&
                             impl_->w_hot_lm_weight->tier == TensorTier::VRAM &&
                             impl_->n_hot_lm > 0);

    impl_->full_layer_ops.resize(static_cast<size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        impl_->full_layer_ops[static_cast<size_t>(il)] = {il, true, true};
    }
    impl_->draft_ops = parse_draft_layer_ops(cfg_.n_layers, cfg_.is_swa);
    impl_->draft_is_proper_subset = false;
    if (!impl_->draft_ops.empty()) {
        if (static_cast<int>(impl_->draft_ops.size()) < cfg_.n_layers) {
            impl_->draft_is_proper_subset = true;
        } else {
            for (const auto& op : impl_->draft_ops) {
                if (!op.run_attn || !op.run_ffn) {
                    impl_->draft_is_proper_subset = true;
                    break;
                }
            }
        }
    }

    // Wave-8 Dynamic CATS / GRIFFIN Sparse FFN setup (active when SONIC_VQ8_* | NEURON_MAJOR ffn_down is present!)
    {
        const float cats_keep = env_float_or_mg("SONIC_CATS_KEEP", 0.0f);
        const bool use_cats_mode = (cats_keep > 0.0f && cats_keep < 0.999f);
        const float griffin_keep = use_cats_mode ? cats_keep : env_float_or_mg("SONIC_GRIFFIN_KEEP", 1.0f);
        const bool griffin_uniform = use_cats_mode ? true : env_flag_set_mg("SONIC_GRIFFIN_UNIFORM");
        impl_->cats_dynamic_mode = use_cats_mode;
        impl_->griffin_keep_ratio = griffin_keep;
        impl_->griffin_enabled = false;
        impl_->griffin_scores_dirty = false;
        impl_->griffin_k.resize(static_cast<size_t>(cfg_.n_layers));
        for (int il = 0; il < cfg_.n_layers; ++il) {
            const int l_ff = (impl_->layers[static_cast<size_t>(il)].n_ff > 0)
                                 ? impl_->layers[static_cast<size_t>(il)].n_ff
                                 : cfg_.n_ff;
            impl_->griffin_k[static_cast<size_t>(il)] = l_ff;
        }
        impl_->griffin_idx_off.assign(static_cast<size_t>(cfg_.n_layers), 0u);

        bool any_vq8_nm_down = false;
        for (const auto& lw : impl_->layers) {
            if (lw.ffn_down &&
                impl_->is_neuron_major(lw.ffn_down) &&
                is_vq8_rowmajor_fmt(impl_->fmt_of(lw.ffn_down)) &&
                lw.ffn_down->tier == TensorTier::VRAM) {
                any_vq8_nm_down = true;
                break;
            }
        }

        if (any_vq8_nm_down && cfg_.n_ff > 256 && griffin_keep > 0.0f && griffin_keep < 0.999f) {
            size_t total_idx = 0;
            for (int il = 0; il < cfg_.n_layers; ++il) {
                const auto& lw = impl_->layers[static_cast<size_t>(il)];
                const int l_ff = (lw.n_ff > 0) ? lw.n_ff : cfg_.n_ff;
                const bool layer_eligible =
                    (use_cats_mode || (il >= 2 && il < cfg_.n_layers - 2)) &&
                    (l_ff > 256) &&
                    lw.ffn_down && impl_->is_neuron_major(lw.ffn_down) &&
                    is_vq8_rowmajor_fmt(impl_->fmt_of(lw.ffn_down)) &&
                    (lw.ffn_down->tier == TensorTier::VRAM) &&
                    lw.ffn_up && is_vq8_rowmajor_fmt(impl_->fmt_of(lw.ffn_up)) &&
                    (lw.ffn_up->tier == TensorTier::VRAM);

                int k = l_ff;
                if (layer_eligible) {
                    float layer_ratio = 1.0f;
                    if (griffin_uniform) {
                        layer_ratio = std::clamp(griffin_keep, 0.10f, 1.0f);
                    } else if (il < 6 || il >= cfg_.n_layers - 6) {
                        layer_ratio = std::clamp(griffin_keep + 0.12f, 0.30f, 1.0f);
                    } else {
                        layer_ratio = std::clamp(griffin_keep - 0.05f, 0.25f, 1.0f);
                    }
                    if (layer_ratio < 0.999f) {
                        const int raw_k = static_cast<int>(layer_ratio * static_cast<float>(l_ff));
                        k = std::clamp(raw_k & ~255, 256, l_ff);
                    }
                }
                impl_->griffin_k[static_cast<size_t>(il)] = k;
                impl_->griffin_idx_off[static_cast<size_t>(il)] = total_idx;
                if (k < l_ff) {
                    total_idx += static_cast<size_t>(k);
                }
            }

            if (total_idx > 0) {
                impl_->griffin_enabled = true;
                impl_->d_griffin_scores.allocate(
                    static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_ff) * sizeof(float));
                SONIC_CUDA_CHECK(cudaMemset(impl_->d_griffin_scores.data(), 0, impl_->d_griffin_scores.size()));

                impl_->d_griffin_idx.allocate(total_idx * sizeof(int32_t));
                std::vector<int32_t> h_init_idx(total_idx);
                for (int il = 0; il < cfg_.n_layers; ++il) {
                    const int l_ff = (impl_->layers[static_cast<size_t>(il)].n_ff > 0)
                                         ? impl_->layers[static_cast<size_t>(il)].n_ff
                                         : cfg_.n_ff;
                    const int k = impl_->griffin_k[static_cast<size_t>(il)];
                    if (k < l_ff) {
                        const size_t base = impl_->griffin_idx_off[static_cast<size_t>(il)];
                        for (int j = 0; j < k; ++j) {
                            h_init_idx[base + static_cast<size_t>(j)] = j;
                        }
                    }
                }
                SONIC_CUDA_CHECK(cudaMemcpy(impl_->d_griffin_idx.data(), h_init_idx.data(),
                                            total_idx * sizeof(int32_t), cudaMemcpyHostToDevice));
                impl_->d_griffin_scratch.allocate(256ULL * 1024);
            }
        }
    }

    // Pin 12 MiB of Ada sm_89's 24 MiB L2 cache for activations & hot weights
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize > 0) {
            const size_t pin_bytes = std::min<size_t>(12ULL * 1024 * 1024, prop.persistingL2CacheMaxSize);
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
        }
    }

    if (impl_->hot_lm_on_vram && static_cast<int>(impl_->h_hot_lm_ids.size()) != impl_->n_hot_lm) {
        impl_->h_hot_lm_ids.resize(static_cast<size_t>(impl_->n_hot_lm));
        SONIC_CUDA_CHECK(cudaMemcpy(impl_->h_hot_lm_ids.data(), impl_->w_hot_lm_ids->gpu_ptr,
                                    static_cast<size_t>(impl_->n_hot_lm) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost));
    }

    // Persistent 1.1 KiB Rank-1 LoRA scalar scratch (immutable pointer across attach_lora & CUDA Graphs!)
    impl_->d_lora_scalar.allocate(
        (std::max<size_t>(static_cast<size_t>(kMusePrefillChunk), static_cast<size_t>(kMuseMaxBatchB)) + 32u) *
        sizeof(float));

    // Check whether any active tensor needs FP16/cuBLAS scratch (non-.sonic, Q6K, or Neuron-Major Q2/TQ1;
    // RAW_IQ1_S/IQ1_M/IQ2_XXS use direct zero-scratch HMMA kernels for all M, and offloaded output allocates lazily!)
    bool need_cublas = !impl_->is_sonic_loaded;
    bool need_f16_scratch = !impl_->is_sonic_loaded;
    if (impl_->is_sonic_loaded) {
        auto check_t = [&](ManagedTensor* t) {
            if (!t) return;
            const SonicWeightFormat f = impl_->fmt_of(t);
            const bool is_direct_iq = kernels::is_ggml_iq_or_ext_quant(t->meta.dtype);
            const bool is_nm_cublas = impl_->is_neuron_major(t) && !is_vq8_rowmajor_fmt(f);
            if ((!is_sonic_q8_input_fmt(f) && !is_direct_iq) || is_nm_cublas) {
                need_cublas = true;
                need_f16_scratch = true;
            }
        };
        for (const auto& lw : impl_->layers) {
            check_t(lw.wq); check_t(lw.wk); check_t(lw.wv); check_t(lw.wgate); check_t(lw.wo);
            check_t(lw.ffn_gate); check_t(lw.ffn_up); check_t(lw.ffn_down);
        }
        if (impl_->full_output_on_vram) {
            check_t(impl_->w_output);
        }
    }

    // VRAM diet for .sonic: 0 MiB FP16 scratch & 0 MiB cuBLAS on VQ8/VQ4/IQ1/Q4/Q3 models (-36 MiB physical GDDR6!)
    if (impl_->is_sonic_loaded) {
        if (need_f16_scratch) {
            impl_->ensure_f16_scratch();
        }
        impl_->ensure_scratch(cfg_, w_tok_embd_, 64, kMuseMaxVerifyM, 1,
                              impl_->can_use_hot_lm_logits() ? 1 : 0);
    } else {
        impl_->d_f16_w_scratch.allocate(36ULL * 1024 * 1024);
        impl_->d_f16_x_scratch.allocate(12ULL * 1024 * 1024);
        impl_->d_f16_y_scratch.allocate(8ULL * 1024 * 1024);
        impl_->ensure_scratch(cfg_, w_tok_embd_, kMusePrefillChunk, kMuseMaxVerifyM, 16, 0);
    }

    // Lazily create & warm up cuBLAS only when actually needed (saves ~14 MiB + startup time on pure-Q8/IQ .sonic!)
    if (need_cublas) {
        impl_->ensure_cublas();
        if (impl_->d_f16_w_scratch.size() >= 128u * 128u * 2u &&
            impl_->d_f16_x_scratch.size() >= 128u * 128u * 2u &&
            impl_->d_f16_y_scratch.size() >= 128u * 128u * 4u) {
            const __half ha = __float2half(1.0f), hb = __float2half(0.0f);
            cublasGemmEx(impl_->cublas.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                         128, 128, 128, &ha,
                         impl_->d_f16_w_scratch.data(), CUDA_R_16F, 128,
                         impl_->d_f16_x_scratch.data(), CUDA_R_16F, 128,
                         &hb, impl_->d_f16_y_scratch.data(), CUDA_R_16F, 128,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            const float fa = 1.0f, fb = 0.0f;
            cublasGemmEx(impl_->cublas.get(), CUBLAS_OP_N, CUBLAS_OP_N,
                         128, 16, 128, &fa,
                         impl_->d_f16_w_scratch.data(), CUDA_R_16F, 128,
                         impl_->d_f16_x_scratch.data(), CUDA_R_16F, 128,
                         &fb, impl_->d_f16_y_scratch.data(), CUDA_R_32F, 128,
                         CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    // Ensure all stream-0 weight uploads complete before any cudaStreamNonBlocking compute stream reads them
    SONIC_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return Status::Ok();
}

Status MuseGlimmerModel::attach_lora(const GGUFFile* lora_gguf, float scale) {
    if (!impl_) return Status::Error(1, "MuseGlimmerModel not initialized");
    impl_->clear_all_lora();
    if (!lora_gguf || !lora_gguf->is_open() || std::abs(scale) <= 1e-12f) {
        return Status::Ok();
    }
    if (impl_->layers.empty() || !w_tok_embd_) {
        return Status::Error(1, "Base Muse-Glimmer model must be loaded before attaching LoRA");
    }

    const std::string general_type = lora_gguf->get_str("general.type", "adapter");
    if (!general_type.empty() && general_type != "adapter") {
        return Status::Error(2, "Expected LoRA GGUF general.type='adapter', got: " + general_type);
    }

    const float lora_alpha = lora_gguf->get_f32("adapter.lora.alpha",
                                                lora_gguf->get_f32("adapter.lora_alpha", 0.0f));

    struct PairMeta {
        const TensorMeta* a = nullptr;
        const TensorMeta* b = nullptr;
    };
    std::unordered_map<std::string, PairMeta> pairs;
    auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };

    for (const auto& tm : lora_gguf->tensors()) {
        if (ends_with(tm.name, ".lora_a")) {
            pairs[tm.name.substr(0, tm.name.size() - 7)].a = &tm;
        } else if (ends_with(tm.name, ".lora_b")) {
            pairs[tm.name.substr(0, tm.name.size() - 7)].b = &tm;
        }
    }
    if (pairs.empty()) {
        return Status::Error(3, "No .lora_a / .lora_b tensor pairs found in LoRA GGUF");
    }

    // Stage all GPU LoRA tensors into one contiguous 256B-aligned host blob -> 1 single cudaMalloc + 1 H2D DMA!
    struct PendingLoraSlice {
        Impl::GpuSlice* target = nullptr;
        size_t offset = 0;
        size_t nbytes = 0;
    };
    std::vector<uint8_t> h_lora_blob;
    std::vector<PendingLoraSlice> pending_slices;
    auto stage_lora_slice = [&](Impl::GpuSlice& target, const std::vector<float>& src) {
        const size_t nbytes = src.size() * sizeof(float);
        const size_t off = (h_lora_blob.size() + 255u) & ~size_t(255u);
        h_lora_blob.resize(off + nbytes, 0u);
        if (nbytes > 0) {
            std::memcpy(h_lora_blob.data() + off, src.data(), nbytes);
        }
        pending_slices.push_back({&target, off, nbytes});
    };

    auto bind_linear = [&](const PairMeta& pm, int expected_K, int expected_N,
                           const std::string& base_name, Impl::LinearLoRA& dst,
                           const std::vector<int32_t>* remap_k_idx = nullptr,
                           const std::vector<int32_t>* remap_n_idx = nullptr) -> Status {
        if (!pm.a || !pm.b) {
            return Status::Error(4, "Incomplete LoRA pair for " + base_name);
        }
        const int a_k = static_cast<int>(pm.a->dims[0]);
        const int a_r = static_cast<int>(pm.a->dims[1]);
        const int b_r = static_cast<int>(pm.b->dims[0]);
        const int b_n = static_cast<int>(pm.b->dims[1]);
        const bool need_k_remap = (a_k != expected_K) && (remap_k_idx != nullptr) &&
                                  (static_cast<int>(remap_k_idx->size()) == expected_K) &&
                                  (a_k == cfg_.n_ff);
        const bool need_n_remap = (b_n != expected_N) && (remap_n_idx != nullptr) &&
                                  (static_cast<int>(remap_n_idx->size()) == expected_N) &&
                                  (b_n == cfg_.n_ff);
        if ((!need_k_remap && a_k != expected_K) ||
            (!need_n_remap && b_n != expected_N) ||
            a_r != b_r || b_r <= 0) {
            return Status::Error(5, "LoRA shape mismatch on " + base_name);
        }
        std::vector<float> ha, hb;
        Status st = decode_gguf_tensor_to_host_f32(*lora_gguf, *pm.a, ha);
        if (!st) return st;
        st = decode_gguf_tensor_to_host_f32(*lora_gguf, *pm.b, hb);
        if (!st) return st;

        if (need_k_remap) {
            std::vector<float> ha_remapped;
            st = Impl::remap_lora_a_cols(ha, a_r, a_k, *remap_k_idx, ha_remapped);
            if (!st) return st;
            ha = std::move(ha_remapped);
        }
        if (need_n_remap) {
            std::vector<float> hb_remapped;
            st = Impl::remap_lora_b_rows(hb, b_n, b_r, *remap_n_idx, hb_remapped);
            if (!st) return st;
            hb = std::move(hb_remapped);
        }

        dst.rank = b_r;
        dst.scale = (lora_alpha != 0.0f) ? (scale * lora_alpha / static_cast<float>(b_r)) : scale;
        stage_lora_slice(dst.d_a, ha);
        stage_lora_slice(dst.d_b, hb);
        impl_->max_lora_rank = std::max(impl_->max_lora_rank, b_r);
        return Status::Ok();
    };

    const int q_dim  = cfg_.n_heads * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    int matched = 0;

    for (const auto& [base_name, pm] : pairs) {
        if (base_name == "token_embd.weight") {
            if (!pm.a || !pm.b) {
                impl_->clear_all_lora();
                return Status::Error(4, "Incomplete LoRA pair for token_embd.weight");
            }
            // llama.cpp token_embd LoRA convention: lora_a [R, n_vocab], lora_b [R, n_embd]
            const int r_a = static_cast<int>(pm.a->dims[0]);
            const int n_v = static_cast<int>(pm.a->dims[1]);
            const int r_b = static_cast<int>(pm.b->dims[0]);
            const int n_e = static_cast<int>(pm.b->dims[1]);
            if (r_a != r_b || r_a <= 0 || n_v != cfg_.n_vocab || n_e != cfg_.n_embd) {
                impl_->clear_all_lora();
                return Status::Error(5, "LoRA shape mismatch on token_embd.weight");
            }
            Status st = decode_gguf_tensor_to_host_f32(*lora_gguf, *pm.a, impl_->tok_lora_a);
            if (!st) { impl_->clear_all_lora(); return st; }
            std::vector<float> hb;
            st = decode_gguf_tensor_to_host_f32(*lora_gguf, *pm.b, hb);
            if (!st) { impl_->clear_all_lora(); return st; }

            // hb is GGML [R, n_embd] (C [n_embd, R]); transpose to C [R, n_embd] for direct SGEMM
            std::vector<float> hb_T(static_cast<size_t>(r_b) * static_cast<size_t>(n_e));
            for (int d = 0; d < n_e; ++d) {
                for (int r = 0; r < r_b; ++r) {
                    hb_T[static_cast<size_t>(r) * n_e + d] = hb[static_cast<size_t>(d) * r_b + r];
                }
            }
            stage_lora_slice(impl_->d_tok_lora_b_T, hb_T);
            impl_->tok_lora_rank = r_b;
            impl_->tok_lora_scale = (lora_alpha != 0.0f) ? (scale * lora_alpha / static_cast<float>(r_b)) : scale;
            impl_->max_lora_rank = std::max(impl_->max_lora_rank, r_b);
            ++matched;
            continue;
        }

        if (base_name == "output.weight") {
            Status st = bind_linear(pm, cfg_.n_embd, cfg_.n_vocab, base_name, impl_->lora_output);
            if (!st) { impl_->clear_all_lora(); return st; }
            ++matched;
            continue;
        }

        if (base_name.rfind("blk.", 0) == 0) {
            const size_t dot2 = base_name.find('.', 4);
            if (dot2 != std::string::npos) {
                const int il = std::atoi(base_name.substr(4, dot2 - 4).c_str());
                if (il >= 0 && il < cfg_.n_layers) {
                    auto& lw = impl_->layers[static_cast<size_t>(il)];
                    const std::string suffix = base_name.substr(dot2 + 1);
                    Status st = Status::Ok();
                    bool hit = true;
                    const int l_ff = (lw.n_ff > 0) ? lw.n_ff : cfg_.n_ff;
                    const std::vector<int32_t>* keep_ptr =
                        (l_ff < cfg_.n_ff && static_cast<int>(lw.ffn_keep_idx.size()) == l_ff)
                            ? &lw.ffn_keep_idx
                            : nullptr;
                    if (suffix == "attn_q.weight") {
                        st = bind_linear(pm, cfg_.n_embd, q_dim, base_name, lw.lora_wq);
                    } else if (suffix == "attn_k.weight") {
                        st = bind_linear(pm, cfg_.n_embd, kv_dim, base_name, lw.lora_wk);
                    } else if (suffix == "attn_v.weight") {
                        st = bind_linear(pm, cfg_.n_embd, kv_dim, base_name, lw.lora_wv);
                    } else if (suffix == "attn_gate.weight") {
                        st = bind_linear(pm, cfg_.n_embd, q_dim, base_name, lw.lora_wgate);
                    } else if (suffix == "attn_output.weight") {
                        st = bind_linear(pm, q_dim, cfg_.n_embd, base_name, lw.lora_wo);
                    } else if (suffix == "ffn_gate.weight") {
                        st = bind_linear(pm, cfg_.n_embd, l_ff, base_name, lw.lora_ffn_gate, nullptr, keep_ptr);
                    } else if (suffix == "ffn_up.weight") {
                        st = bind_linear(pm, cfg_.n_embd, l_ff, base_name, lw.lora_ffn_up, nullptr, keep_ptr);
                    } else if (suffix == "ffn_down.weight") {
                        st = bind_linear(pm, l_ff, cfg_.n_embd, base_name, lw.lora_ffn_down, keep_ptr, nullptr);
                    } else {
                        hit = false;
                    }
                    if (!st) { impl_->clear_all_lora(); return st; }
                    if (hit) ++matched;
                }
            }
        }
    }

    if (matched == 0) {
        impl_->clear_all_lora();
        return Status::Error(6, "LoRA GGUF matched 0 tensors in MuseGlimmerModel");
    }

    if (!h_lora_blob.empty()) {
        impl_->d_lora_arena.allocate(h_lora_blob.size());
        SONIC_CUDA_CHECK(cudaMemcpy(impl_->d_lora_arena.data(), h_lora_blob.data(),
                                    h_lora_blob.size(), cudaMemcpyHostToDevice));
        uint8_t* gpu_base = impl_->d_lora_arena.as<uint8_t>();
        for (const auto& ps : pending_slices) {
            ps.target->bind(gpu_base + ps.offset, ps.nbytes);
        }
    }

    impl_->ensure_scratch(cfg_, w_tok_embd_,
                          std::max(impl_->scratch_max_tok, 32),
                          std::max(impl_->scratch_max_h_out, kMuseMaxVerifyM),
                          std::max(impl_->scratch_max_out, 1),
                          impl_->scratch_max_hot_out);
    // Ensure all stream-0 LoRA H2D uploads complete before any cudaStreamNonBlocking compute stream reads them
    SONIC_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return Status::Ok();
}

bool MuseGlimmerModel::supports_self_speculation() const {
    return impl_ && !impl_->draft_ops.empty() && impl_->draft_is_proper_subset;
}

Status MuseGlimmerModel::draft_self_spec(int32_t last_tok,
                                         int start_pos,
                                         int max_draft,
                                         PagedKVCache& kv,
                                         cudaStream_t stream,
                                         std::vector<int32_t>& out_draft_toks) {
    out_draft_toks.clear();
    std::vector<SelfSpecDraftStep> steps;
    Status st = draft_self_spec_tree(last_tok, start_pos, max_draft, kv, stream, steps);
    if (!st) return st;
    out_draft_toks.reserve(steps.size());
    for (const auto& s : steps) {
        out_draft_toks.push_back(s.top1);
    }
    return Status::Ok();
}

Status MuseGlimmerModel::draft_self_spec_tree(int32_t last_tok,
                                              int start_pos,
                                              int max_draft,
                                              PagedKVCache& kv,
                                              cudaStream_t stream,
                                              std::vector<SelfSpecDraftStep>& out_steps) {
    out_steps.clear();
    if (!supports_self_speculation()) {
        return Status::Error(1, "Self-speculation disabled or unavailable");
    }
    if (max_draft <= 0) return Status::Ok();

    const int avail_ctx = kv.config().max_context - start_pos - 1;
    const int k_steps = std::min(max_draft, avail_ctx);
    if (k_steps <= 0) return Status::Ok();

    Status st = kv.ensure_positions(start_pos, k_steps, stream);
    if (!st) return st;

    if (impl_->griffin_scores_dirty) {
        impl_->refresh_griffin_indices(cfg_, stream);
    }

    impl_->ensure_scratch(cfg_, w_tok_embd_, 1, 1, 1, 0);

    const int saved_seq_len = kv.seq_len();
    const bool no_cuda_graphs = env_flag_set_mg("SONIC_NO_CUDA_GRAPHS");
    const bool use_hot_lm = impl_->can_use_hot_lm_greedy();
    const bool can_graph = !no_cuda_graphs && impl_->all_layers_on_vram && (use_hot_lm || impl_->full_output_on_vram);
    const float draft_sp = (impl_->draft_ffn_sparsity_thresh > 0.0f)
                               ? impl_->draft_ffn_sparsity_thresh
                               : impl_->ffn_sparsity_thresh;

    if (can_graph && impl_->graph_kv_ptr != &kv) {
        impl_->destroy_cuda_graphs();
    }

    out_steps.reserve(static_cast<size_t>(k_steps));
    int32_t cur_tok = last_tok;
    auto* h_step = impl_->h_draft_step.as<SelfSpecDraftStep>();

    for (int step = 0; step < k_steps; ++step) {
        const int32_t pos = start_pos + step;
        kv.set_seq_len(pos + 1, stream);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), &pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));

        st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_, &cur_tok, nullptr, nullptr, 1, stream);
        if (!st) {
            kv.truncate(saved_seq_len, stream);
            return st;
        }

        if (can_graph) {
            if (!impl_->self_spec_graph_exec) {
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                impl_->run_captured_graph_body(
                    cfg_, kv, 1, Impl::KvExecMode::SINGLE_GPU,
                    impl_->draft_ops.data(),
                    static_cast<int>(impl_->draft_ops.size()),
                    draft_sp,
                    /*graph_greedy=*/true,
                    /*graph_hot_logits=*/false,
                    /*emit_hot_top2=*/use_hot_lm,
                    /*capture_eagle_h=*/false, stream);
                SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &impl_->self_spec_graph));
                SONIC_CUDA_CHECK(cudaGraphInstantiate(&impl_->self_spec_graph_exec,
                                                      impl_->self_spec_graph, nullptr, nullptr, 0));
                impl_->graph_kv_ptr = &kv;
            }
            SONIC_CUDA_CHECK(cudaGraphLaunch(impl_->self_spec_graph_exec, stream));
            ++impl_->graph_hits;
        } else {
            impl_->run_layers_body(
                cfg_, mem_, kv, 1, pos, Impl::KvExecMode::PREFILL_HOST,
                impl_->draft_ops.data(),
                static_cast<int>(impl_->draft_ops.size()),
                draft_sp, stream);

            const float* out_norm_w = static_cast<const float*>(
                mem_->get_gpu_ptr(impl_->w_output_norm, stream));
            kernels::rms_norm(impl_->d_hidden.as<float>(), out_norm_w,
                              impl_->d_h_nextn.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

            if (use_hot_lm) {
                const bool hot_wht = impl_->has_wht64(impl_->w_hot_lm_weight);
                auto* q8_a = impl_->d_q8_a.as<kernels::BlockQ8_1>();
                kernels::rms_norm_wht64_to_q8_1(impl_->d_hidden.as<float>(), out_norm_w, nullptr, q8_a,
                                                1, cfg_.n_embd, cfg_.rms_eps, hot_wht, stream);
                kernels::matmul_sonic_q2_lm_argmax(
                    impl_->w_hot_lm_weight->gpu_ptr,
                    impl_->fmt_of(impl_->w_hot_lm_weight),
                    static_cast<const int32_t*>(impl_->w_hot_lm_ids->gpu_ptr),
                    impl_->n_hot_lm,
                    q8_a,
                    impl_->d_greedy_ids.as<int32_t>(),
                    impl_->d_hot_margins.as<float>(),
                    impl_->d_lm_argmax_scratch.data(),
                    1, cfg_.n_embd, stream,
                    impl_->d_hot_top2.as<int32_t>());
            } else if (impl_->full_output_on_vram) {
                impl_->run_vram_full_lm_head(cfg_, impl_->d_hidden.as<float>(), impl_->d_h_nextn.as<float>(),
                                             out_norm_w, impl_->d_logits.as<float>(), 1, stream);
                kernels::argmax_single_to_gpu(impl_->d_logits.as<float>(), cfg_.n_vocab,
                                              impl_->d_lm_argmax_scratch.data(),
                                              impl_->d_greedy_ids.as<int32_t>(), nullptr, stream);
            } else {
                impl_->run_offloaded_full_lm_head(cfg_, impl_->d_h_nextn.as<float>(),
                                                  impl_->d_logits.as<float>(), 1, stream);
                kernels::argmax_single_to_gpu(impl_->d_logits.as<float>(), cfg_.n_vocab,
                                              impl_->d_lm_argmax_scratch.data(),
                                              impl_->d_greedy_ids.as<int32_t>(), nullptr, stream);
            }
        }

        h_step->top1 = 0;
        h_step->top2 = -1;
        h_step->margin = 1e9f;
        SONIC_CUDA_CHECK(cudaMemcpyAsync(&h_step->top1, impl_->d_greedy_ids.data(), sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
        if (use_hot_lm) {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(&h_step->top2, impl_->d_hot_top2.data(), sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, stream));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(&h_step->margin, impl_->d_hot_margins.data(), sizeof(float),
                                             cudaMemcpyDeviceToHost, stream));
        }
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out_steps.push_back(*h_step);
        cur_tok = h_step->top1;
        if (use_hot_lm && impl_->draft_min_margin > 0.0f && step >= 1 &&
            h_step->margin < impl_->draft_min_margin) {
            break;
        }
    }

    // Rewind KV sequence length cleanly before 52-layer target verification overwrites [start_pos .. start_pos + K]
    kv.truncate(saved_seq_len, stream);
    return Status::Ok();
}

Status MuseGlimmerModel::warmup_decode_graphs(PagedKVCache& kv, cudaStream_t stream) {
    if (!impl_ || !mem_ || impl_->layers.empty() || !impl_->all_layers_on_vram ||
        env_flag_set_mg("SONIC_NO_GRAPH_WARMUP") || env_flag_set_mg("SONIC_NO_CUDA_GRAPHS")) {
        return Status::Ok();
    }
    const int max_ctx = kv.config().max_context;
    if (max_ctx < 2) {
        return Status::Ok();
    }

    // VRAM-cliff guard on 8 GiB WDDM GPUs (total <= 9 GiB):
    // - When active weights > 5.8 GiB (e.g. 6.26 GiB 30B muse-vq8.sonic) or free VRAM < 512 MiB,
    //   skip eager multi-graph warmup unless SONIC_WARM_ALL_GRAPHS=1 so only the single active
    //   (M, mode) graph (~35 MiB) is lazily captured on step 0 (zero WDDM GDDR6 eviction!).
    constexpr size_t kNineGiB = 9ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t kMinFreeWarmupBytes = 512ULL * 1024ULL * 1024ULL;
    constexpr size_t kTightWeightBytes = 5000ULL * 1024ULL * 1024ULL;
    const GpuMemoryInfo gi = query_gpu_memory_info(0);
    const bool is_8gb_class_gpu = (gi.total_bytes > 0 && gi.total_bytes <= kNineGiB);
    const bool warm_all_graphs = env_flag_set_mg("SONIC_WARM_ALL_GRAPHS");
    if (is_8gb_class_gpu && !warm_all_graphs &&
        (gi.free_bytes < kMinFreeWarmupBytes ||
         static_cast<size_t>(mem_->vram_allocated_bytes()) > kTightWeightBytes)) {
        return Status::Ok();
    }

    const bool warm_greedy = impl_->can_use_hot_lm_greedy() || impl_->full_output_on_vram;
    const bool can_logits  = impl_->can_use_hot_lm_logits() || impl_->full_output_on_vram;
    const bool warm_logits = can_logits && (!is_8gb_class_gpu || warm_all_graphs || !warm_greedy);
    if (!warm_greedy && !warm_logits) {
        return Status::Ok();
    }

    // Lean SpecTrie warmup: pre-capture M=8 & M=16 (skipping M=1 to save ~35 MiB driver graph VRAM!)
    std::vector<int> warm_ms = {8, 16};
    const std::string tm_str = env_str_mg("SONIC_MUSE_TREE_M");
    const int env_tm = tm_str.empty() ? 0 : std::atoi(tm_str.c_str());
    if (env_flag_set_mg("SONIC_MUSE_AUTO_M24") &&
        std::find(warm_ms.begin(), warm_ms.end(), 24) == warm_ms.end()) {
        warm_ms.push_back(24);
    }
    if (env_tm >= 1 && env_tm <= kMuseMaxVerifyM &&
        std::find(warm_ms.begin(), warm_ms.end(), env_tm) == warm_ms.end()) {
        warm_ms.push_back(env_tm);
    }

    int max_m = 0;
    for (int m : warm_ms) {
        if (1 + m <= max_ctx) {
            max_m = std::max(max_m, m);
        }
    }
    if (max_m <= 0) {
        return Status::Ok();
    }

    // Pre-size all scratch buffers up front so ensure_scratch() never invalidates earlier graphs!
    const int full_need = (!impl_->can_use_hot_lm_logits() && impl_->full_output_on_vram) ? max_m : 1;
    const int hot_need  = impl_->can_use_hot_lm_logits() ? max_m : 0;
    impl_->ensure_scratch(cfg_, w_tok_embd_,
                          std::max(impl_->scratch_max_tok, max_m),
                          std::max(impl_->scratch_max_h_out, max_m),
                          std::max(impl_->scratch_max_out, full_need),
                          std::max(impl_->scratch_max_hot_out, hot_need));

    int32_t dummy_tokens[kMuseMaxVerifyM]{};
    int32_t dummy_depths[kMuseMaxVerifyM]{};
    uint32_t dummy_masks[kMuseMaxVerifyM]{};
    for (int i = 0; i < kMuseMaxVerifyM; ++i) {
        dummy_tokens[i] = 0;
        dummy_depths[i] = i;
        dummy_masks[i]  = (i < 31) ? ((1u << (i + 1)) - 1u) : 0xFFFFFFFFu;
    }

    const uint32_t saved_hits = impl_->graph_hits;
    Status st = kv.ensure_positions(0, 1 + max_m, stream);
    if (!st) return st;

    for (int m : warm_ms) {
        if (1 + m > max_ctx) continue;
        for (int mode = 0; mode < 2; ++mode) {
            const bool is_greedy = (mode == 0);
            if (is_greedy && !warm_greedy) continue;
            if (!is_greedy && !warm_logits) continue;

            ForwardRequest req{};
            req.tokens             = dummy_tokens;
            req.n_tokens           = m;
            req.start_pos          = 1;
            req.return_all_logits  = (m > 1);
            req.greedy_argmax_only = is_greedy;
            if (m > 1) {
                req.tree_depths = dummy_depths;
                req.tree_masks  = dummy_masks;
            }
            ForwardResult out{};
            st = forward(req, kv, stream, out);
            if (!st) {
                cudaStreamSynchronize(stream);
                kv.clear();
                impl_->griffin_scores_dirty = false;
                impl_->graph_hits = saved_hits;
                return st;
            }
        }
    }

    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    kv.clear();
    impl_->griffin_scores_dirty = false;
    impl_->graph_hits = saved_hits;
    return Status::Ok();
}

Status MuseGlimmerModel::calibrate_ffn_importance(PagedKVCache& kv,
                                                  const std::vector<std::vector<int32_t>>& token_seqs,
                                                  std::vector<std::vector<float>>& out_layer_scores,
                                                  cudaStream_t stream) {
    out_layer_scores.clear();
    if (!impl_ || !mem_ || impl_->layers.empty() || !w_tok_embd_) {
        return Status::Error(1, "MuseGlimmerModel is not loaded");
    }
    if (cfg_.n_layers <= 0 || cfg_.n_ff <= 0) {
        return Status::Error(2, "Invalid MuseGlimmerModel dimensions for FFN calibration");
    }
    if (token_seqs.empty()) {
        return Status::Error(2, "calibrate_ffn_importance requires at least one token sequence");
    }

    const int max_ctx = kv.config().max_context;
    if (max_ctx <= 0) {
        return Status::Error(2, "Invalid KV cache max_context for FFN calibration");
    }

    const int prefill_chunk = 64;
    impl_->ensure_scratch(cfg_, w_tok_embd_,
                          std::max(impl_->scratch_max_tok, prefill_chunk),
                          std::max(impl_->scratch_max_h_out, 1),
                          std::max(impl_->scratch_max_out, 1),
                          impl_->scratch_max_hot_out);

    const size_t total_score_elems =
        static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_ff);
    CudaBuffer d_calib_scores(total_score_elems * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemsetAsync(d_calib_scores.data(), 0,
                                     total_score_elems * sizeof(float), stream));

    std::vector<int32_t> h_pos;
    uint64_t total_accum_tokens = 0;

    for (const auto& seq : token_seqs) {
        if (seq.empty()) continue;
        const int seq_len = std::min<int>(static_cast<int>(seq.size()), max_ctx);
        if (seq_len <= 0) continue;

        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        kv.clear();
        Status st = kv.ensure_positions(0, seq_len, stream);
        if (!st) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            kv.clear();
            return st;
        }

        for (int off = 0; off < seq_len; off += prefill_chunk) {
            const int bm = std::min(prefill_chunk, seq_len - off);
            h_pos.resize(static_cast<size_t>(bm));
            for (int i = 0; i < bm; ++i) {
                h_pos[static_cast<size_t>(i)] = off + i;
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), h_pos.data(),
                                             static_cast<size_t>(bm) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            kv.set_seq_len(off + bm, stream);

            st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_,
                                                   seq.data() + off, nullptr, nullptr, bm, stream);
            if (!st) {
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                kv.clear();
                return st;
            }

            // Full 52-layer body only (skips LM head -> 2x faster calibration!), accumulating exact sum_t (silu(g)*u)^2
            impl_->run_layers_body(cfg_, mem_, kv, bm, off, Impl::KvExecMode::PREFILL_HOST,
                                   impl_->full_layer_ops.data(), cfg_.n_layers, 0.0f, stream,
                                   nullptr, nullptr, 0, 0,
                                   /*accum_griffin=*/false,
                                   d_calib_scores.as<float>());

            const int counted = (off == 0 && bm > 1) ? (bm - 1) : bm;
            total_accum_tokens += static_cast<uint64_t>(counted);
        }
    }

    if (total_accum_tokens == 0) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        kv.clear();
        return Status::Error(2, "calibrate_ffn_importance received zero valid tokens");
    }

    std::vector<float> h_scores(total_score_elems, 0.0f);
    SONIC_CUDA_CHECK(cudaMemcpyAsync(h_scores.data(), d_calib_scores.data(),
                                     total_score_elems * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    kv.clear();

    const double inv_n = 1.0 / static_cast<double>(total_accum_tokens);
    out_layer_scores.resize(static_cast<size_t>(cfg_.n_layers));
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const int l_ff = (impl_->layers[static_cast<size_t>(il)].n_ff > 0)
                             ? impl_->layers[static_cast<size_t>(il)].n_ff
                             : cfg_.n_ff;
        auto& dst = out_layer_scores[static_cast<size_t>(il)];
        dst.resize(static_cast<size_t>(l_ff));
        const float* src = h_scores.data() + static_cast<size_t>(il) * static_cast<size_t>(cfg_.n_ff);
        for (int j = 0; j < l_ff; ++j) {
            const double mean_sq = std::max(0.0, static_cast<double>(src[j]) * inv_n);
            dst[static_cast<size_t>(j)] = static_cast<float>(std::sqrt(mean_sq));
        }
    }
    return Status::Ok();
}

Status MuseGlimmerModel::calibrate_imatrix(PagedKVCache& kv,
                                           const std::vector<std::vector<int32_t>>& token_seqs,
                                           std::vector<float>& out_attn_in_h2,
                                           std::vector<float>& out_ffn_in_h2,
                                           std::vector<float>& out_ffn_mid_h2,
                                           cudaStream_t stream) {
    out_attn_in_h2.clear();
    out_ffn_in_h2.clear();
    out_ffn_mid_h2.clear();
    if (!impl_ || !mem_ || impl_->layers.empty() || !w_tok_embd_) {
        return Status::Error(1, "MuseGlimmerModel is not loaded");
    }
    if (cfg_.n_layers <= 0 || cfg_.n_embd <= 0 || cfg_.n_ff <= 0) {
        return Status::Error(2, "Invalid MuseGlimmerModel dimensions for imatrix calibration");
    }
    if (token_seqs.empty()) {
        return Status::Error(2, "calibrate_imatrix requires at least one token sequence");
    }

    const int max_ctx = kv.config().max_context;
    if (max_ctx <= 0) {
        return Status::Error(2, "Invalid KV cache max_context for imatrix calibration");
    }

    const int prefill_chunk = 64;
    impl_->ensure_scratch(cfg_, w_tok_embd_,
                          std::max(impl_->scratch_max_tok, prefill_chunk),
                          std::max(impl_->scratch_max_h_out, 1),
                          std::max(impl_->scratch_max_out, 1),
                          impl_->scratch_max_hot_out);

    const size_t embd_elems =
        static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_embd);
    const size_t ff_elems =
        static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_ff);

    CudaBuffer d_attn_in_h2(embd_elems * sizeof(float));
    CudaBuffer d_ffn_in_h2(embd_elems * sizeof(float));
    CudaBuffer d_ffn_mid_h2(ff_elems * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemsetAsync(d_attn_in_h2.data(), 0, embd_elems * sizeof(float), stream));
    SONIC_CUDA_CHECK(cudaMemsetAsync(d_ffn_in_h2.data(),  0, embd_elems * sizeof(float), stream));
    SONIC_CUDA_CHECK(cudaMemsetAsync(d_ffn_mid_h2.data(), 0, ff_elems * sizeof(float), stream));

    std::vector<int32_t> h_pos;
    uint64_t total_accum_tokens = 0;

    for (const auto& seq : token_seqs) {
        if (seq.empty()) continue;
        const int seq_len = std::min<int>(static_cast<int>(seq.size()), max_ctx);
        if (seq_len <= 0) continue;

        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        kv.clear();
        Status st = kv.ensure_positions(0, seq_len, stream);
        if (!st) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            kv.clear();
            return st;
        }

        for (int off = 0; off < seq_len; off += prefill_chunk) {
            const int bm = std::min(prefill_chunk, seq_len - off);
            h_pos.resize(static_cast<size_t>(bm));
            for (int i = 0; i < bm; ++i) {
                h_pos[static_cast<size_t>(i)] = off + i;
            }
            SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), h_pos.data(),
                                             static_cast<size_t>(bm) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            kv.set_seq_len(off + bm, stream);

            st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_,
                                                   seq.data() + off, nullptr, nullptr, bm, stream);
            if (!st) {
                SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                kv.clear();
                return st;
            }

            // Full 52-layer body only (skips LM head!), capturing attn_in, ffn_in, and ffn_mid E[x_j^2] in 1 sweep!
            impl_->run_layers_body(cfg_, mem_, kv, bm, off, Impl::KvExecMode::PREFILL_HOST,
                                   impl_->full_layer_ops.data(), cfg_.n_layers, 0.0f, stream,
                                   nullptr, nullptr, 0, 0,
                                   /*accum_griffin=*/false,
                                   d_ffn_mid_h2.as<float>(),
                                   d_attn_in_h2.as<float>(),
                                   d_ffn_in_h2.as<float>());

            const int counted = (off == 0 && bm > 1) ? (bm - 1) : bm;
            total_accum_tokens += static_cast<uint64_t>(counted);
        }
    }

    if (total_accum_tokens == 0) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        kv.clear();
        return Status::Error(2, "calibrate_imatrix received zero valid tokens");
    }

    out_attn_in_h2.resize(embd_elems, 0.0f);
    out_ffn_in_h2.resize(embd_elems, 0.0f);
    out_ffn_mid_h2.resize(ff_elems, 0.0f);
    SONIC_CUDA_CHECK(cudaMemcpyAsync(out_attn_in_h2.data(), d_attn_in_h2.data(),
                                     embd_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(out_ffn_in_h2.data(), d_ffn_in_h2.data(),
                                     embd_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(out_ffn_mid_h2.data(), d_ffn_mid_h2.data(),
                                     ff_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    kv.clear();

    const double inv_n = 1.0 / static_cast<double>(total_accum_tokens);
    auto normalize_h2 = [inv_n](std::vector<float>& vec) {
        for (float& v : vec) {
            const double m2 = std::max(0.0, static_cast<double>(v) * inv_n);
            v = std::isfinite(m2) ? static_cast<float>(m2) : 0.0f;
        }
    };
    normalize_h2(out_attn_in_h2);
    normalize_h2(out_ffn_in_h2);
    normalize_h2(out_ffn_mid_h2);
    return Status::Ok();
}

Status MuseGlimmerModel::forward(const ForwardRequest& req,
                                 PagedKVCache& kv,
                                 cudaStream_t stream,
                                 ForwardResult& out) {
    out = ForwardResult{};
    if (req.n_tokens <= 0) return Status::Error(1, "forward called with n_tokens <= 0");
    if (!impl_ || !mem_ || impl_->layers.empty()) return Status::Error(1, "MuseGlimmerModel is not loaded");

    Status st = kv.ensure_positions(req.start_pos, req.n_tokens, stream);
    if (!st) return st;

    const int M = req.n_tokens;
    const bool use_hot_lm = req.greedy_argmax_only && impl_->can_use_hot_lm_greedy();
    const bool use_hot_lm_logits = !req.greedy_argmax_only && !req.skip_logits &&
                                   !req.return_embeddings && impl_->can_use_hot_lm_logits();
    const bool can_graph_greedy = req.greedy_argmax_only && (use_hot_lm || impl_->full_output_on_vram);

    // ------------------------------------------------------------------------
    // Fast Path 1: Single-Token Decode (M == 1) with Full 52-Layer CUDA Graph!
    // (When GRIFFIN is active, start_pos == 0 runs dense via PREFILL_HOST to calibrate d_griffin_idx!
    //  On tight-VRAM 8 GiB models where SpecDecode verify graphs are already live, defer M=1 capture
    //  on a one-off rem_toks==1 tail (consecutive_m1_steps==1) so M=8/M=16 graphs stay hot across
    //  500+ speculative requests, while still capturing M=1 decode graph on step 2 of real M=1 runs!)
    // ------------------------------------------------------------------------
    constexpr size_t kTightWeightBytes = 5000ULL * 1024ULL * 1024ULL;
    const bool tight_vram = (static_cast<size_t>(mem_->vram_allocated_bytes()) > kTightWeightBytes) &&
                            !env_flag_set_mg("SONIC_WARM_ALL_GRAPHS");
    bool has_live_verify_graph = false;
    if (tight_vram && M == 1) {
        for (int vm = 2; vm <= kMuseMaxVerifyM; ++vm) {
            if (impl_->verify_graph_execs[vm] || impl_->verify_graph_greedy_execs[vm]) {
                has_live_verify_graph = true;
                break;
            }
        }
    }
    const bool no_cuda_graphs = env_flag_set_mg("SONIC_NO_CUDA_GRAPHS");
    const bool decode_exec_ready = can_graph_greedy ? (impl_->decode_graph_greedy_exec != nullptr)
                                                    : (impl_->decode_graph_exec != nullptr);
    const bool eligible_m1_graph = (!no_cuda_graphs && M == 1 && !req.is_batched_decode &&
                                    !req.return_all_logits && !req.return_all_hidden &&
                                    (!impl_->griffin_enabled || req.start_pos > 0) &&
                                    req.tokens != nullptr && req.d_raw_embeddings == nullptr &&
                                    impl_->all_layers_on_vram && !req.return_embeddings && !req.skip_logits);
    if (eligible_m1_graph) {
        ++impl_->consecutive_m1_steps;
    } else if (M > 1) {
        impl_->consecutive_m1_steps = 0;
    }
    const bool defer_single_m1_tail =
        tight_vram && !decode_exec_ready && has_live_verify_graph && (impl_->consecutive_m1_steps <= 1);
    const bool can_decode_graph = eligible_m1_graph && !defer_single_m1_tail;
    if (can_decode_graph) {
        if (impl_->griffin_scores_dirty) {
            impl_->refresh_griffin_indices(cfg_, stream);
        }
        impl_->ensure_scratch(cfg_, w_tok_embd_, 1, 1, 1, use_hot_lm_logits ? 1 : 0);
        const int32_t tok = req.tokens[0];
        const int32_t pos = req.start_pos;
        kv.set_seq_len(pos + 1, stream);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), &pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));

        st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_, &tok, nullptr, nullptr, 1, stream);
        if (!st) return st;

        if (impl_->graph_kv_ptr != &kv) {
            impl_->destroy_cuda_graphs();
        }

        const bool graph_hot_logits = !can_graph_greedy && use_hot_lm_logits;
        cudaGraph_t& g_ref = can_graph_greedy ? impl_->decode_graph_greedy : impl_->decode_graph;
        cudaGraphExec_t& ex_ref = can_graph_greedy ? impl_->decode_graph_greedy_exec : impl_->decode_graph_exec;
        if (!ex_ref) {
            if (tight_vram) {
                impl_->destroy_cuda_graphs();
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            impl_->run_captured_graph_body(
                cfg_, kv, 1, Impl::KvExecMode::SINGLE_GPU,
                impl_->full_layer_ops.data(), cfg_.n_layers,
                impl_->ffn_sparsity_thresh, can_graph_greedy,
                graph_hot_logits,
                /*emit_hot_top2=*/false,
                /*capture_eagle_h=*/true, stream);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ref));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ex_ref, g_ref, nullptr, nullptr, 0));
            impl_->graph_kv_ptr = &kv;
        }
        SONIC_CUDA_CHECK(cudaGraphLaunch(ex_ref, stream));
        ++impl_->graph_hits;

        if (can_graph_greedy) {
            if (use_hot_lm) {
                impl_->resolve_hot_lm_cold_fallbacks(cfg_, 1, stream);
            }
            out.d_logits = nullptr;
            out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
            impl_->populate_eagle_h_result(out, 1);
            return Status::Ok();
        }

        if (graph_hot_logits) {
            impl_->populate_hot_logits_result(out, 1);
            return Status::Ok();
        }

        if (!impl_->full_output_on_vram) {
            impl_->run_offloaded_full_lm_head(cfg_, impl_->d_h_nextn.as<float>(),
                                              impl_->d_logits.as<float>(), 1, stream);
        }
        if (req.greedy_argmax_only) {
            kernels::argmax_single_to_gpu(impl_->d_logits.as<float>(), cfg_.n_vocab,
                                          impl_->d_lm_argmax_scratch.data(),
                                          impl_->d_greedy_ids.as<int32_t>(), nullptr, stream);
            out.d_logits = nullptr;
            out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
        } else {
            out.d_logits = impl_->d_logits.as<float>();
            out.d_greedy_ids = nullptr;
        }
        impl_->populate_eagle_h_result(out, 1);
        return Status::Ok();
    }

    // ------------------------------------------------------------------------
    // Fast Path 2: Multi-Token SpecTrie Verify (M = 2..32) CUDA Graph!
    // Require req.tree_masks != nullptr so arbitrary-length prefill tail chunks (M = 2..32)
    // run cleanly via the General Prefill path without leaking up to 31 x ~35 MiB CUDA Graphs!
    // ------------------------------------------------------------------------
    const bool can_verify_graph = (!no_cuda_graphs && M >= 2 && M <= kMuseMaxVerifyM && !req.is_batched_decode &&
                                   req.tree_masks != nullptr &&
                                   req.return_all_logits && req.tokens != nullptr &&
                                   req.d_raw_embeddings == nullptr && impl_->all_layers_on_vram &&
                                   !req.return_embeddings && !req.skip_logits);
    if (can_verify_graph) {
        if (impl_->griffin_scores_dirty) {
            impl_->refresh_griffin_indices(cfg_, stream);
        }
        const int full_logits_need = (can_graph_greedy || use_hot_lm_logits) ? 1 : M;
        const int hot_logits_need  = use_hot_lm_logits ? M : 0;
        impl_->ensure_scratch(cfg_, w_tok_embd_, M, M, full_logits_need, hot_logits_need);

        int32_t h_pos[kMuseMaxVerifyM];
        uint32_t h_mask[kMuseMaxVerifyM];
        const int32_t base_pos = req.start_pos;
        for (int i = 0; i < M; ++i) {
            h_pos[i]  = req.tree_depths ? (base_pos + req.tree_depths[i]) : (base_pos + i);
            h_mask[i] = req.tree_masks  ? req.tree_masks[i] : ((i == 31) ? 0xFFFFFFFFu : ((1u << (i + 1)) - 1u));
        }
        kv.set_seq_len(req.start_pos + M, stream);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), h_pos,
                                         static_cast<size_t>(M) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_base_pos.data(), &base_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tree_mask.data(), h_mask,
                                         static_cast<size_t>(M) * sizeof(uint32_t),
                                         cudaMemcpyHostToDevice, stream));

        st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_, req.tokens, nullptr, nullptr, M, stream);
        if (!st) return st;

        if (impl_->graph_kv_ptr != &kv) {
            impl_->destroy_cuda_graphs();
        }

        const bool graph_hot_logits = !can_graph_greedy && use_hot_lm_logits;
        cudaGraph_t& g_ref = can_graph_greedy ? impl_->verify_graphs_greedy[M] : impl_->verify_graphs[M];
        cudaGraphExec_t& ex_ref = can_graph_greedy ? impl_->verify_graph_greedy_execs[M] : impl_->verify_graph_execs[M];
        if (!ex_ref) {
            if (tight_vram) {
                // Free unused M=1 and opposite-mode verify graphs (plus self_spec_graph on M>=16 EAGLE/large trees);
                // keep same-mode M=8/M=16 pair unless SONIC_MUSE_SINGLE_VERIFY_GRAPH=1 forces strict 1-graph VRAM!
                if (impl_->decode_graph_exec) { cudaGraphExecDestroy(impl_->decode_graph_exec); impl_->decode_graph_exec = nullptr; }
                if (impl_->decode_graph) { cudaGraphDestroy(impl_->decode_graph); impl_->decode_graph = nullptr; }
                if (impl_->decode_graph_greedy_exec) { cudaGraphExecDestroy(impl_->decode_graph_greedy_exec); impl_->decode_graph_greedy_exec = nullptr; }
                if (impl_->decode_graph_greedy) { cudaGraphDestroy(impl_->decode_graph_greedy); impl_->decode_graph_greedy = nullptr; }
                if (M >= 16) {
                    if (impl_->self_spec_graph_exec) { cudaGraphExecDestroy(impl_->self_spec_graph_exec); impl_->self_spec_graph_exec = nullptr; }
                    if (impl_->self_spec_graph) { cudaGraphDestroy(impl_->self_spec_graph); impl_->self_spec_graph = nullptr; }
                }
                auto& opp_g  = can_graph_greedy ? impl_->verify_graphs : impl_->verify_graphs_greedy;
                auto& opp_ex = can_graph_greedy ? impl_->verify_graph_execs : impl_->verify_graph_greedy_execs;
                for (int om = 0; om <= kMuseMaxVerifyM; ++om) {
                    if (opp_ex[om]) { cudaGraphExecDestroy(opp_ex[om]); opp_ex[om] = nullptr; }
                    if (opp_g[om])  { cudaGraphDestroy(opp_g[om]);      opp_g[om]  = nullptr; }
                }
                if (env_flag_set_mg("SONIC_MUSE_SINGLE_VERIFY_GRAPH")) {
                    auto& same_g  = can_graph_greedy ? impl_->verify_graphs_greedy : impl_->verify_graphs;
                    auto& same_ex = can_graph_greedy ? impl_->verify_graph_greedy_execs : impl_->verify_graph_execs;
                    for (int om = 0; om <= kMuseMaxVerifyM; ++om) {
                        if (om == M) continue;
                        if (same_ex[om]) { cudaGraphExecDestroy(same_ex[om]); same_ex[om] = nullptr; }
                        if (same_g[om])  { cudaGraphDestroy(same_g[om]);      same_g[om]  = nullptr; }
                    }
                }
            }
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            // Always disable FFN sparsity during target verification so SpecDecode is 100% lossless!
            impl_->run_captured_graph_body(
                cfg_, kv, M, Impl::KvExecMode::VERIFY_GPU,
                impl_->full_layer_ops.data(), cfg_.n_layers,
                0.0f, can_graph_greedy,
                graph_hot_logits,
                /*emit_hot_top2=*/false,
                /*capture_eagle_h=*/true, stream);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ref));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ex_ref, g_ref, nullptr, nullptr, 0));
            impl_->graph_kv_ptr = &kv;
        }
        SONIC_CUDA_CHECK(cudaGraphLaunch(ex_ref, stream));
        ++impl_->graph_hits;

        if (can_graph_greedy) {
            if (use_hot_lm) {
                impl_->resolve_hot_lm_cold_fallbacks(cfg_, M, stream);
            }
            out.d_logits = nullptr;
            out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
            impl_->populate_eagle_h_result(out, M);
            return Status::Ok();
        }

        if (graph_hot_logits) {
            impl_->populate_hot_logits_result(out, M);
            return Status::Ok();
        }

        if (!impl_->full_output_on_vram) {
            impl_->run_offloaded_full_lm_head(cfg_, impl_->d_h_nextn.as<float>(),
                                              impl_->d_logits.as<float>(), M, stream);
        }
        if (req.greedy_argmax_only) {
            kernels::argmax_batch_gpu(impl_->d_logits.as<float>(), M, cfg_.n_vocab,
                                      impl_->d_greedy_ids.as<int32_t>(), impl_->d_lm_argmax_scratch.data(), stream);
            out.d_logits = nullptr;
            out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
        } else {
            out.d_logits = impl_->d_logits.as<float>();
            out.d_greedy_ids = nullptr;
        }
        impl_->populate_eagle_h_result(out, M);
        return Status::Ok();
    }

    // ------------------------------------------------------------------------
    // General Path: Prompt Prefill (sliced in 64-tok / 256-tok chunks -> low VRAM!),
    // Continuous Batched Multi-Sequence Decode, Tree Fallback, & Offloaded GGUF
    // ------------------------------------------------------------------------
    if (req.is_batched_decode && M <= kMuseMaxBatchB &&
        req.batch_positions && req.batch_kv_starts && req.batch_kv_lens) {
        const int n_out = req.return_all_logits ? M : 1;
        const int full_logits_need = (use_hot_lm || use_hot_lm_logits) ? 1 : n_out;
        const int hot_logits_need  = use_hot_lm_logits ? n_out : 0;
        impl_->ensure_scratch(cfg_, w_tok_embd_, M, n_out, full_logits_need, hot_logits_need);

        int32_t h_slots[kMuseMaxBatchB];
        for (int b = 0; b < M; ++b) {
            h_slots[b] = req.batch_kv_starts[b] + req.batch_positions[b];
        }
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), req.batch_positions,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_batch_kv_starts.data(), req.batch_kv_starts,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_batch_kv_slots.data(), h_slots,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_batch_kv_lens.data(), req.batch_kv_lens,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_, req.tokens,
                                               req.d_raw_embeddings, req.is_raw_embd_mask, M, stream);
        if (!st) return st;

        impl_->run_layers_body(cfg_, mem_, kv, M, 0, Impl::KvExecMode::BATCHED_GPU,
                               impl_->full_layer_ops.data(), cfg_.n_layers, 0.0f, stream,
                               impl_->d_h_low.as<float>(), impl_->d_h_mid.as<float>(), n_out, 0);

        const float* out_norm_w = static_cast<const float*>(mem_->get_gpu_ptr(impl_->w_output_norm, stream));
        kernels::rms_norm(impl_->d_hidden.as<float>(), out_norm_w, impl_->d_h_nextn.as<float>(),
                          n_out, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        if (use_hot_lm) {
            const bool hot_wht = impl_->has_wht64(impl_->w_hot_lm_weight);
            auto* q8_a = impl_->d_q8_a.as<kernels::BlockQ8_1>();
            if (hot_wht) {
                kernels::rms_norm_wht64_to_q8_1(impl_->d_hidden.as<float>(), out_norm_w, nullptr, q8_a,
                                                n_out, cfg_.n_embd, cfg_.rms_eps, true, stream);
            } else {
                kernels::quantize_f32_to_q8_1(impl_->d_h_nextn.as<float>(), q8_a, n_out, cfg_.n_embd, stream);
            }
            kernels::matmul_sonic_q2_lm_argmax(
                impl_->w_hot_lm_weight->gpu_ptr, impl_->fmt_of(impl_->w_hot_lm_weight),
                static_cast<const int32_t*>(impl_->w_hot_lm_ids->gpu_ptr), impl_->n_hot_lm,
                q8_a, impl_->d_greedy_ids.as<int32_t>(), impl_->d_hot_margins.as<float>(),
                impl_->d_lm_argmax_scratch.data(), n_out, cfg_.n_embd, stream);
            impl_->resolve_hot_lm_cold_fallbacks(cfg_, n_out, stream);
            out.d_logits = nullptr;
            out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
        } else if (use_hot_lm_logits) {
            impl_->run_hot_lm_logits(cfg_, impl_->d_hidden.as<float>(), impl_->d_h_nextn.as<float>(),
                                     out_norm_w, impl_->d_hot_logits.as<float>(), n_out, stream);
            impl_->populate_hot_logits_result(out, n_out);
            return Status::Ok();
        } else {
            if (impl_->full_output_on_vram) {
                impl_->run_vram_full_lm_head(cfg_, impl_->d_hidden.as<float>(), impl_->d_h_nextn.as<float>(),
                                             out_norm_w, impl_->d_logits.as<float>(), n_out, stream);
            } else {
                impl_->run_offloaded_full_lm_head(cfg_, impl_->d_h_nextn.as<float>(),
                                                  impl_->d_logits.as<float>(), n_out, stream);
            }
            if (req.greedy_argmax_only) {
                kernels::argmax_batch_gpu(impl_->d_logits.as<float>(), n_out, cfg_.n_vocab,
                                          impl_->d_greedy_ids.as<int32_t>(), impl_->d_lm_argmax_scratch.data(), stream);
                out.d_logits = nullptr;
                out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
            } else {
                out.d_logits = impl_->d_logits.as<float>();
                out.d_greedy_ids = nullptr;
            }
        }
        impl_->populate_eagle_h_result(out, n_out);
        return Status::Ok();
    }

    // Tree verification fallback when layers are offloaded (PINNED_RAM / NVME raw GGUF)
    if (req.tree_masks != nullptr && M <= kMuseMaxVerifyM) {
        if (impl_->griffin_scores_dirty) {
            impl_->refresh_griffin_indices(cfg_, stream);
        }
        const int n_out = req.return_all_logits ? M : 1;
        const int full_logits_need = (use_hot_lm || use_hot_lm_logits) ? 1 : n_out;
        const int hot_logits_need  = use_hot_lm_logits ? n_out : 0;
        impl_->ensure_scratch(cfg_, w_tok_embd_, M, n_out, full_logits_need, hot_logits_need);

        int32_t h_pos[kMuseMaxVerifyM];
        const int32_t base_pos = req.start_pos;
        for (int i = 0; i < M; ++i) {
            h_pos[i] = req.tree_depths ? (base_pos + req.tree_depths[i]) : (base_pos + i);
        }
        kv.set_seq_len(req.start_pos + M, stream);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), h_pos,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_base_pos.data(), &base_pos, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tree_mask.data(), req.tree_masks,
                                         static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_, req.tokens,
                                               req.d_raw_embeddings, req.is_raw_embd_mask, M, stream);
        if (!st) return st;

        const int tree_src_row = (n_out == M) ? 0 : (M - 1);
        impl_->run_layers_body(cfg_, mem_, kv, M, base_pos, Impl::KvExecMode::VERIFY_GPU,
                               impl_->full_layer_ops.data(), cfg_.n_layers, 0.0f, stream,
                               impl_->d_h_low.as<float>(), impl_->d_h_mid.as<float>(),
                               n_out, tree_src_row);

        const float* out_norm_w = static_cast<const float*>(mem_->get_gpu_ptr(impl_->w_output_norm, stream));
        const float* final_in = (n_out == M)
                                    ? impl_->d_hidden.as<float>()
                                    : (impl_->d_hidden.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd);
        kernels::rms_norm(final_in, out_norm_w, impl_->d_h_nextn.as<float>(),
                          n_out, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        if (use_hot_lm) {
            const bool hot_wht = impl_->has_wht64(impl_->w_hot_lm_weight);
            auto* q8_a = impl_->d_q8_a.as<kernels::BlockQ8_1>();
            if (hot_wht) {
                kernels::rms_norm_wht64_to_q8_1(final_in, out_norm_w, nullptr, q8_a,
                                                n_out, cfg_.n_embd, cfg_.rms_eps, true, stream);
            } else {
                kernels::quantize_f32_to_q8_1(impl_->d_h_nextn.as<float>(), q8_a, n_out, cfg_.n_embd, stream);
            }
            kernels::matmul_sonic_q2_lm_argmax(
                impl_->w_hot_lm_weight->gpu_ptr, impl_->fmt_of(impl_->w_hot_lm_weight),
                static_cast<const int32_t*>(impl_->w_hot_lm_ids->gpu_ptr), impl_->n_hot_lm,
                q8_a, impl_->d_greedy_ids.as<int32_t>(), impl_->d_hot_margins.as<float>(),
                impl_->d_lm_argmax_scratch.data(), n_out, cfg_.n_embd, stream);
            impl_->resolve_hot_lm_cold_fallbacks(cfg_, n_out, stream);
            out.d_logits = nullptr;
            out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
        } else if (use_hot_lm_logits) {
            impl_->run_hot_lm_logits(cfg_, final_in, impl_->d_h_nextn.as<float>(),
                                     out_norm_w, impl_->d_hot_logits.as<float>(), n_out, stream);
            impl_->populate_hot_logits_result(out, n_out);
            return Status::Ok();
        } else {
            if (impl_->full_output_on_vram) {
                impl_->run_vram_full_lm_head(cfg_, final_in, impl_->d_h_nextn.as<float>(),
                                             out_norm_w, impl_->d_logits.as<float>(), n_out, stream);
            } else {
                impl_->run_offloaded_full_lm_head(cfg_, impl_->d_h_nextn.as<float>(),
                                                  impl_->d_logits.as<float>(), n_out, stream);
            }
            if (req.greedy_argmax_only) {
                kernels::argmax_batch_gpu(impl_->d_logits.as<float>(), n_out, cfg_.n_vocab,
                                          impl_->d_greedy_ids.as<int32_t>(), impl_->d_lm_argmax_scratch.data(), stream);
                out.d_logits = nullptr;
                out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
            } else {
                out.d_logits = impl_->d_logits.as<float>();
                out.d_greedy_ids = nullptr;
            }
        }
        impl_->populate_eagle_h_result(out, n_out);
        return Status::Ok();
    }

    // Standard Prefill / Sequential Batch (64-tok chunk for .sonic keeps d_tok_arena <= 26 MiB and guarantees bit-exact chunk parity!)
    const int prefill_chunk = impl_->is_sonic_loaded ? 64 : kMusePrefillChunk;
    const bool all_h_out    = (req.return_all_logits || req.return_embeddings || req.return_all_hidden);
    const bool all_lm_out   = req.return_all_logits;
    const bool want_h_out   = (!req.skip_logits || all_h_out);
    const bool want_lm_head = (!req.skip_logits && !req.return_embeddings);
    const int total_h_rows  = want_h_out ? (all_h_out ? M : 1) : 0;
    const int total_lm_rows = want_lm_head ? (all_lm_out ? M : 1) : 0;
    const int full_logits_need = (!want_lm_head || use_hot_lm || use_hot_lm_logits) ? 1 : total_lm_rows;
    const int hot_logits_need  = (want_lm_head && use_hot_lm_logits) ? total_lm_rows : 0;
    const bool accum_griffin_prefill = impl_->griffin_enabled &&
                                       !impl_->cats_dynamic_mode &&
                                       !req.return_embeddings;
    impl_->ensure_scratch(cfg_, w_tok_embd_, std::min(M, prefill_chunk),
                          std::max(1, total_h_rows), full_logits_need, hot_logits_need);

    std::vector<int32_t> h_pos;
    for (int off = 0; off < M; off += prefill_chunk) {
        const int bm = std::min(prefill_chunk, M - off);
        const bool is_last_slice = (off + bm == M);
        const int slice_start_pos = req.start_pos + off;

        h_pos.resize(static_cast<size_t>(bm));
        for (int i = 0; i < bm; ++i) h_pos[static_cast<size_t>(i)] = slice_start_pos + i;
        SONIC_CUDA_CHECK(cudaMemcpyAsync(impl_->d_positions.data(), h_pos.data(),
                                         static_cast<size_t>(bm) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        kv.set_seq_len(slice_start_pos + bm, stream);

        const int32_t* slice_toks = req.tokens ? (req.tokens + off) : nullptr;
        const float* slice_raw_emb = req.d_raw_embeddings
                                         ? (req.d_raw_embeddings + static_cast<size_t>(off) * cfg_.n_embd)
                                         : nullptr;
        const uint8_t* slice_mask = req.is_raw_embd_mask ? (req.is_raw_embd_mask + off) : nullptr;

        st = impl_->gather_embeddings_and_lora(cfg_, mem_, w_tok_embd_, slice_toks,
                                               slice_raw_emb, slice_mask, bm, stream);
        if (!st) return st;

        const float eff_sp = (bm == 1 && !all_h_out)
                                 ? impl_->ffn_sparsity_thresh
                                 : 0.0f;
        const bool slice_want_h  = want_h_out && (all_h_out || is_last_slice);
        const int slice_h_rows   = all_h_out ? bm : 1;
        const int slice_src_row  = all_h_out ? 0 : (bm - 1);
        const int h_dst_row_off  = all_h_out ? off : 0;
        float* h_low_dst = slice_want_h
                               ? (impl_->d_h_low.as<float>() + static_cast<size_t>(h_dst_row_off) * cfg_.n_embd)
                               : nullptr;
        float* h_mid_dst = slice_want_h
                               ? (impl_->d_h_mid.as<float>() + static_cast<size_t>(h_dst_row_off) * cfg_.n_embd)
                               : nullptr;
        impl_->run_layers_body(cfg_, mem_, kv, bm, slice_start_pos, Impl::KvExecMode::PREFILL_HOST,
                               impl_->full_layer_ops.data(), cfg_.n_layers, eff_sp, stream,
                               h_low_dst, h_mid_dst, slice_want_h ? slice_h_rows : 0, slice_src_row,
                               accum_griffin_prefill);

        if (!slice_want_h) continue;

        const float* out_norm_w = static_cast<const float*>(mem_->get_gpu_ptr(impl_->w_output_norm, stream));
        const float* final_in = all_h_out
                                    ? impl_->d_hidden.as<float>()
                                    : (impl_->d_hidden.as<float>() + static_cast<size_t>(bm - 1) * cfg_.n_embd);
        float* h_nextn_dst = impl_->d_h_nextn.as<float>() + static_cast<size_t>(h_dst_row_off) * cfg_.n_embd;

        kernels::rms_norm(final_in, out_norm_w, h_nextn_dst,
                          slice_h_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

        const bool slice_want_lm = want_lm_head && (all_lm_out || is_last_slice);
        if (!slice_want_lm) continue;

        const int lm_rows    = all_lm_out ? bm : 1;
        const int lm_dst_off = all_lm_out ? off : 0;
        const float* lm_final_in = all_lm_out
                                       ? impl_->d_hidden.as<float>()
                                       : (impl_->d_hidden.as<float>() + static_cast<size_t>(bm - 1) * cfg_.n_embd);
        const float* lm_h_nextn = all_lm_out
                                      ? h_nextn_dst
                                      : (h_nextn_dst + static_cast<size_t>(all_h_out ? (bm - 1) : 0) * cfg_.n_embd);

        if (use_hot_lm) {
            const bool hot_wht = impl_->has_wht64(impl_->w_hot_lm_weight);
            auto* q8_a = impl_->d_q8_a.as<kernels::BlockQ8_1>();
            if (hot_wht) {
                kernels::rms_norm_wht64_to_q8_1(lm_final_in, out_norm_w, nullptr, q8_a,
                                                lm_rows, cfg_.n_embd, cfg_.rms_eps, true, stream);
            } else {
                kernels::quantize_f32_to_q8_1(lm_h_nextn, q8_a, lm_rows, cfg_.n_embd, stream);
            }
            kernels::matmul_sonic_q2_lm_argmax(
                impl_->w_hot_lm_weight->gpu_ptr, impl_->fmt_of(impl_->w_hot_lm_weight),
                static_cast<const int32_t*>(impl_->w_hot_lm_ids->gpu_ptr), impl_->n_hot_lm,
                q8_a,
                impl_->d_greedy_ids.as<int32_t>() + lm_dst_off,
                impl_->d_hot_margins.as<float>() + lm_dst_off,
                impl_->d_lm_argmax_scratch.data(), lm_rows, cfg_.n_embd, stream);
        } else if (use_hot_lm_logits) {
            float* hot_logits_dst = impl_->d_hot_logits.as<float>() +
                                    static_cast<size_t>(lm_dst_off) * static_cast<size_t>(impl_->n_hot_lm);
            impl_->run_hot_lm_logits(cfg_, lm_final_in, lm_h_nextn, out_norm_w,
                                     hot_logits_dst, lm_rows, stream);
        } else {
            float* logits_dst = impl_->d_logits.as<float>() + static_cast<size_t>(lm_dst_off) * cfg_.n_vocab;
            if (impl_->full_output_on_vram) {
                impl_->run_vram_full_lm_head(cfg_, lm_final_in, lm_h_nextn, out_norm_w, logits_dst, lm_rows, stream);
            } else {
                impl_->run_offloaded_full_lm_head(cfg_, lm_h_nextn, logits_dst, lm_rows, stream);
            }
        }
    }

    if (!req.skip_logits && impl_->griffin_scores_dirty) {
        impl_->refresh_griffin_indices(cfg_, stream);
    }

    if (!want_h_out) {
        return Status::Ok();
    }
    if (!want_lm_head) {
        impl_->populate_eagle_h_result(out, total_h_rows);
        return Status::Ok();
    }
    if (req.greedy_argmax_only) {
        if (use_hot_lm) {
            const float* lm_h_base = all_lm_out
                                         ? impl_->d_h_nextn.as<float>()
                                         : (impl_->d_h_nextn.as<float>() +
                                            static_cast<size_t>(all_h_out ? (M - 1) : 0) * cfg_.n_embd);
            impl_->resolve_hot_lm_cold_fallbacks(cfg_, total_lm_rows, stream, lm_h_base);
        } else {
            kernels::argmax_batch_gpu(impl_->d_logits.as<float>(), total_lm_rows, cfg_.n_vocab,
                                      impl_->d_greedy_ids.as<int32_t>(), impl_->d_lm_argmax_scratch.data(), stream);
        }
        out.d_logits = nullptr;
        out.d_greedy_ids = impl_->d_greedy_ids.as<int32_t>();
        impl_->populate_eagle_h_result(out, total_lm_rows);
        return Status::Ok();
    }
    if (use_hot_lm_logits) {
        impl_->populate_hot_logits_result(out, total_lm_rows);
        return Status::Ok();
    }
    out.d_logits = impl_->d_logits.as<float>();
    out.d_greedy_ids = nullptr;
    impl_->populate_eagle_h_result(out, total_lm_rows);
    return Status::Ok();
}

} // namespace sonic
