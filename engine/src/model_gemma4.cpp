#include "sonic/model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sonic {

namespace {

ModelArch parse_arch_name(const std::string& a) {
    if (a == "gemma4") return ModelArch::GEMMA4;
    if (a == "gemma4-assistant") return ModelArch::GEMMA4_ASSISTANT;
    if (a == "llama" || a == "LlamaForCausalLM") return ModelArch::LLAMA;
    if (a == "qwen2" || a == "Qwen2ForCausalLM") return ModelArch::QWEN2;
    if (a == "qwen3" || a == "qwen3moe" || a == "Qwen3ForCausalLM") return ModelArch::QWEN3;
    if (a == "mistral" || a == "MistralForCausalLM") return ModelArch::MISTRAL;
    if (a == "deepseek2" || a == "deepseek" || a == "DeepseekV2ForCausalLM" || a == "DeepseekV3ForCausalLM") {
        return ModelArch::DEEPSEEK;
    }
    return ModelArch::LLAMA;
}

} // namespace

ModelConfig parse_config_from_gguf(const GGUFFile& gguf) {
    ModelConfig cfg;
    cfg.arch_name = gguf.get_str("general.architecture", "llama");
    cfg.model_name = gguf.get_str("general.name", cfg.arch_name);
    cfg.arch = parse_arch_name(cfg.arch_name);

    const std::string p = cfg.arch_name + ".";
    cfg.n_layers    = static_cast<int>(gguf.get_u32(p + "block_count", 32));
    cfg.n_embd      = static_cast<int>(gguf.get_u32(p + "embedding_length", 2560));
    cfg.n_ff        = static_cast<int>(gguf.get_u32(p + "feed_forward_length", 10240));
    cfg.n_heads     = static_cast<int>(gguf.get_u32(p + "attention.head_count", 8));
    cfg.n_kv_heads  = static_cast<int>(gguf.get_u32(p + "attention.head_count_kv", static_cast<uint32_t>(cfg.n_heads)));
    cfg.max_context = static_cast<int>(gguf.get_u32(p + "context_length", 8192));
    cfg.rms_eps     = gguf.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_freq_base     = gguf.get_f32(p + "rope.freq_base", 1000000.0f);
    cfg.rope_freq_base_swa = gguf.get_f32(p + "rope.freq_base_swa", 10000.0f);
    cfg.final_logit_softcapping = gguf.get_f32(p + "final_logit_softcapping", 0.0f);

    cfg.head_dim = static_cast<int>(gguf.get_u32(p + "attention.key_length",
                                                 static_cast<uint32_t>(cfg.n_embd / std::max(1, cfg.n_heads))));
    cfg.head_dim_swa = static_cast<int>(gguf.get_u32(p + "attention.key_length_swa",
                                                     static_cast<uint32_t>(cfg.head_dim)));
    cfg.rope_dim     = static_cast<int>(gguf.get_u32(p + "rope.dimension_count", static_cast<uint32_t>(cfg.head_dim)));
    cfg.rope_dim_swa = static_cast<int>(gguf.get_u32(p + "rope.dimension_count_swa", static_cast<uint32_t>(cfg.head_dim_swa)));

    cfg.swa_window       = static_cast<int>(gguf.get_u32(p + "attention.sliding_window", 0));
    cfg.shared_kv_layers = static_cast<int>(gguf.get_u32(p + "attention.shared_kv_layers", 0));
    cfg.n_embd_per_layer = static_cast<int>(gguf.get_u32(p + "embedding_length_per_layer_input", 0));
    cfg.n_experts        = static_cast<int>(gguf.get_u32(p + "expert_count", 0));
    cfg.n_experts_used   = static_cast<int>(gguf.get_u32(p + "expert_used_count", 0));
    cfg.n_ff_exp         = static_cast<int>(gguf.get_u32(p + "expert_feed_forward_length", static_cast<uint32_t>(cfg.n_ff)));

    if (const auto* tok = gguf.find_tensor("token_embd.weight")) {
        cfg.n_vocab = static_cast<int>(tok->dims[1]);
    } else if (const auto* kv = gguf.find_kv("tokenizer.ggml.tokens")) {
        cfg.n_vocab = static_cast<int>(kv->arr_str.size());
    }

    if (const auto* pat = gguf.find_kv(p + "attention.sliding_window_pattern")) {
        cfg.is_swa = pat->arr_bool;
    }
    if (static_cast<int>(cfg.is_swa.size()) != cfg.n_layers) {
        cfg.is_swa.assign(cfg.n_layers, false);
    }

    cfg.kv_source.resize(cfg.n_layers);
    const int n_kv_from_start = cfg.n_layers - cfg.shared_kv_layers;
    for (int il = 0; il < cfg.n_layers; ++il) {
        if (il < n_kv_from_start || cfg.shared_kv_layers <= 0) {
            cfg.kv_source[il] = il;
        } else {
            // Gemma 4 shared KV rule: share last KV-owning layer of same SWA type
            cfg.kv_source[il] = n_kv_from_start - (cfg.is_swa[il] ? 2 : 1);
        }
    }

    if (cfg.arch == ModelArch::GEMMA4 || cfg.arch == ModelArch::GEMMA4_ASSISTANT) {
        cfg.attn_scale = 1.0f;
        cfg.use_geglu = true;
        cfg.neox_rope = true;
        cfg.scale_embeddings = true;
        cfg.tie_word_embeddings = true;
    } else {
        cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        cfg.use_geglu = false;
        cfg.neox_rope = (cfg.arch == ModelArch::QWEN2 || cfg.arch == ModelArch::QWEN3);
        cfg.scale_embeddings = false;
        cfg.tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);
    }

    return cfg;
}

ModelConfig parse_config_from_safetensors(const SafetensorsModel& st) {
    ModelConfig cfg;
    const auto& j = st.config();
    std::string mtype = j.at("model_type").as_string("llama");
    if (j.at("architectures").is_array() && !j.at("architectures").as_array().empty()) {
        cfg.arch_name = j.at("architectures").as_array()[0].as_string(mtype);
    } else {
        cfg.arch_name = mtype;
    }
    cfg.model_name = cfg.arch_name;
    cfg.arch = parse_arch_name(mtype);

    cfg.n_layers    = static_cast<int>(j.at("num_hidden_layers").as_i64(32));
    cfg.n_embd      = static_cast<int>(j.at("hidden_size").as_i64(2560));
    cfg.n_ff        = static_cast<int>(j.at("intermediate_size").as_i64(10240));
    cfg.n_heads     = static_cast<int>(j.at("num_attention_heads").as_i64(8));
    cfg.n_kv_heads  = static_cast<int>(j.at("num_key_value_heads").as_i64(cfg.n_heads));
    cfg.n_vocab     = static_cast<int>(j.at("vocab_size").as_i64(32000));
    cfg.max_context = static_cast<int>(j.at("max_position_embeddings").as_i64(8192));
    cfg.rms_eps     = static_cast<float>(j.at("rms_norm_eps").as_double(1e-6));
    cfg.rope_freq_base = static_cast<float>(j.at("rope_theta").as_double(1000000.0));
    cfg.head_dim    = static_cast<int>(j.at("head_dim").as_i64(cfg.n_embd / std::max(1, cfg.n_heads)));
    cfg.head_dim_swa = cfg.head_dim;
    cfg.rope_dim = cfg.head_dim;
    cfg.rope_dim_swa = cfg.head_dim;
    cfg.tie_word_embeddings = j.at("tie_word_embeddings").as_bool(false);
    cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    cfg.is_swa.assign(cfg.n_layers, false);
    cfg.kv_source.resize(cfg.n_layers);
    for (int i = 0; i < cfg.n_layers; ++i) cfg.kv_source[i] = i;
    return cfg;
}

std::unique_ptr<InferenceModel> create_model_for_arch(ModelArch arch) {
    if (arch == ModelArch::GEMMA4) {
        return std::make_unique<Gemma4Model>();
    }
    return std::make_unique<GenericTransformerModel>();
}

// ============================================================================
// Gemma4Model Implementation
// ============================================================================

KVCacheConfig Gemma4Model::build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const {
    KVCacheConfig kv;
    kv.n_layers = cfg_.n_layers;
    kv.n_kv_heads = cfg_.n_kv_heads;
    kv.head_dim_global = cfg_.head_dim;
    kv.head_dim_swa = cfg_.head_dim_swa;
    kv.swa_window = cfg_.swa_window;
    kv.max_context = std::min(max_ctx, cfg_.max_context);
    kv.page_tokens = 16;
    kv.dtype = kv_dtype;
    kv.tier_mode = tier;
    kv.is_swa = cfg_.is_swa;
    kv.kv_source = cfg_.kv_source;
    return kv;
}

void Gemma4Model::destroy_cuda_graph() {
    if (decode_graph_exec_) {
        cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
        cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
    if (verify_graph_exec_) {
        cudaGraphExecDestroy(verify_graph_exec_);
        verify_graph_exec_ = nullptr;
    }
    if (verify_graph_) {
        cudaGraphDestroy(verify_graph_);
        verify_graph_ = nullptr;
    }
    if (tail_graph_exec_) {
        cudaGraphExecDestroy(tail_graph_exec_);
        tail_graph_exec_ = nullptr;
    }
    if (tail_graph_) {
        cudaGraphDestroy(tail_graph_);
        tail_graph_ = nullptr;
    }
    verify_graph_m_ = 0;
    graph_kv_ptr_ = nullptr;
}

void Gemma4Model::unload() {
    destroy_cuda_graph();
    cublas_.destroy();
    layers_.clear();
    w_tok_embd_ = nullptr;
    w_output_ = nullptr;
    w_output_norm_ = nullptr;
    w_rope_freqs_ = nullptr;
    w_ple_tok_embd_ = nullptr;
    w_ple_model_proj_ = nullptr;
    w_ple_proj_norm_ = nullptr;
    d_tok_ids_.free();
    d_positions_.free();
    d_hidden_.free();
    d_norm_.free();
    d_q_.free();
    d_k_.free();
    d_v_.free();
    d_attn_out_.free();
    d_proj_out_.free();
    d_ffn_gate_.free();
    d_ffn_up_.free();
    d_ple_raw_.free();
    d_ple_tok_.free();
    d_ple_proj_.free();
    d_ple_all_.free();
    d_ple_gate_.free();
    d_h_nextn_.free();
    d_logits_.free();
    d_split_kv_.free();
    d_f16_w_scratch_.free();
    d_f16_x_scratch_.free();
    d_f16_y_scratch_.free();
    d_q8_x_.free();
    scratch_max_tok_ = 0;
    scratch_max_out_ = 0;
    cuda_graph_hits_ = 0;
    mem_ = nullptr;
}

Status Gemma4Model::load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) {
    unload();
    cfg_ = parse_config_from_gguf(gguf);
    if (cfg_.arch != ModelArch::GEMMA4) {
        return Status::Error(1, "Gemma4Model received non-gemma4 GGUF: " + cfg_.arch_name);
    }
    mem_ = &mem;
    cublas_.create();

    uint32_t file_id = 0;
    Status st = mem.register_file(gguf.path(), file_id);
    if (!st) return st;

    auto load_t = [&](const std::string& name, bool required, bool sparse_offload) -> ManagedTensor* {
        const TensorMeta* tm = gguf.find_tensor(name);
        if (!tm) {
            if (required) {
                throw std::runtime_error("Missing required Gemma 4 tensor: " + name);
            }
            return nullptr;
        }
        ManagedTensor* handle = nullptr;
        Status s = mem.register_tensor(*tm, file_id, gguf.tensor_data(*tm), sparse_offload, &handle);
        if (!s) {
            throw std::runtime_error(s.message);
        }
        return handle;
    };

    try {
        // Register tiny norms and compute weights FIRST so they always get VRAM priority!
        w_output_norm_ = load_t("output_norm.weight", true, false);
        w_rope_freqs_  = load_t("rope_freqs.weight", false, false);
        w_tok_embd_    = load_t("token_embd.weight", true, false);
        w_output_      = load_t("output.weight", false, false);
        if (!w_output_) w_output_ = w_tok_embd_;

        if (cfg_.n_embd_per_layer > 0) {
            w_ple_model_proj_ = load_t("per_layer_model_proj.weight", true, false);
            w_ple_proj_norm_  = load_t("per_layer_proj_norm.weight", true, false);
        }

        layers_.resize(cfg_.n_layers);
        for (int i = 0; i < cfg_.n_layers; ++i) {
            auto& lw = layers_[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            const bool owns_kv = (cfg_.kv_source[i] == i);

            lw.attn_norm       = load_t(p + "attn_norm.weight", true, false);
            lw.wq              = load_t(p + "attn_q.weight", true, false);
            lw.wk              = load_t(p + "attn_k.weight", owns_kv, false);
            lw.wv              = load_t(p + "attn_v.weight", false, false);
            lw.wo              = load_t(p + "attn_output.weight", true, false);
            lw.attn_q_norm     = load_t(p + "attn_q_norm.weight", true, false);
            lw.attn_k_norm     = load_t(p + "attn_k_norm.weight", owns_kv, false);
            lw.post_attn_norm  = load_t(p + "post_attention_norm.weight", true, false);

            lw.ffn_norm        = load_t(p + "ffn_norm.weight", true, false);
            lw.ffn_gate        = load_t(p + "ffn_gate.weight", true, false);
            lw.ffn_up          = load_t(p + "ffn_up.weight", true, false);
            lw.ffn_down        = load_t(p + "ffn_down.weight", true, false);
            lw.post_ffw_norm   = load_t(p + "post_ffw_norm.weight", true, false);

            if (cfg_.n_embd_per_layer > 0) {
                lw.ple_inp_gate  = load_t(p + "inp_gate.weight", true, false);
                lw.ple_proj      = load_t(p + "proj.weight", true, false);
                lw.ple_post_norm = load_t(p + "post_norm.weight", true, false);
            }
            lw.layer_out_scale = load_t(p + "layer_output_scale.weight", false, false);
        }

        // Register massive 2.3 GB PLE lookup table LAST with sparse_offload=true!
        // In AUTO/GPU_RAM it lands in pinned RAM; in GPU_NVME/GPU_RAM_NVME it streams directly from NVMe!
        if (cfg_.n_embd_per_layer > 0) {
            w_ple_tok_embd_ = load_t("per_layer_token_embd.weight", true, true);
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(2, e.what());
    }

    // Check if all compute weights (everything except PLE table) are resident in VRAM -> enables CUDA Graph decode!
    all_compute_on_vram_ = (w_tok_embd_->tier == TensorTier::VRAM &&
                            w_output_->tier == TensorTier::VRAM &&
                            w_output_norm_->tier == TensorTier::VRAM &&
                            (!w_ple_model_proj_ || w_ple_model_proj_->tier == TensorTier::VRAM));
    for (const auto& lw : layers_) {
        if (lw.wq->tier != TensorTier::VRAM || lw.wo->tier != TensorTier::VRAM ||
            lw.ffn_gate->tier != TensorTier::VRAM || lw.ffn_up->tier != TensorTier::VRAM ||
            lw.ffn_down->tier != TensorTier::VRAM) {
            all_compute_on_vram_ = false;
            break;
        }
    }

    // Pre-allocate 56 MiB F16 scratch for Q6_K ffn_down (52.4 MiB) & Tensor Core prefill attention,
    // and size activation scratch for CHUNK=1024 upfront so CUDA Graphs never resize/recapture!
    d_f16_w_scratch_.allocate(56ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(24ULL * 1024 * 1024);
    d_f16_y_scratch_.allocate(16ULL * 1024 * 1024);
    ensure_scratch(1024, 8);

    // Warm up cuBLAS Tensor Core path once so first prefill pays zero JIT/init latency
    {
        const __half ha = __float2half(1.0f), hb = __float2half(0.0f);
        cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     256, 512, 256, &ha,
                     d_f16_w_scratch_.data(), CUDA_R_16F, 256,
                     d_f16_x_scratch_.data(), CUDA_R_16F, 256,
                     &hb, d_f16_y_scratch_.data(), CUDA_R_16F, 256,
                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cudaDeviceSynchronize();
    }

    return Status::Ok();
}

Status Gemma4Model::load_safetensors(const SafetensorsModel& /*st*/, TieredMemoryManager& /*mem*/) {
    return Status::Error(1, "Gemma 4 safetensors loading is handled via GenericTransformerModel or GGUF");
}

void Gemma4Model::ensure_scratch(int max_tokens, int max_out) {
    if (max_tokens <= scratch_max_tok_ && max_out <= scratch_max_out_) return;

    // Resizing device buffers invalidates any captured CUDA Graph pointers
    destroy_cuda_graph();

    scratch_max_tok_ = std::max(scratch_max_tok_, max_tokens);
    scratch_max_out_ = std::max(scratch_max_out_, max_out);

    const size_t M = static_cast<size_t>(scratch_max_tok_);
    const size_t Mout = static_cast<size_t>(scratch_max_out_);
    const int max_hd = std::max(cfg_.head_dim, cfg_.head_dim_swa);
    const size_t max_q_dim  = static_cast<size_t>(cfg_.n_heads) * max_hd;
    const size_t max_kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * max_hd;

    d_tok_ids_.allocate(M * sizeof(int32_t));
    d_positions_.allocate(M * sizeof(int32_t));
    d_hidden_.allocate(M * cfg_.n_embd * sizeof(float));
    d_norm_.allocate(M * cfg_.n_embd * sizeof(float));
    d_q_.allocate(M * max_q_dim * sizeof(float));
    d_k_.allocate(M * max_kv_dim * sizeof(float));
    d_v_.allocate(M * max_kv_dim * sizeof(float));
    d_attn_out_.allocate(M * max_q_dim * sizeof(float));
    d_proj_out_.allocate(M * cfg_.n_embd * sizeof(float));
    d_ffn_gate_.allocate(M * cfg_.n_ff * sizeof(float));
    d_ffn_up_.allocate(M * cfg_.n_ff * sizeof(float));

    if (cfg_.n_embd_per_layer > 0) {
        const size_t ple_dim = static_cast<size_t>(cfg_.n_layers) * cfg_.n_embd_per_layer;
        const size_t row_bytes = w_ple_tok_embd_
                                     ? tensor_nbytes(w_ple_tok_embd_->meta.dtype, w_ple_tok_embd_->meta.dims[0])
                                     : ple_dim * 2;
        d_ple_raw_.allocate(M * row_bytes);
        d_ple_tok_.allocate(M * ple_dim * sizeof(float));
        d_ple_proj_.allocate(M * ple_dim * sizeof(float));
        d_ple_all_.allocate(M * ple_dim * sizeof(float));
        d_ple_gate_.allocate(M * cfg_.n_embd_per_layer * sizeof(float));
    }

    d_h_nextn_.allocate(Mout * cfg_.n_embd * sizeof(float));
    d_logits_.allocate(Mout * cfg_.n_vocab * sizeof(float));
    d_split_kv_.allocate(static_cast<size_t>(cfg_.n_heads) * 8 * (max_hd + 2) * sizeof(float));
    const size_t max_k = static_cast<size_t>(std::max({cfg_.n_embd, cfg_.n_ff, static_cast<int>(max_q_dim)}));
    d_q8_x_.allocate(M * (max_k / 32) * sizeof(kernels::BlockQ8_1));
}

void Gemma4Model::run_single_decode_body(PagedKVCache& kv, cudaStream_t stream) {
    kernels::MatmulWorkspace ws{};
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);
    auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();

    const float embd_scale = std::sqrt(static_cast<float>(cfg_.n_embd));
    const int d_ple = cfg_.n_embd_per_layer;

    // 1. Token embedding lookup (from d_tok_ids_[0])
    kernels::get_rows_f32(w_tok_embd_->gpu_ptr, w_tok_embd_->meta.dtype,
                          d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                          1, cfg_.n_embd, embd_scale, stream);

    // 2. Per-Layer Embeddings (PLE)
    if (d_ple > 0 && w_ple_tok_embd_) {
        const int ple_total = cfg_.n_layers * d_ple;
        const float tok_ple_scale = std::sqrt(static_cast<float>(d_ple)) / std::sqrt(2.0f);
        kernels::dequant_rows_f32(d_ple_raw_.data(), w_ple_tok_embd_->meta.dtype,
                                  d_ple_tok_.as<float>(), 1, ple_total, tok_ple_scale, stream);

        kernels::matmul(w_ple_model_proj_->gpu_ptr, w_ple_model_proj_->meta.dtype,
                        d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                        1, ple_total, cfg_.n_embd, ws, stream);

        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        const float proj_scale = 1.0f / std::sqrt(2.0f);
        kernels::rms_norm(d_ple_proj_.as<float>(),
                          static_cast<const float*>(w_ple_proj_norm_->gpu_ptr),
                          d_ple_proj_.as<float>(),
                          cfg_.n_layers, d_ple, proj_eps, proj_scale, stream);

        kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_tok_.as<float>(),
                                           d_ple_all_.as<float>(), 1, cfg_.n_layers, d_ple, stream);
    }

    const float* rope_freqs_ptr = w_rope_freqs_ ? static_cast<const float*>(w_rope_freqs_->gpu_ptr) : nullptr;

    // 3. All 42 Transformer Layers (Fused RMSNorm->Q8_1 + sm_89 DP4A + Fused GateUpGeGLU!)
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        // Fused Pre-attention RMSNorm -> Q8_1 (reused across Q, K, V!)
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                  nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);

        // Q projection (DP4A Q8_1) + Q norm + RoPE
        kernels::matmul_q8_1(lw.wq->gpu_ptr, lw.wq->meta.dtype, q8, d_q_.as<float>(),
                             1, q_dim, cfg_.n_embd, stream);
        kernels::rms_norm(d_q_.as<float>(),
                          static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                          d_q_.as<float>(), cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
        kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                              is_swa ? nullptr : rope_freqs_ptr,
                              1, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);

        if (owns_kv) {
            kernels::matmul_q8_1(lw.wk->gpu_ptr, lw.wk->meta.dtype, q8, d_k_.as<float>(),
                                 1, kv_dim, cfg_.n_embd, stream);
            if (lw.wv) {
                kernels::matmul_q8_1(lw.wv->gpu_ptr, lw.wv->meta.dtype, q8, d_v_.as<float>(),
                                     1, kv_dim, cfg_.n_embd, stream);
            } else {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                 static_cast<size_t>(kv_dim) * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
            }
            kernels::rms_norm(d_k_.as<float>(),
                              static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                              d_k_.as<float>(), cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rms_norm(d_v_.as<float>(), nullptr,
                              d_v_.as<float>(), cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  1, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);

            kv.append_kv_single_gpu(il, d_k_.as<float>(), d_v_.as<float>(),
                                    d_positions_.as<int32_t>(), stream);
        }

        // Split-KV FlashDecoding (scale = 1.0f for Gemma 4)
        kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                     d_split_kv_.as<float>(), kv.d_seq_len(),
                                     cfg_.n_heads, cfg_.attn_scale, stream);

        // Output proj (DP4A Q8_1) + fused post_attention_norm + residual
        kernels::matmul(lw.wo->gpu_ptr, lw.wo->meta.dtype,
                        d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                        1, cfg_.n_embd, q_dim, ws, stream);
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
                                       d_hidden_.as<float>(), nullptr,
                                       1, cfg_.n_embd, cfg_.rms_eps, stream);

        // FFN: Fused RMSNorm->Q8_1 + Fused Gate+Up+GeGLU (Q4_K DP4A) + Down (DP4A) + fused post_ffw_norm + residual!
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.ffn_norm->gpu_ptr),
                                  nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        if (lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
            kernels::matmul_gate_up_geglu_q4_k_q8_1(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, d_ffn_gate_.as<float>(), 1, cfg_.n_ff, cfg_.n_embd, stream);
        } else {
            kernels::matmul_q8_1(lw.ffn_gate->gpu_ptr, lw.ffn_gate->meta.dtype, q8, d_ffn_gate_.as<float>(),
                                 1, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::matmul_q8_1(lw.ffn_up->gpu_ptr, lw.ffn_up->meta.dtype, q8, d_ffn_up_.as<float>(),
                                 1, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                               d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
        }
        kernels::matmul(lw.ffn_down->gpu_ptr, lw.ffn_down->meta.dtype,
                        d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                        1, cfg_.n_embd, cfg_.n_ff, ws, stream);
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                                       d_hidden_.as<float>(),
                                       (d_ple > 0 && lw.ple_inp_gate) ? nullptr :
                                       (lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr),
                                       1, cfg_.n_embd, cfg_.rms_eps, stream);

        // PLE residual block + fused ple_post_norm + residual + layer_output_scale!
        if (d_ple > 0 && lw.ple_inp_gate) {
            kernels::matmul(lw.ple_inp_gate->gpu_ptr, lw.ple_inp_gate->meta.dtype,
                            d_hidden_.as<float>(), d_ple_gate_.as<float>(),
                            1, d_ple, cfg_.n_embd, ws, stream);
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(), d_ple, stream);
            const float* ple_il = d_ple_all_.as<float>() + static_cast<size_t>(il) * d_ple;
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(), d_ple, stream);
            kernels::matmul(lw.ple_proj->gpu_ptr, lw.ple_proj->meta.dtype,
                            d_ple_gate_.as<float>(), d_proj_out_.as<float>(),
                            1, cfg_.n_embd, d_ple, ws, stream);
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                                           d_hidden_.as<float>(),
                                           lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                                           1, cfg_.n_embd, cfg_.rms_eps, stream);
        }
    }

    // 4. Fused Final output norm -> h_nextn (F32 for MTP) + Q8_1 (for 262k Q6_K LM Head!)
    kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                              static_cast<const float*>(w_output_norm_->gpu_ptr),
                              d_h_nextn_.as<float>(), q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);

    // 5. LM Head (DP4A Q6_K x Q8_1) + Final Logit Softcap (30 * tanh(x / 30))
    if (w_output_->meta.dtype == DType::Q6_K || w_output_->meta.dtype == DType::Q4_K) {
        kernels::matmul_q8_1(w_output_->gpu_ptr, w_output_->meta.dtype,
                             q8, d_logits_.as<float>(), 1, cfg_.n_vocab, cfg_.n_embd, stream);
    } else {
        kernels::matmul(w_output_->gpu_ptr, w_output_->meta.dtype,
                        d_h_nextn_.as<float>(), d_logits_.as<float>(),
                        1, cfg_.n_vocab, cfg_.n_embd, ws, stream);
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels::softcap_f32(d_logits_.as<float>(), cfg_.final_logit_softcapping, cfg_.n_vocab, stream);
    }
}

void Gemma4Model::run_verify_batch_body(PagedKVCache& kv, int M, cudaStream_t stream) {
    kernels::MatmulWorkspace ws{};
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);
    auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();

    const float embd_scale = std::sqrt(static_cast<float>(cfg_.n_embd));
    const int d_ple = cfg_.n_embd_per_layer;

    // 1. Token embeddings for all M tokens
    kernels::get_rows_f32(w_tok_embd_->gpu_ptr, w_tok_embd_->meta.dtype,
                          d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                          M, cfg_.n_embd, embd_scale, stream);

    // 2. Per-Layer Embeddings (PLE) for all M tokens
    if (d_ple > 0 && w_ple_tok_embd_) {
        const int ple_total = cfg_.n_layers * d_ple;
        const float tok_ple_scale = std::sqrt(static_cast<float>(d_ple)) / std::sqrt(2.0f);
        kernels::dequant_rows_f32(d_ple_raw_.data(), w_ple_tok_embd_->meta.dtype,
                                  d_ple_tok_.as<float>(), M, ple_total, tok_ple_scale, stream);

        kernels::matmul(w_ple_model_proj_->gpu_ptr, w_ple_model_proj_->meta.dtype,
                        d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                        M, ple_total, cfg_.n_embd, ws, stream);

        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        kernels::rms_norm(d_ple_proj_.as<float>(),
                          static_cast<const float*>(w_ple_proj_norm_->gpu_ptr),
                          d_ple_proj_.as<float>(),
                          M * cfg_.n_layers, d_ple, proj_eps, 1.0f / std::sqrt(2.0f), stream);

        kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_tok_.as<float>(),
                                           d_ple_all_.as<float>(), M, cfg_.n_layers, d_ple, stream);
    }

    const float* rope_freqs_ptr = w_rope_freqs_ ? static_cast<const float*>(w_rope_freqs_->gpu_ptr) : nullptr;

    // 3. All 42 layers in a SINGLE CUDA Graph using single-weight-read DP4A M=5 GEMM!
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                  nullptr, q8, M, cfg_.n_embd, cfg_.rms_eps, stream);

        kernels::matmul_q8_1(lw.wq->gpu_ptr, lw.wq->meta.dtype, q8, d_q_.as<float>(),
                             M, q_dim, cfg_.n_embd, stream);
        kernels::rms_norm(d_q_.as<float>(),
                          static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                          d_q_.as<float>(), M * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
        kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                              is_swa ? nullptr : rope_freqs_ptr,
                              M, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);

        if (owns_kv) {
            kernels::matmul_q8_1(lw.wk->gpu_ptr, lw.wk->meta.dtype, q8, d_k_.as<float>(),
                                 M, kv_dim, cfg_.n_embd, stream);
            if (lw.wv) {
                kernels::matmul_q8_1(lw.wv->gpu_ptr, lw.wv->meta.dtype, q8, d_v_.as<float>(),
                                     M, kv_dim, cfg_.n_embd, stream);
            } else {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                 static_cast<size_t>(M) * kv_dim * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
            }
            kernels::rms_norm(d_k_.as<float>(),
                              static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                              d_k_.as<float>(), M * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rms_norm(d_v_.as<float>(), nullptr,
                              d_v_.as<float>(), M * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  M, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);

            kv.append_kv_gpu_pos(il, d_k_.as<float>(), d_v_.as<float>(),
                                 d_positions_.as<int32_t>(), M, stream);
        }

        // GPU-pos causal FlashAttention for all M verification tokens!
        kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         0, M, cfg_.n_heads, cfg_.attn_scale, stream,
                                         nullptr, d_positions_.as<int32_t>());

        kernels::matmul(lw.wo->gpu_ptr, lw.wo->meta.dtype,
                        d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                        M, cfg_.n_embd, q_dim, ws, stream);
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
                                       d_hidden_.as<float>(), nullptr,
                                       M, cfg_.n_embd, cfg_.rms_eps, stream);

        // FFN: Fused RMSNorm->Q8_1 + Fused Gate+Up+GeGLU DP4A + Down DP4A!
        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.ffn_norm->gpu_ptr),
                                  nullptr, q8, M, cfg_.n_embd, cfg_.rms_eps, stream);
        if (lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
            kernels::matmul_gate_up_geglu_q4_k_q8_1(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, d_ffn_gate_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, stream);
        } else {
            kernels::matmul_q8_1(lw.ffn_gate->gpu_ptr, lw.ffn_gate->meta.dtype, q8, d_ffn_gate_.as<float>(),
                                 M, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::matmul_q8_1(lw.ffn_up->gpu_ptr, lw.ffn_up->meta.dtype, q8, d_ffn_up_.as<float>(),
                                 M, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                               d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
        }
        kernels::matmul(lw.ffn_down->gpu_ptr, lw.ffn_down->meta.dtype,
                        d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                        M, cfg_.n_embd, cfg_.n_ff, ws, stream);
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                                       d_hidden_.as<float>(),
                                       (d_ple > 0 && lw.ple_inp_gate) ? nullptr :
                                       (lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr),
                                       M, cfg_.n_embd, cfg_.rms_eps, stream);

        // PLE residual block + fused ple_post_norm + residual + layer_output_scale!
        if (d_ple > 0 && lw.ple_inp_gate) {
            kernels::matmul(lw.ple_inp_gate->gpu_ptr, lw.ple_inp_gate->meta.dtype,
                            d_hidden_.as<float>(), d_ple_gate_.as<float>(),
                            M, d_ple, cfg_.n_embd, ws, stream);
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(),
                                   static_cast<int64_t>(M) * d_ple, stream);
            const float* ple_il = d_ple_all_.as<float>() + static_cast<size_t>(il) * M * d_ple;
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(),
                             static_cast<int64_t>(M) * d_ple, stream);
            kernels::matmul(lw.ple_proj->gpu_ptr, lw.ple_proj->meta.dtype,
                            d_ple_gate_.as<float>(), d_proj_out_.as<float>(),
                            M, cfg_.n_embd, d_ple, ws, stream);
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                                           d_hidden_.as<float>(),
                                           lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                                           M, cfg_.n_embd, cfg_.rms_eps, stream);
        }
    }

    // 4. Fused Final Norm -> h_nextn + Q8_1
    kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                              static_cast<const float*>(w_output_norm_->gpu_ptr),
                              d_h_nextn_.as<float>(), q8, M, cfg_.n_embd, cfg_.rms_eps, stream);

    // 5. Batched LM Head (single-weight-read DP4A Q6_K!) + Softcap
    if (w_output_->meta.dtype == DType::Q6_K || w_output_->meta.dtype == DType::Q4_K) {
        kernels::matmul_q8_1(w_output_->gpu_ptr, w_output_->meta.dtype,
                             q8, d_logits_.as<float>(), M, cfg_.n_vocab, cfg_.n_embd, stream);
    } else {
        kernels::matmul(w_output_->gpu_ptr, w_output_->meta.dtype,
                        d_h_nextn_.as<float>(), d_logits_.as<float>(),
                        M, cfg_.n_vocab, cfg_.n_embd, ws, stream);
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels::softcap_f32(d_logits_.as<float>(), cfg_.final_logit_softcapping,
                             static_cast<int64_t>(M) * cfg_.n_vocab, stream);
    }
}

// CUDA Graph body for pruned shared-KV tail layers (24..41) + output_norm + 262k LM Head at end of prefill!
// Eliminates 328 un-graphed WDDM kernel launches AND uses 32-block Split-KV FlashDecoding on every tail layer!
void Gemma4Model::run_pruned_tail_body(PagedKVCache& kv, cudaStream_t stream) {
    kernels::MatmulWorkspace ws{};
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);
    auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();

    const int n_kv_from_start = cfg_.n_layers - cfg_.shared_kv_layers;
    const int d_ple = cfg_.n_embd_per_layer;
    const float* rope_freqs_ptr = w_rope_freqs_ ? static_cast<const float*>(w_rope_freqs_->gpu_ptr) : nullptr;

    for (int il = n_kv_from_start; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;

        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.attn_norm->gpu_ptr),
                                  nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        kernels::matmul_q8_1(lw.wq->gpu_ptr, lw.wq->meta.dtype, q8, d_q_.as<float>(),
                             1, q_dim, cfg_.n_embd, stream);
        kernels::rms_norm(d_q_.as<float>(),
                          static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                          d_q_.as<float>(), cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
        kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                              is_swa ? nullptr : rope_freqs_ptr,
                              1, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);

        kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                     d_split_kv_.as<float>(), kv.d_seq_len(),
                                     cfg_.n_heads, cfg_.attn_scale, stream);

        kernels::matmul(lw.wo->gpu_ptr, lw.wo->meta.dtype,
                        d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                        1, cfg_.n_embd, q_dim, ws, stream);
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
                                       d_hidden_.as<float>(), nullptr,
                                       1, cfg_.n_embd, cfg_.rms_eps, stream);

        kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                  static_cast<const float*>(lw.ffn_norm->gpu_ptr),
                                  nullptr, q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        if (lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
            kernels::matmul_gate_up_geglu_q4_k_q8_1(
                lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr,
                q8, d_ffn_gate_.as<float>(), 1, cfg_.n_ff, cfg_.n_embd, stream);
        } else {
            kernels::matmul_q8_1(lw.ffn_gate->gpu_ptr, lw.ffn_gate->meta.dtype, q8, d_ffn_gate_.as<float>(),
                                 1, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::matmul_q8_1(lw.ffn_up->gpu_ptr, lw.ffn_up->meta.dtype, q8, d_ffn_up_.as<float>(),
                                 1, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                               d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
        }
        kernels::matmul(lw.ffn_down->gpu_ptr, lw.ffn_down->meta.dtype,
                        d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                        1, cfg_.n_embd, cfg_.n_ff, ws, stream);
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                                       d_hidden_.as<float>(),
                                       (d_ple > 0 && lw.ple_inp_gate) ? nullptr :
                                       (lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr),
                                       1, cfg_.n_embd, cfg_.rms_eps, stream);

        if (d_ple > 0 && lw.ple_inp_gate) {
            kernels::matmul(lw.ple_inp_gate->gpu_ptr, lw.ple_inp_gate->meta.dtype,
                            d_hidden_.as<float>(), d_ple_gate_.as<float>(),
                            1, d_ple, cfg_.n_embd, ws, stream);
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(), d_ple, stream);
            const float* ple_il = d_ple_tok_.as<float>() + static_cast<size_t>(il - n_kv_from_start) * d_ple;
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(), d_ple, stream);
            kernels::matmul(lw.ple_proj->gpu_ptr, lw.ple_proj->meta.dtype,
                            d_ple_gate_.as<float>(), d_proj_out_.as<float>(),
                            1, cfg_.n_embd, d_ple, ws, stream);
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                                           d_hidden_.as<float>(),
                                           lw.layer_out_scale ? static_cast<const float*>(lw.layer_out_scale->gpu_ptr) : nullptr,
                                           1, cfg_.n_embd, cfg_.rms_eps, stream);
        }
    }

    kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                              static_cast<const float*>(w_output_norm_->gpu_ptr),
                              d_h_nextn_.as<float>(), q8, 1, cfg_.n_embd, cfg_.rms_eps, stream);
    if (w_output_->meta.dtype == DType::Q6_K || w_output_->meta.dtype == DType::Q4_K) {
        kernels::matmul_q8_1(w_output_->gpu_ptr, w_output_->meta.dtype,
                             q8, d_logits_.as<float>(), 1, cfg_.n_vocab, cfg_.n_embd, stream);
    } else {
        kernels::matmul(w_output_->gpu_ptr, w_output_->meta.dtype,
                        d_h_nextn_.as<float>(), d_logits_.as<float>(),
                        1, cfg_.n_vocab, cfg_.n_embd, ws, stream);
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels::softcap_f32(d_logits_.as<float>(), cfg_.final_logit_softcapping, cfg_.n_vocab, stream);
    }
}

Status Gemma4Model::forward(const ForwardRequest& req,
                            PagedKVCache& kv,
                            cudaStream_t stream,
                            ForwardResult& out) {
    if (req.n_tokens <= 0) return Status::Error(1, "forward called with n_tokens <= 0");
    Status st = kv.ensure_positions(req.start_pos, req.n_tokens, stream);
    if (!st) return st;

    const int M = req.n_tokens;
    const int n_out = req.return_all_logits ? M : 1;
    ensure_scratch(M, n_out);

    // Fast path: single-token decode with CUDA Graph capture/replay!
    const bool can_use_graph = (M == 1 && req.tokens != nullptr && req.d_raw_embeddings == nullptr &&
                                all_compute_on_vram_ && !req.return_embeddings);

    if (can_use_graph) {
        const int32_t tok = req.tokens[0];
        const int32_t pos = req.start_pos;
        kv.set_seq_len(pos + 1, stream);

        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (cfg_.n_embd_per_layer > 0 && w_ple_tok_embd_) {
            Status gs = mem_->gather_raw_rows_to_gpu(w_ple_tok_embd_, &tok, 1, d_ple_raw_.data(), stream);
            if (!gs) return gs;
        }

        if (graph_kv_ptr_ != &kv) {
            destroy_cuda_graph();
        }

        if (!decode_graph_exec_) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_single_decode_body(kv, stream);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &decode_graph_));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
            graph_kv_ptr_ = &kv;
        }

        SONIC_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream));
        ++cuda_graph_hits_;

        out.d_logits = d_logits_.as<float>();
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = 1;
        return Status::Ok();
    }

    // Fast path 2: Multi-token MTP verify batch (M = 2..8, return_all_logits) via CUDA Graph!
    const bool can_use_verify_graph = (M >= 2 && M <= 8 && req.return_all_logits &&
                                       req.tokens != nullptr && req.d_raw_embeddings == nullptr &&
                                       all_compute_on_vram_ && !req.return_embeddings);
    if (can_use_verify_graph) {
        std::vector<int32_t> h_pos(M);
        for (int i = 0; i < M; ++i) h_pos[i] = req.start_pos + i;
        kv.set_seq_len(req.start_pos + M, stream);

        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), req.tokens,
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), h_pos.data(),
                                         static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (cfg_.n_embd_per_layer > 0 && w_ple_tok_embd_) {
            Status gs = mem_->gather_raw_rows_to_gpu(w_ple_tok_embd_, req.tokens, M, d_ple_raw_.data(), stream);
            if (!gs) return gs;
        }

        if (graph_kv_ptr_ != &kv || verify_graph_m_ != M) {
            if (verify_graph_exec_) { cudaGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
            if (verify_graph_) { cudaGraphDestroy(verify_graph_); verify_graph_ = nullptr; }
            verify_graph_m_ = 0;
        }

        if (!verify_graph_exec_) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_verify_batch_body(kv, M, stream);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &verify_graph_));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&verify_graph_exec_, verify_graph_, nullptr, nullptr, 0));
            graph_kv_ptr_ = &kv;
            verify_graph_m_ = M;
        }

        SONIC_CUDA_CHECK(cudaGraphLaunch(verify_graph_exec_, stream));
        ++cuda_graph_hits_;

        out.d_logits = d_logits_.as<float>();
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = M;
        return Status::Ok();
    }

    // General path: Prefill / Multimodal / Batched MTP Verification / Offloaded Layers
    std::vector<int32_t> h_pos(M);
    for (int i = 0; i < M; ++i) h_pos[i] = req.start_pos + i;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), h_pos.data(),
                                     static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    kv.set_seq_len(req.start_pos + M, stream);

    const float embd_scale = std::sqrt(static_cast<float>(cfg_.n_embd));
    if (req.d_raw_embeddings && !req.tokens) {
        // Pure multimodal embedding batch (NO sqrt(2560) scaling!)
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_hidden_.data(), req.d_raw_embeddings,
                                         static_cast<size_t>(M) * cfg_.n_embd * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream));
    } else if (req.tokens) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), req.tokens,
                                         static_cast<size_t>(M) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        void* tok_ptr = mem_->get_gpu_ptr(w_tok_embd_, stream);
        kernels::get_rows_f32(tok_ptr, w_tok_embd_->meta.dtype,
                              d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                              M, cfg_.n_embd, embd_scale, stream);
        // Overlay any multimodal embedding rows if mixed batch
        if (req.d_raw_embeddings && req.is_raw_embd_mask) {
            for (int i = 0; i < M; ++i) {
                if (req.is_raw_embd_mask[i]) {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(
                        d_hidden_.as<float>() + static_cast<size_t>(i) * cfg_.n_embd,
                        req.d_raw_embeddings + static_cast<size_t>(i) * cfg_.n_embd,
                        static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    kernels::MatmulWorkspace ws;
    ws.cublas = cublas_.get();
    ws.f16_weight_scratch = d_f16_w_scratch_.data();
    ws.f16_weight_scratch_bytes = d_f16_w_scratch_.size();
    ws.f16_input_scratch = d_f16_x_scratch_.data();
    ws.f16_input_scratch_bytes = d_f16_x_scratch_.size();
    ws.f16_output_scratch = d_f16_y_scratch_.data();
    ws.f16_output_scratch_bytes = d_f16_y_scratch_.size();
    ws.q8_1_scratch = d_q8_x_.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = d_q8_x_.size() / sizeof(kernels::BlockQ8_1);

    // Prefill Row Pruning: layers 24..41 never write to KV cache, so prune non-output prompt rows!
    const int n_kv_from_start = cfg_.n_layers - cfg_.shared_kv_layers;
    const bool prune_shared = (M > 1 && !req.return_all_logits && !req.return_embeddings &&
                               cfg_.shared_kv_layers > 0 && n_kv_from_start > 0 && n_kv_from_start < cfg_.n_layers);
    const bool skip_shared_layers = (req.skip_logits && !req.return_all_logits && !req.return_embeddings &&
                                     cfg_.shared_kv_layers > 0 && n_kv_from_start > 0 && n_kv_from_start < cfg_.n_layers);
    const int active_layers = skip_shared_layers ? n_kv_from_start : cfg_.n_layers;

    const int d_ple = cfg_.n_embd_per_layer;
    if (d_ple > 0 && w_ple_tok_embd_) {
        std::vector<int32_t> ple_ids(M, 0); // Multimodal rows use padding token ID 0
        if (req.tokens) {
            for (int i = 0; i < M; ++i) {
                ple_ids[i] = (req.is_raw_embd_mask && req.is_raw_embd_mask[i]) ? 0 : req.tokens[i];
            }
        }
        Status gs = mem_->gather_raw_rows_to_gpu(w_ple_tok_embd_, ple_ids.data(), M, d_ple_raw_.data(), stream);
        if (!gs) return gs;

        const int ple_total = cfg_.n_layers * d_ple;
        const float tok_ple_scale = std::sqrt(static_cast<float>(d_ple)) / std::sqrt(2.0f);
        kernels::dequant_rows_f32(d_ple_raw_.data(), w_ple_tok_embd_->meta.dtype,
                                  d_ple_tok_.as<float>(), M, ple_total, tok_ple_scale, stream);

        void* proj_w = mem_->get_gpu_ptr(w_ple_model_proj_, stream);
        void* pnorm_w = mem_->get_gpu_ptr(w_ple_proj_norm_, stream);
        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        const float proj_scale = 1.0f / std::sqrt(2.0f);

        if ((skip_shared_layers || prune_shared) && M >= 32 &&
            d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * 2) {
            // Compute per_layer_model_proj ONLY for layers 0..23 across all M tokens (43% FLOP cut!)
            // using 60 TFLOP/s CUBLAS_COMPUTE_16F!
            const int kv_ple_dim = n_kv_from_start * d_ple;
            kernels::cast_f32_to_f16(d_hidden_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(M) * cfg_.n_embd, stream);
            // Write [M, kv_ple_dim] into d_ple_proj_ (contiguous for layers 0..23!)
            kernels::matmul_f16_prefill(proj_w, w_ple_model_proj_->meta.dtype,
                                        d_f16_x_scratch_.data(), d_ple_proj_.data(), false,
                                        M, kv_ple_dim, cfg_.n_embd, ws, stream);
            kernels::rms_norm(d_ple_proj_.as<float>(), static_cast<const float*>(pnorm_w),
                              d_ple_proj_.as<float>(), M * n_kv_from_start, d_ple,
                              proj_eps, proj_scale, stream);
            // Copy layers 0..23 of d_ple_tok_ [M, 42*d_ple] -> compact [M, 24*d_ple] in d_ple_all_?
            // Simpler: combine directly for layers 0..23 using 2D strided copy or compact d_ple_tok_!
            // Actually cudaMemcpy2DAsync extracts [M, kv_ple_dim] cleanly in <0.02 ms!
            SONIC_CUDA_CHECK(cudaMemcpy2DAsync(
                d_ple_all_.data(), static_cast<size_t>(kv_ple_dim) * sizeof(float),
                d_ple_tok_.data(), static_cast<size_t>(ple_total) * sizeof(float),
                static_cast<size_t>(kv_ple_dim) * sizeof(float), static_cast<size_t>(M),
                cudaMemcpyDeviceToDevice, stream));
            // Reuse d_ple_tok_ for final token's layers 24..41 BEFORE overwriting d_ple_all_!
            if (!skip_shared_layers) {
                const int rem_layers = cfg_.n_layers - n_kv_from_start;
                const int rem_dim = rem_layers * d_ple;
                const size_t w_row_bytes = tensor_nbytes(w_ple_model_proj_->meta.dtype, static_cast<uint64_t>(cfg_.n_embd));
                const void* proj_w_rem = static_cast<const uint8_t*>(proj_w) + static_cast<size_t>(kv_ple_dim) * w_row_bytes;
                float* last_proj_dst = d_ple_proj_.as<float>() + static_cast<size_t>(M) * kv_ple_dim;
                kernels::matmul(proj_w_rem, w_ple_model_proj_->meta.dtype,
                                d_hidden_.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd,
                                last_proj_dst, 1, rem_dim, cfg_.n_embd, ws, stream);
                kernels::rms_norm(last_proj_dst, static_cast<const float*>(pnorm_w),
                                  last_proj_dst, rem_layers, d_ple, proj_eps, proj_scale, stream);
                // Add d_ple_tok_[M-1, kv_ple_dim..ple_total) into last_proj_dst -> store at d_ple_tok_[0..rem_dim)
                const float* last_tok_rem = d_ple_tok_.as<float>() + static_cast<size_t>(M - 1) * ple_total + kv_ple_dim;
                kernels::add_f32(last_proj_dst, last_tok_rem, d_ple_tok_.as<float>(), rem_dim, stream);
            }
            // Transpose layers 0..23: d_ple_proj_ [M, 24*d_ple] + d_ple_all_ [M, 24*d_ple] -> d_ple_all_?
            // Note: ple_combine_and_transpose cannot alias src & dst; use d_ple_tok_ + offset or d_ffn_up_ (M*10240 >= M*6144)!
            kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_all_.as<float>(),
                                               d_ffn_up_.as<float>(), M, n_kv_from_start, d_ple, stream);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_ple_all_.data(), d_ffn_up_.data(),
                                             static_cast<size_t>(M) * kv_ple_dim * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream));
        } else {
            if (M >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * 2) {
                kernels::cast_f32_to_f16(d_hidden_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(M) * cfg_.n_embd, stream);
                kernels::matmul_f16_prefill(proj_w, w_ple_model_proj_->meta.dtype,
                                            d_f16_x_scratch_.data(), d_ple_proj_.data(), false,
                                            M, ple_total, cfg_.n_embd, ws, stream);
            } else {
                kernels::matmul(proj_w, w_ple_model_proj_->meta.dtype,
                                d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                                M, ple_total, cfg_.n_embd, ws, stream);
            }
            kernels::rms_norm(d_ple_proj_.as<float>(), static_cast<const float*>(pnorm_w),
                              d_ple_proj_.as<float>(), M * cfg_.n_layers, d_ple,
                              proj_eps, proj_scale, stream);
            kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_tok_.as<float>(),
                                               d_ple_all_.as<float>(), M, cfg_.n_layers, d_ple, stream);
        }
    }

    const bool ple_pruned_layout = (d_ple > 0 && w_ple_tok_embd_ && (skip_shared_layers || prune_shared) &&
                                    M >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * 2);

    const float* rope_freqs_ptr = w_rope_freqs_
                                      ? static_cast<const float*>(mem_->get_gpu_ptr(w_rope_freqs_, stream))
                                      : nullptr;

    int cur_rows = M;
    int cur_start_pos = req.start_pos;
    int ple_tok_offset = 0;

    for (int il = 0; il < active_layers; ++il) {
        // Lookahead prefetch for next layer if offloaded
        if (il + 1 < cfg_.n_layers && layers_[il + 1].wq->tier != TensorTier::VRAM) {
            mem_->prefetch_async(layers_[il + 1].wq);
        }

        if (prune_shared && il == n_kv_from_start) {
            // Keep only the final token row (index M - 1) for layers 24..41 (~40% prefill FLOP reduction!)
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                d_hidden_.data(),
                d_hidden_.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd,
                static_cast<size_t>(cfg_.n_embd) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
            const int32_t last_pos = req.start_pos + M - 1;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                d_positions_.data(), &last_pos, sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));

            // Fast CUDA Graph path for pruned tail layers 24..41 + output_norm + 262k LM Head!
            if (all_compute_on_vram_ && ple_pruned_layout) {
                if (graph_kv_ptr_ != &kv) {
                    destroy_cuda_graph();
                }
                if (!tail_graph_exec_) {
                    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
                    SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                    run_pruned_tail_body(kv, stream);
                    SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &tail_graph_));
                    SONIC_CUDA_CHECK(cudaGraphInstantiate(&tail_graph_exec_, tail_graph_, nullptr, nullptr, 0));
                    graph_kv_ptr_ = &kv;
                }
                SONIC_CUDA_CHECK(cudaGraphLaunch(tail_graph_exec_, stream));
                ++cuda_graph_hits_;
                out.d_logits = d_logits_.as<float>();
                out.d_h_nextn = d_h_nextn_.as<float>();
                out.n_out = 1;
                return Status::Ok();
            }

            cur_rows = 1;
            cur_start_pos = last_pos;
            ple_tok_offset = M - 1;
        }

        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        if (cur_rows <= 8 && lw.wq->meta.dtype == DType::Q4_K &&
            (!owns_kv || (lw.wk->meta.dtype == DType::Q4_K && (!lw.wv || lw.wv->meta.dtype == DType::Q6_K || lw.wv->meta.dtype == DType::Q4_K)))) {
            auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                      nullptr, q8, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            kernels::matmul_q8_1(mem_->get_gpu_ptr(lw.wq, stream), lw.wq->meta.dtype,
                                 q8, d_q_.as<float>(), cur_rows, q_dim, cfg_.n_embd, stream);
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                kernels::matmul_q8_1(mem_->get_gpu_ptr(lw.wk, stream), lw.wk->meta.dtype,
                                     q8, d_k_.as<float>(), cur_rows, kv_dim, cfg_.n_embd, stream);
                if (lw.wv) {
                    kernels::matmul_q8_1(mem_->get_gpu_ptr(lw.wv, stream), lw.wv->meta.dtype,
                                         q8, d_v_.as<float>(), cur_rows, kv_dim, cfg_.n_embd, stream);
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * cfg_.n_embd * 2) {
            kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                     static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                                     d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.wq, stream), lw.wq->meta.dtype,
                                        d_f16_x_scratch_.data(), d_q_.data(), false,
                                        cur_rows, q_dim, cfg_.n_embd, ws, stream);
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.wk, stream), lw.wk->meta.dtype,
                                            d_f16_x_scratch_.data(), d_k_.data(), false,
                                            cur_rows, kv_dim, cfg_.n_embd, ws, stream);
                if (lw.wv) {
                    kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.wv, stream), lw.wv->meta.dtype,
                                                d_f16_x_scratch_.data(), d_v_.data(), false,
                                                cur_rows, kv_dim, cfg_.n_embd, ws, stream);
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        } else {
            kernels::rms_norm(d_hidden_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                              d_norm_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.wq, stream), lw.wq->meta.dtype,
                            d_norm_.as<float>(), d_q_.as<float>(),
                            cur_rows, q_dim, cfg_.n_embd, ws, stream);
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_q_norm, stream)),
                              d_q_.as<float>(), cur_rows * cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                                  is_swa ? nullptr : rope_freqs_ptr,
                                  cur_rows, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);
            if (owns_kv) {
                kernels::matmul(mem_->get_gpu_ptr(lw.wk, stream), lw.wk->meta.dtype,
                                d_norm_.as<float>(), d_k_.as<float>(),
                                cur_rows, kv_dim, cfg_.n_embd, ws, stream);
                if (lw.wv) {
                    kernels::matmul(mem_->get_gpu_ptr(lw.wv, stream), lw.wv->meta.dtype,
                                    d_norm_.as<float>(), d_v_.as<float>(),
                                    cur_rows, kv_dim, cfg_.n_embd, ws, stream);
                } else {
                    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                     static_cast<size_t>(cur_rows) * kv_dim * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, stream));
                }
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_k_norm, stream)),
                                  d_k_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rms_norm(d_v_.as<float>(), nullptr,
                                  d_v_.as<float>(), cur_rows * cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(),
                                      is_swa ? nullptr : rope_freqs_ptr,
                                      cur_rows, cfg_.n_kv_heads, hd, rdim, fbase, true, 0, stream);
                kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), cur_start_pos, cur_rows, stream);
            }
        }

        kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         cur_start_pos, cur_rows, cfg_.n_heads, cfg_.attn_scale, stream, &ws);

        if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * q_dim * 2) {
            kernels::cast_f32_to_f16(d_attn_out_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(cur_rows) * q_dim, stream);
            kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.wo, stream), lw.wo->meta.dtype,
                                        d_f16_x_scratch_.data(), d_proj_out_.data(), false,
                                        cur_rows, cfg_.n_embd, q_dim, ws, stream);
        } else {
            kernels::matmul(mem_->get_gpu_ptr(lw.wo, stream), lw.wo->meta.dtype,
                            d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                            cur_rows, cfg_.n_embd, q_dim, ws, stream);
        }
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                                       d_hidden_.as<float>(), nullptr,
                                       cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);

        // FFN: Pure 60 TFLOP/s CUBLAS_COMPUTE_16F FP16 pipeline for prefill (M >= 32) & Fused DP4A for M <= 8!
        if (cur_rows <= 8 && lw.ffn_gate->meta.dtype == DType::Q4_K && lw.ffn_up->meta.dtype == DType::Q4_K) {
            auto* q8 = d_q8_x_.as<kernels::BlockQ8_1>();
            kernels::rms_norm_to_q8_1(d_hidden_.as<float>(),
                                      static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                      nullptr, q8, cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            kernels::matmul_gate_up_geglu_q4_k_q8_1(
                mem_->get_gpu_ptr(lw.ffn_gate, stream),
                mem_->get_gpu_ptr(lw.ffn_up, stream),
                q8, d_ffn_gate_.as<float>(), cur_rows, cfg_.n_ff, cfg_.n_embd, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_down, stream), lw.ffn_down->meta.dtype,
                            d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                            cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream);
        } else if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * cfg_.n_embd * 2) {
            kernels::rms_norm_to_f16(d_hidden_.as<float>(),
                                     static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                                     d_f16_x_scratch_.data(), cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
            kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.ffn_gate, stream), lw.ffn_gate->meta.dtype,
                                        d_f16_x_scratch_.data(), d_ffn_gate_.data(), true,
                                        cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream);
            kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.ffn_up, stream), lw.ffn_up->meta.dtype,
                                        d_f16_x_scratch_.data(), d_ffn_up_.data(), true,
                                        cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream);
            kernels::geglu_f16(d_ffn_gate_.data(), d_ffn_up_.data(), d_ffn_gate_.data(),
                               static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
            kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.ffn_down, stream), lw.ffn_down->meta.dtype,
                                        d_ffn_gate_.data(), d_proj_out_.data(), false,
                                        cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream);
        } else {
            kernels::rms_norm(d_hidden_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                              d_norm_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_gate, stream), lw.ffn_gate->meta.dtype,
                            d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                            cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_up, stream), lw.ffn_up->meta.dtype,
                            d_norm_.as<float>(), d_ffn_up_.as<float>(),
                            cur_rows, cfg_.n_ff, cfg_.n_embd, ws, stream);
            kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                               d_ffn_gate_.as<float>(), static_cast<int64_t>(cur_rows) * cfg_.n_ff, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_down, stream), lw.ffn_down->meta.dtype,
                            d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                            cur_rows, cfg_.n_embd, cfg_.n_ff, ws, stream);
        }
        kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                       static_cast<const float*>(mem_->get_gpu_ptr(lw.post_ffw_norm, stream)),
                                       d_hidden_.as<float>(),
                                       (d_ple > 0 && lw.ple_inp_gate) ? nullptr :
                                       (lw.layer_out_scale ? static_cast<const float*>(mem_->get_gpu_ptr(lw.layer_out_scale, stream)) : nullptr),
                                       cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);

        // PLE + fused ple_post_norm + residual + layer_output_scale
        if (d_ple > 0 && lw.ple_inp_gate) {
            if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * cfg_.n_embd * 2) {
                kernels::cast_f32_to_f16(d_hidden_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);
                kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.ple_inp_gate, stream), lw.ple_inp_gate->meta.dtype,
                                            d_f16_x_scratch_.data(), d_ple_gate_.data(), false,
                                            cur_rows, d_ple, cfg_.n_embd, ws, stream);
            } else {
                kernels::matmul(mem_->get_gpu_ptr(lw.ple_inp_gate, stream), lw.ple_inp_gate->meta.dtype,
                                d_hidden_.as<float>(), d_ple_gate_.as<float>(),
                                cur_rows, d_ple, cfg_.n_embd, ws, stream);
            }
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(),
                                   static_cast<int64_t>(cur_rows) * d_ple, stream);
            const float* ple_il = (ple_pruned_layout && il >= n_kv_from_start)
                                      ? (d_ple_tok_.as<float>() + static_cast<size_t>(il - n_kv_from_start) * d_ple)
                                      : (d_ple_all_.as<float>() + (static_cast<size_t>(il) * M + ple_tok_offset) * d_ple);
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(),
                             static_cast<int64_t>(cur_rows) * d_ple, stream);
            if (cur_rows >= 32 && d_f16_x_scratch_.size() >= static_cast<size_t>(cur_rows) * d_ple * 2) {
                kernels::cast_f32_to_f16(d_ple_gate_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(cur_rows) * d_ple, stream);
                kernels::matmul_f16_prefill(mem_->get_gpu_ptr(lw.ple_proj, stream), lw.ple_proj->meta.dtype,
                                            d_f16_x_scratch_.data(), d_proj_out_.data(), false,
                                            cur_rows, cfg_.n_embd, d_ple, ws, stream);
            } else {
                kernels::matmul(mem_->get_gpu_ptr(lw.ple_proj, stream), lw.ple_proj->meta.dtype,
                                d_ple_gate_.as<float>(), d_proj_out_.as<float>(),
                                cur_rows, cfg_.n_embd, d_ple, ws, stream);
            }
            kernels::rms_norm_residual_add(d_proj_out_.as<float>(),
                                           static_cast<const float*>(mem_->get_gpu_ptr(lw.ple_post_norm, stream)),
                                           d_hidden_.as<float>(),
                                           lw.layer_out_scale ? static_cast<const float*>(mem_->get_gpu_ptr(lw.layer_out_scale, stream)) : nullptr,
                                           cur_rows, cfg_.n_embd, cfg_.rms_eps, stream);
        }
    }

    if (skip_shared_layers) {
        out.d_logits = nullptr;
        out.d_h_nextn = nullptr;
        out.n_out = 0;
        return Status::Ok();
    }

    const float* final_in = d_hidden_.as<float>();
    int out_rows = cur_rows;
    if (!req.return_all_logits && !req.return_embeddings && cur_rows > 1) {
        final_in = d_hidden_.as<float>() + static_cast<size_t>(cur_rows - 1) * cfg_.n_embd;
        out_rows = 1;
    }

    kernels::rms_norm(final_in,
                      static_cast<const float*>(mem_->get_gpu_ptr(w_output_norm_, stream)),
                      d_h_nextn_.as<float>(), out_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

    if (!req.return_embeddings) {
        kernels::matmul(mem_->get_gpu_ptr(w_output_, stream), w_output_->meta.dtype,
                        d_h_nextn_.as<float>(), d_logits_.as<float>(),
                        out_rows, cfg_.n_vocab, cfg_.n_embd, ws, stream);
        if (cfg_.final_logit_softcapping > 0.0f) {
            kernels::softcap_f32(d_logits_.as<float>(), cfg_.final_logit_softcapping,
                                 static_cast<int64_t>(out_rows) * cfg_.n_vocab, stream);
        }
    }

    out.d_logits = d_logits_.as<float>();
    out.d_h_nextn = d_h_nextn_.as<float>();
    out.n_out = out_rows;
    return Status::Ok();
}

} // namespace sonic
