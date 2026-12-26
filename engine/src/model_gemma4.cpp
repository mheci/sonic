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

    // Pre-allocate decode scratch + 64 MiB cuBLAS F16 weight scratch for blazing fast prefill
    d_f16_w_scratch_.allocate(64ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(16ULL * 1024 * 1024);
    ensure_scratch(64, 8);

    // Warm up cuBLAS Tensor Core path once so first prefill pays zero JIT/init latency
    {
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas_.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     16, 16, 16, &alpha,
                     d_f16_w_scratch_.data(), CUDA_R_16F, 16,
                     d_f16_x_scratch_.data(), CUDA_R_16F, 16,
                     &beta, d_hidden_.data(), CUDA_R_32F, 16,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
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
}

void Gemma4Model::run_single_decode_body(PagedKVCache& kv, cudaStream_t stream) {
    kernels::MatmulWorkspace ws{};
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

    // 3. All 42 Transformer Layers
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool is_swa = cfg_.is_swa[il];
        const bool owns_kv = (cfg_.kv_source[il] == il);
        const int hd = is_swa ? cfg_.head_dim_swa : cfg_.head_dim;
        const int rdim = is_swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float fbase = is_swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const int q_dim = cfg_.n_heads * hd;
        const int kv_dim = cfg_.n_kv_heads * hd;

        // Pre-attention RMSNorm
        kernels::rms_norm(d_hidden_.as<float>(),
                          static_cast<const float*>(lw.attn_norm->gpu_ptr),
                          d_norm_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

        // Q projection + Q norm + RoPE
        kernels::matmul(lw.wq->gpu_ptr, lw.wq->meta.dtype,
                        d_norm_.as<float>(), d_q_.as<float>(),
                        1, q_dim, cfg_.n_embd, ws, stream);
        kernels::rms_norm(d_q_.as<float>(),
                          static_cast<const float*>(lw.attn_q_norm->gpu_ptr),
                          d_q_.as<float>(), cfg_.n_heads, hd, cfg_.rms_eps, 1.0f, stream);
        kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(),
                              is_swa ? nullptr : rope_freqs_ptr,
                              1, cfg_.n_heads, hd, rdim, fbase, true, 0, stream);

        if (owns_kv) {
            kernels::matmul(lw.wk->gpu_ptr, lw.wk->meta.dtype,
                            d_norm_.as<float>(), d_k_.as<float>(),
                            1, kv_dim, cfg_.n_embd, ws, stream);
            if (lw.wv) {
                kernels::matmul(lw.wv->gpu_ptr, lw.wv->meta.dtype,
                                d_norm_.as<float>(), d_v_.as<float>(),
                                1, kv_dim, cfg_.n_embd, ws, stream);
            } else {
                SONIC_CUDA_CHECK(cudaMemcpyAsync(d_v_.data(), d_k_.data(),
                                                 static_cast<size_t>(kv_dim) * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, stream));
            }
            kernels::rms_norm(d_k_.as<float>(),
                              static_cast<const float*>(lw.attn_k_norm->gpu_ptr),
                              d_k_.as<float>(), cfg_.n_kv_heads, hd, cfg_.rms_eps, 1.0f, stream);
            // Parameter-free V-norm!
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

        // Output proj + post_attention_norm + residual
        kernels::matmul(lw.wo->gpu_ptr, lw.wo->meta.dtype,
                        d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                        1, cfg_.n_embd, q_dim, ws, stream);
        kernels::rms_norm(d_proj_out_.as<float>(),
                          static_cast<const float*>(lw.post_attn_norm->gpu_ptr),
                          d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                         d_hidden_.as<float>(), cfg_.n_embd, stream);

        // FFN (GeGLU)
        kernels::rms_norm(d_hidden_.as<float>(),
                          static_cast<const float*>(lw.ffn_norm->gpu_ptr),
                          d_norm_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        kernels::matmul(lw.ffn_gate->gpu_ptr, lw.ffn_gate->meta.dtype,
                        d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                        1, cfg_.n_ff, cfg_.n_embd, ws, stream);
        kernels::matmul(lw.ffn_up->gpu_ptr, lw.ffn_up->meta.dtype,
                        d_norm_.as<float>(), d_ffn_up_.as<float>(),
                        1, cfg_.n_ff, cfg_.n_embd, ws, stream);
        kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                           d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
        kernels::matmul(lw.ffn_down->gpu_ptr, lw.ffn_down->meta.dtype,
                        d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                        1, cfg_.n_embd, cfg_.n_ff, ws, stream);
        kernels::rms_norm(d_proj_out_.as<float>(),
                          static_cast<const float*>(lw.post_ffw_norm->gpu_ptr),
                          d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                         d_hidden_.as<float>(), cfg_.n_embd, stream);

        // PLE residual block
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
            kernels::rms_norm(d_proj_out_.as<float>(),
                              static_cast<const float*>(lw.ple_post_norm->gpu_ptr),
                              d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                             d_hidden_.as<float>(), cfg_.n_embd, stream);
        }

        // Layer output scalar
        if (lw.layer_out_scale) {
            kernels::scale_f32(d_hidden_.as<float>(), d_hidden_.as<float>(),
                               1.0f, static_cast<const float*>(lw.layer_out_scale->gpu_ptr),
                               cfg_.n_embd, stream);
        }
    }

    // 4. Final output norm -> h_nextn
    kernels::rms_norm(d_hidden_.as<float>(),
                      static_cast<const float*>(w_output_norm_->gpu_ptr),
                      d_h_nextn_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

    // 5. LM Head + Final Logit Softcap (30 * tanh(x / 30))
    kernels::matmul(w_output_->gpu_ptr, w_output_->meta.dtype,
                    d_h_nextn_.as<float>(), d_logits_.as<float>(),
                    1, cfg_.n_vocab, cfg_.n_embd, ws, stream);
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
        kernels::matmul(proj_w, w_ple_model_proj_->meta.dtype,
                        d_hidden_.as<float>(), d_ple_proj_.as<float>(),
                        M, ple_total, cfg_.n_embd, ws, stream);

        void* pnorm_w = mem_->get_gpu_ptr(w_ple_proj_norm_, stream);
        const float proj_eps = cfg_.rms_eps * static_cast<float>(cfg_.n_embd);
        kernels::rms_norm(d_ple_proj_.as<float>(), static_cast<const float*>(pnorm_w),
                          d_ple_proj_.as<float>(), M * cfg_.n_layers, d_ple,
                          proj_eps, 1.0f / std::sqrt(2.0f), stream);

        kernels::ple_combine_and_transpose(d_ple_proj_.as<float>(), d_ple_tok_.as<float>(),
                                           d_ple_all_.as<float>(), M, cfg_.n_layers, d_ple, stream);
    }

    const float* rope_freqs_ptr = w_rope_freqs_
                                      ? static_cast<const float*>(mem_->get_gpu_ptr(w_rope_freqs_, stream))
                                      : nullptr;

    // Prefill Row Pruning: layers 24..41 never write to KV cache, so prune non-output prompt rows!
    const int n_kv_from_start = cfg_.n_layers - cfg_.shared_kv_layers;
    const bool prune_shared = (M > 1 && !req.return_all_logits && !req.return_embeddings &&
                               cfg_.shared_kv_layers > 0 && n_kv_from_start > 0 && n_kv_from_start < cfg_.n_layers);

    int cur_rows = M;
    int cur_start_pos = req.start_pos;
    int ple_tok_offset = 0;

    for (int il = 0; il < cfg_.n_layers; ++il) {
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

        kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         cur_start_pos, cur_rows, cfg_.n_heads, cfg_.attn_scale, stream);

        kernels::matmul(mem_->get_gpu_ptr(lw.wo, stream), lw.wo->meta.dtype,
                        d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                        cur_rows, cfg_.n_embd, q_dim, ws, stream);
        kernels::rms_norm(d_proj_out_.as<float>(),
                          static_cast<const float*>(mem_->get_gpu_ptr(lw.post_attn_norm, stream)),
                          d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                         d_hidden_.as<float>(), static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);

        // FFN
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
        kernels::rms_norm(d_proj_out_.as<float>(),
                          static_cast<const float*>(mem_->get_gpu_ptr(lw.post_ffw_norm, stream)),
                          d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                         d_hidden_.as<float>(), static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);

        // PLE
        if (d_ple > 0 && lw.ple_inp_gate) {
            kernels::matmul(mem_->get_gpu_ptr(lw.ple_inp_gate, stream), lw.ple_inp_gate->meta.dtype,
                            d_hidden_.as<float>(), d_ple_gate_.as<float>(),
                            cur_rows, d_ple, cfg_.n_embd, ws, stream);
            kernels::gelu_tanh_f32(d_ple_gate_.as<float>(), d_ple_gate_.as<float>(),
                                   static_cast<int64_t>(cur_rows) * d_ple, stream);
            const float* ple_il = d_ple_all_.as<float>() +
                                  (static_cast<size_t>(il) * M + ple_tok_offset) * d_ple;
            kernels::mul_f32(d_ple_gate_.as<float>(), ple_il, d_ple_gate_.as<float>(),
                             static_cast<int64_t>(cur_rows) * d_ple, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.ple_proj, stream), lw.ple_proj->meta.dtype,
                            d_ple_gate_.as<float>(), d_proj_out_.as<float>(),
                            cur_rows, cfg_.n_embd, d_ple, ws, stream);
            kernels::rms_norm(d_proj_out_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.ple_post_norm, stream)),
                              d_proj_out_.as<float>(), cur_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                             d_hidden_.as<float>(), static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);
        }

        if (lw.layer_out_scale) {
            kernels::scale_f32(d_hidden_.as<float>(), d_hidden_.as<float>(), 1.0f,
                               static_cast<const float*>(mem_->get_gpu_ptr(lw.layer_out_scale, stream)),
                               static_cast<int64_t>(cur_rows) * cfg_.n_embd, stream);
        }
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
