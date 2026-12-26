#include "sonic/model.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sonic {

KVCacheConfig GenericTransformerModel::build_kv_config(int max_ctx, KVCacheDType kv_dtype, MemoryTierMode tier) const {
    KVCacheConfig kv;
    kv.n_layers = cfg_.n_layers;
    kv.n_kv_heads = cfg_.n_kv_heads;
    kv.head_dim_global = cfg_.head_dim;
    kv.head_dim_swa = cfg_.head_dim;
    kv.swa_window = cfg_.swa_window;
    kv.max_context = std::min(max_ctx, cfg_.max_context);
    kv.page_tokens = 16;
    kv.dtype = kv_dtype;
    kv.tier_mode = tier;
    kv.is_swa.assign(cfg_.n_layers, false);
    kv.kv_source.resize(cfg_.n_layers);
    for (int i = 0; i < cfg_.n_layers; ++i) kv.kv_source[i] = i;
    return kv;
}

void GenericTransformerModel::unload() {
    cublas_.destroy();
    layers_.clear();
    w_tok_embd_ = nullptr;
    w_output_ = nullptr;
    w_output_norm_ = nullptr;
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
    d_moe_logits_.free();
    d_moe_idx_.free();
    d_moe_w_.free();
    d_moe_acc_.free();
    d_h_nextn_.free();
    d_logits_.free();
    d_split_kv_.free();
    d_f16_w_scratch_.free();
    d_f16_x_scratch_.free();
    scratch_max_tok_ = 0;
    scratch_max_out_ = 0;
    mem_ = nullptr;
}

Status GenericTransformerModel::load_gguf(const GGUFFile& gguf, TieredMemoryManager& mem) {
    unload();
    cfg_ = parse_config_from_gguf(gguf);
    mem_ = &mem;
    cublas_.create();

    uint32_t file_id = 0;
    Status st = mem.register_file(gguf.path(), file_id);
    if (!st) return st;

    auto load_t = [&](const std::string& name, bool required, bool offload = false) -> ManagedTensor* {
        const TensorMeta* tm = gguf.find_tensor(name);
        if (!tm) {
            if (required) throw std::runtime_error("Missing tensor: " + name);
            return nullptr;
        }
        ManagedTensor* h = nullptr;
        Status s = mem.register_tensor(*tm, file_id, gguf.tensor_data(*tm), offload, &h);
        if (!s) throw std::runtime_error(s.message);
        return h;
    };

    try {
        w_output_norm_ = load_t("output_norm.weight", true);
        w_tok_embd_    = load_t("token_embd.weight", true);
        w_output_      = load_t("output.weight", false);
        if (!w_output_) w_output_ = w_tok_embd_;

        layers_.resize(cfg_.n_layers);
        for (int i = 0; i < cfg_.n_layers; ++i) {
            auto& lw = layers_[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            lw.attn_norm = load_t(p + "attn_norm.weight", true);
            lw.wq        = load_t(p + "attn_q.weight", true);
            lw.wk        = load_t(p + "attn_k.weight", true);
            lw.wv        = load_t(p + "attn_v.weight", true);
            lw.wo        = load_t(p + "attn_output.weight", true);
            lw.q_norm    = load_t(p + "attn_q_norm.weight", false);
            lw.k_norm    = load_t(p + "attn_k_norm.weight", false);
            lw.ffn_norm  = load_t(p + "ffn_norm.weight", true);

            lw.moe_router = load_t(p + "ffn_gate_inp.weight", false);
            if (lw.moe_router && cfg_.n_experts > 0) {
                lw.exp_gate.resize(cfg_.n_experts);
                lw.exp_up.resize(cfg_.n_experts);
                lw.exp_down.resize(cfg_.n_experts);
                for (int e = 0; e < cfg_.n_experts; ++e) {
                    const std::string ep = p + "ffn_";
                    const std::string es = "." + std::to_string(e) + ".weight";
                    lw.exp_gate[e] = load_t(ep + "gate" + es, false, true);
                    lw.exp_up[e]   = load_t(ep + "up"   + es, false, true);
                    lw.exp_down[e] = load_t(ep + "down" + es, false, true);
                }
            }
            lw.ffn_gate = load_t(p + "ffn_gate.weight", lw.moe_router == nullptr);
            lw.ffn_up   = load_t(p + "ffn_up.weight",   lw.moe_router == nullptr);
            lw.ffn_down = load_t(p + "ffn_down.weight", lw.moe_router == nullptr);
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(1, e.what());
    }

    d_f16_w_scratch_.allocate(64ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(16ULL * 1024 * 1024);
    ensure_scratch(64, 4);
    return Status::Ok();
}

Status GenericTransformerModel::load_safetensors(const SafetensorsModel& st, TieredMemoryManager& mem) {
    unload();
    cfg_ = parse_config_from_safetensors(st);
    mem_ = &mem;
    cublas_.create();

    std::vector<uint32_t> shard_file_ids(st.shards().size(), 0);
    for (size_t i = 0; i < st.shards().size(); ++i) {
        Status s = mem.register_file(st.shards()[i].path, shard_file_ids[i]);
        if (!s) return s;
    }

    auto load_t = [&](const std::string& name, bool required, bool offload = false) -> ManagedTensor* {
        const TensorMeta* tm = st.find_tensor(name);
        if (!tm) {
            if (required) throw std::runtime_error("Missing safetensors tensor: " + name);
            return nullptr;
        }
        ManagedTensor* h = nullptr;
        Status s = mem.register_tensor(*tm, shard_file_ids[tm->shard_index],
                                       st.tensor_data(*tm), offload, &h);
        if (!s) throw std::runtime_error(s.message);
        return h;
    };

    try {
        w_tok_embd_    = load_t("model.embed_tokens.weight", true);
        w_output_norm_ = load_t("model.norm.weight", true);
        w_output_      = load_t("lm_head.weight", false);
        if (!w_output_) w_output_ = w_tok_embd_;

        layers_.resize(cfg_.n_layers);
        for (int i = 0; i < cfg_.n_layers; ++i) {
            auto& lw = layers_[i];
            const std::string p = "model.layers." + std::to_string(i) + ".";
            lw.attn_norm = load_t(p + "input_layernorm.weight", true);
            lw.wq        = load_t(p + "self_attn.q_proj.weight", true);
            lw.wk        = load_t(p + "self_attn.k_proj.weight", true);
            lw.wv        = load_t(p + "self_attn.v_proj.weight", true);
            lw.wo        = load_t(p + "self_attn.o_proj.weight", true);
            lw.q_norm    = load_t(p + "self_attn.q_norm.weight", false);
            lw.k_norm    = load_t(p + "self_attn.k_norm.weight", false);
            lw.ffn_norm  = load_t(p + "post_attention_layernorm.weight", true);
            lw.ffn_gate  = load_t(p + "mlp.gate_proj.weight", true);
            lw.ffn_up    = load_t(p + "mlp.up_proj.weight", true);
            lw.ffn_down  = load_t(p + "mlp.down_proj.weight", true);
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(1, e.what());
    }

    d_f16_w_scratch_.allocate(64ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(16ULL * 1024 * 1024);
    ensure_scratch(64, 4);
    return Status::Ok();
}

void GenericTransformerModel::ensure_scratch(int max_tokens, int max_out) {
    if (max_tokens <= scratch_max_tok_ && max_out <= scratch_max_out_) return;
    scratch_max_tok_ = std::max(scratch_max_tok_, max_tokens);
    scratch_max_out_ = std::max(scratch_max_out_, max_out);

    const size_t M = static_cast<size_t>(scratch_max_tok_);
    const size_t Mout = static_cast<size_t>(scratch_max_out_);
    const size_t q_dim  = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
    const size_t kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

    d_tok_ids_.allocate(M * sizeof(int32_t));
    d_positions_.allocate(M * sizeof(int32_t));
    d_hidden_.allocate(M * cfg_.n_embd * sizeof(float));
    d_norm_.allocate(M * cfg_.n_embd * sizeof(float));
    d_q_.allocate(M * q_dim * sizeof(float));
    d_k_.allocate(M * kv_dim * sizeof(float));
    d_v_.allocate(M * kv_dim * sizeof(float));
    d_attn_out_.allocate(M * q_dim * sizeof(float));
    d_proj_out_.allocate(M * cfg_.n_embd * sizeof(float));
    d_ffn_gate_.allocate(M * std::max(cfg_.n_ff, cfg_.n_ff_exp) * sizeof(float));
    d_ffn_up_.allocate(M * std::max(cfg_.n_ff, cfg_.n_ff_exp) * sizeof(float));
    if (cfg_.n_experts > 0) {
        d_moe_logits_.allocate(M * cfg_.n_experts * sizeof(float));
        d_moe_idx_.allocate(M * std::max(1, cfg_.n_experts_used) * sizeof(int32_t));
        d_moe_w_.allocate(M * std::max(1, cfg_.n_experts_used) * sizeof(float));
        d_moe_acc_.allocate(M * cfg_.n_embd * sizeof(float));
    }
    d_h_nextn_.allocate(Mout * cfg_.n_embd * sizeof(float));
    d_logits_.allocate(Mout * cfg_.n_vocab * sizeof(float));
    d_split_kv_.allocate(static_cast<size_t>(cfg_.n_heads) * 8 * (cfg_.head_dim + 2) * sizeof(float));
}

Status GenericTransformerModel::forward(const ForwardRequest& req,
                                        PagedKVCache& kv,
                                        cudaStream_t stream,
                                        ForwardResult& out) {
    if (req.n_tokens <= 0) return Status::Error(1, "forward called with n_tokens <= 0");
    Status st = kv.ensure_positions(req.start_pos, req.n_tokens, stream);
    if (!st) return st;

    const int M = req.n_tokens;
    const int n_out = req.return_all_logits ? M : 1;
    ensure_scratch(M, n_out);

    std::vector<int32_t> h_pos(M);
    for (int i = 0; i < M; ++i) h_pos[i] = req.start_pos + i;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), h_pos.data(),
                                     static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    kv.set_seq_len(req.start_pos + M, stream);

    if (req.tokens) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), req.tokens,
                                         static_cast<size_t>(M) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        kernels::get_rows_f32(mem_->get_gpu_ptr(w_tok_embd_, stream), w_tok_embd_->meta.dtype,
                              d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                              M, cfg_.n_embd, 1.0f, stream);
    } else if (req.d_raw_embeddings) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_hidden_.data(), req.d_raw_embeddings,
                                         static_cast<size_t>(M) * cfg_.n_embd * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream));
    }

    kernels::MatmulWorkspace ws;
    ws.cublas = cublas_.get();
    ws.f16_weight_scratch = d_f16_w_scratch_.data();
    ws.f16_weight_scratch_bytes = d_f16_w_scratch_.size();
    ws.f16_input_scratch = d_f16_x_scratch_.data();
    ws.f16_input_scratch_bytes = d_f16_x_scratch_.size();

    const int q_dim  = cfg_.n_heads * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        kernels::rms_norm(d_hidden_.as<float>(),
                          static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                          d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

        kernels::matmul(mem_->get_gpu_ptr(lw.wq, stream), lw.wq->meta.dtype,
                        d_norm_.as<float>(), d_q_.as<float>(), M, q_dim, cfg_.n_embd, ws, stream);
        kernels::matmul(mem_->get_gpu_ptr(lw.wk, stream), lw.wk->meta.dtype,
                        d_norm_.as<float>(), d_k_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream);
        kernels::matmul(mem_->get_gpu_ptr(lw.wv, stream), lw.wv->meta.dtype,
                        d_norm_.as<float>(), d_v_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream);

        if (lw.q_norm) {
            kernels::rms_norm(d_q_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.q_norm, stream)),
                              d_q_.as<float>(), M * cfg_.n_heads, cfg_.head_dim, cfg_.rms_eps, 1.0f, stream);
        }
        if (lw.k_norm) {
            kernels::rms_norm(d_k_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.k_norm, stream)),
                              d_k_.as<float>(), M * cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_eps, 1.0f, stream);
        }

        kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(), nullptr,
                              M, cfg_.n_heads, cfg_.head_dim, cfg_.rope_dim,
                              cfg_.rope_freq_base, cfg_.neox_rope, 0, stream);
        kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(), nullptr,
                              M, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_dim,
                              cfg_.rope_freq_base, cfg_.neox_rope, 0, stream);

        kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), req.start_pos, M, stream);

        if (M == 1) {
            kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         d_split_kv_.as<float>(), kv.d_seq_len(),
                                         cfg_.n_heads, cfg_.attn_scale, stream);
        } else {
            kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                             req.start_pos, M, cfg_.n_heads, cfg_.attn_scale, stream);
        }

        kernels::matmul(mem_->get_gpu_ptr(lw.wo, stream), lw.wo->meta.dtype,
                        d_attn_out_.as<float>(), d_proj_out_.as<float>(),
                        M, cfg_.n_embd, q_dim, ws, stream);
        kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                         d_hidden_.as<float>(), static_cast<int64_t>(M) * cfg_.n_embd, stream);

        kernels::rms_norm(d_hidden_.as<float>(),
                          static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                          d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

        if (lw.moe_router && !lw.exp_gate.empty() && cfg_.n_experts_used > 0) {
            // MoE Top-K Routing + Tiered Expert Execution
            kernels::matmul(mem_->get_gpu_ptr(lw.moe_router, stream), lw.moe_router->meta.dtype,
                            d_norm_.as<float>(), d_moe_logits_.as<float>(),
                            M, cfg_.n_experts, cfg_.n_embd, ws, stream);
            kernels::moe_topk_softmax(d_moe_logits_.as<float>(), d_moe_idx_.as<int32_t>(),
                                      d_moe_w_.as<float>(), M, cfg_.n_experts, cfg_.n_experts_used,
                                      true, stream);
            std::vector<int32_t> h_idx(static_cast<size_t>(M) * cfg_.n_experts_used);
            std::vector<float> h_w(static_cast<size_t>(M) * cfg_.n_experts_used);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_moe_idx_.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(h_w.data(), d_moe_w_.data(), h_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

            d_moe_acc_.zero(stream);
            for (int t = 0; t < M; ++t) {
                const float* x_tok = d_norm_.as<float>() + static_cast<size_t>(t) * cfg_.n_embd;
                float* acc_tok = d_moe_acc_.as<float>() + static_cast<size_t>(t) * cfg_.n_embd;
                for (int k = 0; k < cfg_.n_experts_used; ++k) {
                    const int e = h_idx[static_cast<size_t>(t) * cfg_.n_experts_used + k];
                    const float w = h_w[static_cast<size_t>(t) * cfg_.n_experts_used + k];
                    if (e < 0 || e >= cfg_.n_experts || !lw.exp_gate[e]) continue;
                    kernels::matmul(mem_->get_gpu_ptr(lw.exp_gate[e], stream), lw.exp_gate[e]->meta.dtype,
                                    x_tok, d_ffn_gate_.as<float>(), 1, cfg_.n_ff_exp, cfg_.n_embd, ws, stream);
                    kernels::matmul(mem_->get_gpu_ptr(lw.exp_up[e], stream), lw.exp_up[e]->meta.dtype,
                                    x_tok, d_ffn_up_.as<float>(), 1, cfg_.n_ff_exp, cfg_.n_embd, ws, stream);
                    kernels::swiglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                        d_ffn_gate_.as<float>(), cfg_.n_ff_exp, stream);
                    kernels::matmul(mem_->get_gpu_ptr(lw.exp_down[e], stream), lw.exp_down[e]->meta.dtype,
                                    d_ffn_gate_.as<float>(), d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff_exp, ws, stream);
                    kernels::add_scaled_f32(acc_tok, d_proj_out_.as<float>(), acc_tok, w, cfg_.n_embd, stream);
                }
            }
            kernels::add_f32(d_hidden_.as<float>(), d_moe_acc_.as<float>(),
                             d_hidden_.as<float>(), static_cast<int64_t>(M) * cfg_.n_embd, stream);
        } else {
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_gate, stream), lw.ffn_gate->meta.dtype,
                            d_norm_.as<float>(), d_ffn_gate_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, ws, stream);
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_up, stream), lw.ffn_up->meta.dtype,
                            d_norm_.as<float>(), d_ffn_up_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, ws, stream);
            if (cfg_.use_geglu) {
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
            } else {
                kernels::swiglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                    d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
            }
            kernels::matmul(mem_->get_gpu_ptr(lw.ffn_down, stream), lw.ffn_down->meta.dtype,
                            d_ffn_gate_.as<float>(), d_proj_out_.as<float>(),
                            M, cfg_.n_embd, cfg_.n_ff, ws, stream);
            kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                             d_hidden_.as<float>(), static_cast<int64_t>(M) * cfg_.n_embd, stream);
        }
    }

    const float* final_in = d_hidden_.as<float>();
    int out_rows = M;
    if (!req.return_all_logits && !req.return_embeddings && M > 1) {
        final_in = d_hidden_.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd;
        out_rows = 1;
    }

    kernels::rms_norm(final_in,
                      static_cast<const float*>(mem_->get_gpu_ptr(w_output_norm_, stream)),
                      d_h_nextn_.as<float>(), out_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);

    if (!req.return_embeddings) {
        kernels::matmul(mem_->get_gpu_ptr(w_output_, stream), w_output_->meta.dtype,
                        d_h_nextn_.as<float>(), d_logits_.as<float>(),
                        out_rows, cfg_.n_vocab, cfg_.n_embd, ws, stream);
    }

    out.d_logits = d_logits_.as<float>();
    out.d_h_nextn = d_h_nextn_.as<float>();
    out.n_out = out_rows;
    return Status::Ok();
}

} // namespace sonic
