#include "sonic/mtp.h"
#include "sonic/kernels.h"

#include <cmath>
#include <stdexcept>

namespace sonic {

Status Gemma4MtpDrafter::load(const std::string& mtp_gguf_path, const ModelConfig& target_cfg) {
    unload();

    GGUFFile gguf;
    Status st = gguf.open(mtp_gguf_path);
    if (!st) return st;

    const std::string arch = gguf.get_str("general.architecture", "gemma4-assistant");
    const std::string p = arch + ".";

    n_layers_        = static_cast<int>(gguf.get_u32(p + "nextn_predict_layers", gguf.get_u32(p + "block_count", 4)));
    d_assist_        = static_cast<int>(gguf.get_u32(p + "embedding_length", 256));
    d_backbone_      = static_cast<int>(gguf.get_u32(p + "embedding_length_out", static_cast<uint32_t>(target_cfg.n_embd)));
    n_ff_            = static_cast<int>(gguf.get_u32(p + "feed_forward_length", 2048));
    n_heads_         = static_cast<int>(gguf.get_u32(p + "attention.head_count", 4));
    head_dim_global_ = static_cast<int>(gguf.get_u32(p + "attention.key_length", 512));
    head_dim_swa_    = static_cast<int>(gguf.get_u32(p + "attention.key_length_swa", 256));
    eps_             = gguf.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    freq_base_global_= gguf.get_f32(p + "rope.freq_base", 1000000.0f);
    freq_base_swa_   = gguf.get_f32(p + "rope.freq_base_swa", 10000.0f);

    if (const auto* pat = gguf.find_kv(p + "attention.sliding_window_pattern")) {
        is_swa_ = pat->arr_bool;
    }
    if (static_cast<int>(is_swa_.size()) != n_layers_) {
        is_swa_ = {true, true, true, false};
    }

    // Target's last SWA and Global KV layers (in Gemma 4 E4B: layers 22 and 23)
    target_swa_kv_layer_ = std::max(0, target_cfg.n_layers - target_cfg.shared_kv_layers - 2);
    target_global_kv_layer_ = std::max(0, target_cfg.n_layers - target_cfg.shared_kv_layers - 1);

    auto upload = [&](const std::string& name, CudaBuffer& dst, DType* out_dt = nullptr, bool required = true) {
        const TensorMeta* tm = gguf.find_tensor(name);
        if (!tm) {
            if (required) throw std::runtime_error("Missing MTP tensor: " + name);
            return;
        }
        dst.allocate(static_cast<size_t>(tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpy(dst.data(), gguf.tensor_data(*tm),
                                    static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice));
        vram_bytes_ += static_cast<size_t>(tm->nbytes);
        if (out_dt) *out_dt = tm->dtype;
    };

    try {
        if (const auto* te = gguf.find_tensor("token_embd.weight")) {
            n_vocab_ = static_cast<int>(te->dims[1]);
        }
        upload("token_embd.weight", w_tok_embd_, &w_tok_embd_dt_);
        // Quantize 128 MiB BF16 MTP LM head [262144, 256] -> 37.7 MiB Group-32 INT4 (default)
        // OR 67.1 MiB row-wise FP8 when SONIC_MTP_LM_FP8=1 (for A/B precision vs speed evaluation!)
        if (w_tok_embd_dt_ == DType::BF16 && d_assist_ == 256 && n_vocab_ > 0) {
            bool want_fp8_lm = false;
#ifdef _WIN32
            {
                char* ev = nullptr; size_t elen = 0;
                if (_dupenv_s(&ev, &elen, "SONIC_MTP_LM_FP8") == 0 && ev) {
                    want_fp8_lm = (ev[0] == '1');
                    std::free(ev);
                }
            }
#else
            if (const char* ev = std::getenv("SONIC_MTP_LM_FP8")) want_fp8_lm = (ev[0] == '1');
#endif
            if (want_fp8_lm) {
                w_tok_embd_fp8_.allocate(static_cast<size_t>(n_vocab_) * d_assist_);
                w_tok_embd_fp8_scales_.allocate(static_cast<size_t>(n_vocab_) * sizeof(float));
                kernels::quantize_bf16_to_fp8_rowwise(
                    w_tok_embd_.data(), w_tok_embd_fp8_.data(), w_tok_embd_fp8_scales_.as<float>(),
                    n_vocab_, d_assist_, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                vram_bytes_ -= w_tok_embd_.size();
                w_tok_embd_.free();
                vram_bytes_ += w_tok_embd_fp8_.size() + w_tok_embd_fp8_scales_.size();
                use_fp8_lm_head_ = true;
            } else {
                w_tok_q4_qs_.allocate(static_cast<size_t>(n_vocab_) * (d_assist_ >> 5) * 16);
                w_tok_q4_scales_.allocate(static_cast<size_t>(n_vocab_) * (d_assist_ >> 5) * sizeof(uint16_t));
                kernels::quantize_bf16_to_q4_g32(
                    w_tok_embd_.data(), w_tok_q4_qs_.data(), w_tok_q4_scales_.data(),
                    n_vocab_, d_assist_, nullptr);
                SONIC_CUDA_CHECK(cudaDeviceSynchronize());
                vram_bytes_ -= w_tok_embd_.size();
                w_tok_embd_.free();
                vram_bytes_ += w_tok_q4_qs_.size() + w_tok_q4_scales_.size();
                use_q4_lm_head_ = true;
            }
        }
        upload("output_norm.weight", w_output_norm_);
        upload("rope_freqs.weight", w_rope_freqs_, nullptr, false);
        upload("nextn.pre_projection.weight", w_pre_proj_, &w_pre_proj_dt_);
        upload("nextn.post_projection.weight", w_post_proj_, &w_post_proj_dt_);

        layers_.resize(n_layers_);
        for (int i = 0; i < n_layers_; ++i) {
            auto& lw = layers_[i];
            const std::string lp = "blk." + std::to_string(i) + ".";
            upload(lp + "attn_norm.weight", lw.attn_norm);
            upload(lp + "attn_q.weight", lw.wq, &lw.wq_dt);
            upload(lp + "attn_output.weight", lw.wo, &lw.wo_dt);
            upload(lp + "attn_q_norm.weight", lw.attn_q_norm);
            upload(lp + "post_attention_norm.weight", lw.post_attn_norm);
            upload(lp + "ffn_norm.weight", lw.ffn_norm);
            upload(lp + "ffn_gate.weight", lw.ffn_gate, &lw.gate_dt);
            upload(lp + "ffn_up.weight", lw.ffn_up, &lw.up_dt);
            upload(lp + "ffn_down.weight", lw.ffn_down, &lw.down_dt);
            upload(lp + "post_ffw_norm.weight", lw.post_ffw_norm);
            upload(lp + "layer_output_scale.weight", lw.out_scale, nullptr, false);
        }

        // Pack ALL 4 assistant layers + pre/post projections (21.8 MB BF16 -> 10.9 MB FP8)
        // into ONE contiguous L2-pinnable pool -> fits 100% inside RTX 4060's 24 MB L2 cache!
        bool all_bf16 = (w_pre_proj_dt_ == DType::BF16 && w_post_proj_dt_ == DType::BF16 &&
                         (d_assist_ % 16) == 0 && (d_backbone_ % 16) == 0 && (n_ff_ % 16) == 0);
        for (int i = 0; i < n_layers_ && all_bf16; ++i) {
            const auto& lw = layers_[i];
            if (lw.wq_dt != DType::BF16 || lw.wo_dt != DType::BF16 ||
                lw.gate_dt != DType::BF16 || lw.up_dt != DType::BF16 || lw.down_dt != DType::BF16) {
                all_bf16 = false;
            }
        }
        if (all_bf16) {
            auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
            size_t data_bytes = 0, scale_elems = 0;
            auto reserve_m = [&](int N, int K) {
                data_bytes += align256(static_cast<size_t>(N) * K);
                scale_elems += align256(static_cast<size_t>(N));
            };
            reserve_m(d_assist_, 2 * d_backbone_);
            reserve_m(d_backbone_, d_assist_);
            for (int i = 0; i < n_layers_; ++i) {
                const int q_dim = n_heads_ * (is_swa_[i] ? head_dim_swa_ : head_dim_global_);
                reserve_m(q_dim, d_assist_);
                reserve_m(d_assist_, q_dim);
                reserve_m(n_ff_, d_assist_);
                reserve_m(n_ff_, d_assist_);
                reserve_m(d_assist_, n_ff_);
            }
            w_fp8_pool_.allocate(data_bytes);
            w_fp8_scales_pool_.allocate(scale_elems * sizeof(float));
            size_t d_off = 0, s_off = 0;
            auto pack_bf16 = [&](CudaBuffer& src, int N, int K, Fp8Slice& dst) {
                dst.data   = w_fp8_pool_.as<uint8_t>() + d_off;
                dst.scales = w_fp8_scales_pool_.as<float>() + s_off;
                kernels::quantize_bf16_to_fp8_rowwise(src.data(), dst.data, dst.scales, N, K, nullptr);
                d_off += align256(static_cast<size_t>(N) * K);
                s_off += align256(static_cast<size_t>(N));
            };
            pack_bf16(w_pre_proj_, d_assist_, 2 * d_backbone_, w_pre_proj_fp8_);
            pack_bf16(w_post_proj_, d_backbone_, d_assist_, w_post_proj_fp8_);
            for (int i = 0; i < n_layers_; ++i) {
                auto& lw = layers_[i];
                const int q_dim = n_heads_ * (is_swa_[i] ? head_dim_swa_ : head_dim_global_);
                pack_bf16(lw.wq, q_dim, d_assist_, lw.wq_fp8);
                pack_bf16(lw.wo, d_assist_, q_dim, lw.wo_fp8);
                pack_bf16(lw.ffn_gate, n_ff_, d_assist_, lw.gate_fp8);
                pack_bf16(lw.ffn_up, n_ff_, d_assist_, lw.up_fp8);
                pack_bf16(lw.ffn_down, d_assist_, n_ff_, lw.down_fp8);
            }
            SONIC_CUDA_CHECK(cudaDeviceSynchronize());
            auto release_old = [&](CudaBuffer& b) { vram_bytes_ -= b.size(); b.free(); };
            release_old(w_pre_proj_);
            release_old(w_post_proj_);
            for (auto& lw : layers_) {
                release_old(lw.wq); release_old(lw.wo);
                release_old(lw.ffn_gate); release_old(lw.ffn_up); release_old(lw.ffn_down);
            }
            vram_bytes_ += w_fp8_pool_.size() + w_fp8_scales_pool_.size();
            use_fp8_layers_ = true;
        }
    } catch (const std::exception& e) {
        unload();
        return Status::Error(2, e.what());
    }

    // Allocate compact decode scratch (~1 MB)
    const int max_q_dim = n_heads_ * std::max(head_dim_swa_, head_dim_global_);
    d_tok_id_.allocate(sizeof(int32_t));
    d_pos_.allocate(sizeof(int32_t));
    d_kv_pos_.allocate(sizeof(int32_t));
    d_draft_pack_.allocate(48 * sizeof(int32_t));
    SONIC_CUDA_CHECK(cudaHostAlloc(&h_draft_pinned_, 48 * sizeof(int32_t), cudaHostAllocDefault));
    d_x_target_.allocate(static_cast<size_t>(d_backbone_) * sizeof(float));
    d_h_state_.allocate(static_cast<size_t>(d_backbone_) * sizeof(float));
    d_xh_.allocate(static_cast<size_t>(2 * d_backbone_) * sizeof(float));
    d_hidden_.allocate(static_cast<size_t>(d_assist_) * sizeof(float));
    d_norm_.allocate(static_cast<size_t>(d_assist_) * sizeof(float));
    d_q_.allocate(static_cast<size_t>(max_q_dim) * sizeof(float));
    d_attn_out_.allocate(static_cast<size_t>(max_q_dim) * sizeof(float));
    d_proj_.allocate(static_cast<size_t>(d_assist_) * sizeof(float));
    d_ffn_gate_.allocate(static_cast<size_t>(n_ff_) * sizeof(float));
    d_ffn_up_.allocate(static_cast<size_t>(n_ff_) * sizeof(float));
    if (!use_q4_lm_head_ && !use_fp8_lm_head_) {
        d_logits_.allocate(static_cast<size_t>(n_vocab_) * sizeof(float));
    }
    const int max_hd = std::max(head_dim_swa_, head_dim_global_);
    d_split_kv_.allocate(static_cast<size_t>(n_heads_) * 8 * (max_hd + 2) * sizeof(float));
    d_argmax_scratch_.allocate(32ULL * 1024);

    // Saved spine hidden states + batched B<=8 branch expansion scratch (~500 KB)
    constexpr size_t MAX_BR = 8;
    d_h_spine_.allocate(16ULL * static_cast<size_t>(d_backbone_) * sizeof(float));
    d_br_tok_ids_.allocate(MAX_BR * sizeof(int32_t));
    d_br_pos_.allocate(MAX_BR * sizeof(int32_t));
    d_br_out_.allocate(32 * sizeof(int32_t));
    d_br_x_target_.allocate(MAX_BR * static_cast<size_t>(d_backbone_) * sizeof(float));
    d_br_h_state_.allocate(MAX_BR * static_cast<size_t>(d_backbone_) * sizeof(float));
    d_br_xh_.allocate(MAX_BR * static_cast<size_t>(2 * d_backbone_) * sizeof(float));
    d_br_hidden_.allocate(MAX_BR * static_cast<size_t>(d_assist_) * sizeof(float));
    d_br_norm_.allocate(MAX_BR * static_cast<size_t>(d_assist_) * sizeof(float));
    d_br_q_.allocate(MAX_BR * static_cast<size_t>(max_q_dim) * sizeof(float));
    d_br_attn_out_.allocate(MAX_BR * static_cast<size_t>(max_q_dim) * sizeof(float));
    d_br_proj_.allocate(MAX_BR * static_cast<size_t>(d_assist_) * sizeof(float));
    d_br_ffn_gate_.allocate(MAX_BR * static_cast<size_t>(n_ff_) * sizeof(float));

    loaded_ = true;
    return Status::Ok();
}

void Gemma4MtpDrafter::destroy_draft_graph() {
    if (draft_graph_exec_) {
        cudaGraphExecDestroy(draft_graph_exec_);
        draft_graph_exec_ = nullptr;
    }
    if (draft_graph_) {
        cudaGraphDestroy(draft_graph_);
        draft_graph_ = nullptr;
    }
    if (branch_graph_exec_) {
        cudaGraphExecDestroy(branch_graph_exec_);
        branch_graph_exec_ = nullptr;
    }
    if (branch_graph_) {
        cudaGraphDestroy(branch_graph_);
        branch_graph_ = nullptr;
    }
    graph_kv_ptr_ = nullptr;
    graph_target_embd_ptr_ = nullptr;
    graph_n_draft_ = 0;
    graph_br_b_ = 0;
    graph_br_steps_ = 0;
}

void Gemma4MtpDrafter::unload() {
    destroy_draft_graph();
    layers_.clear();
    w_fp8_pool_.free();
    w_fp8_scales_pool_.free();
    use_fp8_layers_ = false;
    w_tok_embd_.free();
    w_tok_q4_qs_.free();
    w_tok_q4_scales_.free();
    use_q4_lm_head_ = false;
    w_tok_embd_fp8_.free();
    w_tok_embd_fp8_scales_.free();
    use_fp8_lm_head_ = false;
    w_output_norm_.free();
    w_rope_freqs_.free();
    w_pre_proj_.free();
    w_post_proj_.free();
    d_tok_id_.free();
    d_pos_.free();
    d_kv_pos_.free();
    d_draft_pack_.free();
    if (h_draft_pinned_) {
        cudaFreeHost(h_draft_pinned_);
        h_draft_pinned_ = nullptr;
    }
    l2_pinned_stream_ = nullptr;
    d_x_target_.free();
    d_h_state_.free();
    d_xh_.free();
    d_hidden_.free();
    d_norm_.free();
    d_q_.free();
    d_attn_out_.free();
    d_proj_.free();
    d_ffn_gate_.free();
    d_ffn_up_.free();
    d_logits_.free();
    d_split_kv_.free();
    d_argmax_scratch_.free();
    d_h_spine_.free();
    d_br_tok_ids_.free();
    d_br_pos_.free();
    d_br_out_.free();
    d_br_x_target_.free();
    d_br_h_state_.free();
    d_br_xh_.free();
    d_br_hidden_.free();
    d_br_norm_.free();
    d_br_q_.free();
    d_br_attn_out_.free();
    d_br_proj_.free();
    d_br_ffn_gate_.free();
    vram_bytes_ = 0;
    loaded_ = false;
}

void Gemma4MtpDrafter::run_draft_steps_body(const ManagedTensor* target_tok_embd,
                                            const PagedKVCache& target_kv,
                                            int n_draft,
                                            cudaStream_t stream) {
    const float target_embd_scale = std::sqrt(static_cast<float>(d_backbone_));
    kernels::MatmulWorkspace ws{};

    for (int step = 0; step < n_draft; ++step) {
        if (step > 0) {
            kernels::increment_i32_gpu(d_pos_.as<int32_t>(), stream);
        }

        // 1. x = target_tok_embd[*d_tok_id_] * sqrt(2560)
        if (target_tok_embd->repacked && target_tok_embd->meta.dtype == DType::Q6_K) {
            kernels::get_rows_repacked_q6_k(target_tok_embd->gpu_ptr,
                                            d_tok_id_.as<int32_t>(), d_x_target_.as<float>(),
                                            1, static_cast<int>(target_tok_embd->meta.dims[1]),
                                            d_backbone_, target_embd_scale, stream);
        } else {
            kernels::get_rows_f32(target_tok_embd->gpu_ptr, target_tok_embd->meta.dtype,
                                  d_tok_id_.as<int32_t>(), d_x_target_.as<float>(),
                                  1, d_backbone_, target_embd_scale, stream);
        }

        // 2 & 3. Fused concat(x, h_state) + pre_projection -> [256] (L2-pinned FP8, -10 launches!)
        if (use_fp8_layers_) {
            kernels::matmul_fp8_rowwise_concat2_m1(w_pre_proj_fp8_.data, w_pre_proj_fp8_.scales,
                                                   d_x_target_.as<float>(), d_h_state_.as<float>(),
                                                   d_hidden_.as<float>(), d_assist_, d_backbone_, stream);
        } else {
            kernels::concat_last_dim(d_x_target_.as<float>(), d_backbone_,
                                     d_h_state_.as<float>(), d_backbone_,
                                     d_xh_.as<float>(), 1, stream);
            kernels::matmul(w_pre_proj_.data(), w_pre_proj_dt_,
                            d_xh_.as<float>(), d_hidden_.as<float>(),
                            1, d_assist_, 2 * d_backbone_, ws, stream);
        }

        // 4. 4 L2-pinned FP8 assistant layers sharing target KV (layer 22 SWA, layer 23 Global)
        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[il];
            const bool is_swa = is_swa_[il];
            const int hd = is_swa ? head_dim_swa_ : head_dim_global_;
            const float fbase = is_swa ? freq_base_swa_ : freq_base_global_;
            const int q_dim = n_heads_ * hd;
            const int kv_layer = is_swa ? target_swa_kv_layer_ : target_global_kv_layer_;

            if (use_fp8_layers_ && d_assist_ == 256) {
                // Fused RMSNorm(256) + FP8 Q projection (8 rows/block, -40 launches per K=10 draft!)
                kernels::matmul_fp8_rowwise_rmsnorm256_m1(lw.wq_fp8.data, lw.wq_fp8.scales,
                                                          d_hidden_.as<float>(), lw.attn_norm.as<float>(),
                                                          eps_, d_q_.as<float>(), q_dim, stream);
            } else {
                kernels::rms_norm(d_hidden_.as<float>(), lw.attn_norm.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                if (use_fp8_layers_) {
                    kernels::matmul_fp8_rowwise_m1_anyk(lw.wq_fp8.data, lw.wq_fp8.scales,
                                                        d_norm_.as<float>(), d_q_.as<float>(),
                                                        q_dim, d_assist_, stream);
                } else {
                    kernels::matmul(lw.wq.data(), lw.wq_dt,
                                    d_norm_.as<float>(), d_q_.as<float>(),
                                    1, q_dim, d_assist_, ws, stream);
                }
            }
            kernels::rms_norm_rope_inplace(d_q_.as<float>(), lw.attn_q_norm.as<float>(),
                                           d_pos_.as<int32_t>(),
                                           is_swa ? nullptr : w_rope_freqs_.as<float>(),
                                           1, n_heads_, hd, hd, eps_, fbase, stream);

            // Attend to target KV prefix [0 .. *target_kv.d_seq_len()] via Split-KV FlashDecoding
            kernels::flash_decoding_step(d_q_.as<float>(), target_kv, kv_layer,
                                         d_attn_out_.as<float>(), d_split_kv_.as<float>(),
                                         target_kv.d_seq_len(), n_heads_, 1.0f, stream);

            if (use_fp8_layers_) {
                kernels::matmul_fp8_rowwise_m1_anyk(lw.wo_fp8.data, lw.wo_fp8.scales,
                                                    d_attn_out_.as<float>(), d_proj_.as<float>(),
                                                    d_assist_, q_dim, stream);
            } else {
                kernels::matmul(lw.wo.data(), lw.wo_dt,
                                d_attn_out_.as<float>(), d_proj_.as<float>(),
                                1, d_assist_, q_dim, ws, stream);
            }
            kernels::rms_norm_residual_add(d_proj_.as<float>(), lw.post_attn_norm.as<float>(),
                                           d_hidden_.as<float>(), nullptr, 1, d_assist_, eps_, stream);

            // FFN (Fused RMSNorm(256) + L2-pinned FP8 Gate+Up+GeGLU + FP8 Down, -40 launches per K=10 draft!)
            if (use_fp8_layers_ && d_assist_ == 256) {
                kernels::matmul_fp8_rowwise_rmsnorm256_gate_up_geglu_m1(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_hidden_.as<float>(), lw.ffn_norm.as<float>(), eps_,
                    d_ffn_gate_.as<float>(), n_ff_, stream);
                kernels::matmul_fp8_rowwise_m1_anyk(lw.down_fp8.data, lw.down_fp8.scales,
                                                    d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                                                    d_assist_, n_ff_, stream);
            } else if (use_fp8_layers_) {
                kernels::rms_norm(d_hidden_.as<float>(), lw.ffn_norm.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                kernels::matmul_fp8_rowwise_gate_up_geglu_m1(
                    lw.gate_fp8.data, lw.gate_fp8.scales,
                    lw.up_fp8.data, lw.up_fp8.scales,
                    d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                    n_ff_, d_assist_, stream);
                kernels::matmul_fp8_rowwise_m1_anyk(lw.down_fp8.data, lw.down_fp8.scales,
                                                    d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                                                    d_assist_, n_ff_, stream);
            } else {
                kernels::rms_norm(d_hidden_.as<float>(), lw.ffn_norm.as<float>(),
                                  d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
                kernels::matmul(lw.ffn_gate.data(), lw.gate_dt,
                                d_norm_.as<float>(), d_ffn_gate_.as<float>(),
                                1, n_ff_, d_assist_, ws, stream);
                kernels::matmul(lw.ffn_up.data(), lw.up_dt,
                                d_norm_.as<float>(), d_ffn_up_.as<float>(),
                                1, n_ff_, d_assist_, ws, stream);
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), n_ff_, stream);
                kernels::matmul(lw.ffn_down.data(), lw.down_dt,
                                d_ffn_gate_.as<float>(), d_proj_.as<float>(),
                                1, d_assist_, n_ff_, ws, stream);
            }
            kernels::rms_norm_residual_add(d_proj_.as<float>(), lw.post_ffw_norm.as<float>(),
                                           d_hidden_.as<float>(),
                                           lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                                           1, d_assist_, eps_, stream);
        }

        // 5. Final output norm -> Fused Zero-Logits Top-2 Assistant LM Head (Q4_G32 default or FP8)!
        kernels::rms_norm(d_hidden_.as<float>(), w_output_norm_.as<float>(),
                          d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);

        int32_t* d_top1_pack   = d_draft_pack_.as<int32_t>();
        int32_t* d_top2_pack   = d_draft_pack_.as<int32_t>() + 16;
        float*   d_margin_pack = reinterpret_cast<float*>(d_draft_pack_.as<int32_t>() + 32);

        if (use_q4_lm_head_) {
            kernels::matmul_q4_g32_lm_top2_m1(
                w_tok_q4_qs_.data(), w_tok_q4_scales_.data(),
                d_norm_.as<float>(), n_vocab_, d_assist_,
                d_argmax_scratch_.data(),
                d_tok_id_.as<int32_t>(),
                d_top1_pack + step,
                d_top2_pack + step,
                d_margin_pack + step,
                stream);
        } else if (use_fp8_lm_head_) {
            kernels::matmul_fp8_lm_top2_m1(
                w_tok_embd_fp8_.data(), w_tok_embd_fp8_scales_.as<float>(),
                d_norm_.as<float>(), n_vocab_, d_assist_,
                d_argmax_scratch_.data(),
                d_tok_id_.as<int32_t>(),
                d_top1_pack + step,
                d_top2_pack + step,
                d_margin_pack + step,
                stream);
        } else {
            kernels::matmul(w_tok_embd_.data(), w_tok_embd_dt_,
                            d_norm_.as<float>(), d_logits_.as<float>(),
                            1, n_vocab_, d_assist_, ws, stream);
            kernels::argmax_single_to_gpu(d_logits_.as<float>(), n_vocab_,
                                          d_argmax_scratch_.data(),
                                          d_tok_id_.as<int32_t>(),
                                          d_top1_pack + step, stream);
        }

        if (step + 1 < n_draft) {
            if (use_fp8_layers_) {
                kernels::matmul_fp8_rowwise_m1_anyk(w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                                                    d_norm_.as<float>(), d_h_state_.as<float>(),
                                                    d_backbone_, d_assist_, stream);
            } else {
                kernels::matmul(w_post_proj_.data(), w_post_proj_dt_,
                                d_norm_.as<float>(), d_h_state_.as<float>(),
                                1, d_backbone_, d_assist_, ws, stream);
            }
            // Save post-proj hidden state for 2-level EAGLE-2 sibling branch expansion (< 0.001 ms D2D!)
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                d_h_spine_.as<float>() + static_cast<size_t>(step) * d_backbone_,
                d_h_state_.as<float>(),
                static_cast<size_t>(d_backbone_) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
    }
}

void Gemma4MtpDrafter::run_branch_steps_body(const ManagedTensor* target_tok_embd,
                                             const PagedKVCache& target_kv,
                                             int B,
                                             int n_steps,
                                             cudaStream_t stream) {
    const float target_embd_scale = std::sqrt(static_cast<float>(d_backbone_));

    for (int step = 0; step < n_steps; ++step) {
        if (step > 0) {
            for (int b = 0; b < B; ++b) {
                kernels::increment_i32_gpu(d_br_pos_.as<int32_t>() + b, stream);
            }
        }

        // 1. Gather B target token embeddings in one launch
        if (target_tok_embd->repacked && target_tok_embd->meta.dtype == DType::Q6_K) {
            kernels::get_rows_repacked_q6_k(target_tok_embd->gpu_ptr,
                                            d_br_tok_ids_.as<int32_t>(), d_br_x_target_.as<float>(),
                                            B, static_cast<int>(target_tok_embd->meta.dims[1]),
                                            d_backbone_, target_embd_scale, stream);
        } else {
            kernels::get_rows_f32(target_tok_embd->gpu_ptr, target_tok_embd->meta.dtype,
                                  d_br_tok_ids_.as<int32_t>(), d_br_x_target_.as<float>(),
                                  B, d_backbone_, target_embd_scale, stream);
        }

        // 2. Concat [x, h_state] for all B branches -> [B, 5120]
        kernels::concat_last_dim(d_br_x_target_.as<float>(), d_backbone_,
                                 d_br_h_state_.as<float>(), d_backbone_,
                                 d_br_xh_.as<float>(), B, stream);

        // 3. Batched pre_projection (1 weight read for ALL B branches!)
        kernels::matmul_fp8_rowwise_batched_anyk(w_pre_proj_fp8_.data, w_pre_proj_fp8_.scales,
                                                 d_br_xh_.as<float>(), d_br_hidden_.as<float>(),
                                                 B, d_assist_, 2 * d_backbone_, stream);

        // 4. 4 L2-pinned FP8 assistant layers batched across all B branches
        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[il];
            const bool is_swa = is_swa_[il];
            const int hd = is_swa ? head_dim_swa_ : head_dim_global_;
            const float fbase = is_swa ? freq_base_swa_ : freq_base_global_;
            const int q_dim = n_heads_ * hd;
            const int kv_layer = is_swa ? target_swa_kv_layer_ : target_global_kv_layer_;

            kernels::rms_norm(d_br_hidden_.as<float>(), lw.attn_norm.as<float>(),
                              d_br_norm_.as<float>(), B, d_assist_, eps_, 1.0f, stream);
            kernels::matmul_fp8_rowwise_batched_anyk(lw.wq_fp8.data, lw.wq_fp8.scales,
                                                     d_br_norm_.as<float>(), d_br_q_.as<float>(),
                                                     B, q_dim, d_assist_, stream);
            kernels::rms_norm_rope_inplace(d_br_q_.as<float>(), lw.attn_q_norm.as<float>(),
                                           d_br_pos_.as<int32_t>(),
                                           is_swa ? nullptr : w_rope_freqs_.as<float>(),
                                           B, n_heads_, hd, hd, eps_, fbase, stream);

            for (int b = 0; b < B; ++b) {
                kernels::flash_decoding_step(d_br_q_.as<float>() + static_cast<size_t>(b) * q_dim,
                                             target_kv, kv_layer,
                                             d_br_attn_out_.as<float>() + static_cast<size_t>(b) * q_dim,
                                             d_split_kv_.as<float>(), target_kv.d_seq_len(),
                                             n_heads_, 1.0f, stream);
            }

            kernels::matmul_fp8_rowwise_batched_anyk(lw.wo_fp8.data, lw.wo_fp8.scales,
                                                     d_br_attn_out_.as<float>(), d_br_proj_.as<float>(),
                                                     B, d_assist_, q_dim, stream);
            kernels::rms_norm_residual_add(d_br_proj_.as<float>(), lw.post_attn_norm.as<float>(),
                                           d_br_hidden_.as<float>(), nullptr, B, d_assist_, eps_, stream);

            kernels::rms_norm(d_br_hidden_.as<float>(), lw.ffn_norm.as<float>(),
                              d_br_norm_.as<float>(), B, d_assist_, eps_, 1.0f, stream);
            kernels::matmul_fp8_rowwise_gate_up_geglu_batched(
                lw.gate_fp8.data, lw.gate_fp8.scales,
                lw.up_fp8.data, lw.up_fp8.scales,
                d_br_norm_.as<float>(), d_br_ffn_gate_.as<float>(),
                B, n_ff_, d_assist_, stream);
            kernels::matmul_fp8_rowwise_batched_anyk(lw.down_fp8.data, lw.down_fp8.scales,
                                                     d_br_ffn_gate_.as<float>(), d_br_proj_.as<float>(),
                                                     B, d_assist_, n_ff_, stream);
            kernels::rms_norm_residual_add(d_br_proj_.as<float>(), lw.post_ffw_norm.as<float>(),
                                           d_br_hidden_.as<float>(),
                                           lw.out_scale ? lw.out_scale.as<float>() : nullptr,
                                           B, d_assist_, eps_, stream);
        }

        // 5. Final norm + Batched Q4_G32 LM Head Top-1 (reads 37.7 MB ONCE for ALL B branches!)
        kernels::rms_norm(d_br_hidden_.as<float>(), w_output_norm_.as<float>(),
                          d_br_norm_.as<float>(), B, d_assist_, eps_, 1.0f, stream);
        kernels::matmul_q4_g32_lm_top1_batched(
            w_tok_q4_qs_.data(), w_tok_q4_scales_.data(),
            d_br_norm_.as<float>(), B, n_vocab_, d_assist_,
            d_argmax_scratch_.data(),
            d_br_tok_ids_.as<int32_t>(),
            d_br_out_.as<int32_t>() + step * B,
            stream);

        if (step + 1 < n_steps) {
            kernels::matmul_fp8_rowwise_batched_anyk(w_post_proj_fp8_.data, w_post_proj_fp8_.scales,
                                                     d_br_norm_.as<float>(), d_br_h_state_.as<float>(),
                                                     B, d_backbone_, d_assist_, stream);
        }
    }
}

Status Gemma4MtpDrafter::draft_branches_batched(const ManagedTensor* target_tok_embd,
                                                const int32_t* branch_seed_toks,
                                                const int32_t* branch_spine_steps,
                                                const int32_t* branch_positions,
                                                int B,
                                                int n_steps,
                                                const PagedKVCache& target_kv,
                                                cudaStream_t stream,
                                                std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (!loaded_ || !use_fp8_layers_ || !use_q4_lm_head_ || B <= 0 || B > 8 || n_steps <= 0 || n_steps > 4) {
        return Status::Error(1, "Batched branch drafting unavailable");
    }

    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_br_tok_ids_.data(), branch_seed_toks,
                                     static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_br_pos_.data(), branch_positions,
                                     static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    for (int b = 0; b < B; ++b) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(
            d_br_h_state_.as<float>() + static_cast<size_t>(b) * d_backbone_,
            d_h_spine_.as<float>() + static_cast<size_t>(branch_spine_steps[b]) * d_backbone_,
            static_cast<size_t>(d_backbone_) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }

    if (graph_kv_ptr_ != &target_kv || graph_target_embd_ptr_ != target_tok_embd->gpu_ptr ||
        graph_br_b_ != B || graph_br_steps_ != n_steps) {
        if (branch_graph_exec_) { cudaGraphExecDestroy(branch_graph_exec_); branch_graph_exec_ = nullptr; }
        if (branch_graph_) { cudaGraphDestroy(branch_graph_); branch_graph_ = nullptr; }
        graph_br_b_ = 0;
        graph_br_steps_ = 0;
    }
    if (!branch_graph_exec_) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        run_branch_steps_body(target_tok_embd, target_kv, B, n_steps, stream);
        SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &branch_graph_));
        SONIC_CUDA_CHECK(cudaGraphInstantiate(&branch_graph_exec_, branch_graph_, nullptr, nullptr, 0));
        graph_kv_ptr_ = &target_kv;
        graph_target_embd_ptr_ = target_tok_embd->gpu_ptr;
        graph_br_b_ = B;
        graph_br_steps_ = n_steps;
    }

    SONIC_CUDA_CHECK(cudaGraphLaunch(branch_graph_exec_, stream));

    out_tokens.resize(static_cast<size_t>(B * n_steps));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(out_tokens.data(), d_br_out_.data(),
                                     out_tokens.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::Ok();
}

Status Gemma4MtpDrafter::draft_tokens_top2(const ManagedTensor* target_tok_embd,
                                           int32_t seed_token,
                                           const float* d_h_nextn_target,
                                           const PagedKVCache& target_kv,
                                           int start_pos,
                                           int n_draft,
                                           cudaStream_t stream,
                                           std::vector<int32_t>& out_top1,
                                           std::vector<int32_t>& out_top2,
                                           std::vector<float>& out_margins) {
    out_top1.clear();
    out_top2.clear();
    out_margins.clear();
    if (!loaded_ || !target_tok_embd || !target_tok_embd->gpu_ptr || !d_h_nextn_target || n_draft <= 0) {
        return Status::Error(1, "MTP drafter not ready");
    }
    const int kv_len = target_kv.seq_len();
    if (kv_len <= 0 || n_draft > 16) return Status::Ok();

    // Pin the 10.9 MiB contiguous 4-layer assistant FP8 pool inside Ada's 24 MB L2 cache ONCE per stream!
    if (use_fp8_layers_ && w_fp8_pool_.data() && l2_pinned_stream_ != stream) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = w_fp8_pool_.data();
        attr.accessPolicyWindow.num_bytes = w_fp8_pool_.size();
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        l2_pinned_stream_ = stream;
    }

    const int32_t pos0 = start_pos;
    const int32_t kv_pos = kv_len - 1;
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_id_.data(), &seed_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pos_.data(), &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_kv_pos_.data(), &kv_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_h_state_.data(), d_h_nextn_target,
                                     static_cast<size_t>(d_backbone_) * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));

    if (graph_kv_ptr_ != &target_kv || graph_target_embd_ptr_ != target_tok_embd->gpu_ptr ||
        graph_n_draft_ != n_draft) {
        destroy_draft_graph();
    }
    if (!draft_graph_exec_) {
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        run_draft_steps_body(target_tok_embd, target_kv, n_draft, stream);
        SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &draft_graph_));
        SONIC_CUDA_CHECK(cudaGraphInstantiate(&draft_graph_exec_, draft_graph_, nullptr, nullptr, 0));
        graph_kv_ptr_ = &target_kv;
        graph_target_embd_ptr_ = target_tok_embd->gpu_ptr;
        graph_n_draft_ = n_draft;
    }

    SONIC_CUDA_CHECK(cudaGraphLaunch(draft_graph_exec_, stream));

    // Single pinned D2H copy (192 bytes!) instead of 3 pageable D2H copies!
    SONIC_CUDA_CHECK(cudaMemcpyAsync(h_draft_pinned_, d_draft_pack_.data(),
                                     48 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

    out_top1.assign(h_draft_pinned_, h_draft_pinned_ + n_draft);
    out_top2.assign(h_draft_pinned_ + 16, h_draft_pinned_ + 16 + n_draft);
    const float* pm = reinterpret_cast<const float*>(h_draft_pinned_ + 32);
    out_margins.assign(pm, pm + n_draft);
    return Status::Ok();
}

Status Gemma4MtpDrafter::draft_tokens(const ManagedTensor* target_tok_embd,
                                      int32_t seed_token,
                                      const float* d_h_nextn_target,
                                      const PagedKVCache& target_kv,
                                      int start_pos,
                                      int n_draft,
                                      cudaStream_t stream,
                                      std::vector<int32_t>& out_draft_tokens) {
    std::vector<int32_t> top2;
    std::vector<float> margins;
    return draft_tokens_top2(target_tok_embd, seed_token, d_h_nextn_target, target_kv,
                             start_pos, n_draft, stream, out_draft_tokens, top2, margins);
}

void Gemma4MtpDrafter::record_verification(int n_drafted, int n_accepted) {
    total_drafted_ += static_cast<uint64_t>(n_drafted);
    total_accepted_ += static_cast<uint64_t>(n_accepted);
    ++total_steps_;
}

void Gemma4MtpDrafter::reset_stats() {
    total_drafted_ = 0;
    total_accepted_ = 0;
    total_steps_ = 0;
}

double Gemma4MtpDrafter::acceptance_rate() const {
    if (total_drafted_ == 0) return 0.0;
    return static_cast<double>(total_accepted_) / static_cast<double>(total_drafted_);
}

double Gemma4MtpDrafter::estimated_speedup() const {
    if (total_steps_ == 0) return 1.0;
    // Average tokens emitted per verification step = (total_accepted + total_steps) / total_steps
    return static_cast<double>(total_accepted_ + total_steps_) / static_cast<double>(total_steps_);
}

} // namespace sonic
