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
    } catch (const std::exception& e) {
        unload();
        return Status::Error(2, e.what());
    }

    // Allocate compact decode scratch (~2 MB)
    const int max_q_dim = n_heads_ * std::max(head_dim_swa_, head_dim_global_);
    d_tok_id_.allocate(sizeof(int32_t));
    d_pos_.allocate(sizeof(int32_t));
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
    d_logits_.allocate(static_cast<size_t>(n_vocab_) * sizeof(float));
    d_argmax_scratch_.allocate(4096);

    loaded_ = true;
    return Status::Ok();
}

void Gemma4MtpDrafter::unload() {
    layers_.clear();
    w_tok_embd_.free();
    w_output_norm_.free();
    w_rope_freqs_.free();
    w_pre_proj_.free();
    w_post_proj_.free();
    d_tok_id_.free();
    d_pos_.free();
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
    d_argmax_scratch_.free();
    vram_bytes_ = 0;
    loaded_ = false;
}

Status Gemma4MtpDrafter::draft_tokens(const ManagedTensor* target_tok_embd,
                                      int32_t seed_token,
                                      const float* d_h_nextn_target,
                                      const PagedKVCache& target_kv,
                                      int start_pos,
                                      int n_draft,
                                      cudaStream_t stream,
                                      std::vector<int32_t>& out_draft_tokens) {
    out_draft_tokens.clear();
    if (!loaded_ || !target_tok_embd || !target_tok_embd->gpu_ptr || !d_h_nextn_target || n_draft <= 0) {
        return Status::Error(1, "MTP drafter not ready");
    }

    // Initialize recurrent hidden state h from target's post-output-norm state
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_h_state_.data(), d_h_nextn_target,
                                     static_cast<size_t>(d_backbone_) * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));

    const float target_embd_scale = std::sqrt(static_cast<float>(d_backbone_));
    kernels::MatmulWorkspace ws{};
    kernels::SampleParams greedy{};
    greedy.temperature = 0.0f;

    int32_t cur_tok = seed_token;
    out_draft_tokens.reserve(static_cast<size_t>(n_draft));

    // Notice: KV cache currently contains valid keys/values up to position `start_pos - 1`
    // (i.e. target_kv.seq_len() == start_pos). Assistant attends over existing target KV prefix!
    const int kv_len = target_kv.seq_len();
    if (kv_len <= 0) return Status::Ok();

    for (int step = 0; step < n_draft; ++step) {
        const int32_t pos = start_pos + step;
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_id_.data(), &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pos_.data(), &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        // 1. x = target_tok_embd[cur_tok] * sqrt(2560)
        kernels::get_rows_f32(target_tok_embd->gpu_ptr, target_tok_embd->meta.dtype,
                              d_tok_id_.as<int32_t>(), d_x_target_.as<float>(),
                              1, d_backbone_, target_embd_scale, stream);

        // 2. xh = concat(x, h_state) -> [5120]
        kernels::concat_last_dim(d_x_target_.as<float>(), d_backbone_,
                                 d_h_state_.as<float>(), d_backbone_,
                                 d_xh_.as<float>(), 1, stream);

        // 3. cur = pre_projection(xh) -> [256]
        kernels::matmul(w_pre_proj_.data(), w_pre_proj_dt_,
                        d_xh_.as<float>(), d_hidden_.as<float>(),
                        1, d_assist_, 2 * d_backbone_, ws, stream);

        // 4. 4 assistant layers sharing target KV (layer 22 SWA, layer 23 Global)
        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[il];
            const bool is_swa = is_swa_[il];
            const int hd = is_swa ? head_dim_swa_ : head_dim_global_;
            const float fbase = is_swa ? freq_base_swa_ : freq_base_global_;
            const int q_dim = n_heads_ * hd;
            const int kv_layer = is_swa ? target_swa_kv_layer_ : target_global_kv_layer_;

            kernels::rms_norm(d_hidden_.as<float>(), lw.attn_norm.as<float>(),
                              d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);

            kernels::matmul(lw.wq.data(), lw.wq_dt,
                            d_norm_.as<float>(), d_q_.as<float>(),
                            1, q_dim, d_assist_, ws, stream);
            kernels::rms_norm(d_q_.as<float>(), lw.attn_q_norm.as<float>(),
                              d_q_.as<float>(), n_heads_, hd, eps_, 1.0f, stream);
            kernels::rope_inplace(d_q_.as<float>(), d_pos_.as<int32_t>(),
                                  is_swa ? nullptr : w_rope_freqs_.as<float>(),
                                  1, n_heads_, hd, hd, fbase, true, 0, stream);

            // Attend to target KV prefix [0 .. kv_len - 1]
            kernels::flash_attention_prefill(d_q_.as<float>(), target_kv, kv_layer,
                                             d_attn_out_.as<float>(), kv_len - 1, 1,
                                             n_heads_, 1.0f, stream);

            kernels::matmul(lw.wo.data(), lw.wo_dt,
                            d_attn_out_.as<float>(), d_proj_.as<float>(),
                            1, d_assist_, q_dim, ws, stream);
            kernels::rms_norm(d_proj_.as<float>(), lw.post_attn_norm.as<float>(),
                              d_proj_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
            kernels::add_f32(d_hidden_.as<float>(), d_proj_.as<float>(),
                             d_hidden_.as<float>(), d_assist_, stream);

            // FFN (GeGLU)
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
            kernels::rms_norm(d_proj_.as<float>(), lw.post_ffw_norm.as<float>(),
                              d_proj_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);
            kernels::add_f32(d_hidden_.as<float>(), d_proj_.as<float>(),
                             d_hidden_.as<float>(), d_assist_, stream);

            if (lw.out_scale) {
                kernels::scale_f32(d_hidden_.as<float>(), d_hidden_.as<float>(),
                                   1.0f, lw.out_scale.as<float>(), d_assist_, stream);
            }
        }

        // 5. Final output norm -> draft logits + recurrent h_next
        kernels::rms_norm(d_hidden_.as<float>(), w_output_norm_.as<float>(),
                          d_norm_.as<float>(), 1, d_assist_, eps_, 1.0f, stream);

        kernels::matmul(w_tok_embd_.data(), w_tok_embd_dt_,
                        d_norm_.as<float>(), d_logits_.as<float>(),
                        1, n_vocab_, d_assist_, ws, stream);

        if (step + 1 < n_draft) {
            kernels::matmul(w_post_proj_.data(), w_post_proj_dt_,
                            d_norm_.as<float>(), d_h_state_.as<float>(),
                            1, d_backbone_, d_assist_, ws, stream);
        }

        int32_t next_tok = kernels::sample_token_gpu(
            d_logits_.as<float>(), n_vocab_, greedy, {},
            d_argmax_scratch_.data(), d_argmax_scratch_.size(), stream);
        out_draft_tokens.push_back(next_tok);
        cur_tok = next_tok;
    }

    return Status::Ok();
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
