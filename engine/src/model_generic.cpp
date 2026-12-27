#include "sonic/model.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace sonic {

namespace {

// Per-instance fast-path state for GenericTransformerModel (keeps model.h ABI untouched
// while giving Llama/Qwen/Mistral/DeepSeek/MoE SuperTile repacking, Q8_1/Q8_K TC, and M=1 CUDA Graphs!)
struct GenericFastState {
    CudaBuffer d_q8_x;
    CudaBuffer d_q8_ffn;
    CudaBuffer d_q8k_x;
    CudaBuffer d_f16_y_scratch;
    CudaBuffer d_greedy_ids;
    CudaBuffer d_lm_argmax_scratch;
    bool all_compute_on_vram = false;

    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    cudaGraph_t decode_graph_greedy = nullptr;
    cudaGraphExec_t decode_graph_greedy_exec = nullptr;
    const PagedKVCache* graph_kv_ptr = nullptr;
    uint32_t graph_hits = 0;

    void destroy_graphs() {
        auto kill = [](cudaGraphExec_t& ex, cudaGraph_t& gr) {
            if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
            if (gr) { cudaGraphDestroy(gr); gr = nullptr; }
        };
        kill(decode_graph_exec, decode_graph);
        kill(decode_graph_greedy_exec, decode_graph_greedy);
        graph_kv_ptr = nullptr;
    }

    void free_all() {
        destroy_graphs();
        d_q8_x.free();
        d_q8_ffn.free();
        d_q8k_x.free();
        d_f16_y_scratch.free();
        d_greedy_ids.free();
        d_lm_argmax_scratch.free();
        all_compute_on_vram = false;
        graph_hits = 0;
    }
};

std::mutex& generic_state_mutex() {
    static std::mutex* mu = new std::mutex();
    return *mu;
}

std::unordered_map<const GenericTransformerModel*, GenericFastState>& generic_state_map() {
    static auto* m = new std::unordered_map<const GenericTransformerModel*, GenericFastState>();
    return *m;
}

GenericFastState& get_fast_state(const GenericTransformerModel* self) {
    std::lock_guard<std::mutex> lk(generic_state_mutex());
    return generic_state_map()[self];
}

void erase_fast_state(const GenericTransformerModel* self) {
    std::lock_guard<std::mutex> lk(generic_state_mutex());
    auto& m = generic_state_map();
    auto it = m.find(self);
    if (it != m.end()) {
        it->second.free_all();
        m.erase(it);
    }
}

void repack_if_eligible(ManagedTensor* t, TieredMemoryManager& mem) {
    if (!t || t->tier != TensorTier::VRAM || t->repacked || !t->gpu_ptr) return;
    const int K = static_cast<int>(t->meta.dims[0]);
    const int N = static_cast<int>(t->meta.dims[1]);
    if (K <= 0 || N <= 0 || (K % 256) != 0 || (N % 16) != 0) return;
    if (t->meta.dtype == DType::Q4_K) {
        CudaBuffer dst(kernels::repacked_q4_k_bytes(N, K));
        kernels::repack_q4_k(t->gpu_ptr, dst.data(), N, K, nullptr, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        mem.replace_vram_buffer(t, std::move(dst), true);
    } else if (t->meta.dtype == DType::Q6_K) {
        CudaBuffer dst(kernels::repacked_q6_k_bytes(N, K));
        kernels::repack_q6_k(t->gpu_ptr, dst.data(), N, K, nullptr, nullptr);
        SONIC_CUDA_CHECK(cudaDeviceSynchronize());
        mem.replace_vram_buffer(t, std::move(dst), true);
    }
}

void run_matmul_smart(ManagedTensor* w,
                      TieredMemoryManager& mem,
                      const float* x_f32,
                      const kernels::BlockQ8_1* x_q8,
                      const kernels::BlockQ8_K* x_q8k,
                      const void* x_f16,
                      float* y_f32,
                      int M, int N, int K,
                      const kernels::MatmulWorkspace& ws,
                      cudaStream_t stream) {
    void* w_ptr = mem.get_gpu_ptr(w, stream);
    if (w->repacked && w->meta.dtype == DType::Q4_K) {
        if (M == 1 && x_q8) {
            kernels::matmul_repacked_q4_k_m1_v3(w_ptr, x_q8, y_f32, N, K, stream);
            return;
        }
        if (M <= 32 && x_q8) {
            kernels::matmul_repacked_q4_k_q8_1(w_ptr, x_q8, y_f32, false, M, N, K, stream);
            return;
        }
        if (M > 32 && x_q8k) {
            kernels::matmul_repacked_q4_k_q8_k(w_ptr, x_q8k, y_f32, false, M, N, K, stream);
            return;
        }
    }
    if (w->repacked && w->meta.dtype == DType::Q6_K) {
        if (M == 1 && x_q8) {
            kernels::matmul_repacked_q6_k_m1_v3(w_ptr, x_q8, y_f32, N, K, 0.0f, stream);
            return;
        }
        if (M > 1 && x_f16) {
            kernels::matmul_repacked_q6_k_f16(w_ptr, x_f16, y_f32, false, M, N, K, 0.0f, stream);
            return;
        }
    }
    if (M <= 8 && x_q8 && (w->meta.dtype == DType::Q4_K || w->meta.dtype == DType::Q6_K) && (K % 256) == 0) {
        kernels::matmul_q8_1(w_ptr, w->meta.dtype, x_q8, y_f32, M, N, K, stream);
        return;
    }
    kernels::matmul(w_ptr, w->meta.dtype, x_f32, y_f32, M, N, K, ws, stream);
}

} // namespace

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
    erase_fast_state(this);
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

    // Repack all VRAM-resident Q4_K / Q6_K matrices into sm_89 SuperTile layout!
    repack_if_eligible(w_tok_embd_, mem);
    repack_if_eligible(w_output_, mem);
    auto& fst = get_fast_state(this);
    fst.all_compute_on_vram = (w_tok_embd_->tier == TensorTier::VRAM &&
                               w_output_->tier == TensorTier::VRAM &&
                               w_output_norm_->tier == TensorTier::VRAM);
    for (auto& lw : layers_) {
        repack_if_eligible(lw.wq, mem);
        repack_if_eligible(lw.wk, mem);
        repack_if_eligible(lw.wv, mem);
        repack_if_eligible(lw.wo, mem);
        repack_if_eligible(lw.ffn_gate, mem);
        repack_if_eligible(lw.ffn_up, mem);
        repack_if_eligible(lw.ffn_down, mem);
        for (auto* e : lw.exp_gate) repack_if_eligible(e, mem);
        for (auto* e : lw.exp_up)   repack_if_eligible(e, mem);
        for (auto* e : lw.exp_down) repack_if_eligible(e, mem);

        if (lw.attn_norm->tier != TensorTier::VRAM || lw.wq->tier != TensorTier::VRAM ||
            lw.wk->tier != TensorTier::VRAM || lw.wv->tier != TensorTier::VRAM ||
            lw.wo->tier != TensorTier::VRAM || lw.ffn_norm->tier != TensorTier::VRAM ||
            (lw.q_norm && lw.q_norm->tier != TensorTier::VRAM) ||
            (lw.k_norm && lw.k_norm->tier != TensorTier::VRAM) ||
            (lw.ffn_gate && lw.ffn_gate->tier != TensorTier::VRAM) ||
            (lw.ffn_up && lw.ffn_up->tier != TensorTier::VRAM) ||
            (lw.ffn_down && lw.ffn_down->tier != TensorTier::VRAM)) {
            fst.all_compute_on_vram = false;
        }
    }

    d_f16_w_scratch_.allocate(64ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(24ULL * 1024 * 1024);
    fst.d_f16_y_scratch.allocate(16ULL * 1024 * 1024);
    fst.d_greedy_ids.allocate(32 * sizeof(int32_t));
    fst.d_lm_argmax_scratch.allocate(64ULL * 1024);
    ensure_scratch(256, 4);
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

    auto& fst = get_fast_state(this);
    fst.all_compute_on_vram = (w_tok_embd_->tier == TensorTier::VRAM &&
                               w_output_->tier == TensorTier::VRAM &&
                               w_output_norm_->tier == TensorTier::VRAM);
    for (const auto& lw : layers_) {
        if (lw.attn_norm->tier != TensorTier::VRAM || lw.wq->tier != TensorTier::VRAM ||
            lw.wk->tier != TensorTier::VRAM || lw.wv->tier != TensorTier::VRAM ||
            lw.wo->tier != TensorTier::VRAM || lw.ffn_norm->tier != TensorTier::VRAM ||
            (lw.q_norm && lw.q_norm->tier != TensorTier::VRAM) ||
            (lw.k_norm && lw.k_norm->tier != TensorTier::VRAM) ||
            lw.ffn_gate->tier != TensorTier::VRAM || lw.ffn_up->tier != TensorTier::VRAM ||
            lw.ffn_down->tier != TensorTier::VRAM) {
            fst.all_compute_on_vram = false;
            break;
        }
    }

    d_f16_w_scratch_.allocate(64ULL * 1024 * 1024);
    d_f16_x_scratch_.allocate(24ULL * 1024 * 1024);
    fst.d_f16_y_scratch.allocate(16ULL * 1024 * 1024);
    fst.d_greedy_ids.allocate(32 * sizeof(int32_t));
    fst.d_lm_argmax_scratch.allocate(64ULL * 1024);
    ensure_scratch(256, 4);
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
    const size_t max_k  = std::max<size_t>({static_cast<size_t>(cfg_.n_embd), q_dim,
                                            static_cast<size_t>(std::max(cfg_.n_ff, cfg_.n_ff_exp))});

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

    auto& fst = get_fast_state(this);
    // Invalidate captured M=1 CUDA graphs before reallocating scratch pointers!
    fst.destroy_graphs();
    fst.d_q8_x.allocate(M * ((max_k + 31) / 32) * sizeof(kernels::BlockQ8_1));
    fst.d_q8_ffn.allocate(M * ((max_k + 31) / 32) * sizeof(kernels::BlockQ8_1));
    fst.d_q8k_x.allocate(M * ((max_k + 255) / 256) * sizeof(kernels::BlockQ8_K));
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

    auto& fst = get_fast_state(this);
    const int q_dim  = cfg_.n_heads * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    const bool embd_q8_ok = (cfg_.n_embd % 32) == 0;
    const bool qdim_q8_ok = (q_dim % 32) == 0;
    const bool ff_q8_ok   = (cfg_.n_ff % 32) == 0;

    kernels::MatmulWorkspace ws;
    ws.cublas = cublas_.get();
    ws.f16_weight_scratch = d_f16_w_scratch_.data();
    ws.f16_weight_scratch_bytes = d_f16_w_scratch_.size();
    ws.f16_input_scratch = d_f16_x_scratch_.data();
    ws.f16_input_scratch_bytes = d_f16_x_scratch_.size();
    ws.f16_output_scratch = fst.d_f16_y_scratch.data();
    ws.f16_output_scratch_bytes = fst.d_f16_y_scratch.size();
    ws.q8_1_scratch = fst.d_q8_x.as<kernels::BlockQ8_1>();
    ws.q8_1_scratch_blocks = fst.d_q8_x.size() / sizeof(kernels::BlockQ8_1);

    auto run_m1_body = [&](bool use_fused_argmax) {
        if (w_tok_embd_->repacked && w_tok_embd_->meta.dtype == DType::Q6_K) {
            kernels::get_rows_repacked_q6_k(
                w_tok_embd_->gpu_ptr, d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                1, cfg_.n_vocab, cfg_.n_embd, 1.0f, stream);
        } else {
            kernels::get_rows_f32(
                w_tok_embd_->gpu_ptr, w_tok_embd_->meta.dtype,
                d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                1, cfg_.n_embd, 1.0f, stream);
        }

        auto* q8_buf = fst.d_q8_x.as<kernels::BlockQ8_1>();

        for (int il = 0; il < cfg_.n_layers; ++il) {
            const auto& lw = layers_[il];
            if (embd_q8_ok) {
                kernels::rms_norm_to_q8_1(
                    d_hidden_.as<float>(), static_cast<const float*>(lw.attn_norm->gpu_ptr),
                    d_norm_.as<float>(), q8_buf, 1, cfg_.n_embd, cfg_.rms_eps, stream);
            } else {
                kernels::rms_norm(
                    d_hidden_.as<float>(), static_cast<const float*>(lw.attn_norm->gpu_ptr),
                    d_norm_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            }

            if (embd_q8_ok && lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K &&
                lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K &&
                lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K) {
                kernels::matmul_repacked_q4_k_qkv_m1_v3(
                    lw.wq->gpu_ptr, q_dim, d_q_.as<float>(),
                    lw.wk->gpu_ptr, kv_dim, d_k_.as<float>(),
                    lw.wv->gpu_ptr, kv_dim, d_v_.as<float>(),
                    q8_buf, cfg_.n_embd, stream);
            } else {
                run_matmul_smart(lw.wq, *mem_, d_norm_.as<float>(), embd_q8_ok ? q8_buf : nullptr,
                                 nullptr, nullptr, d_q_.as<float>(), 1, q_dim, cfg_.n_embd, ws, stream);
                run_matmul_smart(lw.wk, *mem_, d_norm_.as<float>(), embd_q8_ok ? q8_buf : nullptr,
                                 nullptr, nullptr, d_k_.as<float>(), 1, kv_dim, cfg_.n_embd, ws, stream);
                run_matmul_smart(lw.wv, *mem_, d_norm_.as<float>(), embd_q8_ok ? q8_buf : nullptr,
                                 nullptr, nullptr, d_v_.as<float>(), 1, kv_dim, cfg_.n_embd, ws, stream);
            }

            if (lw.q_norm && cfg_.neox_rope) {
                kernels::rms_norm_rope_inplace(
                    d_q_.as<float>(), static_cast<const float*>(lw.q_norm->gpu_ptr),
                    d_positions_.as<int32_t>(), nullptr, 1, cfg_.n_heads,
                    cfg_.head_dim, cfg_.rope_dim, cfg_.rms_eps, cfg_.rope_freq_base, stream);
            } else {
                if (lw.q_norm) {
                    kernels::rms_norm(d_q_.as<float>(), static_cast<const float*>(lw.q_norm->gpu_ptr),
                                      d_q_.as<float>(), cfg_.n_heads, cfg_.head_dim, cfg_.rms_eps, 1.0f, stream);
                }
                kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(), nullptr,
                                      1, cfg_.n_heads, cfg_.head_dim, cfg_.rope_dim,
                                      cfg_.rope_freq_base, cfg_.neox_rope, 0, stream);
            }
            if (lw.k_norm && cfg_.neox_rope) {
                kernels::rms_norm_rope_inplace(
                    d_k_.as<float>(), static_cast<const float*>(lw.k_norm->gpu_ptr),
                    d_positions_.as<int32_t>(), nullptr, 1, cfg_.n_kv_heads,
                    cfg_.head_dim, cfg_.rope_dim, cfg_.rms_eps, cfg_.rope_freq_base, stream);
            } else {
                if (lw.k_norm) {
                    kernels::rms_norm(d_k_.as<float>(), static_cast<const float*>(lw.k_norm->gpu_ptr),
                                      d_k_.as<float>(), cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_eps, 1.0f, stream);
                }
                kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(), nullptr,
                                      1, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_dim,
                                      cfg_.rope_freq_base, cfg_.neox_rope, 0, stream);
            }

            kv.append_kv_single_gpu(il, d_k_.as<float>(), d_v_.as<float>(), d_positions_.as<int32_t>(), stream);

            kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         d_split_kv_.as<float>(), kv.d_seq_len(),
                                         cfg_.n_heads, cfg_.attn_scale, stream);

            if (qdim_q8_ok && (lw.wo->repacked || lw.wo->meta.dtype == DType::Q4_K || lw.wo->meta.dtype == DType::Q6_K)) {
                kernels::quantize_f32_to_q8_1(d_attn_out_.as<float>(), q8_buf, 1, q_dim, stream);
                run_matmul_smart(lw.wo, *mem_, d_attn_out_.as<float>(), q8_buf,
                                 nullptr, nullptr, d_proj_out_.as<float>(), 1, cfg_.n_embd, q_dim, ws, stream);
            } else {
                kernels::matmul(lw.wo->gpu_ptr, lw.wo->meta.dtype, d_attn_out_.as<float>(),
                                d_proj_out_.as<float>(), 1, cfg_.n_embd, q_dim, ws, stream);
            }
            kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                             d_hidden_.as<float>(), cfg_.n_embd, stream);

            if (embd_q8_ok) {
                kernels::rms_norm_to_q8_1(
                    d_hidden_.as<float>(), static_cast<const float*>(lw.ffn_norm->gpu_ptr),
                    d_norm_.as<float>(), q8_buf, 1, cfg_.n_embd, cfg_.rms_eps, stream);
            } else {
                kernels::rms_norm(
                    d_hidden_.as<float>(), static_cast<const float*>(lw.ffn_norm->gpu_ptr),
                    d_norm_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            }

            if (embd_q8_ok && ff_q8_ok && cfg_.n_embd <= 32768 && (cfg_.n_ff % 32) == 0 &&
                lw.ffn_gate->repacked && lw.ffn_gate->meta.dtype == DType::Q4_K &&
                lw.ffn_up->repacked && lw.ffn_up->meta.dtype == DType::Q4_K) {
                auto* q8_ffn_buf = fst.d_q8_ffn.as<kernels::BlockQ8_1>();
                const bool down_uses_q8 = (lw.ffn_down->repacked ||
                                           ((lw.ffn_down->meta.dtype == DType::Q4_K || lw.ffn_down->meta.dtype == DType::Q6_K) &&
                                            (cfg_.n_ff % 256) == 0));
                float* ffn_f32_out = down_uses_q8 ? nullptr : d_ffn_gate_.as<float>();
                if (cfg_.use_geglu) {
                    kernels::matmul_repacked_q4_k_gate_up_geglu_m1_v3(
                        lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr, q8_buf,
                        ffn_f32_out, q8_ffn_buf, cfg_.n_ff, cfg_.n_embd, stream);
                } else {
                    kernels::matmul_repacked_q4_k_gate_up_swiglu_m1_v3(
                        lw.ffn_gate->gpu_ptr, lw.ffn_up->gpu_ptr, q8_buf,
                        ffn_f32_out, q8_ffn_buf, cfg_.n_ff, cfg_.n_embd, stream);
                }
                run_matmul_smart(lw.ffn_down, *mem_, d_ffn_gate_.as<float>(), q8_ffn_buf,
                                 nullptr, nullptr, d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream);
            } else {
                run_matmul_smart(lw.ffn_gate, *mem_, d_norm_.as<float>(), embd_q8_ok ? q8_buf : nullptr,
                                 nullptr, nullptr, d_ffn_gate_.as<float>(), 1, cfg_.n_ff, cfg_.n_embd, ws, stream);
                run_matmul_smart(lw.ffn_up, *mem_, d_norm_.as<float>(), embd_q8_ok ? q8_buf : nullptr,
                                 nullptr, nullptr, d_ffn_up_.as<float>(), 1, cfg_.n_ff, cfg_.n_embd, ws, stream);
                if (cfg_.use_geglu) {
                    kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                       d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
                } else {
                    kernels::swiglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                        d_ffn_gate_.as<float>(), cfg_.n_ff, stream);
                }
                if (ff_q8_ok && (lw.ffn_down->repacked || lw.ffn_down->meta.dtype == DType::Q4_K || lw.ffn_down->meta.dtype == DType::Q6_K)) {
                    kernels::quantize_f32_to_q8_1(d_ffn_gate_.as<float>(), q8_buf, 1, cfg_.n_ff, stream);
                    run_matmul_smart(lw.ffn_down, *mem_, d_ffn_gate_.as<float>(), q8_buf,
                                     nullptr, nullptr, d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream);
                } else {
                    kernels::matmul(lw.ffn_down->gpu_ptr, lw.ffn_down->meta.dtype, d_ffn_gate_.as<float>(),
                                    d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff, ws, stream);
                }
            }
            kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                             d_hidden_.as<float>(), cfg_.n_embd, stream);
        }

        if (embd_q8_ok) {
            kernels::rms_norm_to_q8_1(
                d_hidden_.as<float>(), static_cast<const float*>(w_output_norm_->gpu_ptr),
                d_h_nextn_.as<float>(), q8_buf, 1, cfg_.n_embd, cfg_.rms_eps, stream);
        } else {
            kernels::rms_norm(
                d_hidden_.as<float>(), static_cast<const float*>(w_output_norm_->gpu_ptr),
                d_h_nextn_.as<float>(), 1, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
        }

        if (use_fused_argmax && embd_q8_ok && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K) {
            kernels::matmul_repacked_q6_k_q8_1_m1_argmax_v3(
                w_output_->gpu_ptr, q8_buf, fst.d_greedy_ids.as<int32_t>(),
                fst.d_lm_argmax_scratch.data(), cfg_.n_vocab, cfg_.n_embd, stream);
        } else {
            run_matmul_smart(w_output_, *mem_, d_h_nextn_.as<float>(), embd_q8_ok ? q8_buf : nullptr,
                             nullptr, nullptr, d_logits_.as<float>(), 1, cfg_.n_vocab, cfg_.n_embd, ws, stream);
        }
    };

    // Fast Path 1: M=1 Single-Token Decode via CUDA Graph (Llama/Qwen/Mistral/DeepSeek dense models!)
    const bool can_use_graph = (M == 1 && req.tokens != nullptr && req.d_raw_embeddings == nullptr &&
                                !req.return_embeddings && !req.skip_logits &&
                                fst.all_compute_on_vram && cfg_.n_experts == 0);
    if (can_use_graph) {
        const bool use_fused_argmax = (req.greedy_argmax_only && embd_q8_ok &&
                                       w_output_->repacked && w_output_->meta.dtype == DType::Q6_K);
        const int32_t tok = req.tokens[0];
        const int32_t pos = req.start_pos;
        kv.set_seq_len(pos + 1, stream);
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_.data(), &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_positions_.data(), &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (fst.graph_kv_ptr != &kv) {
            fst.destroy_graphs();
        }
        cudaGraph_t& g_ref = use_fused_argmax ? fst.decode_graph_greedy : fst.decode_graph;
        cudaGraphExec_t& ex_ref = use_fused_argmax ? fst.decode_graph_greedy_exec : fst.decode_graph_exec;
        if (!ex_ref) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            SONIC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_m1_body(use_fused_argmax);
            SONIC_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ref));
            SONIC_CUDA_CHECK(cudaGraphInstantiate(&ex_ref, g_ref, nullptr, nullptr, 0));
            fst.graph_kv_ptr = &kv;
        }
        SONIC_CUDA_CHECK(cudaGraphLaunch(ex_ref, stream));
        ++fst.graph_hits;

        out.d_logits = use_fused_argmax ? nullptr : d_logits_.as<float>();
        out.d_greedy_ids = use_fused_argmax ? fst.d_greedy_ids.as<int32_t>() : nullptr;
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = 1;
        return Status::Ok();
    }

    // General Prefill / MoE / Tiered-Offload Path (still accelerated with SuperTile repacked kernels!)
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
        if (w_tok_embd_->repacked && w_tok_embd_->meta.dtype == DType::Q6_K) {
            kernels::get_rows_repacked_q6_k(
                mem_->get_gpu_ptr(w_tok_embd_, stream), d_tok_ids_.as<int32_t>(),
                d_hidden_.as<float>(), M, cfg_.n_vocab, cfg_.n_embd, 1.0f, stream);
        } else {
            kernels::get_rows_f32(mem_->get_gpu_ptr(w_tok_embd_, stream), w_tok_embd_->meta.dtype,
                                  d_tok_ids_.as<int32_t>(), d_hidden_.as<float>(),
                                  M, cfg_.n_embd, 1.0f, stream);
        }
    } else if (req.d_raw_embeddings) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_hidden_.data(), req.d_raw_embeddings,
                                         static_cast<size_t>(M) * cfg_.n_embd * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream));
    }

    auto* q8_buf = fst.d_q8_x.as<kernels::BlockQ8_1>();
    auto* q8k_buf = fst.d_q8k_x.as<kernels::BlockQ8_K>();
    const bool embd_q8k_ok = (cfg_.n_embd % 256) == 0;
    const bool qdim_q8k_ok = (q_dim % 256) == 0;
    const bool ff_q8k_ok   = (cfg_.n_ff % 256) == 0;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        const bool any_qkv_repacked_q4 = (lw.wq->repacked && lw.wq->meta.dtype == DType::Q4_K) ||
                                         (lw.wk->repacked && lw.wk->meta.dtype == DType::Q4_K) ||
                                         (lw.wv->repacked && lw.wv->meta.dtype == DType::Q4_K);
        const bool any_qkv_repacked_q6 = (lw.wq->repacked && lw.wq->meta.dtype == DType::Q6_K) ||
                                         (lw.wk->repacked && lw.wk->meta.dtype == DType::Q6_K) ||
                                         (lw.wv->repacked && lw.wv->meta.dtype == DType::Q6_K);

        if (M <= 32 && embd_q8_ok) {
            kernels::rms_norm_to_q8_1(
                d_hidden_.as<float>(), static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                d_norm_.as<float>(), q8_buf, M, cfg_.n_embd, cfg_.rms_eps, stream);
        } else {
            kernels::rms_norm(
                d_hidden_.as<float>(), static_cast<const float*>(mem_->get_gpu_ptr(lw.attn_norm, stream)),
                d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
            if (M > 32 && embd_q8k_ok && any_qkv_repacked_q4) {
                kernels::quantize_f32_to_q8_k(d_norm_.as<float>(), q8k_buf, M, cfg_.n_embd, stream);
            }
        }
        void* norm_f16 = nullptr;
        if (M > 1 && any_qkv_repacked_q6 &&
            d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * sizeof(__half)) {
            kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(M) * cfg_.n_embd, stream);
            norm_f16 = d_f16_x_scratch_.data();
        }

        const auto* x_q8_use = (M <= 32 && embd_q8_ok) ? q8_buf : nullptr;
        const auto* x_q8k_use = (M > 32 && embd_q8k_ok && any_qkv_repacked_q4) ? q8k_buf : nullptr;
        run_matmul_smart(lw.wq, *mem_, d_norm_.as<float>(), x_q8_use, x_q8k_use, norm_f16,
                         d_q_.as<float>(), M, q_dim, cfg_.n_embd, ws, stream);
        run_matmul_smart(lw.wk, *mem_, d_norm_.as<float>(), x_q8_use, x_q8k_use, norm_f16,
                         d_k_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream);
        run_matmul_smart(lw.wv, *mem_, d_norm_.as<float>(), x_q8_use, x_q8k_use, norm_f16,
                         d_v_.as<float>(), M, kv_dim, cfg_.n_embd, ws, stream);

        if (lw.q_norm && cfg_.neox_rope) {
            kernels::rms_norm_rope_inplace(
                d_q_.as<float>(), static_cast<const float*>(mem_->get_gpu_ptr(lw.q_norm, stream)),
                d_positions_.as<int32_t>(), nullptr, M, cfg_.n_heads,
                cfg_.head_dim, cfg_.rope_dim, cfg_.rms_eps, cfg_.rope_freq_base, stream);
        } else {
            if (lw.q_norm) {
                kernels::rms_norm(d_q_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.q_norm, stream)),
                                  d_q_.as<float>(), M * cfg_.n_heads, cfg_.head_dim, cfg_.rms_eps, 1.0f, stream);
            }
            kernels::rope_inplace(d_q_.as<float>(), d_positions_.as<int32_t>(), nullptr,
                                  M, cfg_.n_heads, cfg_.head_dim, cfg_.rope_dim,
                                  cfg_.rope_freq_base, cfg_.neox_rope, 0, stream);
        }
        if (lw.k_norm && cfg_.neox_rope) {
            kernels::rms_norm_rope_inplace(
                d_k_.as<float>(), static_cast<const float*>(mem_->get_gpu_ptr(lw.k_norm, stream)),
                d_positions_.as<int32_t>(), nullptr, M, cfg_.n_kv_heads,
                cfg_.head_dim, cfg_.rope_dim, cfg_.rms_eps, cfg_.rope_freq_base, stream);
        } else {
            if (lw.k_norm) {
                kernels::rms_norm(d_k_.as<float>(),
                                  static_cast<const float*>(mem_->get_gpu_ptr(lw.k_norm, stream)),
                                  d_k_.as<float>(), M * cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_eps, 1.0f, stream);
            }
            kernels::rope_inplace(d_k_.as<float>(), d_positions_.as<int32_t>(), nullptr,
                                  M, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_dim,
                                  cfg_.rope_freq_base, cfg_.neox_rope, 0, stream);
        }

        kv.append_kv(il, d_k_.as<float>(), d_v_.as<float>(), req.start_pos, M, stream);

        if (M == 1) {
            kernels::flash_decoding_step(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                         d_split_kv_.as<float>(), kv.d_seq_len(),
                                         cfg_.n_heads, cfg_.attn_scale, stream);
        } else {
            kernels::flash_attention_prefill(d_q_.as<float>(), kv, il, d_attn_out_.as<float>(),
                                             req.start_pos, M, cfg_.n_heads, cfg_.attn_scale, stream, &ws);
        }

        const kernels::BlockQ8_1* wo_q8 = nullptr;
        const kernels::BlockQ8_K* wo_q8k = nullptr;
        void* wo_f16 = nullptr;
        if (M <= 32 && qdim_q8_ok && (lw.wo->repacked || lw.wo->meta.dtype == DType::Q4_K || lw.wo->meta.dtype == DType::Q6_K)) {
            kernels::quantize_f32_to_q8_1(d_attn_out_.as<float>(), q8_buf, M, q_dim, stream);
            wo_q8 = q8_buf;
        } else if (M > 32 && qdim_q8k_ok && lw.wo->repacked && lw.wo->meta.dtype == DType::Q4_K) {
            kernels::quantize_f32_to_q8_k(d_attn_out_.as<float>(), q8k_buf, M, q_dim, stream);
            wo_q8k = q8k_buf;
        } else if (M > 1 && lw.wo->repacked && lw.wo->meta.dtype == DType::Q6_K &&
                   d_f16_x_scratch_.size() >= static_cast<size_t>(M) * q_dim * sizeof(__half)) {
            kernels::cast_f32_to_f16(d_attn_out_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(M) * q_dim, stream);
            wo_f16 = d_f16_x_scratch_.data();
        }
        run_matmul_smart(lw.wo, *mem_, d_attn_out_.as<float>(), wo_q8, wo_q8k, wo_f16,
                         d_proj_out_.as<float>(), M, cfg_.n_embd, q_dim, ws, stream);
        kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                         d_hidden_.as<float>(), static_cast<int64_t>(M) * cfg_.n_embd, stream);

        if (lw.moe_router && !lw.exp_gate.empty() && cfg_.n_experts_used > 0) {
            kernels::rms_norm(d_hidden_.as<float>(),
                              static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                              d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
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
                if (embd_q8_ok) kernels::quantize_f32_to_q8_1(x_tok, q8_buf, 1, cfg_.n_embd, stream);
                for (int k = 0; k < cfg_.n_experts_used; ++k) {
                    const int e = h_idx[static_cast<size_t>(t) * cfg_.n_experts_used + k];
                    const float w = h_w[static_cast<size_t>(t) * cfg_.n_experts_used + k];
                    if (e < 0 || e >= cfg_.n_experts || !lw.exp_gate[e]) continue;
                    run_matmul_smart(lw.exp_gate[e], *mem_, x_tok, embd_q8_ok ? q8_buf : nullptr,
                                     nullptr, nullptr, d_ffn_gate_.as<float>(), 1, cfg_.n_ff_exp, cfg_.n_embd, ws, stream);
                    run_matmul_smart(lw.exp_up[e], *mem_, x_tok, embd_q8_ok ? q8_buf : nullptr,
                                     nullptr, nullptr, d_ffn_up_.as<float>(), 1, cfg_.n_ff_exp, cfg_.n_embd, ws, stream);
                    kernels::swiglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                        d_ffn_gate_.as<float>(), cfg_.n_ff_exp, stream);
                    if ((cfg_.n_ff_exp % 32) == 0 &&
                        (lw.exp_down[e]->repacked || lw.exp_down[e]->meta.dtype == DType::Q4_K || lw.exp_down[e]->meta.dtype == DType::Q6_K)) {
                        auto* q8_ffn_buf = fst.d_q8_ffn.as<kernels::BlockQ8_1>();
                        kernels::quantize_f32_to_q8_1(d_ffn_gate_.as<float>(), q8_ffn_buf, 1, cfg_.n_ff_exp, stream);
                        run_matmul_smart(lw.exp_down[e], *mem_, d_ffn_gate_.as<float>(), q8_ffn_buf,
                                         nullptr, nullptr, d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff_exp, ws, stream);
                    } else {
                        kernels::matmul(mem_->get_gpu_ptr(lw.exp_down[e], stream), lw.exp_down[e]->meta.dtype,
                                        d_ffn_gate_.as<float>(), d_proj_out_.as<float>(), 1, cfg_.n_embd, cfg_.n_ff_exp, ws, stream);
                    }
                    kernels::add_scaled_f32(acc_tok, d_proj_out_.as<float>(), acc_tok, w, cfg_.n_embd, stream);
                }
            }
            kernels::add_f32(d_hidden_.as<float>(), d_moe_acc_.as<float>(),
                             d_hidden_.as<float>(), static_cast<int64_t>(M) * cfg_.n_embd, stream);
        } else {
            const bool ffn_q4 = (lw.ffn_gate->repacked && lw.ffn_gate->meta.dtype == DType::Q4_K) ||
                                (lw.ffn_up->repacked && lw.ffn_up->meta.dtype == DType::Q4_K);
            const bool ffn_q6 = (lw.ffn_gate->repacked && lw.ffn_gate->meta.dtype == DType::Q6_K) ||
                                (lw.ffn_up->repacked && lw.ffn_up->meta.dtype == DType::Q6_K);
            if (M <= 32 && embd_q8_ok) {
                kernels::rms_norm_to_q8_1(
                    d_hidden_.as<float>(), static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                    d_norm_.as<float>(), q8_buf, M, cfg_.n_embd, cfg_.rms_eps, stream);
            } else {
                kernels::rms_norm(
                    d_hidden_.as<float>(), static_cast<const float*>(mem_->get_gpu_ptr(lw.ffn_norm, stream)),
                    d_norm_.as<float>(), M, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
                if (M > 32 && embd_q8k_ok && ffn_q4) {
                    kernels::quantize_f32_to_q8_k(d_norm_.as<float>(), q8k_buf, M, cfg_.n_embd, stream);
                }
            }
            void* ffn_f16 = nullptr;
            if (M > 1 && ffn_q6 &&
                d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_embd * sizeof(__half)) {
                kernels::cast_f32_to_f16(d_norm_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(M) * cfg_.n_embd, stream);
                ffn_f16 = d_f16_x_scratch_.data();
            }

            const auto* fx_q8 = (M <= 32 && embd_q8_ok) ? q8_buf : nullptr;
            const auto* fx_q8k = (M > 32 && embd_q8k_ok && ffn_q4) ? q8k_buf : nullptr;
            run_matmul_smart(lw.ffn_gate, *mem_, d_norm_.as<float>(), fx_q8, fx_q8k, ffn_f16,
                             d_ffn_gate_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, ws, stream);
            run_matmul_smart(lw.ffn_up, *mem_, d_norm_.as<float>(), fx_q8, fx_q8k, ffn_f16,
                             d_ffn_up_.as<float>(), M, cfg_.n_ff, cfg_.n_embd, ws, stream);
            if (cfg_.use_geglu) {
                kernels::geglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                   d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
            } else {
                kernels::swiglu_f32(d_ffn_gate_.as<float>(), d_ffn_up_.as<float>(),
                                    d_ffn_gate_.as<float>(), static_cast<int64_t>(M) * cfg_.n_ff, stream);
            }

            const kernels::BlockQ8_1* dn_q8 = nullptr;
            const kernels::BlockQ8_K* dn_q8k = nullptr;
            void* dn_f16 = nullptr;
            if (M <= 32 && ff_q8_ok && (lw.ffn_down->repacked || lw.ffn_down->meta.dtype == DType::Q4_K || lw.ffn_down->meta.dtype == DType::Q6_K)) {
                kernels::quantize_f32_to_q8_1(d_ffn_gate_.as<float>(), q8_buf, M, cfg_.n_ff, stream);
                dn_q8 = q8_buf;
            } else if (M > 32 && ff_q8k_ok && lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q4_K) {
                kernels::quantize_f32_to_q8_k(d_ffn_gate_.as<float>(), q8k_buf, M, cfg_.n_ff, stream);
                dn_q8k = q8k_buf;
            } else if (M > 1 && lw.ffn_down->repacked && lw.ffn_down->meta.dtype == DType::Q6_K &&
                       d_f16_x_scratch_.size() >= static_cast<size_t>(M) * cfg_.n_ff * sizeof(__half)) {
                kernels::cast_f32_to_f16(d_ffn_gate_.as<float>(), d_f16_x_scratch_.data(),
                                         static_cast<int64_t>(M) * cfg_.n_ff, stream);
                dn_f16 = d_f16_x_scratch_.data();
            }
            run_matmul_smart(lw.ffn_down, *mem_, d_ffn_gate_.as<float>(), dn_q8, dn_q8k, dn_f16,
                             d_proj_out_.as<float>(), M, cfg_.n_embd, cfg_.n_ff, ws, stream);
            kernels::add_f32(d_hidden_.as<float>(), d_proj_out_.as<float>(),
                             d_hidden_.as<float>(), static_cast<int64_t>(M) * cfg_.n_embd, stream);
        }
    }

    if (req.skip_logits && !req.return_embeddings) {
        out.d_logits = nullptr;
        out.d_greedy_ids = nullptr;
        out.d_h_nextn = d_h_nextn_.as<float>();
        out.n_out = 0;
        return Status::Ok();
    }

    const float* final_in = d_hidden_.as<float>();
    int out_rows = M;
    if (!req.return_all_logits && !req.return_embeddings && M > 1) {
        final_in = d_hidden_.as<float>() + static_cast<size_t>(M - 1) * cfg_.n_embd;
        out_rows = 1;
    }

    if (out_rows <= 32 && embd_q8_ok) {
        kernels::rms_norm_to_q8_1(
            final_in, static_cast<const float*>(mem_->get_gpu_ptr(w_output_norm_, stream)),
            d_h_nextn_.as<float>(), q8_buf, out_rows, cfg_.n_embd, cfg_.rms_eps, stream);
    } else {
        kernels::rms_norm(
            final_in, static_cast<const float*>(mem_->get_gpu_ptr(w_output_norm_, stream)),
            d_h_nextn_.as<float>(), out_rows, cfg_.n_embd, cfg_.rms_eps, 1.0f, stream);
    }

    if (!req.return_embeddings) {
        void* lm_f16 = nullptr;
        if (out_rows > 1 && w_output_->repacked && w_output_->meta.dtype == DType::Q6_K &&
            d_f16_x_scratch_.size() >= static_cast<size_t>(out_rows) * cfg_.n_embd * sizeof(__half)) {
            kernels::cast_f32_to_f16(d_h_nextn_.as<float>(), d_f16_x_scratch_.data(),
                                     static_cast<int64_t>(out_rows) * cfg_.n_embd, stream);
            lm_f16 = d_f16_x_scratch_.data();
        }
        run_matmul_smart(w_output_, *mem_, d_h_nextn_.as<float>(),
                         (out_rows <= 32 && embd_q8_ok) ? q8_buf : nullptr,
                         nullptr, lm_f16, d_logits_.as<float>(),
                         out_rows, cfg_.n_vocab, cfg_.n_embd, ws, stream);
    }

    out.d_logits = d_logits_.as<float>();
    out.d_greedy_ids = nullptr;
    out.d_h_nextn = d_h_nextn_.as<float>();
    out.n_out = out_rows;
    return Status::Ok();
}

} // namespace sonic
