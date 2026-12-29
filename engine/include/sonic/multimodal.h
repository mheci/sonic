#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/gguf.h"
#include "sonic/types.h"

#include <cublasLt.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sonic {

struct ImageData {
    int width = 0;
    int height = 0;
    std::vector<float> rgb; // H * W * 3 in [0.0f, 1.0f]
};

struct AudioData {
    int sample_rate = 16000;
    std::vector<float> samples; // Mono PCM in [-1.0f, 1.0f]
};

// Thread-safe reusable GPU buffer pool so MultimodalEmbeddings incurs zero WDDM cudaMalloc/cudaFree per call
struct CudaBufferPool {
    std::mutex mu;
    std::vector<CudaBuffer> free_list;

    CudaBuffer acquire(size_t nbytes) {
        {
            std::lock_guard<std::mutex> lk(mu);
            for (size_t i = 0; i < free_list.size(); ++i) {
                if (free_list[i].size() >= nbytes) {
                    CudaBuffer b = std::move(free_list[i]);
                    free_list[i] = std::move(free_list.back());
                    free_list.pop_back();
                    return b;
                }
            }
        }
        return CudaBuffer(nbytes);
    }

    void release(CudaBuffer&& b) {
        if (!b) return;
        std::lock_guard<std::mutex> lk(mu);
        if (free_list.size() < 8) {
            free_list.push_back(std::move(b));
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        free_list.clear();
    }
};

class PooledCudaBuffer {
public:
    PooledCudaBuffer() = default;
    PooledCudaBuffer(CudaBuffer&& buf, std::shared_ptr<CudaBufferPool> pool) noexcept
        : buf_(std::move(buf)), pool_(std::move(pool)) {}
    ~PooledCudaBuffer() { free(); }

    PooledCudaBuffer(const PooledCudaBuffer&) = delete;
    PooledCudaBuffer& operator=(const PooledCudaBuffer&) = delete;

    PooledCudaBuffer(PooledCudaBuffer&& other) noexcept
        : buf_(std::move(other.buf_)), pool_(std::move(other.pool_)) {}

    PooledCudaBuffer& operator=(PooledCudaBuffer&& other) noexcept {
        if (this != &other) {
            free();
            buf_ = std::move(other.buf_);
            pool_ = std::move(other.pool_);
        }
        return *this;
    }

    void allocate(size_t nbytes, const std::shared_ptr<CudaBufferPool>& pool = nullptr) {
        if (nbytes == 0) {
            free();
            return;
        }
        if (buf_ && buf_.size() >= nbytes) {
            return;
        }
        free();
        pool_ = pool;
        buf_ = pool_ ? pool_->acquire(nbytes) : CudaBuffer(nbytes);
    }

    void free() {
        if (buf_) {
            if (pool_) {
                pool_->release(std::move(buf_));
            } else {
                buf_.free();
            }
        }
        pool_.reset();
    }

    void* data() const { return buf_.data(); }
    template <typename T>
    T* as() const { return buf_.as<T>(); }
    size_t size() const { return buf_.size(); }
    explicit operator bool() const { return static_cast<bool>(buf_); }

private:
    CudaBuffer buf_;
    std::shared_ptr<CudaBufferPool> pool_;
};

struct MultimodalEmbeddings {
    PooledCudaBuffer d_embeddings; // [n_tokens, proj_dim] F32 on GPU
    int n_tokens = 0;
    int proj_dim = 2560;
    double encode_ms = 0.0;
};

// Image & Audio file loaders (PNG/JPEG/BMP/PPM via Windows WIC + built-in PPM/BMP/WAV)
Status load_image_file(const std::string& path, ImageData& out);
Status load_wav_file(const std::string& path, AudioData& out);

// Compute 128-bin log-mel spectrogram [n_frames, n_mel] from 16 kHz mono audio
std::vector<float> compute_log_mel_spectrogram(const AudioData& audio, int n_mel_bins, int& out_frames);

class Gemma4Multimodal {
public:
    Gemma4Multimodal() = default;
    ~Gemma4Multimodal() { unload(); }

    Status load(const std::string& mmproj_gguf_path);
    void unload();

    bool is_loaded() const { return gguf_.is_open(); }
    bool has_vision() const { return has_vision_; }
    bool has_audio() const { return has_audio_; }
    bool is_muse_glimmer() const { return is_muse_glimmer_; }
    bool zero_vram_streaming() const { return muse_stream_host_; }
    int  projection_dim() const { return proj_dim_; }

    Status encode_image_file(const std::string& image_path,
                             cudaStream_t stream,
                             MultimodalEmbeddings& out);
    Status encode_image(const ImageData& img,
                        cudaStream_t stream,
                        MultimodalEmbeddings& out);

    Status encode_audio_file(const std::string& wav_path,
                             cudaStream_t stream,
                             MultimodalEmbeddings& out);
    Status encode_audio(const AudioData& audio,
                        cudaStream_t stream,
                        MultimodalEmbeddings& out);

private:
    struct ClampRange {
        bool has_in = false;
        bool has_out = false;
        float in_min = -1e30f, in_max = 1e30f;
        float out_min = -1e30f, out_max = 1e30f;
    };

    struct LinearI8 {
        const int8_t* w_i8 = nullptr;    // [N, K]
        const float*  w_scale = nullptr; // [N]
        ClampRange    clamp;
    };

    struct VisionLayerGPU {
        const int8_t* w_qkv_i8 = nullptr;      // [3 * D, D]
        const float*  w_qkv_scale = nullptr;   // [3 * D]
        LinearI8      attn_out;                // [D, D]
        const int8_t* w_gate_up_i8 = nullptr;  // [2 * FFN, D]
        const float*  w_gate_up_scale = nullptr; // [2 * FFN]
        LinearI8      ffn_down;                // [D, FFN]

        const float* ln1_w = nullptr;            // [D]
        const float* q_norm_w = nullptr;         // [hd]
        const float* k_norm_w = nullptr;         // [hd]
        const float* attn_post_norm_w = nullptr; // [D]
        const float* ln2_w = nullptr;            // [D]
        const float* ffn_post_norm_w = nullptr;  // [D]

        ClampRange q_clamp;
        ClampRange k_clamp;
        ClampRange v_clamp;
        ClampRange gate_clamp;
        ClampRange up_clamp;
        bool qkv_same_in = true;
        bool gu_same_in = true;
    };

    struct AudioLayerGPU {
        // Half-step FFN 1
        const float* ffn_norm_w = nullptr;
        LinearI8     ffn_up;
        LinearI8     ffn_down;
        const float* ffn_post_norm_w = nullptr;

        // Local Conformer Self-Attention
        const float*  attn_pre_norm_w = nullptr;
        const int8_t* w_qkv_i8 = nullptr;    // [3 * D, D]
        const float*  w_qkv_scale = nullptr; // [3 * D]
        ClampRange    q_clamp;
        ClampRange    k_clamp;
        ClampRange    v_clamp;
        bool          qkv_same_in = true;
        const float*  per_dim_scale_w = nullptr; // [hd]
        LinearI8      attn_out;
        const float*  attn_post_norm_w = nullptr;

        // Conformer Depthwise Conv Module
        const float* norm_conv_w = nullptr;
        LinearI8     conv_pw1;
        const float* conv_dw_t_w = nullptr; // Transposed [K_dw, D] for coalesced float4 loads
        int          conv_dw_k = 5;
        const float* conv_norm_w = nullptr;
        LinearI8     conv_pw2;

        // Half-step FFN 2 + LayerNorm
        const float* ffn_norm_1_w = nullptr;
        LinearI8     ffn_up_1;
        LinearI8     ffn_down_1;
        const float* ffn_post_norm_1_w = nullptr;
        const float* ln2_w = nullptr;
    };

    struct LtI8Plan {
        bool valid = false;
        bool has_algo = false;
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };

    struct CachedGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };

    ClampRange read_clamp(const std::string& prefix) const;
    void destroy_graphs();
    void destroy_lt_plans();
    const LtI8Plan& get_or_tune_lt_i8(int M, int N, int K, const void* sample_a,
                                      const void* sample_b, void* sample_c, cudaStream_t tune_stream);
    void launch_gemm_i8(const int8_t* w_i8, const int8_t* x_i8, int32_t* y_i32,
                        int M, int N, int K, cudaStream_t s);

    void ensure_vision_scratch(int N, int n_out);
    void ensure_audio_scratch(int n_frames, int max_samples);
    void record_vision_body(int src_w, int src_h, int dst_w, int dst_h,
                            int nx, int ny, int N, int N_pad, int k_merge, int n_out, cudaStream_t s);
    void record_audio_body(int n_frames, int t1, int f1, int T, int f2, int T_pad, cudaStream_t s);

    // Fallback path when free VRAM cannot hold the preloaded GPU weight arena
    void clippable_matmul_fallback(const std::string& weight_name,
                                   const float* d_x,
                                   float* d_y,
                                   int M, int N, int K,
                                   CudaBuffer& w_tmp,
                                   CudaBuffer& x_tmp,
                                   cudaStream_t stream);
    Status encode_image_fallback(const ImageData& img, cudaStream_t stream, MultimodalEmbeddings& out);
    Status encode_image_muse_glimmer(const ImageData& img, cudaStream_t stream, MultimodalEmbeddings& out);
    Status encode_audio_fallback(const AudioData& audio, cudaStream_t stream, MultimodalEmbeddings& out);

    GGUFFile gguf_;
    CublasHandle cublas_;
    cublasLtHandle_t cublas_lt_ = nullptr;
    std::unordered_map<uint64_t, LtI8Plan> lt_i8_plans_;

    CudaStream capture_stream_;
    CudaBuffer d_cublas_ws_;
    std::shared_ptr<CudaBufferPool> out_pool_;

    // Unified contiguous GPU weight arena (~456 MiB for all Vision + Audio weights, scales, norms & Mel tables!)
    CudaBuffer d_weight_pool_;
    bool fast_gpu_ready_ = false;

    // Pre-resolved Vision GPU pointers (slices into d_weight_pool_)
    const __half* d_v_patch_w_f16_ = nullptr; // [D, 3 * P * P]
    const __half* d_v_pos_w_f16_ = nullptr;   // [2, v_pos_size_, D]
    int v_pos_size_ = 0;
    const __half* d_v_mm_proj_f16_ = nullptr; // [proj_dim_, D]
    ClampRange v_mm_proj_clamp_;
    std::vector<VisionLayerGPU> v_layers_gpu_;

    // Pre-resolved Audio GPU pointers (slices into d_weight_pool_)
    const float*   d_hann_win_ = nullptr;       // [400]
    const float*   d_mel_fb_ = nullptr;         // [a_mel_bins_, 257]
    const int32_t* d_mel_bounds_ = nullptr;     // [a_mel_bins_ * 2] (k_start, k_end)
    const float*   d_a_conv0_w_t_ = nullptr;    // Transposed [9, c1] for coalesced loads
    const float*   d_a_conv0_nw_ = nullptr;     // [c1]
    int a_conv0_cout_ = 128;
    const __half*  d_a_conv1_w_f16_ = nullptr;  // [c2, 9 * c1] FP16 for Tensor Core conv1 GEMM
    const float*   d_a_conv1_nw_ = nullptr;     // [c2]
    int a_conv1_cin_ = 128;
    int a_conv1_cout_ = 32;
    const __half*  d_a_in_proj_f16_ = nullptr;  // [D, f2 * c2]
    ClampRange     a_in_proj_clamp_;
    bool           a_has_pre_out_ = false;
    int            a_mid_dim_ = 1536;
    const __half*  d_a_pre_out_f16_ = nullptr;  // [mid_dim, D]
    const float*   d_a_pre_out_bias_ = nullptr; // [mid_dim]
    ClampRange     a_pre_out_clamp_;
    const __half*  d_a_mm_proj_f16_ = nullptr;  // [proj_dim_, mid_dim]
    ClampRange     a_mm_proj_clamp_;
    std::vector<AudioLayerGPU> a_layers_gpu_;

    // Persistent pinned staging & GPU scratch buffers (zero runtime cudaMalloc/cudaFree)
    PinnedBuffer h_img_pinned_;
    PinnedBuffer h_pcm_pinned_;

    CudaBuffer d_v_img_in_;
    CudaBuffer d_v_scratch_;
    int v_scratch_N_ = 0;
    int v_scratch_nout_ = 0;
    // Vision scratch sub-pointers
    __half*  d_v_patch_f16_ = nullptr;
    float*   d_v_x_ = nullptr;
    int8_t*  d_v_act_i8_ = nullptr;
    float*   d_v_x_scale_ = nullptr;
    int32_t* d_v_i32_ = nullptr;
    __half*  d_v_q_bh_ = nullptr;
    __half*  d_v_k_bh_ = nullptr;
    __half*  d_v_v_bh_ = nullptr;
    float*   d_v_attn_s_ = nullptr;
    __half*  d_v_attn_p_ = nullptr;
    __half*  d_v_o_f16_ = nullptr;
    float*   d_v_graph_out_ = nullptr;

    CudaBuffer d_a_pcm_in_;
    CudaBuffer d_a_scratch_;
    int a_scratch_frames_ = 0;
    // Audio scratch sub-pointers
    float*   d_a_mel_ = nullptr;
    __half*  d_a_h1_f16_ = nullptr;
    __half*  d_a_im2col_f16_ = nullptr;
    float*   d_a_conv1_f32_ = nullptr;
    __half*  d_a_cur_f16_ = nullptr;
    float*   d_a_x_ = nullptr;
    int8_t*  d_a_act_i8_ = nullptr;
    float*   d_a_x_scale_ = nullptr;
    int32_t* d_a_i32_ = nullptr;
    float*   d_a_qkv_f32_ = nullptr;
    float*   d_a_mid_f32_ = nullptr;
    __half*  d_a_mid_f16_ = nullptr;
    float*   d_a_graph_out_ = nullptr;

    // Captured CUDA Graphs keyed by shape
    std::unordered_map<uint64_t, CachedGraph> v_graphs_;
    std::unordered_map<int, CachedGraph> a_graphs_;

    // Fallback scratch when !fast_gpu_ready_
    CudaBuffer f16_w_scratch_;
    CudaBuffer f16_x_scratch_;
    PinnedBuffer host_stage_;

    bool has_vision_ = false;
    bool has_audio_ = false;
    bool is_muse_glimmer_ = false;
    bool muse_swap_pos_wh_ = false;
    bool muse_stream_host_ = false;
    int proj_dim_ = 2560;

    // Vision hparams
    int v_img_size_ = 224;
    int v_patch_size_ = 16;
    int v_embd_ = 768;
    int v_ffn_ = 3072;
    int v_layers_ = 16;
    int v_heads_ = 12;
    int v_merge_ = 2;
    float v_eps_ = 1e-6f;
    int muse_sparse_factor_ = 4;
    float muse_rope_theta_ = 10000.0f;
    int muse_max_tokens_ = 1024;
    float v_img_mean_[3] = {0.5f, 0.5f, 0.5f};
    float v_img_std_[3]  = {0.5f, 0.5f, 0.5f};

    // Audio hparams
    int a_mel_bins_ = 128;
    int a_embd_ = 1024;
    int a_ffn_ = 4096;
    int a_layers_ = 12;
    int a_heads_ = 8;
    float a_eps_ = 1e-6f;
};

} // namespace sonic
