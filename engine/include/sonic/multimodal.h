#pragma once

#include "sonic/cuda_utils.h"
#include "sonic/gguf.h"
#include "sonic/types.h"

#include <cstdint>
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

struct MultimodalEmbeddings {
    CudaBuffer d_embeddings; // [n_tokens, proj_dim] F32 on GPU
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

    ClampRange read_clamp(const std::string& prefix) const;
    void clippable_matmul(const std::string& weight_name,
                          const float* d_x,
                          float* d_y,
                          int M, int N, int K,
                          CudaBuffer& w_tmp,
                          CudaBuffer& x_tmp,
                          cudaStream_t stream);

    GGUFFile gguf_;
    CublasHandle cublas_;
    CudaBuffer f16_w_scratch_;
    CudaBuffer f16_x_scratch_;
    PinnedBuffer host_stage_;
    std::unordered_map<std::string, CudaBuffer> gpu_cache_;
    bool cache_on_gpu_ = false;

    bool has_vision_ = false;
    bool has_audio_ = false;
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

    // Audio hparams
    int a_mel_bins_ = 128;
    int a_embd_ = 1024;
    int a_ffn_ = 4096;
    int a_layers_ = 12;
    int a_heads_ = 8;
    float a_eps_ = 1e-6f;
};

} // namespace sonic
