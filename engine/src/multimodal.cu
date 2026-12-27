#include "sonic/multimodal.h"
#include "sonic/kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")
#endif

namespace sonic {

namespace {

constexpr float PI_F = 3.14159265358979323846f;

// Resize RGB image with bilinear interpolation
ImageData resize_rgb_bilinear(const ImageData& src, int dst_w, int dst_h) {
    ImageData dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    for (int y = 0; y < dst_h; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(src.height) / static_cast<float>(dst_h) - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src.height - 1);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float wy = std::clamp(sy - y0, 0.0f, 1.0f);

        for (int x = 0; x < dst_w; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(src.width) / static_cast<float>(dst_w) - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src.width - 1);
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float wx = std::clamp(sx - x0, 0.0f, 1.0f);

            for (int c = 0; c < 3; ++c) {
                const float v00 = src.rgb[(static_cast<size_t>(y0) * src.width + x0) * 3 + c];
                const float v01 = src.rgb[(static_cast<size_t>(y0) * src.width + x1) * 3 + c];
                const float v10 = src.rgb[(static_cast<size_t>(y1) * src.width + x0) * 3 + c];
                const float v11 = src.rgb[(static_cast<size_t>(y1) * src.width + x1) * 3 + c];
                const float top = v00 * (1.0f - wx) + v01 * wx;
                const float bot = v10 * (1.0f - wx) + v11 * wx;
                dst.rgb[(static_cast<size_t>(y) * dst_w + x) * 3 + c] = top * (1.0f - wy) + bot * wy;
            }
        }
    }
    return dst;
}

// ============================================================================
// CUDA Kernels for Vision & Audio Encoders
// ============================================================================

// Patch Conv2D: img [H, W, 3] (scaled 2*x-1), kernel [16, 16, 3, C_out] (GGML dims [kw, kh, cin, cout])
__global__ void kernel_patch_conv2d(
    const float* __restrict__ img,     // [H, W, 3]
    const float* __restrict__ weight,  // [C_out, 3, P, P] in GGML memory order (dims[0]=kw, dims[1]=kh, dims[2]=cin, dims[3]=cout)
    float* __restrict__ out,           // [n_patches, C_out]
    int W, int P, int nx, int ny, int c_out) {
    const int patch = blockIdx.x;
    const int n_patches = nx * ny;
    if (patch >= n_patches) return;

    const int py = patch / nx;
    const int px = patch % nx;

    for (int oc = threadIdx.x; oc < c_out; oc += blockDim.x) {
        float acc = 0.0f;
        const float* w_oc = weight + static_cast<size_t>(oc) * 3 * P * P;
        for (int c = 0; c < 3; ++c) {
            const float* w_c = w_oc + static_cast<size_t>(c) * P * P;
            for (int ky = 0; ky < P; ++ky) {
                const int iy = py * P + ky;
                for (int kx = 0; kx < P; ++kx) {
                    const int ix = px * P + kx;
                    const float pix = img[(static_cast<size_t>(iy) * W + ix) * 3 + c] * 2.0f - 1.0f;
                    acc += pix * w_c[ky * P + kx];
                }
            }
        }
        out[static_cast<size_t>(patch) * c_out + oc] = acc;
    }
}

__global__ void kernel_add_2d_pos_embd(
    float* __restrict__ x,          // [n_patches, D]
    const float* __restrict__ tbl,  // [2, pos_size, D]
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    int n_patches, int D, int pos_size) {
    const int p = blockIdx.x;
    if (p >= n_patches) return;
    const int px = pos_x[p];
    const int py = pos_y[p];
    const float* ex = tbl + static_cast<size_t>(px) * D;
    const float* ey = tbl + static_cast<size_t>(pos_size + py) * D;
    float* row = x + static_cast<size_t>(p) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        row[d] += ex[d] + ey[d];
    }
}

// Bidirectional multi-head self-attention for ViT (`kq_scale = 1.0f`)
__global__ void kernel_vit_attn(
    const float* __restrict__ Q, // [N, H, D]
    const float* __restrict__ K, // [N, H, D]
    const float* __restrict__ V, // [N, H, D]
    float* __restrict__ O,       // [N, H, D]
    int N, int H, int D, float scale) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H || qi >= N) return;

    extern __shared__ float smem[];
    float* sq = smem; // [D]

    const float* q_ptr = Q + (static_cast<size_t>(qi) * H + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sq[d] = q_ptr[d];
    __syncthreads();

    // Online softmax across all N keys (N=196 for 224x224)
    float m = -1e30f;
    float l = 0.0f;
    float out_val = 0.0f; // Each thread owns dimension d = threadIdx.x (D=64)

    const int d = threadIdx.x;
    const bool valid_d = (d < D);

    for (int ki = 0; ki < N; ++ki) {
        const float* k_ptr = K + (static_cast<size_t>(ki) * H + h) * D;
        const float* v_ptr = V + (static_cast<size_t>(ki) * H + h) * D;

        // Dot product across D (blockDim.x == 64 or 128)
        float part = valid_d ? (sq[d] * k_ptr[d]) : 0.0f;
        __shared__ float s_dot[128];
        s_dot[threadIdx.x] = part;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
            __syncthreads();
        }
        const float score = s_dot[0] * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (valid_d) {
            out_val = out_val * alpha + p * v_ptr[d];
        }
        __syncthreads();
    }

    if (valid_d) {
        O[(static_cast<size_t>(qi) * H + h) * D + d] = (l > 0.0f) ? (out_val / l) : 0.0f;
    }
}

__global__ void kernel_pool2d_avg(
    const float* __restrict__ in, // [ny, nx, D]
    float* __restrict__ out,      // [out_y, out_x, D]
    int nx, int ny, int D, int k, float scale) {
    const int out_x = nx / k;
    const int out_y = ny / k;
    const int idx = blockIdx.x;
    if (idx >= out_x * out_y) return;

    const int oy = idx / out_x;
    const int ox = idx % out_x;
    const float inv_area = scale / static_cast<float>(k * k);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int dy = 0; dy < k; ++dy) {
            for (int dx = 0; dx < k; ++dx) {
                const int iy = oy * k + dy;
                const int ix = ox * k + dx;
                sum += in[(static_cast<size_t>(iy) * nx + ix) * D + d];
            }
        }
        out[static_cast<size_t>(idx) * D + d] = sum * inv_area;
    }
}

// Audio Conformer self-attention with per-dim Q scale, local window, and softcap=50
__global__ void kernel_conformer_attn(
    const float* __restrict__ Q, // [T, H, D]
    const float* __restrict__ K, // [T, H, D]
    const float* __restrict__ V, // [T, H, D]
    const float* __restrict__ per_dim_scale, // [D]
    float* __restrict__ O,       // [T, H, D]
    int T, int H, int D, float q_scale, float k_scale, float softcap, int window) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= H || qi >= T) return;

    const int d = threadIdx.x; // D = 128
    const bool valid_d = (d < D);
    __shared__ float sq[128];
    if (valid_d) {
        const float ps = per_dim_scale ? per_dim_scale[d] : 1.0f;
        sq[d] = Q[(static_cast<size_t>(qi) * H + h) * D + d] * q_scale * ps;
    }
    __syncthreads();

    const int k_start = max(0, qi - window);
    const int k_end = min(T, qi + window + 1);

    float m = -1e30f;
    float l = 0.0f;
    float out_v = 0.0f;

    __shared__ float s_dot[128];
    for (int ki = k_start; ki < k_end; ++ki) {
        const float* kp = K + (static_cast<size_t>(ki) * H + h) * D;
        const float* vp = V + (static_cast<size_t>(ki) * H + h) * D;
        s_dot[threadIdx.x] = valid_d ? (sq[d] * kp[d] * k_scale) : 0.0f;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_dot[threadIdx.x] += s_dot[threadIdx.x + s];
            __syncthreads();
        }
        float score = s_dot[0];
        score = softcap * tanhf(score / softcap);
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (valid_d) out_v = out_v * alpha + p * vp[d];
        __syncthreads();
    }
    if (valid_d) {
        O[(static_cast<size_t>(qi) * H + h) * D + d] = (l > 0.0f) ? (out_v / l) : 0.0f;
    }
}

__global__ void kernel_glu_half(const float* __restrict__ in, float* __restrict__ out, int T, int D) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = in + static_cast<size_t>(t) * (2 * D);
    float* dst = out + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float g = 1.0f / (1.0f + expf(-row[d + D]));
        dst[d] = row[d] * g;
    }
}

__global__ void kernel_causal_dw_conv1d(
    const float* __restrict__ in,     // [T, D]
    const float* __restrict__ weight, // [D, K] (GGML [K, D])
    float* __restrict__ out,          // [T, D]
    int T, int D, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        const float* wd = weight + static_cast<size_t>(d) * K;
        for (int k = 0; k < K; ++k) {
            const int src_t = t - (K - 1) + k;
            if (src_t >= 0 && src_t < T) {
                acc += in[static_cast<size_t>(src_t) * D + d] * wd[k];
            }
        }
        out[static_cast<size_t>(t) * D + d] = acc;
    }
}

__global__ void kernel_add_bias_row(float* x, const float* bias, int T, int D) {
    const int t = blockIdx.x;
    if (t >= T) return;
    float* row = x + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) row[d] += bias[d];
}

// GPU 3x3 stride-2 Conv2D + LayerNorm(channels) + ReLU for Gemma 4 Audio subsampling
// Input: [T_in, F_in, C_in], Weight: [C_out, C_in, 3, 3], Output: [T_out, F_out, C_out]
__global__ void kernel_audio_conv2d_s2_ln_relu(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ ln_w,
    float* __restrict__ out,
    int T_in, int F_in, int C_in,
    int T_out, int F_out, int C_out,
    float eps) {
    const int pos = blockIdx.x;
    if (pos >= T_out * F_out) return;
    const int ot = pos / F_out;
    const int of = pos % F_out;

    __shared__ float vals[128]; // C_out is 128 or 32
    const int oc = threadIdx.x;
    float acc = 0.0f;
    if (oc < C_out) {
        for (int ic = 0; ic < C_in; ++ic) {
            const float* wk = w + (static_cast<size_t>(oc) * C_in + ic) * 9;
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                const int it = ot * 2 + kt - 1;
                if (it < 0 || it >= T_in) continue;
                #pragma unroll
                for (int kf = 0; kf < 3; ++kf) {
                    const int iff = of * 2 + kf - 1;
                    if (iff < 0 || iff >= F_in) continue;
                    acc += in[(static_cast<size_t>(it) * F_in + iff) * C_in + ic] * wk[kt * 3 + kf];
                }
            }
        }
        vals[oc] = acc;
    }
    __syncthreads();

    if (ln_w && oc < C_out) {
        float mean = 0.0f;
        for (int c = 0; c < C_out; ++c) mean += vals[c];
        mean /= static_cast<float>(C_out);
        float var = 0.0f;
        for (int c = 0; c < C_out; ++c) {
            const float d = vals[c] - mean;
            var += d * d;
        }
        const float inv = rsqrtf(var / static_cast<float>(C_out) + eps);
        const float v = (vals[oc] - mean) * inv * ln_w[oc];
        out[(static_cast<size_t>(ot) * F_out + of) * C_out + oc] = fmaxf(0.0f, v);
    } else if (oc < C_out) {
        out[(static_cast<size_t>(ot) * F_out + of) * C_out + oc] = fmaxf(0.0f, vals[oc]);
    }
}

} // namespace

// ============================================================================
// Image & Audio File Loaders
// ============================================================================

Status load_image_file(const std::string& path, ImageData& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return Status::Error(1, "Cannot open image file: " + path);

    char hdr[4] = {};
    ifs.read(hdr, 2);

    // Built-in PPM (P6) loader
    if (hdr[0] == 'P' && hdr[1] == '6') {
        ifs.seekg(2);
        auto skip_ws_comments = [&]() {
            char c = 0;
            while (ifs.get(c)) {
                if (c == '#') {
                    std::string line;
                    std::getline(ifs, line);
                } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                    ifs.unget();
                    break;
                }
            }
        };
        int w = 0, h = 0, maxv = 255;
        skip_ws_comments(); ifs >> w;
        skip_ws_comments(); ifs >> h;
        skip_ws_comments(); ifs >> maxv;
        ifs.get(); // single whitespace
        if (w <= 0 || h <= 0) return Status::Error(2, "Invalid PPM dimensions");
        std::vector<uint8_t> raw(static_cast<size_t>(w) * h * 3);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        out.width = w;
        out.height = h;
        out.rgb.resize(raw.size());
        const float inv = 1.0f / static_cast<float>(std::max(1, maxv));
        for (size_t i = 0; i < raw.size(); ++i) out.rgb[i] = static_cast<float>(raw[i]) * inv;
        return Status::Ok();
    }

    // Built-in uncompressed 24/32-bit BMP loader
    if (hdr[0] == 'B' && hdr[1] == 'M') {
        ifs.seekg(0);
        uint8_t hbuf[54] = {};
        ifs.read(reinterpret_cast<char*>(hbuf), 54);
        uint32_t data_off = 0;
        int32_t w = 0, h = 0;
        uint16_t bpp = 0;
        std::memcpy(&data_off, hbuf + 10, 4);
        std::memcpy(&w, hbuf + 18, 4);
        std::memcpy(&h, hbuf + 22, 4);
        std::memcpy(&bpp, hbuf + 28, 2);
        const bool top_down = (h < 0);
        h = std::abs(h);
        if (w <= 0 || h <= 0 || (bpp != 24 && bpp != 32)) {
            return Status::Error(3, "Unsupported BMP format");
        }
        const int ch = bpp / 8;
        const size_t row_stride = ((static_cast<size_t>(w) * ch) + 3) & ~size_t(3);
        ifs.seekg(data_off);
        std::vector<uint8_t> row(row_stride);
        out.width = w;
        out.height = h;
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            ifs.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row_stride));
            const int dst_y = top_down ? y : (h - 1 - y);
            for (int x = 0; x < w; ++x) {
                const size_t o = (static_cast<size_t>(dst_y) * w + x) * 3;
                out.rgb[o + 0] = row[x * ch + 2] / 255.0f;
                out.rgb[o + 1] = row[x * ch + 1] / 255.0f;
                out.rgb[o + 2] = row[x * ch + 0] / 255.0f;
            }
        }
        return Status::Ok();
    }
    ifs.close();

#ifdef _WIN32
    // Windows Imaging Component (WIC) for PNG, JPEG, WebP, GIF, TIFF, BMP!
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IWICImagingFactory* factory = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr) || !factory) {
        return Status::Error(4, "WIC factory creation failed");
    }

    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);

    IWICBitmapDecoder* decoder = nullptr;
    hr = factory->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ,
                                            WICDecodeMetadataCacheOnLoad, &decoder);
    if (FAILED(hr) || !decoder) {
        factory->Release();
        return Status::Error(5, "WIC failed to decode image: " + path);
    }

    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    hr = decoder->GetFrame(0, &frame);
    if (SUCCEEDED(hr)) hr = factory->CreateFormatConverter(&conv);
    if (SUCCEEDED(hr)) {
        hr = conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                              nullptr, 0.0, WICBitmapPaletteTypeCustom);
    }
    if (SUCCEEDED(hr)) {
        UINT w = 0, h = 0;
        conv->GetSize(&w, &h);
        std::vector<uint8_t> raw(static_cast<size_t>(w) * h * 3);
        hr = conv->CopyPixels(nullptr, w * 3, static_cast<UINT>(raw.size()), raw.data());
        if (SUCCEEDED(hr)) {
            out.width = static_cast<int>(w);
            out.height = static_cast<int>(h);
            out.rgb.resize(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) out.rgb[i] = raw[i] / 255.0f;
        }
    }
    if (conv) conv->Release();
    if (frame) frame->Release();
    decoder->Release();
    factory->Release();
    return SUCCEEDED(hr) ? Status::Ok() : Status::Error(6, "WIC pixel copy failed");
#else
    return Status::Error(4, "Unsupported image format (use PPM/BMP on Linux): " + path);
#endif
}

Status load_wav_file(const std::string& path, AudioData& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return Status::Error(1, "Cannot open WAV file: " + path);

    char riff[12] = {};
    ifs.read(riff, 12);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        return Status::Error(2, "Invalid WAV RIFF header");
    }

    uint16_t audio_fmt = 1, channels = 1, bits_per_sample = 16;
    uint32_t sample_rate = 16000;
    std::vector<float> raw_mono;

    while (ifs) {
        char cid[4] = {};
        uint32_t csize = 0;
        ifs.read(cid, 4);
        ifs.read(reinterpret_cast<char*>(&csize), 4);
        if (!ifs) break;

        if (std::memcmp(cid, "fmt ", 4) == 0 && csize >= 16) {
            std::vector<uint8_t> f(csize);
            ifs.read(reinterpret_cast<char*>(f.data()), csize);
            std::memcpy(&audio_fmt, f.data() + 0, 2);
            std::memcpy(&channels, f.data() + 2, 2);
            std::memcpy(&sample_rate, f.data() + 4, 4);
            std::memcpy(&bits_per_sample, f.data() + 14, 2);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            std::vector<uint8_t> d(csize);
            ifs.read(reinterpret_cast<char*>(d.data()), csize);
            const size_t bytes_per_frame = static_cast<size_t>(channels) * (bits_per_sample / 8);
            if (bytes_per_frame == 0) break;
            const size_t n_frames = csize / bytes_per_frame;
            raw_mono.resize(n_frames);
            for (size_t i = 0; i < n_frames; ++i) {
                float sum = 0.0f;
                for (int c = 0; c < channels; ++c) {
                    const uint8_t* p = d.data() + i * bytes_per_frame + c * (bits_per_sample / 8);
                    if (audio_fmt == 3 && bits_per_sample == 32) {
                        float v = 0.0f;
                        std::memcpy(&v, p, 4);
                        sum += v;
                    } else if (bits_per_sample == 16) {
                        int16_t v = 0;
                        std::memcpy(&v, p, 2);
                        sum += static_cast<float>(v) / 32768.0f;
                    }
                }
                raw_mono[i] = sum / static_cast<float>(std::max<uint16_t>(1, channels));
            }
            break;
        } else {
            ifs.seekg(csize + (csize & 1), std::ios::cur);
        }
    }

    if (raw_mono.empty()) return Status::Error(3, "WAV file contains no audio samples");

    // Linear resample to 16000 Hz if needed
    out.sample_rate = 16000;
    if (sample_rate == 16000) {
        out.samples = std::move(raw_mono);
    } else {
        const double ratio = static_cast<double>(sample_rate) / 16000.0;
        const size_t dst_len = std::max<size_t>(1, static_cast<size_t>(raw_mono.size() / ratio));
        out.samples.resize(dst_len);
        for (size_t i = 0; i < dst_len; ++i) {
            const double pos = i * ratio;
            const size_t i0 = std::min(static_cast<size_t>(pos), raw_mono.size() - 1);
            const size_t i1 = std::min(i0 + 1, raw_mono.size() - 1);
            const float f = static_cast<float>(pos - i0);
            out.samples[i] = raw_mono[i0] * (1.0f - f) + raw_mono[i1] * f;
        }
    }
    return Status::Ok();
}

std::vector<float> compute_log_mel_spectrogram(const AudioData& audio, int n_mel_bins, int& out_frames) {
    constexpr int WIN_LEN = 400; // 25ms @ 16kHz
    constexpr int HOP_LEN = 160; // 10ms @ 16kHz
    constexpr int N_FFT   = 512;
    constexpr int N_FREQ  = N_FFT / 2 + 1;

    const int n_samples = static_cast<int>(audio.samples.size());
    out_frames = std::max(4, (n_samples >= WIN_LEN) ? (1 + (n_samples - WIN_LEN) / HOP_LEN) : 4);
    // Pad frames to multiple of 4 for 2x stride-2 Conv2D subsampling
    out_frames = ((out_frames + 3) / 4) * 4;

    // Periodic Hann window
    std::vector<float> win(WIN_LEN);
    for (int i = 0; i < WIN_LEN; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(i) / static_cast<float>(WIN_LEN)));
    }

    // Build Mel filterbank [n_mel_bins, N_FREQ] (125 Hz .. 7500 Hz)
    auto hz_to_mel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    auto mel_to_hz = [](float m) { return 700.0f * (std::pow(10.0f, m / 2595.0f) - 1.0f); };

    const float mel_min = hz_to_mel(125.0f);
    const float mel_max = hz_to_mel(7500.0f);
    std::vector<float> hz_pts(n_mel_bins + 2);
    for (int m = 0; m < n_mel_bins + 2; ++m) {
        hz_pts[m] = mel_to_hz(mel_min + (mel_max - mel_min) * static_cast<float>(m) / static_cast<float>(n_mel_bins + 1));
    }

    std::vector<float> mel_fb(static_cast<size_t>(n_mel_bins) * N_FREQ, 0.0f);
    for (int m = 0; m < n_mel_bins; ++m) {
        const float f_l = hz_pts[m], f_c = hz_pts[m + 1], f_r = hz_pts[m + 2];
        for (int k = 0; k < N_FREQ; ++k) {
            const float f = static_cast<float>(k) * 16000.0f / static_cast<float>(N_FFT);
            if (f >= f_l && f <= f_c && f_c > f_l) {
                mel_fb[static_cast<size_t>(m) * N_FREQ + k] = (f - f_l) / (f_c - f_l);
            } else if (f > f_c && f <= f_r && f_r > f_c) {
                mel_fb[static_cast<size_t>(m) * N_FREQ + k] = (f_r - f) / (f_r - f_c);
            }
        }
    }

    // Radix-2 Cooley-Tukey FFT on 512 points
    std::vector<float> out(static_cast<size_t>(out_frames) * n_mel_bins, 0.0f);
    std::vector<float> re(N_FFT), im(N_FFT), power(N_FREQ);

    for (int t = 0; t < out_frames; ++t) {
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        const int start = t * HOP_LEN;
        for (int i = 0; i < WIN_LEN; ++i) {
            const int idx = start + i;
            if (idx < n_samples) re[i] = audio.samples[idx] * win[i];
        }

        // Bit-reversal permutation
        for (int i = 1, j = 0; i < N_FFT; ++i) {
            int bit = N_FFT >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        for (int len = 2; len <= N_FFT; len <<= 1) {
            const float ang = -2.0f * PI_F / static_cast<float>(len);
            const float w_re = std::cos(ang), w_im = std::sin(ang);
            for (int i = 0; i < N_FFT; i += len) {
                float cur_re = 1.0f, cur_im = 0.0f;
                for (int j = 0; j < len / 2; ++j) {
                    const float u_re = re[i + j], u_im = im[i + j];
                    const float v_re = re[i + j + len / 2] * cur_re - im[i + j + len / 2] * cur_im;
                    const float v_im = re[i + j + len / 2] * cur_im + im[i + j + len / 2] * cur_re;
                    re[i + j] = u_re + v_re;
                    im[i + j] = u_im + v_im;
                    re[i + j + len / 2] = u_re - v_re;
                    im[i + j + len / 2] = u_im - v_im;
                    const float nr = cur_re * w_re - cur_im * w_im;
                    cur_im = cur_re * w_im + cur_im * w_re;
                    cur_re = nr;
                }
            }
        }
        for (int k = 0; k < N_FREQ; ++k) {
            power[k] = std::sqrt(re[k] * re[k] + im[k] * im[k] + 1e-10f);
        }
        for (int m = 0; m < n_mel_bins; ++m) {
            float e = 0.0f;
            const float* fb = mel_fb.data() + static_cast<size_t>(m) * N_FREQ;
            for (int k = 0; k < N_FREQ; ++k) e += fb[k] * power[k];
            out[static_cast<size_t>(t) * n_mel_bins + m] = std::log(e + 1e-3f);
        }
    }
    return out;
}

// ============================================================================
// Gemma4Multimodal Implementation
// ============================================================================

Status Gemma4Multimodal::load(const std::string& mmproj_gguf_path) {
    unload();
    Status st = gguf_.open(mmproj_gguf_path);
    if (!st) return st;

    has_vision_ = gguf_.get_bool("clip.has_vision_encoder", false);
    has_audio_  = gguf_.get_bool("clip.has_audio_encoder", false);
    proj_dim_   = static_cast<int>(gguf_.get_u32("clip.vision.projection_dim",
                                   gguf_.get_u32("clip.audio.projection_dim", 2560)));

    v_img_size_   = static_cast<int>(gguf_.get_u32("clip.vision.image_size", 224));
    v_patch_size_ = static_cast<int>(gguf_.get_u32("clip.vision.patch_size", 16));
    v_embd_       = static_cast<int>(gguf_.get_u32("clip.vision.embedding_length", 768));
    v_ffn_        = static_cast<int>(gguf_.get_u32("clip.vision.feed_forward_length", 3072));
    v_layers_     = static_cast<int>(gguf_.get_u32("clip.vision.block_count", 16));
    v_heads_      = static_cast<int>(gguf_.get_u32("clip.vision.attention.head_count", 12));
    v_merge_      = static_cast<int>(gguf_.get_u32("clip.vision.spatial_merge_size", 2));
    v_eps_        = gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

    a_mel_bins_ = static_cast<int>(gguf_.get_u32("clip.audio.num_mel_bins", 128));
    a_embd_     = static_cast<int>(gguf_.get_u32("clip.audio.embedding_length", 1024));
    a_ffn_      = static_cast<int>(gguf_.get_u32("clip.audio.feed_forward_length", 4096));
    a_layers_   = static_cast<int>(gguf_.get_u32("clip.audio.block_count", 12));
    a_heads_    = static_cast<int>(gguf_.get_u32("clip.audio.attention.head_count", 8));
    a_eps_      = gguf_.get_f32("clip.audio.attention.layer_norm_epsilon", 1e-6f);

    cublas_.create();
    f16_w_scratch_.allocate(16ULL * 1024 * 1024);
    f16_x_scratch_.allocate(8ULL * 1024 * 1024);
    host_stage_.allocate(16ULL * 1024 * 1024);
    // Preload mmproj tensors onto GPU when >= 1.05 GiB VRAM is free (mmproj is 946 MiB -> zero H2D latency!)
    const auto gi = query_gpu_memory_info(0);
    cache_on_gpu_ = (gi.free_bytes > 1050ULL * 1024 * 1024);
    if (cache_on_gpu_) {
        for (const auto& tm : gguf_.tensors()) {
            // Skip tiny 1-float clamp bounds (read on CPU by read_clamp)
            if (tm.nbytes <= 4) continue;
            CudaBuffer buf(static_cast<size_t>(tm.nbytes));
            SONIC_CUDA_CHECK(cudaMemcpy(buf.data(), gguf_.tensor_data(tm),
                                        static_cast<size_t>(tm.nbytes), cudaMemcpyHostToDevice));
            gpu_cache_.emplace(tm.name, std::move(buf));
        }
    }
    return Status::Ok();
}

void Gemma4Multimodal::unload() {
    gpu_cache_.clear();
    cache_on_gpu_ = false;
    cublas_.destroy();
    f16_w_scratch_.free();
    f16_x_scratch_.free();
    host_stage_.free();
    gguf_.close();
    has_vision_ = false;
    has_audio_ = false;
}

Gemma4Multimodal::ClampRange Gemma4Multimodal::read_clamp(const std::string& prefix) const {
    ClampRange r;
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".input_min")) {
        std::memcpy(&r.in_min, p, sizeof(float));
        r.has_in = true;
    }
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".input_max")) {
        std::memcpy(&r.in_max, p, sizeof(float));
        r.has_in = true;
    }
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".output_min")) {
        std::memcpy(&r.out_min, p, sizeof(float));
        r.has_out = true;
    }
    if (const uint8_t* p = gguf_.tensor_data(prefix + ".output_max")) {
        std::memcpy(&r.out_max, p, sizeof(float));
        r.has_out = true;
    }
    return r;
}

void Gemma4Multimodal::clippable_matmul(const std::string& weight_name,
                                        const float* d_x,
                                        float* d_y,
                                        int M, int N, int K,
                                        CudaBuffer& w_tmp,
                                        CudaBuffer& x_tmp,
                                        cudaStream_t stream) {
    const TensorMeta* tm = gguf_.find_tensor(weight_name);
    if (!tm) throw std::runtime_error("Missing mmproj tensor: " + weight_name);
    const uint8_t* host_w = gguf_.tensor_data(*tm);

    // Strip ".weight" suffix to locate Gemma4ClippableLinear clamp tensors
    std::string prefix = weight_name;
    if (prefix.size() > 7 && prefix.substr(prefix.size() - 7) == ".weight") {
        prefix.resize(prefix.size() - 7);
    }
    ClampRange cr = read_clamp(prefix);

    const float* x_in = d_x;
    if (cr.has_in) {
        x_tmp.allocate(static_cast<size_t>(M) * K * sizeof(float));
        kernels::clamp_f32(d_x, x_tmp.as<float>(), cr.in_min, cr.in_max,
                           static_cast<int64_t>(M) * K, stream);
        x_in = x_tmp.as<float>();
    }

    const void* w_gpu_ptr = nullptr;
    if (cache_on_gpu_) {
        auto it = gpu_cache_.find(weight_name);
        if (it == gpu_cache_.end()) {
            CudaBuffer buf(static_cast<size_t>(tm->nbytes));
            SONIC_CUDA_CHECK(cudaMemcpy(buf.data(), host_w, static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice));
            it = gpu_cache_.emplace(weight_name, std::move(buf)).first;
        }
        w_gpu_ptr = it->second.data();
    } else {
        w_tmp.allocate(static_cast<size_t>(tm->nbytes));
        // Synchronize stream before reusing host_stage_ to avoid overwriting in-flight DMA
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (tm->nbytes <= host_stage_.size()) {
            std::memcpy(host_stage_.data(), host_w, static_cast<size_t>(tm->nbytes));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(w_tmp.data(), host_stage_.data(), static_cast<size_t>(tm->nbytes),
                                             cudaMemcpyHostToDevice, stream));
        } else {
            SONIC_CUDA_CHECK(cudaMemcpyAsync(w_tmp.data(), host_w, static_cast<size_t>(tm->nbytes),
                                             cudaMemcpyHostToDevice, stream));
        }
        w_gpu_ptr = w_tmp.data();
    }

    kernels::MatmulWorkspace ws;
    ws.cublas = cublas_.get();
    ws.f16_weight_scratch = f16_w_scratch_.data();
    ws.f16_weight_scratch_bytes = f16_w_scratch_.size();
    ws.f16_input_scratch = f16_x_scratch_.data();
    ws.f16_input_scratch_bytes = f16_x_scratch_.size();

    kernels::matmul(w_gpu_ptr, tm->dtype, x_in, d_y, M, N, K, ws, stream);

    if (cr.has_out) {
        kernels::clamp_f32(d_y, d_y, cr.out_min, cr.out_max, static_cast<int64_t>(M) * N, stream);
    }
}

Status Gemma4Multimodal::encode_image_file(const std::string& image_path,
                                           cudaStream_t stream,
                                           MultimodalEmbeddings& out) {
    ImageData img;
    Status st = load_image_file(image_path, img);
    if (!st) return st;
    return encode_image(img, stream, out);
}

Status Gemma4Multimodal::encode_image(const ImageData& img,
                                      cudaStream_t stream,
                                      MultimodalEmbeddings& out) {
    if (!has_vision_) return Status::Error(1, "Vision encoder not loaded in mmproj");
    const auto t0 = std::chrono::steady_clock::now();

    // Resize to v_img_size_ x v_img_size_ (224x224 -> 14x14 = 196 patches -> 7x7 = 49 pooled tokens)
    ImageData resized = (img.width == v_img_size_ && img.height == v_img_size_)
                            ? img
                            : resize_rgb_bilinear(img, v_img_size_, v_img_size_);

    const int P = v_patch_size_;
    const int nx = resized.width / P;
    const int ny = resized.height / P;
    const int N = nx * ny;
    const int D = v_embd_;
    const int H = v_heads_;
    const int hd = D / H;

    CudaBuffer d_img(resized.rgb.size() * sizeof(float));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_img.data(), resized.rgb.data(),
                                     resized.rgb.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    // Patch Conv2D
    const TensorMeta* pw_tm = gguf_.find_tensor("v.patch_embd.weight");
    if (!pw_tm) return Status::Error(2, "Missing v.patch_embd.weight");
    CudaBuffer d_pw(static_cast<size_t>(pw_tm->nbytes));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pw.data(), gguf_.tensor_data(*pw_tm),
                                     static_cast<size_t>(pw_tm->nbytes), cudaMemcpyHostToDevice, stream));

    CudaBuffer d_x(static_cast<size_t>(N) * D * sizeof(float));
    kernel_patch_conv2d<<<N, 256, 0, stream>>>(
        d_img.as<float>(), d_pw.as<float>(), d_x.as<float>(), resized.width, P, nx, ny, D);

    // 2D learned position embeddings + prepare pos_x / pos_y for 2D NeoX RoPE
    std::vector<int32_t> h_px(N), h_py(N);
    for (int py = 0; py < ny; ++py) {
        for (int px = 0; px < nx; ++px) {
            h_px[py * nx + px] = px;
            h_py[py * nx + px] = py;
        }
    }
    CudaBuffer d_px(N * sizeof(int32_t)), d_py(N * sizeof(int32_t));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_px.data(), h_px.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(d_py.data(), h_py.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (const TensorMeta* pos_tm = gguf_.find_tensor("v.position_embd.weight")) {
        CudaBuffer d_pos_tbl(static_cast<size_t>(pos_tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_pos_tbl.data(), gguf_.tensor_data(*pos_tm),
                                         static_cast<size_t>(pos_tm->nbytes), cudaMemcpyHostToDevice, stream));
        const int pos_size = static_cast<int>(pos_tm->dims[1]);
        kernel_add_2d_pos_embd<<<N, 256, 0, stream>>>(
            d_x.as<float>(), d_pos_tbl.as<float>(), d_px.as<int32_t>(), d_py.as<int32_t>(), N, D, pos_size);
    }

    // 16 ViT blocks
    CudaBuffer d_norm(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_q(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_k(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_v(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_o(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_proj(static_cast<size_t>(N) * D * sizeof(float));
    CudaBuffer d_gate(static_cast<size_t>(N) * v_ffn_ * sizeof(float));
    CudaBuffer d_up(static_cast<size_t>(N) * v_ffn_ * sizeof(float));
    CudaBuffer w_tmp, x_tmp, norm_w;

    auto load_norm = [&](const std::string& name) -> const float* {
        if (cache_on_gpu_) {
            auto it = gpu_cache_.find(name);
            if (it != gpu_cache_.end()) return it->second.as<float>();
        }
        const TensorMeta* tm = gguf_.find_tensor(name);
        if (!tm) return nullptr;
        norm_w.allocate(static_cast<size_t>(tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(norm_w.data(), gguf_.tensor_data(*tm),
                                         static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice, stream));
        return norm_w.as<float>();
    };

    try {
        for (int il = 0; il < v_layers_; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";

            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ln1.weight"),
                              d_norm.as<float>(), N, D, v_eps_, 1.0f, stream);

            clippable_matmul(p + "attn_q.weight", d_norm.as<float>(), d_q.as<float>(), N, D, D, w_tmp, x_tmp, stream);
            clippable_matmul(p + "attn_k.weight", d_norm.as<float>(), d_k.as<float>(), N, D, D, w_tmp, x_tmp, stream);
            clippable_matmul(p + "attn_v.weight", d_norm.as<float>(), d_v.as<float>(), N, D, D, w_tmp, x_tmp, stream);

            kernels::rms_norm(d_q.as<float>(), load_norm(p + "attn_q_norm.weight"),
                              d_q.as<float>(), N * H, hd, v_eps_, 1.0f, stream);
            kernels::rms_norm(d_k.as<float>(), load_norm(p + "attn_k_norm.weight"),
                              d_k.as<float>(), N * H, hd, v_eps_, 1.0f, stream);
            kernels::rms_norm(d_v.as<float>(), nullptr,
                              d_v.as<float>(), N * H, hd, v_eps_, 1.0f, stream);

            // 2D NeoX RoPE: [0..hd/2) with pos_x, [hd/2..hd) with pos_y
            kernels::rope_inplace(d_q.as<float>(), d_px.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, 0, stream);
            kernels::rope_inplace(d_q.as<float>(), d_py.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, hd / 2, stream);
            kernels::rope_inplace(d_k.as<float>(), d_px.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, 0, stream);
            kernels::rope_inplace(d_k.as<float>(), d_py.as<int32_t>(), nullptr, N, H, hd, hd / 2, 100.0f, true, hd / 2, stream);

            dim3 agrid(static_cast<unsigned>(H), static_cast<unsigned>(N));
            kernel_vit_attn<<<agrid, hd, static_cast<size_t>(hd) * sizeof(float), stream>>>(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_o.as<float>(), N, H, hd, 1.0f);

            clippable_matmul(p + "attn_out.weight", d_o.as<float>(), d_proj.as<float>(), N, D, D, w_tmp, x_tmp, stream);
            kernels::rms_norm(d_proj.as<float>(), load_norm(p + "attn_post_norm.weight"),
                              d_proj.as<float>(), N, D, v_eps_, 1.0f, stream);
            kernels::add_f32(d_x.as<float>(), d_proj.as<float>(), d_x.as<float>(), static_cast<int64_t>(N) * D, stream);

            // FFN (GeGLU)
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ln2.weight"),
                              d_norm.as<float>(), N, D, v_eps_, 1.0f, stream);
            clippable_matmul(p + "ffn_gate.weight", d_norm.as<float>(), d_gate.as<float>(), N, v_ffn_, D, w_tmp, x_tmp, stream);
            clippable_matmul(p + "ffn_up.weight", d_norm.as<float>(), d_up.as<float>(), N, v_ffn_, D, w_tmp, x_tmp, stream);
            kernels::geglu_f32(d_gate.as<float>(), d_up.as<float>(), d_gate.as<float>(), static_cast<int64_t>(N) * v_ffn_, stream);
            clippable_matmul(p + "ffn_down.weight", d_gate.as<float>(), d_proj.as<float>(), N, D, v_ffn_, w_tmp, x_tmp, stream);
            kernels::rms_norm(d_proj.as<float>(), load_norm(p + "ffn_post_norm.weight"),
                              d_proj.as<float>(), N, D, v_eps_, 1.0f, stream);
            kernels::add_f32(d_x.as<float>(), d_proj.as<float>(), d_x.as<float>(), static_cast<int64_t>(N) * D, stream);
        }

        // 2D Average Pooler + scale by sqrt(768)
        const int k_merge = (nx % v_merge_ == 0 && ny % v_merge_ == 0) ? v_merge_ : 1;
        const int n_out = (nx / k_merge) * (ny / k_merge);
        CudaBuffer d_pooled(static_cast<size_t>(n_out) * D * sizeof(float));
        kernel_pool2d_avg<<<n_out, 256, 0, stream>>>(
            d_x.as<float>(), d_pooled.as<float>(), nx, ny, D, k_merge, std::sqrt(static_cast<float>(D)));

        // Pre-projection parameter-free RMSNorm + mm.input_projection.weight (768 -> 2560)
        kernels::rms_norm(d_pooled.as<float>(), nullptr, d_pooled.as<float>(), n_out, D, v_eps_, 1.0f, stream);

        out.d_embeddings.allocate(static_cast<size_t>(n_out) * proj_dim_ * sizeof(float));
        clippable_matmul("mm.input_projection.weight", d_pooled.as<float>(), out.d_embeddings.as<float>(),
                         n_out, proj_dim_, D, w_tmp, x_tmp, stream);
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out.n_tokens = n_out;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return Status::Ok();
}

Status Gemma4Multimodal::encode_audio_file(const std::string& wav_path,
                                           cudaStream_t stream,
                                           MultimodalEmbeddings& out) {
    AudioData audio;
    Status st = load_wav_file(wav_path, audio);
    if (!st) return st;
    return encode_audio(audio, stream, out);
}

Status Gemma4Multimodal::encode_audio(const AudioData& audio,
                                      cudaStream_t stream,
                                      MultimodalEmbeddings& out) {
    if (!has_audio_) return Status::Error(1, "Audio encoder not loaded in mmproj");
    const auto t0 = std::chrono::steady_clock::now();

    int n_frames = 0;
    std::vector<float> mel = compute_log_mel_spectrogram(audio, a_mel_bins_, n_frames);

    // 2x stride-2 Conv2D subsampling on GPU! (~0.4 ms vs ~650 ms on CPU!)
    auto run_conv2d_s2_gpu = [&](const CudaBuffer& d_in, int T_in, int F_in, int C_in,
                                 const std::string& w_name, const std::string& n_name,
                                 int& T_out, int& F_out, int& C_out, CudaBuffer& d_out) {
        const TensorMeta* w_tm = gguf_.find_tensor(w_name);
        if (!w_tm) throw std::runtime_error("Missing audio conv tensor: " + w_name);
        C_out = static_cast<int>(w_tm->dims[3]);
        T_out = (T_in + 1) / 2;
        F_out = (F_in + 1) / 2;

        CudaBuffer d_w(static_cast<size_t>(w_tm->nbytes));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_w.data(), gguf_.tensor_data(*w_tm),
                                         static_cast<size_t>(w_tm->nbytes), cudaMemcpyHostToDevice, stream));
        CudaBuffer d_nw;
        const float* nw_ptr = nullptr;
        if (const TensorMeta* n_tm = gguf_.find_tensor(n_name)) {
            d_nw.allocate(static_cast<size_t>(n_tm->nbytes));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(d_nw.data(), gguf_.tensor_data(*n_tm),
                                             static_cast<size_t>(n_tm->nbytes), cudaMemcpyHostToDevice, stream));
            nw_ptr = d_nw.as<float>();
        }
        d_out.allocate(static_cast<size_t>(T_out) * F_out * C_out * sizeof(float));
        const int blocks = T_out * F_out;
        const int threads = (C_out <= 32) ? 32 : 128;
        kernel_audio_conv2d_s2_ln_relu<<<blocks, threads, 0, stream>>>(
            d_in.as<float>(), d_w.as<float>(), nw_ptr, d_out.as<float>(),
            T_in, F_in, C_in, T_out, F_out, C_out, a_eps_);
    };

    try {
        CudaBuffer d_mel(mel.size() * sizeof(float));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_mel.data(), mel.data(), mel.size() * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
        int t1 = 0, f1 = 0, c1 = 0;
        CudaBuffer d_h1;
        run_conv2d_s2_gpu(d_mel, n_frames, a_mel_bins_, 1, "a.conv1d.0.weight", "a.conv1d.0.norm.weight", t1, f1, c1, d_h1);
        int T = 0, f2 = 0, c2 = 0;
        CudaBuffer d_cur;
        run_conv2d_s2_gpu(d_h1, t1, f1, c1, "a.conv1d.1.weight", "a.conv1d.1.norm.weight", T, f2, c2, d_cur);

        const int D = a_embd_; // 1024 (= f2 * c2 = 32 * 32)
        const int H = a_heads_;
        const int hd = D / H;

        CudaBuffer d_x(static_cast<size_t>(T) * D * sizeof(float));

        CudaBuffer w_tmp, x_tmp, norm_w, pds_w;
        clippable_matmul("a.input_projection.weight", d_cur.as<float>(), d_x.as<float>(), T, D, f2 * c2, w_tmp, x_tmp, stream);

        CudaBuffer d_q(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_k(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_v(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_o(static_cast<size_t>(T) * D * sizeof(float));
        CudaBuffer d_ff(static_cast<size_t>(T) * a_ffn_ * sizeof(float));
        CudaBuffer d_pw1(static_cast<size_t>(T) * 2 * D * sizeof(float));
        CudaBuffer d_glu(static_cast<size_t>(T) * D * sizeof(float));

        auto load_norm = [&](const std::string& name) -> const float* {
            const TensorMeta* tm = gguf_.find_tensor(name);
            if (!tm) return nullptr;
            norm_w.allocate(static_cast<size_t>(tm->nbytes));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(norm_w.data(), gguf_.tensor_data(*tm),
                                             static_cast<size_t>(tm->nbytes), cudaMemcpyHostToDevice, stream));
            return norm_w.as<float>();
        };

        const float q_scale = (1.0f / std::sqrt(static_cast<float>(hd))) / std::log(2.0f);
        const float k_scale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);

        for (int il = 0; il < a_layers_; ++il) {
            const std::string p = "a.blk." + std::to_string(il) + ".";

            // Half-step FFN 1
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ffn_norm.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul(p + "ffn_up.weight", d_cur.as<float>(), d_ff.as<float>(), T, a_ffn_, D, w_tmp, x_tmp, stream);
            kernels::silu_f32(d_ff.as<float>(), d_ff.as<float>(), static_cast<int64_t>(T) * a_ffn_, stream);
            clippable_matmul(p + "ffn_down.weight", d_ff.as<float>(), d_cur.as<float>(), T, D, a_ffn_, w_tmp, x_tmp, stream);
            if (const float* pn = load_norm(p + "ffn_post_norm.weight")) {
                kernels::rms_norm(d_cur.as<float>(), pn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::add_scaled_f32(d_x.as<float>(), d_cur.as<float>(), d_x.as<float>(), 0.5f, static_cast<int64_t>(T) * D, stream);

            // Local Self-Attention with softcap=50
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "attn_pre_norm.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul(p + "attn_q.weight", d_cur.as<float>(), d_q.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            clippable_matmul(p + "attn_k.weight", d_cur.as<float>(), d_k.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            clippable_matmul(p + "attn_v.weight", d_cur.as<float>(), d_v.as<float>(), T, D, D, w_tmp, x_tmp, stream);

            const float* pds = nullptr;
            if (const TensorMeta* pdm = gguf_.find_tensor(p + "per_dim_scale.weight")) {
                pds_w.allocate(static_cast<size_t>(pdm->nbytes));
                SONIC_CUDA_CHECK(cudaMemcpyAsync(pds_w.data(), gguf_.tensor_data(*pdm),
                                                 static_cast<size_t>(pdm->nbytes), cudaMemcpyHostToDevice, stream));
                pds = pds_w.as<float>();
            }
            dim3 agrid(static_cast<unsigned>(H), static_cast<unsigned>(T));
            kernel_conformer_attn<<<agrid, hd, 0, stream>>>(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), pds, d_o.as<float>(),
                T, H, hd, q_scale, k_scale, 50.0f, 12);

            clippable_matmul(p + "attn_out.weight", d_o.as<float>(), d_cur.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            if (const float* pn = load_norm(p + "attn_post_norm.weight")) {
                kernels::rms_norm(d_cur.as<float>(), pn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::add_f32(d_x.as<float>(), d_cur.as<float>(), d_x.as<float>(), static_cast<int64_t>(T) * D, stream);

            // Conformer Convolution Module
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "norm_conv.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul(p + "conv_pw1.weight", d_cur.as<float>(), d_pw1.as<float>(), T, 2 * D, D, w_tmp, x_tmp, stream);
            kernel_glu_half<<<T, 256, 0, stream>>>(d_pw1.as<float>(), d_glu.as<float>(), T, D);

            if (const TensorMeta* dw = gguf_.find_tensor(p + "conv_dw.weight")) {
                w_tmp.allocate(static_cast<size_t>(dw->nbytes));
                SONIC_CUDA_CHECK(cudaMemcpyAsync(w_tmp.data(), gguf_.tensor_data(*dw),
                                                 static_cast<size_t>(dw->nbytes), cudaMemcpyHostToDevice, stream));
                kernel_causal_dw_conv1d<<<T, 256, 0, stream>>>(
                    d_glu.as<float>(), w_tmp.as<float>(), d_cur.as<float>(), T, D, static_cast<int>(dw->dims[0]));
            }
            if (const float* cn = load_norm(p + "conv_norm.weight")) {
                kernels::rms_norm(d_cur.as<float>(), cn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::silu_f32(d_cur.as<float>(), d_cur.as<float>(), static_cast<int64_t>(T) * D, stream);
            clippable_matmul(p + "conv_pw2.weight", d_cur.as<float>(), d_glu.as<float>(), T, D, D, w_tmp, x_tmp, stream);
            kernels::add_f32(d_x.as<float>(), d_glu.as<float>(), d_x.as<float>(), static_cast<int64_t>(T) * D, stream);

            // Half-step FFN 2
            kernels::rms_norm(d_x.as<float>(), load_norm(p + "ffn_norm_1.weight"), d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            clippable_matmul(p + "ffn_up_1.weight", d_cur.as<float>(), d_ff.as<float>(), T, a_ffn_, D, w_tmp, x_tmp, stream);
            kernels::silu_f32(d_ff.as<float>(), d_ff.as<float>(), static_cast<int64_t>(T) * a_ffn_, stream);
            clippable_matmul(p + "ffn_down_1.weight", d_ff.as<float>(), d_cur.as<float>(), T, D, a_ffn_, w_tmp, x_tmp, stream);
            if (const float* pn = load_norm(p + "ffn_post_norm_1.weight")) {
                kernels::rms_norm(d_cur.as<float>(), pn, d_cur.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
            kernels::add_scaled_f32(d_x.as<float>(), d_cur.as<float>(), d_x.as<float>(), 0.5f, static_cast<int64_t>(T) * D, stream);

            if (const float* ln2 = load_norm(p + "ln2.weight")) {
                kernels::rms_norm(d_x.as<float>(), ln2, d_x.as<float>(), T, D, a_eps_, 1.0f, stream);
            }
        }

        // Output projection 1024 -> 1536 -> RMSNorm -> 2560
        int mid_dim = D;
        CudaBuffer d_mid;
        if (const TensorMeta* op = gguf_.find_tensor("a.pre_encode.out.weight")) {
            mid_dim = static_cast<int>(op->dims[1]);
            d_mid.allocate(static_cast<size_t>(T) * mid_dim * sizeof(float));
            clippable_matmul("a.pre_encode.out.weight", d_x.as<float>(), d_mid.as<float>(), T, mid_dim, D, w_tmp, x_tmp, stream);
            if (const float* b = load_norm("a.pre_encode.out.bias")) {
                kernel_add_bias_row<<<T, 256, 0, stream>>>(d_mid.as<float>(), b, T, mid_dim);
            }
        } else {
            d_mid = std::move(d_x);
        }

        kernels::rms_norm(d_mid.as<float>(), nullptr, d_mid.as<float>(), T, mid_dim, a_eps_, 1.0f, stream);

        out.d_embeddings.allocate(static_cast<size_t>(T) * proj_dim_ * sizeof(float));
        clippable_matmul("mm.a.input_projection.weight", d_mid.as<float>(), out.d_embeddings.as<float>(),
                         T, proj_dim_, mid_dim, w_tmp, x_tmp, stream);
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

        out.n_tokens = T;
        out.proj_dim = proj_dim_;
    } catch (const std::exception& e) {
        return Status::Error(10, e.what());
    }

    const auto t_end = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    return Status::Ok();
}

} // namespace sonic
