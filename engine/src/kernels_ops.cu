#include "sonic/kernels.h"
#include "sonic/cuda_utils.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <random>
#include <vector>

namespace sonic::kernels {

namespace {

struct alignas(8) Half4 {
    __half2 lo;
    __half2 hi;
};

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Single-barrier block reduction: every warp reduces smem[0..n_warps-1] in parallel,
// eliminating the second __syncthreads() across all 126+ norm launches per decode step!
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int n_warps = blockDim.x >> 5;
    float wv = (lane < n_warps) ? smem[lane] : 0.0f;
    return warp_sum(wv);
}

__device__ __forceinline__ void warp_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

// Register-cached float4 RMSNorm: single global load pass for dim <= 4096 (covers K=2560, 256, 512!)
__global__ void kernel_rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int n_rows,
    int dim,
    float eps,
    float weight_scale) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    float ss = 0.0f;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        float4* __restrict__ yr4 = reinterpret_cast<float4*>(yr);

        if (dim4 <= static_cast<int>(blockDim.x) * 4) {
            float4 reg[4];
            int count = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + k * blockDim.x;
                if (i < dim4) {
                    const float4 v = __ldg(xr4 + i);
                    reg[k] = v;
                    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    count = k + 1;
                }
            }
            const float sc = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps) * weight_scale;
            if (weight) {
                const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < count) {
                        const int i = threadIdx.x + k * blockDim.x;
                        const float4 v = reg[k];
                        const float4 w = __ldg(w4 + i);
                        yr4[i] = make_float4(v.x * sc * w.x, v.y * sc * w.y,
                                             v.z * sc * w.z, v.w * sc * w.w);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k < count) {
                        const int i = threadIdx.x + k * blockDim.x;
                        const float4 v = reg[k];
                        yr4[i] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
                    }
                }
            }
            return;
        }

        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 v = __ldg(xr4 + i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float sc = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps) * weight_scale;
        if (weight) {
            const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                const float4 v = __ldg(xr4 + i);
                const float4 w = __ldg(w4 + i);
                yr4[i] = make_float4(v.x * sc * w.x, v.y * sc * w.y, v.z * sc * w.z, v.w * sc * w.w);
            }
        } else {
            for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
                const float4 v = __ldg(xr4 + i);
                yr4[i] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
            }
        }
        return;
    }

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float sc = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps) * weight_scale;
    if (weight) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            yr[i] = xr[i] * sc * weight[i];
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            yr[i] = xr[i] * sc;
        }
    }
}

__global__ void kernel_rms_norm_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    __half* __restrict__ out_f16,
    int n_rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    __half* yr = out_f16 + static_cast<size_t>(row) * dim;

    const int dim4 = dim >> 2;
    const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
    Half4* __restrict__ yr4 = reinterpret_cast<Half4*>(yr);
    float ss = 0.0f;

    if (dim4 <= static_cast<int>(blockDim.x) * 4) {
        float4 reg[4];
        int count = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * blockDim.x;
            if (i < dim4) {
                const float4 v = __ldg(xr4 + i);
                reg[k] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                count = k + 1;
            }
        }
        const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps);
        if (weight) {
            const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < count) {
                    const int i = threadIdx.x + k * blockDim.x;
                    const float4 v = reg[k];
                    const float4 w = __ldg(w4 + i);
                    yr4[i] = Half4{
                        __floats2half2_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y),
                        __floats2half2_rn(v.z * inv_rms * w.z, v.w * inv_rms * w.w)};
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < count) {
                    const int i = threadIdx.x + k * blockDim.x;
                    const float4 v = reg[k];
                    yr4[i] = Half4{
                        __floats2half2_rn(v.x * inv_rms, v.y * inv_rms),
                        __floats2half2_rn(v.z * inv_rms, v.w * inv_rms)};
                }
            }
        }
        return;
    }

    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        const float4 v = __ldg(xr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps);
    if (weight) {
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 v = __ldg(xr4 + i);
            const float4 w = __ldg(w4 + i);
            yr4[i] = Half4{
                __floats2half2_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y),
                __floats2half2_rn(v.z * inv_rms * w.z, v.w * inv_rms * w.w)};
        }
    } else {
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 v = __ldg(xr4 + i);
            yr4[i] = Half4{
                __floats2half2_rn(v.x * inv_rms, v.y * inv_rms),
                __floats2half2_rn(v.z * inv_rms, v.w * inv_rms)};
        }
    }
}

__global__ void kernel_rms_norm_residual_add(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ residual,
    const float* __restrict__ d_out_scale,
    int n_rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* rr = residual + static_cast<size_t>(row) * dim;

    const int dim4 = dim >> 2;
    const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
    float4* __restrict__ rr4 = reinterpret_cast<float4*>(rr);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        const float4 v = __ldg(xr4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps);
    const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;
    const float4* __restrict__ w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        const float4 v = __ldg(xr4 + i);
        const float4 r = rr4[i];
        float4 nv;
        if (w4) {
            const float4 w = __ldg(w4 + i);
            nv = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                             v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        } else {
            nv = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
        rr4[i] = make_float4((r.x + nv.x) * out_sc, (r.y + nv.y) * out_sc,
                             (r.z + nv.z) * out_sc, (r.w + nv.w) * out_sc);
    }
}

__global__ void kernel_rms_norm_residual_add_f16_in(
    const __half* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ residual,
    const float* __restrict__ d_out_scale,
    int n_rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const __half* xr = x + static_cast<size_t>(row) * dim;
    float* rr = residual + static_cast<size_t>(row) * dim;

    const int dim4 = dim >> 2;
    const Half4* __restrict__ xr4 = reinterpret_cast<const Half4*>(xr);
    float4* __restrict__ rr4 = reinterpret_cast<float4*>(rr);
    float ss = 0.0f;

    if (dim4 <= static_cast<int>(blockDim.x) * 4) {
        float4 reg[4];
        int count = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * blockDim.x;
            if (i < dim4) {
                const Half4 h = xr4[i];
                const float2 f0 = __half22float2(h.lo);
                const float2 f1 = __half22float2(h.hi);
                reg[k] = make_float4(f0.x, f0.y, f1.x, f1.y);
                ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
                count = k + 1;
            }
        }
        const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps);
        const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;
        const float4* __restrict__ w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < count) {
                const int i = threadIdx.x + k * blockDim.x;
                const float4 v = reg[k];
                const float4 r = rr4[i];
                float4 nv;
                if (w4) {
                    const float4 w = __ldg(w4 + i);
                    nv = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w);
                } else {
                    nv = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
                }
                rr4[i] = make_float4((r.x + nv.x) * out_sc, (r.y + nv.y) * out_sc,
                                     (r.z + nv.z) * out_sc, (r.w + nv.w) * out_sc);
            }
        }
        return;
    }

    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        const Half4 h = xr4[i];
        const float2 f0 = __half22float2(h.lo), f1 = __half22float2(h.hi);
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps);
    const float out_sc = d_out_scale ? __ldg(d_out_scale) : 1.0f;
    const float4* __restrict__ w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        const Half4 h = xr4[i];
        const float2 f0 = __half22float2(h.lo), f1 = __half22float2(h.hi);
        const float4 r = rr4[i];
        float4 nv;
        if (w4) {
            const float4 w = __ldg(w4 + i);
            nv = make_float4(f0.x * inv_rms * w.x, f0.y * inv_rms * w.y,
                             f1.x * inv_rms * w.z, f1.y * inv_rms * w.w);
        } else {
            nv = make_float4(f0.x * inv_rms, f0.y * inv_rms, f1.x * inv_rms, f1.y * inv_rms);
        }
        rr4[i] = make_float4((r.x + nv.x) * out_sc, (r.y + nv.y) * out_sc,
                             (r.z + nv.z) * out_sc, (r.w + nv.w) * out_sc);
    }
}

// Single-pass register-cached RMSNorm + NeoX RoPE with fast-skip for unrotated proportional RoPE dims!
__global__ void kernel_rms_norm_rope_neox(
    float* __restrict__ x,
    const float* __restrict__ weight,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ rope_freqs,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    float eps,
    float freq_base) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    if (tok >= n_tokens || h >= n_heads) return;

    float* vec = x + (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const int half = rope_dim >> 1;

    // Fast 1-pair-per-thread register-cached path (covers head_dim == rope_dim == 256/512 in Gemma 4!)
    if (rope_dim == head_dim && half <= static_cast<int>(blockDim.x)) {
        const int i = threadIdx.x;
        float v0 = 0.0f, v1 = 0.0f;
        float ss = 0.0f;
        if (i < half) {
            v0 = vec[i];
            v1 = vec[i + half];
            ss = __fmul_rn(v0, v0);
            ss = __fmaf_rn(v1, v1, ss);
        }
        const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(head_dim) + eps);
        if (i < half) {
            float x0 = v0 * inv_rms;
            float x1 = v1 * inv_rms;
            if (weight) {
                x0 *= __ldg(weight + i);
                x1 *= __ldg(weight + i + half);
            }
            const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
            if (freq_factor >= 1e20f) {
                // Proportional RoPE unrotated pair (75% of Gemma 4 global dims!): skip powf/sincosf!
                vec[i]        = x0;
                vec[i + half] = x1;
            } else {
                const int pos = __ldg(d_pos + tok);
                const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
                const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
                float s, c;
                __sincosf(theta, &s, &c);
                vec[i]        = x0 * c - x1 * s;
                vec[i + half] = x0 * s + x1 * c;
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = vec[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(ss) / static_cast<float>(head_dim) + eps);
    const int pos = __ldg(d_pos + tok);

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = vec[i] * inv_rms;
        float x1 = vec[i + half] * inv_rms;
        if (weight) {
            x0 *= __ldg(weight + i);
            x1 *= __ldg(weight + i + half);
        }
        const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
        if (freq_factor >= 1e20f) {
            vec[i]        = x0;
            vec[i + half] = x1;
        } else {
            const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
            float s, c;
            __sincosf(theta, &s, &c);
            vec[i]        = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        }
    }
    for (int i = rope_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = vec[i] * inv_rms;
        if (weight) v *= __ldg(weight + i);
        vec[i] = v;
    }
}

__global__ void kernel_layer_norm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    if ((dim & 3) == 0 && (dim >> 2) <= static_cast<int>(blockDim.x) * 4) {
        const int dim4 = dim >> 2;
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        float4 reg[4];
        int count = 0;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + k * blockDim.x;
            if (i < dim4) {
                const float4 v = __ldg(xr4 + i);
                reg[k] = v;
                s += v.x + v.y + v.z + v.w;
                count = k + 1;
            }
        }
        const float mean = block_sum(s) / static_cast<float>(dim);
        float var = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < count) {
                const float4 v = reg[k];
                const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                var = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, var))));
            }
        }
        const float inv_std = rsqrtf(block_sum(var) / static_cast<float>(dim) + eps);
        float4* __restrict__ yr4 = reinterpret_cast<float4*>(yr);
        const float4* __restrict__ w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
        const float4* __restrict__ b4 = bias ? reinterpret_cast<const float4*>(bias) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < count) {
                const int i = threadIdx.x + k * blockDim.x;
                const float4 v = reg[k];
                float o0 = (v.x - mean) * inv_std;
                float o1 = (v.y - mean) * inv_std;
                float o2 = (v.z - mean) * inv_std;
                float o3 = (v.w - mean) * inv_std;
                if (w4) {
                    const float4 w = __ldg(w4 + i);
                    o0 *= w.x; o1 *= w.y; o2 *= w.z; o3 *= w.w;
                }
                if (b4) {
                    const float4 b = __ldg(b4 + i);
                    o0 += b.x; o1 += b.y; o2 += b.z; o3 += b.w;
                }
                yr4[i] = make_float4(o0, o1, o2, o3);
            }
        }
        return;
    }

    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / static_cast<float>(dim);

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        var = fmaf(d, d, var);
    }
    const float inv_std = rsqrtf(block_sum(var) / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (weight) v *= weight[i];
        if (bias)   v += bias[i];
        yr[i] = v;
    }
}

__device__ __forceinline__ float gelu_tanh_fn(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float COEFF = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + COEFF * x * x * x)));
}

__device__ __forceinline__ float silu_fn(float x) {
    return x / (1.0f + expf(-x));
}

// ---- Vectorized float4 Elementwise Kernels + Scalar Fallbacks ----

__global__ void kernel_add_vec4(const float4* __restrict__ a, const float4* __restrict__ b,
                                float4* __restrict__ out, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 va = __ldg(a + i);
        const float4 vb = __ldg(b + i);
        out[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

__global__ void kernel_add(const float* a, const float* b, float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void kernel_add_scaled_vec4(const float4* __restrict__ a, const float4* __restrict__ b,
                                       float4* __restrict__ out, float scale, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 va = __ldg(a + i);
        const float4 vb = __ldg(b + i);
        out[i] = make_float4(va.x + scale * vb.x, va.y + scale * vb.y,
                             va.z + scale * vb.z, va.w + scale * vb.w);
    }
}

__global__ void kernel_add_scaled(const float* a, const float* b, float* out, float scale, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + scale * b[i];
}

__global__ void kernel_scale_vec4(const float4* __restrict__ x, float4* __restrict__ out,
                                  float scale, const float* __restrict__ d_scale, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float sc = d_scale ? (__ldg(d_scale) * scale) : scale;
        const float4 vx = __ldg(x + i);
        out[i] = make_float4(vx.x * sc, vx.y * sc, vx.z * sc, vx.w * sc);
    }
}

__global__ void kernel_scale(const float* x, float* out, float scale, const float* d_scale, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float sc = d_scale ? (__ldg(d_scale) * scale) : scale;
        out[i] = x[i] * sc;
    }
}

__global__ void kernel_mul_vec4(const float4* __restrict__ a, const float4* __restrict__ b,
                                float4* __restrict__ out, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 va = __ldg(a + i);
        const float4 vb = __ldg(b + i);
        out[i] = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
    }
}

__global__ void kernel_mul(const float* a, const float* b, float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

__global__ void kernel_clamp_vec4(const float4* __restrict__ x, float4* __restrict__ out,
                                  float lo, float hi, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = __ldg(x + i);
        out[i] = make_float4(fminf(fmaxf(v.x, lo), hi), fminf(fmaxf(v.y, lo), hi),
                             fminf(fmaxf(v.z, lo), hi), fminf(fmaxf(v.w, lo), hi));
    }
}

__global__ void kernel_clamp(const float* x, float* out, float lo, float hi, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fminf(fmaxf(x[i], lo), hi);
}

__global__ void kernel_geglu_vec4(const float4* __restrict__ gate, const float4* __restrict__ up,
                                  float4* __restrict__ out, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 g = __ldg(gate + i);
        const float4 u = __ldg(up + i);
        out[i] = make_float4(gelu_tanh_fn(g.x) * u.x, gelu_tanh_fn(g.y) * u.y,
                             gelu_tanh_fn(g.z) * u.z, gelu_tanh_fn(g.w) * u.w);
    }
}

__global__ void kernel_geglu(const float* gate, const float* up, float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu_tanh_fn(gate[i]) * up[i];
}

__global__ void kernel_swiglu_vec4(const float4* __restrict__ gate, const float4* __restrict__ up,
                                   float4* __restrict__ out, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 g = __ldg(gate + i);
        const float4 u = __ldg(up + i);
        out[i] = make_float4(silu_fn(g.x) * u.x, silu_fn(g.y) * u.y,
                             silu_fn(g.z) * u.z, silu_fn(g.w) * u.w);
    }
}

__global__ void kernel_swiglu(const float* gate, const float* up, float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu_fn(gate[i]) * up[i];
}

__global__ void kernel_gelu_tanh_vec4(const float4* __restrict__ x, float4* __restrict__ out, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = __ldg(x + i);
        out[i] = make_float4(gelu_tanh_fn(v.x), gelu_tanh_fn(v.y),
                             gelu_tanh_fn(v.z), gelu_tanh_fn(v.w));
    }
}

__global__ void kernel_gelu_tanh(const float* x, float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu_tanh_fn(x[i]);
}

__global__ void kernel_gelu_mul_f32_vec4(float4* __restrict__ x_inout, const float4* __restrict__ mul_src, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x_inout[i];
        const float4 m = __ldg(mul_src + i);
        x_inout[i] = make_float4(gelu_tanh_fn(v.x) * m.x, gelu_tanh_fn(v.y) * m.y,
                                 gelu_tanh_fn(v.z) * m.z, gelu_tanh_fn(v.w) * m.w);
    }
}

__global__ void kernel_gelu_mul_f32(float* __restrict__ x_inout, const float* __restrict__ mul_src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x_inout[i] = gelu_tanh_fn(x_inout[i]) * __ldg(mul_src + i);
}

__global__ void kernel_silu_vec4(const float4* __restrict__ x, float4* __restrict__ out, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = __ldg(x + i);
        out[i] = make_float4(silu_fn(v.x), silu_fn(v.y), silu_fn(v.z), silu_fn(v.w));
    }
}

__global__ void kernel_silu(const float* x, float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu_fn(x[i]);
}

__global__ void kernel_softcap(float* x, float cap, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = cap * tanhf(x[i] / cap);
    }
}

__global__ void kernel_rope(
    float* __restrict__ x,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ rope_freqs,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    float freq_base,
    bool neox,
    int dim_offset) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y;
    if (tok >= n_tokens || h >= n_heads) return;

    const int half = rope_dim >> 1;
    const int pos = __ldg(d_pos + tok);
    float* vec = x + (static_cast<size_t>(tok) * n_heads + h) * head_dim + dim_offset;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float freq_factor = rope_freqs ? __ldg(rope_freqs + i) : 1.0f;
        if (freq_factor >= 1e20f) continue; // Unrotated proportional RoPE pair
        const float inv_freq = powf(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos) * inv_freq / freq_factor;
        float s, c;
        __sincosf(theta, &s, &c);

        if (neox) {
            const float x0 = vec[i];
            const float x1 = vec[i + half];
            vec[i]        = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        } else {
            const float x0 = vec[2 * i];
            const float x1 = vec[2 * i + 1];
            vec[2 * i]     = x0 * c - x1 * s;
            vec[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

__global__ void kernel_ple_combine_transpose(
    const float* __restrict__ ple_proj,
    const float* __restrict__ ple_tok,
    float* __restrict__ ple_out,
    int n_tokens,
    int n_layers,
    int d_ple) {
    const int tok = blockIdx.x;
    const int il  = blockIdx.y;
    if (tok >= n_tokens || il >= n_layers) return;

    const size_t src_off = (static_cast<size_t>(tok) * n_layers + il) * d_ple;
    const size_t dst_off = (static_cast<size_t>(il) * n_tokens + tok) * d_ple;

    if ((d_ple & 3) == 0) {
        const int d4 = d_ple >> 2;
        const float4* __restrict__ p4 = reinterpret_cast<const float4*>(ple_proj + src_off);
        const float4* __restrict__ t4 = reinterpret_cast<const float4*>(ple_tok + src_off);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(ple_out + dst_off);
        for (int d = threadIdx.x; d < d4; d += blockDim.x) {
            const float4 vp = __ldg(p4 + d);
            const float4 vt = __ldg(t4 + d);
            o4[d] = make_float4(vp.x + vt.x, vp.y + vt.y, vp.z + vt.z, vp.w + vt.w);
        }
    } else {
        for (int d = threadIdx.x; d < d_ple; d += blockDim.x) {
            ple_out[dst_off + d] = __ldg(ple_proj + src_off + d) + __ldg(ple_tok + src_off + d);
        }
    }
}

__global__ void kernel_concat_last_dim(
    const float* __restrict__ a, int d1,
    const float* __restrict__ b, int d2,
    float* __restrict__ dst, int n_rows) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int total = d1 + d2;
    float* out = dst + static_cast<size_t>(row) * total;
    if (((d1 | d2) & 3) == 0) {
        const int d1_4 = d1 >> 2;
        const int tot4 = total >> 2;
        const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(row) * d1);
        const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b + static_cast<size_t>(row) * d2);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(out);
        for (int i = threadIdx.x; i < tot4; i += blockDim.x) {
            o4[i] = (i < d1_4) ? __ldg(a4 + i) : __ldg(b4 + (i - d1_4));
        }
    } else {
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            if (i < d1) out[i] = a[static_cast<size_t>(row) * d1 + i];
            else        out[i] = b[static_cast<size_t>(row) * d2 + (i - d1)];
        }
    }
}

// Fast Warp-Shuffle GPU 2-stage Argmax for greedy decoding
__global__ void kernel_argmax_stage1(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int n) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    float best_v = -1e38f;
    int32_t best_i = 0;

    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = __ldg(logits + i);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    warp_argmax(best_v, best_i);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        float wv = (lane < n_warps) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < n_warps) ? s_idx[lane] : 0;
        warp_argmax(wv, wi);
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

__global__ void kernel_argmax_stage2(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_idx,
    int n_blocks) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        const float v = block_vals[i];
        const int32_t idx = block_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    warp_argmax(best_v, best_i);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        float wv = (lane < n_warps) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < n_warps) ? s_idx[lane] : 0;
        warp_argmax(wv, wi);
        if (lane == 0) *out_idx = wi;
    }
}

__global__ void kernel_argmax_stage2_dual(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_a,
    int32_t* __restrict__ out_b,
    int n_blocks) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        const float v = block_vals[i];
        const int32_t idx = block_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    warp_argmax(best_v, best_i);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        float wv = (lane < n_warps) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < n_warps) ? s_idx[lane] : 0;
        warp_argmax(wv, wi);
        if (lane == 0) {
            if (out_a) *out_a = wi;
            if (out_b) *out_b = wi;
        }
    }
}

__global__ void kernel_inc_i32(int32_t* v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *v = *v + 1;
    }
}

__global__ void kernel_moe_topk_softmax(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int n_tokens,
    int n_experts,
    int top_k,
    bool norm_weights) {
    const int tok = blockIdx.x;
    if (tok >= n_tokens || threadIdx.x != 0) return;

    const float* logits = router_logits + static_cast<size_t>(tok) * n_experts;
    float max_v = -1e38f;
    for (int e = 0; e < n_experts; ++e) max_v = fmaxf(max_v, logits[e]);

    float denom = 0.0f;
    for (int e = 0; e < n_experts; ++e) denom += expf(logits[e] - max_v);

    int32_t* out_i = topk_indices + static_cast<size_t>(tok) * top_k;
    float*   out_w = topk_weights + static_cast<size_t>(tok) * top_k;

    float sum_w = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best = -1e38f;
        int best_e = 0;
        for (int e = 0; e < n_experts; ++e) {
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (out_i[p] == e) { used = true; break; }
            }
            if (!used && logits[e] > best) {
                best = logits[e];
                best_e = e;
            }
        }
        out_i[k] = best_e;
        const float prob = expf(best - max_v) / denom;
        out_w[k] = prob;
        sum_w += prob;
    }
    if (norm_weights && sum_w > 0.0f) {
        const float inv = 1.0f / sum_w;
        for (int k = 0; k < top_k; ++k) out_w[k] *= inv;
    }
}

} // namespace

void rms_norm(const float* x, const float* weight, float* out,
              int n_rows, int dim, float eps, float weight_scale, cudaStream_t stream) {
    if (n_rows <= 0 || dim <= 0) return;
    int threads = 256;
    if (dim <= 64) threads = 64;
    else if (dim <= 128) threads = 128;
    kernel_rms_norm<<<n_rows, threads, 0, stream>>>(x, weight, out, n_rows, dim, eps, weight_scale);
}

void rms_norm_to_f16(const float* x, const float* weight, void* out_f16,
                     int n_rows, int dim, float eps, cudaStream_t stream) {
    if (n_rows <= 0 || dim <= 0) return;
    int threads = (dim <= 128) ? 128 : 256;
    kernel_rms_norm_to_f16<<<n_rows, threads, 0, stream>>>(
        x, weight, static_cast<__half*>(out_f16), n_rows, dim, eps);
}

void rms_norm_residual_add(const float* x, const float* weight, float* residual_inout,
                           const float* d_out_scale, int n_rows, int dim, float eps, cudaStream_t stream) {
    if (n_rows <= 0 || dim <= 0) return;
    int threads = (dim <= 128) ? 128 : 256;
    kernel_rms_norm_residual_add<<<n_rows, threads, 0, stream>>>(
        x, weight, residual_inout, d_out_scale, n_rows, dim, eps);
}

void layer_norm(const float* x, const float* weight, const float* bias, float* out,
                int n_rows, int dim, float eps, cudaStream_t stream) {
    if (n_rows <= 0 || dim <= 0) return;
    int threads = (dim <= 256) ? 64 : ((dim <= 512) ? 128 : 256);
    kernel_layer_norm<<<n_rows, threads, 0, stream>>>(x, weight, bias, out, n_rows, dim, eps);
}

void add_f32(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_add_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b),
            reinterpret_cast<float4*>(out), n4);
    } else {
        kernel_add<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
    }
}

void add_scaled_f32(const float* a, const float* b, float* out, float scale, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_add_scaled_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b),
            reinterpret_cast<float4*>(out), scale, n4);
    } else {
        kernel_add_scaled<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(a, b, out, scale, n);
    }
}

void scale_f32(const float* x, float* out, float scale, const float* d_scale, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(x) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_scale_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), scale, d_scale, n4);
    } else {
        kernel_scale<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, out, scale, d_scale, n);
    }
}

void mul_f32(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_mul_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b),
            reinterpret_cast<float4*>(out), n4);
    } else {
        kernel_mul<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
    }
}

void clamp_f32(const float* x, float* out, float lo, float hi, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(x) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_clamp_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), lo, hi, n4);
    } else {
        kernel_clamp<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, out, lo, hi, n);
    }
}

void geglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_geglu_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
            reinterpret_cast<float4*>(out), n4);
    } else {
        kernel_geglu<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
    }
}

void swiglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_swiglu_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
            reinterpret_cast<float4*>(out), n4);
    } else {
        kernel_swiglu<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
    }
}

void gelu_tanh_f32(const float* x, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(x) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_gelu_tanh_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n4);
    } else {
        kernel_gelu_tanh<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, out, n);
    }
}

void gelu_mul_f32(float* x_inout, const float* mul_src, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(x_inout) && is_aligned_16(mul_src)) {
        const int64_t n4 = n >> 2;
        kernel_gelu_mul_f32_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<float4*>(x_inout), reinterpret_cast<const float4*>(mul_src), n4);
    } else {
        kernel_gelu_mul_f32<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x_inout, mul_src, n);
    }
}

void silu_f32(const float* x, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && is_aligned_16(x) && is_aligned_16(out)) {
        const int64_t n4 = n >> 2;
        kernel_silu_vec4<<<static_cast<int>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n4);
    } else {
        kernel_silu<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, out, n);
    }
}

void softcap_f32(float* x, float cap, int64_t n, cudaStream_t stream) {
    if (n <= 0 || cap <= 0.0f) return;
    kernel_softcap<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, cap, n);
}

void rope_inplace(float* x, const int32_t* d_pos, const float* rope_freqs,
                  int n_tokens, int n_heads, int head_dim, int rope_dim,
                  float freq_base, bool neox, int dim_offset, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_heads));
    const int half = rope_dim >> 1;
    const int threads = std::min(256, std::max(32, ((half + 31) / 32) * 32));
    kernel_rope<<<grid, threads, 0, stream>>>(
        x, d_pos, rope_freqs, n_tokens, n_heads, head_dim, rope_dim, freq_base, neox, dim_offset);
}

void ple_combine_and_transpose(const float* ple_proj, const float* ple_tok, float* ple_out,
                               int n_tokens, int n_layers, int d_ple, cudaStream_t stream) {
    if (n_tokens <= 0 || n_layers <= 0) return;
    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_layers));
    const int threads = ((d_ple & 3) == 0)
                            ? std::min(256, std::max(32, (((d_ple >> 2) + 31) / 32) * 32))
                            : std::min(256, std::max(32, d_ple));
    kernel_ple_combine_transpose<<<grid, threads, 0, stream>>>(
        ple_proj, ple_tok, ple_out, n_tokens, n_layers, d_ple);
}

void concat_last_dim(const float* a, int d1, const float* b, int d2,
                     float* dst, int n_rows, cudaStream_t stream) {
    if (n_rows <= 0) return;
    kernel_concat_last_dim<<<n_rows, 256, 0, stream>>>(a, d1, b, d2, dst, n_rows);
}

constexpr int kSampleBlocks  = 128;
constexpr int kMaxPenUnique  = 512;
constexpr int kMaxGpuCands   = 4096;

struct GpuSamplerState {
    std::mutex mu;
    uint32_t* d_pen_bits   = nullptr;
    size_t    pen_words    = 0;
    int32_t*  d_pen_ids    = nullptr;
    int32_t*  d_pen_counts = nullptr;
    float*    d_blk_vals   = nullptr;
    int32_t*  d_blk_idxs   = nullptr;
    float*    d_max_val    = nullptr;
    int32_t*  d_max_idx    = nullptr;
    int32_t*  d_cand_count = nullptr;
    int32_t*  d_out_id     = nullptr;
    float*    d_cand_vals  = nullptr;
    int32_t*  d_cand_idxs  = nullptr;
    int32_t*  h_pinned_out = nullptr;
    int32_t*  h_pinned_pen = nullptr; // [2 * kMaxPenUnique]: ids then counts
    bool      initialized  = false;

    void ensure(int vocab_size) {
        if (!initialized) {
            SONIC_CUDA_CHECK(cudaMalloc(&d_pen_ids, kMaxPenUnique * sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_pen_counts, kMaxPenUnique * sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_blk_vals, kSampleBlocks * sizeof(float)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_blk_idxs, kSampleBlocks * sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_max_val, sizeof(float)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_max_idx, sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_cand_count, sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_out_id, sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_cand_vals, kMaxGpuCands * sizeof(float)));
            SONIC_CUDA_CHECK(cudaMalloc(&d_cand_idxs, kMaxGpuCands * sizeof(int32_t)));
            SONIC_CUDA_CHECK(cudaHostAlloc(&h_pinned_out, sizeof(int32_t), cudaHostAllocDefault));
            SONIC_CUDA_CHECK(cudaHostAlloc(&h_pinned_pen, 2 * kMaxPenUnique * sizeof(int32_t), cudaHostAllocDefault));
            initialized = true;
        }
        const size_t need_words = static_cast<size_t>((vocab_size + 31) / 32);
        if (need_words > pen_words) {
            if (d_pen_bits) {
                cudaFree(d_pen_bits);
                d_pen_bits = nullptr;
            }
            SONIC_CUDA_CHECK(cudaMalloc(&d_pen_bits, need_words * sizeof(uint32_t)));
            pen_words = need_words;
        }
    }
};

GpuSamplerState& gpu_sampler_state() {
    static GpuSamplerState* s = new GpuSamplerState();
    return *s;
}

__global__ void kernel_set_pen_bits(
    uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    int n_pen,
    int vocab_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pen) {
        const int32_t tok = pen_ids[i];
        if (tok >= 0 && tok < vocab_size) {
            atomicOr(pen_bits + (tok >> 5), 1u << (tok & 31));
        }
    }
}

__device__ __forceinline__ float apply_penalties_dev(
    float v,
    int32_t idx,
    const uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ s_pen_ids,
    const int32_t* __restrict__ s_pen_counts,
    int n_pen,
    float repeat_penalty,
    float presence_penalty,
    float frequency_penalty) {
    if (!isfinite(v)) return -1e38f;
    const uint32_t word = __ldg(pen_bits + (idx >> 5));
    if ((word >> (idx & 31)) & 1u) {
        for (int p = 0; p < n_pen; ++p) {
            if (s_pen_ids[p] == idx) {
                const int cnt = s_pen_counts[p];
                if (repeat_penalty > 1.0f) {
                    v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
                }
                if (frequency_penalty != 0.0f) {
                    v -= frequency_penalty * static_cast<float>(cnt);
                }
                if (presence_penalty != 0.0f) {
                    v -= presence_penalty;
                }
                break;
            }
        }
    }
    return v;
}

template <bool HAS_PEN>
__global__ void kernel_sample_max_stage1(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    const uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    float repeat_penalty,
    float presence_penalty,
    float frequency_penalty,
    int n) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int32_t s_pen_ids[HAS_PEN ? kMaxPenUnique : 1];
    __shared__ int32_t s_pen_counts[HAS_PEN ? kMaxPenUnique : 1];

    const int tid = threadIdx.x;
    if constexpr (HAS_PEN) {
        for (int p = tid; p < n_pen; p += blockDim.x) {
            s_pen_ids[p] = __ldg(pen_ids + p);
            s_pen_counts[p] = __ldg(pen_counts + p);
        }
        __syncthreads();
    }

    float best_v = -1e38f;
    int32_t best_i = 0;

    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = __ldg(logits + i);
        if constexpr (HAS_PEN) {
            v = apply_penalties_dev(v, i, pen_bits, s_pen_ids, s_pen_counts,
                                    n_pen, repeat_penalty, presence_penalty, frequency_penalty);
        } else if (!isfinite(v)) {
            v = -1e38f;
        }
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    warp_argmax(best_v, best_i);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        float wv = (lane < n_warps) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < n_warps) ? s_idx[lane] : 0;
        warp_argmax(wv, wi);
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

__global__ void kernel_sample_max_stage2(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    float* __restrict__ out_max_val,
    int32_t* __restrict__ out_max_idx,
    int32_t* __restrict__ cand_count,
    int n_blocks) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        const float v = block_vals[i];
        const int32_t idx = block_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    warp_argmax(best_v, best_i);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        float wv = (lane < n_warps) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < n_warps) ? s_idx[lane] : 0;
        warp_argmax(wv, wi);
        if (lane == 0) {
            *out_max_val = wv;
            *out_max_idx = wi;
            if (cand_count) *cand_count = 0;
        }
    }
}

template <bool HAS_PEN>
__global__ void kernel_sample_gather_cands(
    const float* __restrict__ logits,
    const float* __restrict__ d_max_val,
    float* __restrict__ cand_vals,
    int32_t* __restrict__ cand_idxs,
    int32_t* __restrict__ cand_count,
    const uint32_t* __restrict__ pen_bits,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    float repeat_penalty,
    float presence_penalty,
    float frequency_penalty,
    float temperature,
    float min_p,
    int vocab_size) {
    __shared__ int32_t s_pen_ids[HAS_PEN ? kMaxPenUnique : 1];
    __shared__ int32_t s_pen_counts[HAS_PEN ? kMaxPenUnique : 1];

    const int tid = threadIdx.x;
    if constexpr (HAS_PEN) {
        for (int p = tid; p < n_pen; p += blockDim.x) {
            s_pen_ids[p] = __ldg(pen_ids + p);
            s_pen_counts[p] = __ldg(pen_counts + p);
        }
        __syncthreads();
    }

    const float max_v = __ldg(d_max_val);
    const float clamped_min_p = fminf(min_p, 1.0f);
    const float cutoff = (clamped_min_p > 0.0f)
                             ? (max_v + temperature * logf(clamped_min_p) - 1e-4f)
                             : (max_v - 20.0f * temperature);

    const int lane = tid & 31;
    const int stride = blockDim.x * gridDim.x;
    for (int base_i = blockIdx.x * blockDim.x; base_i < vocab_size; base_i += stride) {
        const int i = base_i + tid;
        float v = -1e38f;
        bool pass = false;
        if (i < vocab_size) {
            v = __ldg(logits + i);
            if constexpr (HAS_PEN) {
                v = apply_penalties_dev(v, i, pen_bits, s_pen_ids, s_pen_counts,
                                        n_pen, repeat_penalty, presence_penalty, frequency_penalty);
            } else if (!isfinite(v)) {
                v = -1e38f;
            }
            pass = (v >= cutoff);
        }

        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (mask != 0u) {
            int dst_base = 0;
            if (lane == 0) {
                dst_base = atomicAdd(cand_count, __popc(mask));
            }
            dst_base = __shfl_sync(0xFFFFFFFFu, dst_base, 0);
            if (pass) {
                const int slot = dst_base + __popc(mask & ((1u << lane) - 1u));
                if (slot < kMaxGpuCands) {
                    cand_vals[slot] = v;
                    cand_idxs[slot] = i;
                }
            }
        }
    }
}

__global__ void kernel_sample_finalize(
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ cand_idxs,
    const int32_t* __restrict__ cand_count,
    const int32_t* __restrict__ d_max_idx,
    int32_t* __restrict__ out_id,
    int top_k,
    float top_p,
    float min_p,
    float temperature,
    double u01) {
    __shared__ float s_vals[kMaxGpuCands];
    __shared__ int32_t s_idxs[kMaxGpuCands];

    const int tid = threadIdx.x;
    const int count = *cand_count;
    if (count <= 0) {
        if (tid == 0) *out_id = *d_max_idx;
        return;
    }
    if (count > kMaxGpuCands) {
        if (tid == 0) *out_id = -1; // Signal exact CPU fallback
        return;
    }

    int pow2_n = 1;
    while (pow2_n < count) pow2_n <<= 1;

    for (int i = tid; i < pow2_n; i += blockDim.x) {
        if (i < count) {
            s_vals[i] = cand_vals[i];
            s_idxs[i] = cand_idxs[i];
        } else {
            s_vals[i] = -1e38f;
            s_idxs[i] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    // Parallel Bitonic Sort in shared memory (descending val, tie-break smaller idx first)
    for (int k = 2; k <= pow2_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < pow2_n; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc_dir = ((i & k) == 0);
                    const float vi = s_vals[i];
                    const float vj = s_vals[ixj];
                    const int32_t ii = s_idxs[i];
                    const int32_t ij = s_idxs[ixj];
                    const bool i_before_j = (vi > vj) || (vi == vj && ii < ij);
                    const bool do_swap = desc_dir ? (!i_before_j) : i_before_j;
                    if (do_swap) {
                        s_vals[i] = vj;
                        s_idxs[i] = ij;
                        s_vals[ixj] = vi;
                        s_idxs[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n = (top_k > 0 && top_k < count) ? top_k : count;
        const float max_l = s_vals[0];
        const float inv_t = 1.0f / temperature;
        for (int i = 0; i < n; ++i) {
            s_vals[i] = expf((s_vals[i] - max_l) * inv_t);
        }

        int keep = n;
        if (min_p > 0.0f) {
            const float thresh = s_vals[0] * fminf(min_p, 1.0f);
            keep = 1;
            while (keep < n && s_vals[keep] >= thresh) ++keep;
        }

        double sum_minp = 0.0;
        for (int i = 0; i < keep; ++i) sum_minp += static_cast<double>(s_vals[i]);

        if (top_p > 0.0f && top_p < 1.0f && sum_minp > 0.0) {
            const double target = static_cast<double>(top_p) * sum_minp;
            double cum = 0.0;
            int keep_p = 0;
            while (keep_p < keep) {
                cum += static_cast<double>(s_vals[keep_p]);
                ++keep_p;
                if (cum >= target) break;
            }
            keep = (keep_p > 0) ? keep_p : 1;
        }

        double renorm = 0.0;
        for (int i = 0; i < keep; ++i) renorm += static_cast<double>(s_vals[i]);

        const double r = u01 * renorm;
        double acc = 0.0;
        int32_t winner = s_idxs[keep - 1];
        for (int i = 0; i < keep; ++i) {
            acc += static_cast<double>(s_vals[i]);
            if (acc >= r) {
                winner = s_idxs[i];
                break;
            }
        }
        *out_id = winner;
    }
}

int32_t sample_token_gpu(const float* d_logits,
                         int vocab_size,
                         const SampleParams& params,
                         const std::vector<int32_t>& recent_tokens,
                         void* d_scratch,
                         size_t scratch_bytes,
                         cudaStream_t stream) {
    if (vocab_size <= 0) return 0;

    // 1. Zero-overhead GPU greedy argmax fast path (no penalties, temperature <= 1e-5)
    if (params.is_pure_greedy() &&
        d_scratch && scratch_bytes >= 256 * (sizeof(float) + sizeof(int32_t)) + sizeof(int32_t)) {
        constexpr int NBLK = 128;
        float* b_vals = static_cast<float*>(d_scratch);
        int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK);
        int32_t* out_id = b_idxs + NBLK;

        kernel_argmax_stage1<<<NBLK, 256, 0, stream>>>(d_logits, b_vals, b_idxs, vocab_size);
        kernel_argmax_stage2<<<1, 256, 0, stream>>>(b_vals, b_idxs, out_id, NBLK);
        int32_t result = 0;
        SONIC_CUDA_CHECK(cudaMemcpyAsync(&result, out_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }

    // Build deduplicated (token_id, count) penalty table when penalties are enabled
    const bool has_pen_cfg = params.has_penalties() && !recent_tokens.empty();
    std::vector<std::pair<int32_t, int32_t>> pen_entries;
    if (has_pen_cfg) {
        pen_entries.reserve(std::min<size_t>(recent_tokens.size(), 128));
        for (int32_t tok : recent_tokens) {
            if (tok < 0 || tok >= vocab_size) continue;
            bool found = false;
            for (auto& kv : pen_entries) {
                if (kv.first == tok) {
                    ++kv.second;
                    found = true;
                    break;
                }
            }
            if (!found) pen_entries.emplace_back(tok, 1);
        }
    }
    const int n_pen = static_cast<int>(pen_entries.size());

    // Advance deterministic host PRNG once per stochastic call (shared across GPU & fallback)
    double u01 = 0.0;
    if (params.temperature > 1e-5f) {
        static thread_local std::mt19937_64 rng(42);
        static thread_local uint64_t last_seed = 42;
        if (params.seed != last_seed) {
            rng.seed(params.seed);
            last_seed = params.seed;
        }
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        u01 = dist(rng);
    }

    // 2. 100% GPU-Native Zero-Stall Path (4-byte D2H return, zero 1 MB logit copy!)
    if (n_pen <= kMaxPenUnique) {
        auto& st = gpu_sampler_state();
        std::lock_guard<std::mutex> lk(st.mu);
        st.ensure(vocab_size);

        if (n_pen > 0) {
            for (int i = 0; i < n_pen; ++i) {
                st.h_pinned_pen[i] = pen_entries[static_cast<size_t>(i)].first;
                st.h_pinned_pen[kMaxPenUnique + i] = pen_entries[static_cast<size_t>(i)].second;
            }
            SONIC_CUDA_CHECK(cudaMemsetAsync(st.d_pen_bits, 0,
                                             static_cast<size_t>((vocab_size + 31) / 32) * sizeof(uint32_t),
                                             stream));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_pen_ids, st.h_pinned_pen,
                                             static_cast<size_t>(n_pen) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(st.d_pen_counts, st.h_pinned_pen + kMaxPenUnique,
                                             static_cast<size_t>(n_pen) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
            const int pen_blocks = (n_pen + 127) / 128;
            kernel_set_pen_bits<<<pen_blocks, 128, 0, stream>>>(st.d_pen_bits, st.d_pen_ids, n_pen, vocab_size);
        }

        if (n_pen > 0) {
            kernel_sample_max_stage1<true><<<kSampleBlocks, 256, 0, stream>>>(
                d_logits, st.d_blk_vals, st.d_blk_idxs,
                st.d_pen_bits, st.d_pen_ids, st.d_pen_counts, n_pen,
                params.repeat_penalty, params.presence_penalty, params.frequency_penalty, vocab_size);
        } else {
            kernel_sample_max_stage1<false><<<kSampleBlocks, 256, 0, stream>>>(
                d_logits, st.d_blk_vals, st.d_blk_idxs,
                nullptr, nullptr, nullptr, 0, 1.0f, 0.0f, 0.0f, vocab_size);
        }

        // Penalized greedy fast path (temperature <= 1e-5 with penalties active)
        if (params.temperature <= 1e-5f) {
            kernel_sample_max_stage2<<<1, 256, 0, stream>>>(
                st.d_blk_vals, st.d_blk_idxs, st.d_max_val, st.d_out_id, nullptr, kSampleBlocks);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(st.h_pinned_out, st.d_out_id, sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, stream));
            SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
            return *st.h_pinned_out;
        }

        // Stochastic GPU Top-K + Min-P + Top-P + Multinomial path
        kernel_sample_max_stage2<<<1, 256, 0, stream>>>(
            st.d_blk_vals, st.d_blk_idxs, st.d_max_val, st.d_max_idx, st.d_cand_count, kSampleBlocks);
        if (n_pen > 0) {
            kernel_sample_gather_cands<true><<<kSampleBlocks, 256, 0, stream>>>(
                d_logits, st.d_max_val, st.d_cand_vals, st.d_cand_idxs, st.d_cand_count,
                st.d_pen_bits, st.d_pen_ids, st.d_pen_counts, n_pen,
                params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                params.temperature, params.min_p, vocab_size);
        } else {
            kernel_sample_gather_cands<false><<<kSampleBlocks, 256, 0, stream>>>(
                d_logits, st.d_max_val, st.d_cand_vals, st.d_cand_idxs, st.d_cand_count,
                nullptr, nullptr, nullptr, 0, 1.0f, 0.0f, 0.0f,
                params.temperature, params.min_p, vocab_size);
        }
        kernel_sample_finalize<<<1, 256, 0, stream>>>(
            st.d_cand_vals, st.d_cand_idxs, st.d_cand_count, st.d_max_idx, st.d_out_id,
            params.top_k, params.top_p, params.min_p, params.temperature, u01);

        SONIC_CUDA_CHECK(cudaMemcpyAsync(st.h_pinned_out, st.d_out_id, sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
        SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const int32_t gpu_tok = *st.h_pinned_out;
        if (gpu_tok >= 0) {
            return gpu_tok;
        }
    }

    // 3. Exact CPU fallback (only when > 4096 candidates survive cutoff, e.g. uniform logits, or > 512 unique penalties)
    static thread_local std::vector<float> h_logits;
    h_logits.resize(static_cast<size_t>(vocab_size));
    SONIC_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits,
                                     static_cast<size_t>(vocab_size) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
    SONIC_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (const auto& kv : pen_entries) {
        float& v = h_logits[static_cast<size_t>(kv.first)];
        if (params.repeat_penalty > 1.0f) {
            v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
        }
        if (params.frequency_penalty != 0.0f) {
            v -= params.frequency_penalty * static_cast<float>(kv.second);
        }
        if (params.presence_penalty != 0.0f) {
            v -= params.presence_penalty;
        }
    }

    if (params.temperature <= 1e-5f) {
        auto it = std::max_element(h_logits.begin(), h_logits.end());
        return static_cast<int32_t>(std::distance(h_logits.begin(), it));
    }

    const int k = std::clamp(params.top_k > 0 ? params.top_k : vocab_size, 1, vocab_size);
    static thread_local std::vector<std::pair<float, int32_t>> cands;
    cands.resize(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        const float v = std::isfinite(h_logits[static_cast<size_t>(i)]) ? h_logits[static_cast<size_t>(i)] : -1e38f;
        cands[static_cast<size_t>(i)] = {v, i};
    }

    auto cand_cmp = [](const auto& a, const auto& b) {
        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
    };
    if (k < vocab_size) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(), cand_cmp);
        cands.resize(static_cast<size_t>(k));
    }
    std::sort(cands.begin(), cands.end(), cand_cmp);

    const float max_l = cands[0].first;
    const float inv_t = 1.0f / params.temperature;
    for (auto& c : cands) {
        c.first = std::exp((c.first - max_l) * inv_t);
    }

    // Min-P filter
    if (params.min_p > 0.0f) {
        const float thresh = cands[0].first * std::min(params.min_p, 1.0f);
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].first >= thresh) ++keep;
        cands.resize(keep);
    }

    // Top-P nucleus filter (renormalized over surviving min_p candidates)
    double sum_minp = 0.0;
    for (const auto& c : cands) sum_minp += static_cast<double>(c.first);
    if (params.top_p > 0.0f && params.top_p < 1.0f && sum_minp > 0.0) {
        const double target = static_cast<double>(params.top_p) * sum_minp;
        double cum = 0.0;
        size_t keep = 0;
        while (keep < cands.size()) {
            cum += static_cast<double>(cands[keep].first);
            ++keep;
            if (cum >= target) break;
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double renorm = 0.0;
    for (const auto& c : cands) renorm += static_cast<double>(c.first);

    const double r = u01 * renorm;
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += static_cast<double>(c.first);
        if (acc >= r) return c.second;
    }
    return cands.back().second;
}

void argmax_single_to_gpu(const float* d_logits,
                          int vocab_size,
                          void* d_scratch,
                          int32_t* d_out_a,
                          int32_t* d_out_b,
                          cudaStream_t stream) {
    constexpr int NBLK = 128;
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK);
    kernel_argmax_stage1<<<NBLK, 256, 0, stream>>>(d_logits, b_vals, b_idxs, vocab_size);
    kernel_argmax_stage2_dual<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_out_a, d_out_b, NBLK);
}

void argmax_batch_gpu(const float* d_logits,
                      int M,
                      int vocab_size,
                      int32_t* d_out_ids,
                      void* d_scratch,
                      cudaStream_t stream) {
    constexpr int NBLK = 128;
    float* b_vals = static_cast<float*>(d_scratch);
    int32_t* b_idxs = reinterpret_cast<int32_t*>(b_vals + NBLK);
    for (int m = 0; m < M; ++m) {
        const float* row = d_logits + static_cast<size_t>(m) * vocab_size;
        kernel_argmax_stage1<<<NBLK, 256, 0, stream>>>(row, b_vals, b_idxs, vocab_size);
        kernel_argmax_stage2_dual<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_out_ids + m, nullptr, NBLK);
    }
}

void increment_i32_gpu(int32_t* d_val, cudaStream_t stream) {
    kernel_inc_i32<<<1, 1, 0, stream>>>(d_val);
}

void rms_norm_residual_add_f16_in(const void* x_f16, const float* weight, float* residual_inout,
                                  const float* d_out_scale, int n_rows, int dim, float eps, cudaStream_t stream) {
    if (n_rows <= 0) return;
    int threads = 256;
    if (dim >= 2048) threads = 512;
    kernel_rms_norm_residual_add_f16_in<<<n_rows, threads, 0, stream>>>(
        static_cast<const __half*>(x_f16), weight, residual_inout, d_out_scale, n_rows, dim, eps);
}

void rms_norm_rope_inplace(float* x, const float* norm_weight, const int32_t* d_positions,
                           const float* rope_freqs, int n_tokens, int n_heads,
                           int head_dim, int rope_dim, float eps, float freq_base, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(n_heads));
    int threads = std::min(256, std::max(32, head_dim / 2));
    threads = ((threads + 31) / 32) * 32;
    kernel_rms_norm_rope_neox<<<grid, threads, 0, stream>>>(
        x, norm_weight, d_positions, rope_freqs, n_tokens, n_heads, head_dim, rope_dim, eps, freq_base);
}

void moe_topk_softmax(const float* router_logits, int32_t* topk_indices, float* topk_weights,
                      int n_tokens, int n_experts, int top_k, bool norm_weights, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    kernel_moe_topk_softmax<<<n_tokens, 1, 0, stream>>>(
        router_logits, topk_indices, topk_weights, n_tokens, n_experts, top_k, norm_weights);
}

} // namespace sonic::kernels
