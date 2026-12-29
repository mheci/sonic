#include "sonic/kv_cache.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sonic {

namespace {

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline size_t kv_k_row_bytes(KVCacheDType dt, int head_dim) {
    if (is_kv_k8v4(dt) || dt == KVCacheDType::FP8_E4M3 || dt == KVCacheDType::Q8_0) {
        return static_cast<size_t>(head_dim);
    }
    if (dt == KVCacheDType::Q4_0) {
        return static_cast<size_t>(head_dim) >> 1;
    }
    return static_cast<size_t>(head_dim) * 2;
}

inline size_t kv_v_row_bytes(KVCacheDType dt, int head_dim) {
    if (is_kv_k8v4(dt) || dt == KVCacheDType::Q4_0) {
        return static_cast<size_t>(head_dim) >> 1;
    }
    if (dt == KVCacheDType::FP8_E4M3 || dt == KVCacheDType::Q8_0) {
        return static_cast<size_t>(head_dim);
    }
    return static_cast<size_t>(head_dim) * 2;
}

inline bool kv_uses_scales(KVCacheDType dt) {
    return dt == KVCacheDType::FP8_E4M3 || dt == KVCacheDType::Q8_0 ||
           dt == KVCacheDType::Q4_0 || is_kv_k8v4(dt);
}

struct alignas(8) Half4 {
    __half2 lo;
    __half2 hi;
};

__device__ __forceinline__ float warp_max_kv(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Kernel: append K and V `[n_tokens, n_kv_heads, head_dim]` into 4 KiB-aligned Paged KV Cache
// Supports F16, FP8_E4M3, Q8_0, Q4_0, and asymmetric K8V4 (INT8 K + Q4_0 V).
__global__ void kernel_append_kv_f16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int tok_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tok_idx >= n_tokens || h >= n_kv_heads) return;

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int logical_pos = (base_pos + tok_idx) % max_tokens;
    const int logical_page = logical_pos / page_tokens;
    const int slot_in_page = logical_pos % page_tokens;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    if (threadIdx.x == 0 && h == 0) {
        lru_stamps[phys_page] = atomicAdd(lru_clock, 1u) + 1u;
    }

    const size_t in_base = (static_cast<size_t>(tok_idx) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    __half* k_dst = reinterpret_cast<__half*>(k_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    __half* v_dst = reinterpret_cast<__half*>(v_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;

    if ((head_dim & 3) == 0) {
        const int n4 = head_dim >> 2;
        const float4* __restrict__ k4 = reinterpret_cast<const float4*>(k_in + in_base);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(v_in + in_base);
        Half4* __restrict__ kd4 = reinterpret_cast<Half4*>(k_dst);
        Half4* __restrict__ vd4 = reinterpret_cast<Half4*>(v_dst);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 kf = k4[i];
            const float4 vf = v4[i];
            kd4[i] = Half4{__floats2half2_rn(kf.x, kf.y), __floats2half2_rn(kf.z, kf.w)};
            vd4[i] = Half4{__floats2half2_rn(vf.x, vf.y), __floats2half2_rn(vf.z, vf.w)};
        }
    } else {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            k_dst[d] = __float2half(k_in[in_base + d]);
            v_dst[d] = __float2half(v_in[in_base + d]);
        }
    }
}

__global__ void kernel_append_kv_fp8(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int tok_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tok_idx >= n_tokens || h >= n_kv_heads) return;

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int logical_pos = (base_pos + tok_idx) % max_tokens;
    const int logical_page = logical_pos / page_tokens;
    const int slot_in_page = logical_pos % page_tokens;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    if (threadIdx.x == 0 && h == 0) {
        lru_stamps[phys_page] = atomicAdd(lru_clock, 1u) + 1u;
    }

    const size_t in_base = (static_cast<size_t>(tok_idx) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    __nv_fp8_e4m3* k_dst = reinterpret_cast<__nv_fp8_e4m3*>(k_pool + page_off) +
                           (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    __nv_fp8_e4m3* v_dst = reinterpret_cast<__nv_fp8_e4m3*>(v_pool + page_off) +
                           (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;

    const int n_blocks = head_dim / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x / 32;

    for (int b = warp_id; b < n_blocks; b += n_warps) {
        const int d = b * 32 + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk / 448.0f) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv / 448.0f) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + b;
        if (lane == 0) {
            k_scales[sc_idx] = k_sc;
            v_scales[sc_idx] = v_sc;
        }
        k_dst[d] = __nv_fp8_e4m3(kv / k_sc);
        v_dst[d] = __nv_fp8_e4m3(vv / v_sc);
    }
}

__global__ void kernel_append_kv_q8(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int tok_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tok_idx >= n_tokens || h >= n_kv_heads) return;

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int logical_pos = (base_pos + tok_idx) % max_tokens;
    const int logical_page = logical_pos / page_tokens;
    const int slot_in_page = logical_pos % page_tokens;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    if (threadIdx.x == 0 && h == 0) {
        lru_stamps[phys_page] = atomicAdd(lru_clock, 1u) + 1u;
    }

    const size_t in_base = (static_cast<size_t>(tok_idx) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    int8_t* k_dst = reinterpret_cast<int8_t*>(k_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    int8_t* v_dst = reinterpret_cast<int8_t*>(v_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;

    const int n_blocks = head_dim / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x / 32;

    for (int b = warp_id; b < n_blocks; b += n_warps) {
        const int d = b * 32 + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk / 127.0f) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv / 127.0f) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + b;
        if (lane == 0) {
            k_scales[sc_idx] = k_sc;
            v_scales[sc_idx] = v_sc;
        }
        k_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kv / k_sc, -127.0f), 127.0f)));
        v_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / v_sc, -127.0f), 127.0f)));
    }
}

__global__ void kernel_append_kv_q4(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int tok_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tok_idx >= n_tokens || h >= n_kv_heads) return;

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int logical_pos = (base_pos + tok_idx) % max_tokens;
    const int logical_page = logical_pos / page_tokens;
    const int slot_in_page = logical_pos % page_tokens;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    if (threadIdx.x == 0 && h == 0) {
        lru_stamps[phys_page] = atomicAdd(lru_clock, 1u) + 1u;
    }

    const size_t in_base = (static_cast<size_t>(tok_idx) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
    uint8_t* k_dst = (k_pool + page_off) + (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * row_bytes;
    uint8_t* v_dst = (v_pool + page_off) + (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * row_bytes;

    const int n_blocks = head_dim >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int b = warp_id; b < n_blocks; b += n_warps) {
        const int d = (b << 5) + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 7.0f)) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 7.0f)) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + b;
        if (lane == 0) {
            k_scales[sc_idx] = k_sc;
            v_scales[sc_idx] = v_sc;
        }
        const int qk = __float2int_rn(fminf(fmaxf(kv / k_sc, -7.0f), 7.0f)) + 8;
        const int qv = __float2int_rn(fminf(fmaxf(vv / v_sc, -7.0f), 7.0f)) + 8;
        const int qk_hi = __shfl_xor_sync(0xFFFFFFFFu, qk, 1);
        const int qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
        if ((lane & 1) == 0) {
            const int byte_idx = (b << 4) + (lane >> 1);
            k_dst[byte_idx] = static_cast<uint8_t>((qk & 0xFu) | ((qk_hi & 0xFu) << 4));
            v_dst[byte_idx] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
        }
    }
}

// Asymmetric K8V4 append: INT8 Keys (per-32 scale, razor-sharp 128K dot products!) + Q4_0 Values!
__global__ void kernel_append_kv_k8v4(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k,
    size_t page_bytes_v) {
    const int tok_idx = blockIdx.x;
    const int h = blockIdx.y;
    if (tok_idx >= n_tokens || h >= n_kv_heads) return;

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int logical_pos = (base_pos + tok_idx) % max_tokens;
    const int logical_page = logical_pos / page_tokens;
    const int slot_in_page = logical_pos % page_tokens;
    const int phys_page = page_table[logical_page];
    if (phys_page < 0) return;

    if (threadIdx.x == 0 && h == 0) {
        lru_stamps[phys_page] = atomicAdd(lru_clock, 1u) + 1u;
    }

    const size_t in_base = (static_cast<size_t>(tok_idx) * n_kv_heads + h) * head_dim;
    const size_t k_page_off = static_cast<size_t>(phys_page) * page_bytes_k;
    const size_t v_page_off = static_cast<size_t>(phys_page) * page_bytes_v;
    int8_t* k_dst = reinterpret_cast<int8_t*>(k_pool + k_page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    const size_t v_row_bytes = static_cast<size_t>(head_dim) >> 1;
    uint8_t* v_dst = (v_pool + v_page_off) +
                     (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * v_row_bytes;

    const int n_blocks = head_dim >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    for (int b = warp_id; b < n_blocks; b += n_warps) {
        const int d = (b << 5) + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 127.0f)) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 7.0f)) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + b;
        if (lane == 0) {
            k_scales[sc_idx] = k_sc;
            v_scales[sc_idx] = v_sc;
        }
        k_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kv / k_sc, -127.0f), 127.0f)));
        const int qv = __float2int_rn(fminf(fmaxf(vv / v_sc, -7.0f), 7.0f)) + 8;
        const int qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
        if ((lane & 1) == 0) {
            const int byte_idx = (b << 4) + (lane >> 1);
            v_dst[byte_idx] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
        }
    }
}

__global__ void kernel_append_kv_batched_k8v4(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_kv_slots,
    int batch_size,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k,
    size_t page_bytes_v) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch_size || h >= n_kv_heads) return;

    const int logical_pos = d_kv_slots[b] % max_tokens;
    const int phys_page = page_table[logical_pos / page_tokens];
    if (phys_page < 0) return;
    const int slot_in_page = logical_pos % page_tokens;

    const size_t in_base = (static_cast<size_t>(b) * n_kv_heads + h) * head_dim;
    int8_t* k_dst = reinterpret_cast<int8_t*>(k_pool + static_cast<size_t>(phys_page) * page_bytes_k) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    const size_t v_row_bytes = static_cast<size_t>(head_dim) >> 1;
    uint8_t* v_dst = (v_pool + static_cast<size_t>(phys_page) * page_bytes_v) +
                     (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * v_row_bytes;

    const int n_blocks = head_dim >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int d = (blk << 5) + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 127.0f)) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 7.0f)) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + blk;
        if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
        k_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kv / k_sc, -127.0f), 127.0f)));
        const int qv = __float2int_rn(fminf(fmaxf(vv / v_sc, -7.0f), 7.0f)) + 8;
        const int qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
        if ((lane & 1) == 0) {
            const int byte_idx = (blk << 4) + (lane >> 1);
            v_dst[byte_idx] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
        }
    }
}

__global__ void kernel_append_kv_batched_q8(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_kv_slots,
    int batch_size,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch_size || h >= n_kv_heads) return;

    const int logical_pos = d_kv_slots[b] % max_tokens;
    const int phys_page = page_table[logical_pos / page_tokens];
    if (phys_page < 0) return;
    const int slot_in_page = logical_pos % page_tokens;

    const size_t in_base = (static_cast<size_t>(b) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    int8_t* k_dst = reinterpret_cast<int8_t*>(k_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    int8_t* v_dst = reinterpret_cast<int8_t*>(v_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;

    const int n_blocks = head_dim >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int d = (blk << 5) + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 127.0f)) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 127.0f)) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + blk;
        if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
        k_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kv / k_sc, -127.0f), 127.0f)));
        v_dst[d] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / v_sc, -127.0f), 127.0f)));
    }
}

__global__ void kernel_append_kv_batched_q4(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_kv_slots,
    int batch_size,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch_size || h >= n_kv_heads) return;

    const int logical_pos = d_kv_slots[b] % max_tokens;
    const int phys_page = page_table[logical_pos / page_tokens];
    if (phys_page < 0) return;
    const int slot_in_page = logical_pos % page_tokens;

    const size_t in_base = (static_cast<size_t>(b) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
    uint8_t* k_dst = (k_pool + page_off) + (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * row_bytes;
    uint8_t* v_dst = (v_pool + page_off) + (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * row_bytes;

    const int n_blocks = head_dim >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int d = (blk << 5) + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk * (1.0f / 7.0f)) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv * (1.0f / 7.0f)) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + blk;
        if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
        const int qk = __float2int_rn(fminf(fmaxf(kv / k_sc, -7.0f), 7.0f)) + 8;
        const int qv = __float2int_rn(fminf(fmaxf(vv / v_sc, -7.0f), 7.0f)) + 8;
        const int qk_hi = __shfl_xor_sync(0xFFFFFFFFu, qk, 1);
        const int qv_hi = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
        if ((lane & 1) == 0) {
            const int byte_idx = (blk << 4) + (lane >> 1);
            k_dst[byte_idx] = static_cast<uint8_t>((qk & 0xFu) | ((qk_hi & 0xFu) << 4));
            v_dst[byte_idx] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
        }
    }
}

__global__ void kernel_append_kv_batched_f16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_kv_slots,
    int batch_size,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch_size || h >= n_kv_heads) return;

    const int logical_pos = d_kv_slots[b] % max_tokens;
    const int phys_page = page_table[logical_pos / page_tokens];
    if (phys_page < 0) return;
    const int slot_in_page = logical_pos % page_tokens;

    const size_t in_base = (static_cast<size_t>(b) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    __half* k_dst = reinterpret_cast<__half*>(k_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    __half* v_dst = reinterpret_cast<__half*>(v_pool + page_off) +
                    (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;

    if ((head_dim & 3) == 0) {
        const int n4 = head_dim >> 2;
        const float4* __restrict__ k4 = reinterpret_cast<const float4*>(k_in + in_base);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(v_in + in_base);
        Half4* __restrict__ kd4 = reinterpret_cast<Half4*>(k_dst);
        Half4* __restrict__ vd4 = reinterpret_cast<Half4*>(v_dst);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 kf = k4[i];
            const float4 vf = v4[i];
            kd4[i] = Half4{__floats2half2_rn(kf.x, kf.y), __floats2half2_rn(kf.z, kf.w)};
            vd4[i] = Half4{__floats2half2_rn(vf.x, vf.y), __floats2half2_rn(vf.z, vf.w)};
        }
    } else {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            k_dst[d] = __float2half(k_in[in_base + d]);
            v_dst[d] = __float2half(v_in[in_base + d]);
        }
    }
}

__global__ void kernel_append_kv_batched_fp8(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_kv_slots,
    int batch_size,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch_size || h >= n_kv_heads) return;

    const int logical_pos = d_kv_slots[b] % max_tokens;
    const int phys_page = page_table[logical_pos / page_tokens];
    if (phys_page < 0) return;
    const int slot_in_page = logical_pos % page_tokens;

    const size_t in_base = (static_cast<size_t>(b) * n_kv_heads + h) * head_dim;
    const size_t page_off = static_cast<size_t>(phys_page) * page_bytes;
    __nv_fp8_e4m3* k_dst = reinterpret_cast<__nv_fp8_e4m3*>(k_pool + page_off) +
                           (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;
    __nv_fp8_e4m3* v_dst = reinterpret_cast<__nv_fp8_e4m3*>(v_pool + page_off) +
                           (static_cast<size_t>(slot_in_page) * n_kv_heads + h) * head_dim;

    const int n_blocks = head_dim >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int d = (blk << 5) + lane;
        const float kv = k_in[in_base + d];
        const float vv = v_in[in_base + d];
        const float mk = warp_max_kv(fabsf(kv));
        const float mv = warp_max_kv(fabsf(vv));
        const float k_sc = (mk > 1e-8f) ? (mk / 448.0f) : 1.0f;
        const float v_sc = (mv > 1e-8f) ? (mv / 448.0f) : 1.0f;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot_in_page) * n_kv_heads + h) * n_blocks + blk;
        if (lane == 0) { k_scales[sc_idx] = k_sc; v_scales[sc_idx] = v_sc; }
        k_dst[d] = __nv_fp8_e4m3(kv / k_sc);
        v_dst[d] = __nv_fp8_e4m3(vv / v_sc);
    }
}

// ============================================================================
// Exact Per-Page INT8 Min/Max Key Bounding Box Builder (Zero Races, Sound Bounds!)
// Reads L2-hot K pool directly for all valid slots in each touched page, computing:
//   k_min[p, h, d] = floor(min_s K[s, h, d] / scale)  (int8_t in [-127, 127])
//   k_max[p, h, d] = ceil (max_s K[s, h, d] / scale)  (int8_t in [-127, 127])
//   k_scale[p, h, blk] = absmax(min, max) / 127.0f    (per-32-elem float)
// K_MODE: 0=F16, 1=FP8_E4M3, 2=Q8_0/K8V4, 3=Q4_0
// ============================================================================
template <int K_MODE>
__device__ __forceinline__ float load_k_for_bbox(
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ k_scales,
    int phys_page,
    int slot,
    int h,
    int blk,
    int d,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    size_t page_bytes_k) {
    const size_t base = static_cast<size_t>(phys_page) * page_bytes_k;
    if constexpr (K_MODE == 0) {
        const size_t elem = (static_cast<size_t>(slot) * n_kv_heads + h) * head_dim + d;
        return __half2float(__ldg(reinterpret_cast<const __half*>(k_pool + base) + elem));
    } else if constexpr (K_MODE == 1) {
        const size_t elem = (static_cast<size_t>(slot) * n_kv_heads + h) * head_dim + d;
        const int n_blk = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot) * n_kv_heads + h) * n_blk + blk;
        const uint8_t raw = __ldg(k_pool + base + elem);
        __nv_fp8_e4m3 fp8v;
        memcpy(&fp8v, &raw, 1);
        return static_cast<float>(fp8v) * __ldg(k_scales + sc_idx);
    } else if constexpr (K_MODE == 2) {
        const size_t elem = (static_cast<size_t>(slot) * n_kv_heads + h) * head_dim + d;
        const int n_blk = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot) * n_kv_heads + h) * n_blk + blk;
        const int8_t q = __ldg(reinterpret_cast<const int8_t*>(k_pool + base) + elem);
        return static_cast<float>(q) * __ldg(k_scales + sc_idx);
    } else {
        const size_t row_bytes = static_cast<size_t>(head_dim) >> 1;
        const size_t row_off = (static_cast<size_t>(slot) * n_kv_heads + h) * row_bytes;
        const uint8_t packed = __ldg(k_pool + base + row_off + (d >> 1));
        const int q = ((d & 1) == 0) ? (static_cast<int>(packed & 0xFu) - 8)
                                     : (static_cast<int>(packed >> 4) - 8);
        const int n_blk = head_dim >> 5;
        const size_t sc_idx = ((static_cast<size_t>(phys_page) * page_tokens + slot) * n_kv_heads + h) * n_blk + blk;
        return static_cast<float>(q) * __ldg(k_scales + sc_idx);
    }
}

template <int K_MODE>
__global__ void kernel_rebuild_page_bbox_range(
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ k_scales,
    const int32_t* __restrict__ page_table,
    int8_t* __restrict__ sparse_k_min,
    int8_t* __restrict__ sparse_k_max,
    float* __restrict__ sparse_k_scale,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k) {
    const int h = blockIdx.y;
    if (h >= n_kv_heads || n_tokens <= 0) return;

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int end_pos = min(max_tokens, base_pos + n_tokens);
    if (base_pos < 0 || base_pos >= end_pos) return;

    const int first_page = base_pos / page_tokens;
    const int last_page  = (end_pos - 1) / page_tokens;
    const int lpage = first_page + static_cast<int>(blockIdx.x);
    if (lpage > last_page) return;

    const int phys_page = __ldg(page_table + lpage);
    if (phys_page < 0) return;

    const int page_tok_start = lpage * page_tokens;
    const int valid_slots = min(page_tokens, end_pos - page_tok_start);
    if (valid_slots <= 0) return;

    const int n_blocks = head_dim >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    const size_t head_dim_base = (static_cast<size_t>(phys_page) * n_kv_heads + h) * head_dim;
    const size_t head_sc_base  = (static_cast<size_t>(phys_page) * n_kv_heads + h) * n_blocks;

    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int d = (blk << 5) + lane;
        float mn = 1e30f;
        float mx = -1e30f;
        for (int slot = 0; slot < valid_slots; ++slot) {
            const float v = load_k_for_bbox<K_MODE>(
                k_pool, k_scales, phys_page, slot, h, blk, d,
                n_kv_heads, head_dim, page_tokens, page_bytes_k);
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
        const float amax = warp_max_kv(fmaxf(fabsf(mn), fabsf(mx)));
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

        // Sound rounding: floor for min, ceil for max -> guaranteed k_min*sc <= K <= k_max*sc!
        const int qmin = max(-127, min(127, static_cast<int>(floorf(mn * inv_sc))));
        const int qmax = max(-127, min(127, static_cast<int>(ceilf(mx * inv_sc))));
        sparse_k_min[head_dim_base + d] = static_cast<int8_t>(qmin);
        sparse_k_max[head_dim_base + d] = static_cast<int8_t>(qmax);
        if (lane == 0) {
            sparse_k_scale[head_sc_base + blk] = sc;
        }
    }
}

template <int K_MODE>
__global__ void kernel_rebuild_page_bbox_batched(
    const uint8_t* __restrict__ k_pool,
    const float* __restrict__ k_scales,
    const int32_t* __restrict__ page_table,
    int8_t* __restrict__ sparse_k_min,
    int8_t* __restrict__ sparse_k_max,
    float* __restrict__ sparse_k_scale,
    const int32_t* __restrict__ d_kv_slots,
    int batch_size,
    int n_kv_heads,
    int head_dim,
    int page_tokens,
    int max_tokens,
    size_t page_bytes_k) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch_size || h >= n_kv_heads) return;

    const int logical_pos = d_kv_slots[b] % max_tokens;
    const int lpage = logical_pos / page_tokens;
    const int valid_slots = (logical_pos % page_tokens) + 1;
    const int phys_page = __ldg(page_table + lpage);
    if (phys_page < 0) return;

    const int n_blocks = head_dim >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;

    const size_t head_dim_base = (static_cast<size_t>(phys_page) * n_kv_heads + h) * head_dim;
    const size_t head_sc_base  = (static_cast<size_t>(phys_page) * n_kv_heads + h) * n_blocks;

    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int d = (blk << 5) + lane;
        float mn = 1e30f;
        float mx = -1e30f;
        for (int slot = 0; slot < valid_slots; ++slot) {
            const float v = load_k_for_bbox<K_MODE>(
                k_pool, k_scales, phys_page, slot, h, blk, d,
                n_kv_heads, head_dim, page_tokens, page_bytes_k);
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
        const float amax = warp_max_kv(fmaxf(fabsf(mn), fabsf(mx)));
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        const int qmin = max(-127, min(127, static_cast<int>(floorf(mn * inv_sc))));
        const int qmax = max(-127, min(127, static_cast<int>(ceilf(mx * inv_sc))));
        sparse_k_min[head_dim_base + d] = static_cast<int8_t>(qmin);
        sparse_k_max[head_dim_base + d] = static_cast<int8_t>(qmax);
        if (lane == 0) {
            sparse_k_scale[head_sc_base + blk] = sc;
        }
    }
}

// ============================================================================
// GPU-Resident Exact-LRU Directory (`SonicPureLRU`, inspired by MFlashKV lru.cu)
// O(1) doubly-linked-list MRU promotion + exact cold-tail victim selection on GPU!
// ============================================================================
__global__ void kernel_lru_init(
    int32_t* __restrict__ lru_prev,
    int32_t* __restrict__ lru_next,
    int32_t* __restrict__ lru_state,
    uint8_t* __restrict__ page_tier,
    int max_pages) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < max_pages) {
        lru_prev[i] = (i > 0) ? (i - 1) : -1;
        lru_next[i] = (i + 1 < max_pages) ? (i + 1) : -1;
        page_tier[i] = static_cast<uint8_t>(KVPageTier::VRAM);
    }
    if (i == 0) {
        lru_state[0] = (max_pages > 0) ? 0 : -1;             // head_mru
        lru_state[1] = (max_pages > 0) ? (max_pages - 1) : -1; // tail_lru
        lru_state[2] = max_pages;                             // resident_count
        lru_state[3] = 4;                                     // pinned_sink
    }
}

__global__ void kernel_lru_touch_pages(
    const int32_t* __restrict__ d_pages,
    const int32_t* __restrict__ d_count,
    int max_pages_hint,
    const int32_t* __restrict__ page_table,
    uint32_t* __restrict__ lru_stamps,
    uint32_t* __restrict__ lru_clock,
    int32_t* __restrict__ lru_prev,
    int32_t* __restrict__ lru_next,
    int32_t* __restrict__ lru_state,
    int max_pages) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int count = d_count ? *d_count : max_pages_hint;
    if (count <= 0) return;
    const int limit = min(count, max_pages_hint);

    int32_t head = lru_state[0];
    int32_t tail = lru_state[1];
    uint32_t clk = atomicAdd(lru_clock, static_cast<uint32_t>(limit));

    for (int i = 0; i < limit; ++i) {
        const int32_t lpage = d_pages[i];
        if (lpage < 0 || lpage >= max_pages) continue;
        const int32_t p = page_table[lpage];
        if (p < 0 || p >= max_pages) continue;

        lru_stamps[p] = ++clk;
        if (p == head) continue;

        // Unlink p from doubly-linked list
        const int32_t pr = lru_prev[p];
        const int32_t nx = lru_next[p];
        if (pr >= 0) lru_next[pr] = nx;
        if (nx >= 0) lru_prev[nx] = pr;
        if (p == tail) tail = pr;

        // Insert p at MRU head
        lru_prev[p] = -1;
        lru_next[p] = head;
        if (head >= 0) lru_prev[head] = p;
        head = p;
        if (tail < 0) tail = p;
    }

    lru_state[0] = head;
    lru_state[1] = tail;
}

__global__ void kernel_lru_select_victims(
    const int32_t* __restrict__ lru_prev,
    const int32_t* __restrict__ lru_state,
    const uint8_t* __restrict__ page_tier,
    const int32_t* __restrict__ d_seq_len,
    int page_tokens,
    int max_pages,
    int n_victims,
    int protect_sink_pages,
    int protect_tail_pages,
    int32_t* __restrict__ victims_out,
    int32_t* __restrict__ victim_count_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int active_tokens = *d_seq_len;
    const int active_pages = min(max_pages, (active_tokens + page_tokens - 1) / page_tokens);
    const int tail_protect_start = max(protect_sink_pages, active_pages - protect_tail_pages);

    int32_t cur = lru_state[1]; // Start from coldest LRU tail
    int found = 0;
    int steps = 0;
    while (cur >= 0 && found < n_victims && steps < max_pages) {
        if (cur < active_pages &&
            cur >= protect_sink_pages &&
            cur < tail_protect_start &&
            page_tier[cur] == static_cast<uint8_t>(KVPageTier::VRAM)) {
            victims_out[found++] = cur;
        }
        cur = lru_prev[cur];
        ++steps;
    }
    *victim_count_out = found;
}

uint64_t fnv1a_tokens(const std::vector<int32_t>& tokens) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t t : tokens) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

Status PagedKVCache::init(const KVCacheConfig& cfg) {
    free();
    cfg_ = cfg;
    if (cfg_.page_tokens <= 0) cfg_.page_tokens = 16;

    layer_meta_.resize(cfg_.n_layers);

    std::unordered_map<int, int> owner_to_phys;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const bool is_swa = (il < static_cast<int>(cfg_.is_swa.size())) ? cfg_.is_swa[il] : false;
        int src_layer = il;
        if (il < static_cast<int>(cfg_.kv_source.size()) && cfg_.kv_source[il] >= 0) {
            src_layer = cfg_.kv_source[il];
        }

        if (src_layer == il) {
            PhysicalLayerPool pool;
            pool.owner_layer = il;
            pool.is_swa = is_swa;
            pool.head_dim = is_swa ? cfg_.head_dim_swa : cfg_.head_dim_global;

            if (is_swa && cfg_.swa_window > 0 && cfg_.swa_window < cfg_.max_context) {
                const size_t swa_extra = (cfg_.max_context >= 32768) ? 1536u : 3584u;
                const int ring = static_cast<int>(align_up(static_cast<size_t>(cfg_.swa_window) + swa_extra,
                                                           static_cast<size_t>(cfg_.page_tokens)));
                pool.max_tokens = std::min(cfg_.max_context, ring);
            } else {
                pool.max_tokens = static_cast<int>(align_up(static_cast<size_t>(cfg_.max_context),
                                                            static_cast<size_t>(cfg_.page_tokens)));
            }
            pool.max_pages = (pool.max_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens;

            const size_t raw_page_k = static_cast<size_t>(cfg_.page_tokens) * cfg_.n_kv_heads *
                                      kv_k_row_bytes(cfg_.dtype, pool.head_dim);
            const size_t raw_page_v = static_cast<size_t>(cfg_.page_tokens) * cfg_.n_kv_heads *
                                      kv_v_row_bytes(cfg_.dtype, pool.head_dim);
            pool.page_bytes_k = align_up(raw_page_k, PAGE_ALIGN);
            pool.page_bytes_v = align_up(raw_page_v, PAGE_ALIGN);

            const size_t pool_bytes_k = static_cast<size_t>(pool.max_pages) * pool.page_bytes_k;
            const size_t pool_bytes_v = static_cast<size_t>(pool.max_pages) * pool.page_bytes_v;
            pool.k_pool.allocate(pool_bytes_k);
            pool.v_pool.allocate(pool_bytes_v);
            pool.k_pool.zero();
            pool.v_pool.zero();
            total_vram_bytes_ += pool_bytes_k + pool_bytes_v;

            if (kv_uses_scales(cfg_.dtype)) {
                pool.scale_elems_per_page = static_cast<size_t>(cfg_.page_tokens) * cfg_.n_kv_heads * (pool.head_dim / 32);
            }
            if (pool.scale_elems_per_page > 0) {
                const size_t sc_bytes = static_cast<size_t>(pool.max_pages) * pool.scale_elems_per_page * sizeof(float);
                pool.k_scales.allocate(sc_bytes);
                pool.v_scales.allocate(sc_bytes);
                pool.k_scales.zero();
                pool.v_scales.zero();
                total_vram_bytes_ += sc_bytes * 2;
            }

            // Initialize GPU-side SonicPureLRU page table & exact doubly-linked-list directory
            pool.h_page_table.resize(pool.max_pages);
            for (int p = 0; p < pool.max_pages; ++p) pool.h_page_table[p] = p;
            pool.d_page_table.allocate(static_cast<size_t>(pool.max_pages) * sizeof(int32_t));
            SONIC_CUDA_CHECK(cudaMemcpy(pool.d_page_table.data(), pool.h_page_table.data(),
                                        static_cast<size_t>(pool.max_pages) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice));
            pool.d_lru_stamps.allocate(static_cast<size_t>(pool.max_pages) * sizeof(uint32_t));
            pool.d_lru_stamps.zero();
            pool.d_lru_prev.allocate(static_cast<size_t>(pool.max_pages) * sizeof(int32_t));
            pool.d_lru_next.allocate(static_cast<size_t>(pool.max_pages) * sizeof(int32_t));
            pool.d_lru_state.allocate(4 * sizeof(int32_t));
            pool.d_page_tier.allocate(static_cast<size_t>(pool.max_pages) * sizeof(uint8_t));
            {
                const int blk = 256;
                const int grd = (pool.max_pages + blk - 1) / blk;
                kernel_lru_init<<<grd, blk>>>(
                    pool.d_lru_prev.as<int32_t>(), pool.d_lru_next.as<int32_t>(),
                    pool.d_lru_state.as<int32_t>(), pool.d_page_tier.as<uint8_t>(),
                    pool.max_pages);
            }

            // Allocate per-page INT8 Min/Max Key Bounding Boxes for MFlashKV + Strata-QSA on Global layers!
            // 4 global layers x 8,192 pages x 2 heads x 512 dims x 2 (min+max) = 64 MiB + 4 MiB scales!
            if (!is_swa && (pool.head_dim % 32) == 0) {
                const size_t bbox_bytes = static_cast<size_t>(pool.max_pages) * cfg_.n_kv_heads * pool.head_dim;
                const size_t bbox_sc_bytes = static_cast<size_t>(pool.max_pages) * cfg_.n_kv_heads *
                                             (pool.head_dim / 32) * sizeof(float);
                pool.sparse_k_min.allocate(bbox_bytes);
                pool.sparse_k_max.allocate(bbox_bytes);
                pool.sparse_k_scale.allocate(bbox_sc_bytes);
                pool.sparse_k_min.zero();
                pool.sparse_k_max.zero();
                pool.sparse_k_scale.zero();
                sparse_vram_bytes_ += bbox_bytes * 2 + bbox_sc_bytes;
                total_vram_bytes_ += bbox_bytes * 2 + bbox_sc_bytes;
            }

            total_pages_vram_ += static_cast<uint32_t>(pool.max_pages);

            int pidx = static_cast<int>(phys_layers_.size());
            owner_to_phys[il] = pidx;
            phys_layers_.push_back(std::move(pool));
        }
    }

    // Bind logical layers (including shared KV layers 24..41!) to physical pools
    for (int il = 0; il < cfg_.n_layers; ++il) {
        int src_layer = il;
        if (il < static_cast<int>(cfg_.kv_source.size()) && cfg_.kv_source[il] >= 0) {
            src_layer = cfg_.kv_source[il];
        }
        auto it = owner_to_phys.find(src_layer);
        if (it == owner_to_phys.end()) {
            return Status::Error(1, "Invalid kv_source mapping for layer " + std::to_string(il));
        }
        const auto& pool = phys_layers_[it->second];
        layer_meta_[il].physical_layer = it->second;
        layer_meta_[il].is_swa = pool.is_swa;
        layer_meta_[il].head_dim = pool.head_dim;
        layer_meta_[il].max_tokens = pool.max_tokens;
        layer_meta_[il].max_pages = pool.max_pages;
        layer_meta_[il].page_bytes_k = pool.page_bytes_k;
        layer_meta_[il].page_bytes_v = pool.page_bytes_v;
    }

    d_seq_len_.allocate(sizeof(int));
    d_seq_len_.zero();
    d_lru_clock_.allocate(sizeof(uint32_t));
    d_lru_clock_.zero();
    seq_len_ = 0;
    // Ensure default-stream page-table & zero uploads complete before any cudaStreamNonBlocking compute stream reads them
    SONIC_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return Status::Ok();
}

void PagedKVCache::free() {
    phys_layers_.clear();
    layer_meta_.clear();
    d_seq_len_.free();
    d_lru_clock_.free();
    cached_tokens_.clear();
    seq_len_ = 0;
    prefix_hash_ = 0;
    total_vram_bytes_ = 0;
    sparse_vram_bytes_ = 0;
    total_pages_vram_ = 0;
    total_pages_ram_ = 0;
    total_pages_nvme_ = 0;
}

void PagedKVCache::clear() {
    seq_len_ = 0;
    cached_tokens_.clear();
    prefix_hash_ = 0;
    if (d_seq_len_) {
        d_seq_len_.zero();
        // d_seq_len_.zero() queues on legacy stream 0; sync so cudaStreamNonBlocking compute streams never race with it
        SONIC_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
}

void PagedKVCache::truncate(int new_seq_len, cudaStream_t stream) {
    new_seq_len = std::max(0, std::min(new_seq_len, seq_len_));
    set_seq_len(new_seq_len, stream);
    if (static_cast<int>(cached_tokens_.size()) > new_seq_len) {
        cached_tokens_.resize(static_cast<size_t>(new_seq_len));
        prefix_hash_ = fnv1a_tokens(cached_tokens_);
    }
    // Keep partial tail page bounding box accurate on truncation
    if (new_seq_len > 0 && (new_seq_len % cfg_.page_tokens) != 0) {
        const int tail_page_start = (new_seq_len / cfg_.page_tokens) * cfg_.page_tokens;
        const int tail_n = new_seq_len - tail_page_start;
        for (const auto& pool : phys_layers_) {
            if (!pool.is_swa && pool.sparse_k_min) {
                update_sparse_bboxes(pool.owner_layer, tail_page_start, tail_n, stream);
            }
        }
    }
}

void PagedKVCache::copy_kv_slot(int dst_pos, int src_pos, cudaStream_t stream) {
    if (dst_pos == src_pos) return;
    for (auto& pool : phys_layers_) {
        const int d_ring = dst_pos % pool.max_tokens;
        const int s_ring = src_pos % pool.max_tokens;
        const int d_pp = pool.h_page_table[d_ring / cfg_.page_tokens];
        const int s_pp = pool.h_page_table[s_ring / cfg_.page_tokens];
        const int d_sl = d_ring % cfg_.page_tokens;
        const int s_sl = s_ring % cfg_.page_tokens;
        const size_t k_slot_bytes = static_cast<size_t>(cfg_.n_kv_heads) * kv_k_row_bytes(cfg_.dtype, pool.head_dim);
        const size_t v_slot_bytes = static_cast<size_t>(cfg_.n_kv_heads) * kv_v_row_bytes(cfg_.dtype, pool.head_dim);
        const size_t d_k_off = static_cast<size_t>(d_pp) * pool.page_bytes_k + static_cast<size_t>(d_sl) * k_slot_bytes;
        const size_t s_k_off = static_cast<size_t>(s_pp) * pool.page_bytes_k + static_cast<size_t>(s_sl) * k_slot_bytes;
        const size_t d_v_off = static_cast<size_t>(d_pp) * pool.page_bytes_v + static_cast<size_t>(d_sl) * v_slot_bytes;
        const size_t s_v_off = static_cast<size_t>(s_pp) * pool.page_bytes_v + static_cast<size_t>(s_sl) * v_slot_bytes;
        SONIC_CUDA_CHECK(cudaMemcpyAsync(pool.k_pool.as<uint8_t>() + d_k_off,
                                         pool.k_pool.as<uint8_t>() + s_k_off,
                                         k_slot_bytes, cudaMemcpyDeviceToDevice, stream));
        SONIC_CUDA_CHECK(cudaMemcpyAsync(pool.v_pool.as<uint8_t>() + d_v_off,
                                         pool.v_pool.as<uint8_t>() + s_v_off,
                                         v_slot_bytes, cudaMemcpyDeviceToDevice, stream));
        if (pool.scale_elems_per_page > 0) {
            const size_t sc_per_slot = static_cast<size_t>(cfg_.n_kv_heads) * (pool.head_dim / 32);
            const size_t d_sc = (static_cast<size_t>(d_pp) * cfg_.page_tokens + d_sl) * sc_per_slot;
            const size_t s_sc = (static_cast<size_t>(s_pp) * cfg_.page_tokens + s_sl) * sc_per_slot;
            SONIC_CUDA_CHECK(cudaMemcpyAsync(pool.k_scales.as<float>() + d_sc,
                                             pool.k_scales.as<float>() + s_sc,
                                             sc_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            SONIC_CUDA_CHECK(cudaMemcpyAsync(pool.v_scales.as<float>() + d_sc,
                                             pool.v_scales.as<float>() + s_sc,
                                             sc_per_slot * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        if (!pool.is_swa && pool.sparse_k_min) {
            update_sparse_bboxes(pool.owner_layer, dst_pos, 1, stream);
        }
    }
}

void PagedKVCache::set_seq_len(int seq_len, cudaStream_t stream) {
    seq_len_ = seq_len;
    if (d_seq_len_) {
        SONIC_CUDA_CHECK(cudaMemcpyAsync(d_seq_len_.data(), &seq_len_, sizeof(int),
                                         cudaMemcpyHostToDevice, stream));
    }
}

bool PagedKVCache::layer_owns_kv(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layer_meta_.size())) return false;
    return phys_layers_[layer_meta_[layer].physical_layer].owner_layer == layer;
}

Status PagedKVCache::ensure_positions(int start_pos, int n_tokens, cudaStream_t /*stream*/) {
    if (start_pos + n_tokens > cfg_.max_context) {
        return Status::Error(2, "KV cache max_context exceeded");
    }
    return Status::Ok();
}

void PagedKVCache::update_sparse_bboxes(int layer, int start_pos, int n_tokens, cudaStream_t stream) {
    if (!layer_owns_kv(layer) || n_tokens <= 0) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    if (pool.is_swa || !pool.sparse_k_min) return;

    const int end_pos = std::min(pool.max_tokens, start_pos + n_tokens);
    if (start_pos < 0 || start_pos >= end_pos) return;
    const int first_page = start_pos / cfg_.page_tokens;
    const int last_page  = (end_pos - 1) / cfg_.page_tokens;
    const int n_pages = last_page - first_page + 1;
    if (n_pages <= 0) return;

    dim3 grid(static_cast<unsigned>(n_pages), static_cast<unsigned>(cfg_.n_kv_heads));
    auto launch = [&](auto kmode_tag) {
        constexpr int KM = decltype(kmode_tag)::value;
        kernel_rebuild_page_bbox_range<KM><<<grid, 256, 0, stream>>>(
            pool.k_pool.as<uint8_t>(), pool.k_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.sparse_k_min.as<int8_t>(), pool.sparse_k_max.as<int8_t>(),
            pool.sparse_k_scale.as<float>(),
            start_pos, nullptr, end_pos - start_pos,
            cfg_.n_kv_heads, pool.head_dim, cfg_.page_tokens,
            pool.max_tokens, pool.page_bytes_k);
    };
    if (cfg_.dtype == KVCacheDType::FP8_E4M3) {
        launch(std::integral_constant<int, 1>{});
    } else if (cfg_.dtype == KVCacheDType::Q8_0 || is_kv_k8v4(cfg_.dtype)) {
        launch(std::integral_constant<int, 2>{});
    } else if (cfg_.dtype == KVCacheDType::Q4_0) {
        launch(std::integral_constant<int, 3>{});
    } else {
        launch(std::integral_constant<int, 0>{});
    }
}

void PagedKVCache::update_sparse_bboxes_gpu(int layer, const int32_t* d_pos, int n_tokens, cudaStream_t stream) {
    if (!layer_owns_kv(layer) || n_tokens <= 0 || !d_pos) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    if (pool.is_swa || !pool.sparse_k_min) return;

    // Worst-case pages touched by `n_tokens` contiguous tokens starting at arbitrary alignment
    const int max_touched = (n_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens + 1;
    dim3 grid(static_cast<unsigned>(max_touched), static_cast<unsigned>(cfg_.n_kv_heads));
    auto launch = [&](auto kmode_tag) {
        constexpr int KM = decltype(kmode_tag)::value;
        kernel_rebuild_page_bbox_range<KM><<<grid, 256, 0, stream>>>(
            pool.k_pool.as<uint8_t>(), pool.k_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.sparse_k_min.as<int8_t>(), pool.sparse_k_max.as<int8_t>(),
            pool.sparse_k_scale.as<float>(),
            0, d_pos, n_tokens,
            cfg_.n_kv_heads, pool.head_dim, cfg_.page_tokens,
            pool.max_tokens, pool.page_bytes_k);
    };
    if (cfg_.dtype == KVCacheDType::FP8_E4M3) {
        launch(std::integral_constant<int, 1>{});
    } else if (cfg_.dtype == KVCacheDType::Q8_0 || is_kv_k8v4(cfg_.dtype)) {
        launch(std::integral_constant<int, 2>{});
    } else if (cfg_.dtype == KVCacheDType::Q4_0) {
        launch(std::integral_constant<int, 3>{});
    } else {
        launch(std::integral_constant<int, 0>{});
    }
}

void PagedKVCache::update_sparse_bboxes_batched_gpu(int layer, const int32_t* d_kv_slots, int batch_size, cudaStream_t stream) {
    if (!layer_owns_kv(layer) || batch_size <= 0 || !d_kv_slots) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    if (pool.is_swa || !pool.sparse_k_min) return;

    dim3 grid(static_cast<unsigned>(batch_size), static_cast<unsigned>(cfg_.n_kv_heads));
    auto launch = [&](auto kmode_tag) {
        constexpr int KM = decltype(kmode_tag)::value;
        kernel_rebuild_page_bbox_batched<KM><<<grid, 256, 0, stream>>>(
            pool.k_pool.as<uint8_t>(), pool.k_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.sparse_k_min.as<int8_t>(), pool.sparse_k_max.as<int8_t>(),
            pool.sparse_k_scale.as<float>(),
            d_kv_slots, batch_size,
            cfg_.n_kv_heads, pool.head_dim, cfg_.page_tokens,
            pool.max_tokens, pool.page_bytes_k);
    };
    if (cfg_.dtype == KVCacheDType::FP8_E4M3) {
        launch(std::integral_constant<int, 1>{});
    } else if (cfg_.dtype == KVCacheDType::Q8_0 || is_kv_k8v4(cfg_.dtype)) {
        launch(std::integral_constant<int, 2>{});
    } else if (cfg_.dtype == KVCacheDType::Q4_0) {
        launch(std::integral_constant<int, 3>{});
    } else {
        launch(std::integral_constant<int, 0>{});
    }
}

void PagedKVCache::rebuild_all_sparse_bboxes(cudaStream_t stream) {
    if (seq_len_ <= 0) return;
    for (const auto& pool : phys_layers_) {
        if (!pool.is_swa && pool.sparse_k_min) {
            update_sparse_bboxes(pool.owner_layer, 0, std::min(seq_len_, pool.max_tokens), stream);
        }
    }
}

void PagedKVCache::lru_touch_pages(int layer,
                                   const int32_t* d_pages,
                                   const int32_t* d_count,
                                   int max_pages_hint,
                                   cudaStream_t stream) {
    if (!d_pages || max_pages_hint <= 0) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    kernel_lru_touch_pages<<<1, 1, 0, stream>>>(
        d_pages, d_count, max_pages_hint,
        pool.d_page_table.as<int32_t>(),
        pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
        pool.d_lru_prev.as<int32_t>(), pool.d_lru_next.as<int32_t>(),
        pool.d_lru_state.as<int32_t>(), pool.max_pages);
}

void PagedKVCache::lru_select_eviction_victims(int layer,
                                               int n_victims,
                                               int protect_sink_pages,
                                               int protect_tail_pages,
                                               int32_t* d_victims_out,
                                               int32_t* d_victim_count_out,
                                               cudaStream_t stream) const {
    if (!d_victims_out || !d_victim_count_out || n_victims <= 0) return;
    const auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    kernel_lru_select_victims<<<1, 1, 0, stream>>>(
        pool.d_lru_prev.as<int32_t>(), pool.d_lru_state.as<int32_t>(),
        pool.d_page_tier.as<uint8_t>(), d_seq_len_.as<int32_t>(),
        cfg_.page_tokens, pool.max_pages, n_victims,
        protect_sink_pages, protect_tail_pages,
        d_victims_out, d_victim_count_out);
}

void PagedKVCache::append_kv(int layer,
                             const float* d_k,
                             const float* d_v,
                             int start_pos,
                             int n_tokens,
                             cudaStream_t stream) {
    if (!layer_owns_kv(layer) || n_tokens <= 0) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];

    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(cfg_.n_kv_heads));
    if (cfg_.dtype == KVCacheDType::F16 || cfg_.dtype == KVCacheDType::BF16) {
        const int threads = ((pool.head_dim & 3) == 0)
                                ? std::min(256, std::max(32, pool.head_dim >> 2))
                                : std::min(256, pool.head_dim);
        kernel_append_kv_f16<<<grid, threads, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            start_pos, nullptr, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::FP8_E4M3) {
        kernel_append_kv_fp8<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            start_pos, nullptr, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::Q8_0) {
        kernel_append_kv_q8<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            start_pos, nullptr, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::Q4_0) {
        kernel_append_kv_q4<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            start_pos, nullptr, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (is_kv_k8v4(cfg_.dtype)) {
        kernel_append_kv_k8v4<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            start_pos, nullptr, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k, pool.page_bytes_v);
    }

    // Automatically maintain per-page INT8 min/max key bounding boxes on Global layers!
    if (!pool.is_swa && pool.sparse_k_min) {
        update_sparse_bboxes(layer, start_pos, n_tokens, stream);
    }
}

void PagedKVCache::append_kv_single_gpu(int layer,
                                        const float* d_k,
                                        const float* d_v,
                                        const int32_t* d_pos,
                                        cudaStream_t stream) {
    append_kv_gpu_pos(layer, d_k, d_v, d_pos, 1, stream);
}

void PagedKVCache::append_kv_batched_gpu(int layer,
                                         const float* d_k,
                                         const float* d_v,
                                         const int32_t* d_kv_slots,
                                         int batch_size,
                                         cudaStream_t stream) {
    if (!layer_owns_kv(layer) || batch_size <= 0) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    dim3 grid(static_cast<unsigned>(batch_size), static_cast<unsigned>(cfg_.n_kv_heads));
    if (cfg_.dtype == KVCacheDType::FP8_E4M3) {
        kernel_append_kv_batched_fp8<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(), d_kv_slots,
            batch_size, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::Q8_0) {
        kernel_append_kv_batched_q8<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(), d_kv_slots,
            batch_size, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::Q4_0) {
        kernel_append_kv_batched_q4<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(), d_kv_slots,
            batch_size, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (is_kv_k8v4(cfg_.dtype)) {
        kernel_append_kv_batched_k8v4<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(), d_kv_slots,
            batch_size, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k, pool.page_bytes_v);
    } else {
        const int threads = ((pool.head_dim & 3) == 0)
                                ? std::min(256, std::max(32, pool.head_dim >> 2))
                                : std::min(256, pool.head_dim);
        kernel_append_kv_batched_f16<<<grid, threads, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.d_page_table.as<int32_t>(), d_kv_slots,
            batch_size, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    }

    if (!pool.is_swa && pool.sparse_k_min) {
        update_sparse_bboxes_batched_gpu(layer, d_kv_slots, batch_size, stream);
    }
}

void PagedKVCache::append_kv_gpu_pos(int layer,
                                     const float* d_k,
                                     const float* d_v,
                                     const int32_t* d_pos,
                                     int n_tokens,
                                     cudaStream_t stream) {
    if (!layer_owns_kv(layer) || n_tokens <= 0) return;
    auto& pool = phys_layers_[layer_meta_[layer].physical_layer];

    dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(cfg_.n_kv_heads));
    if (cfg_.dtype == KVCacheDType::F16 || cfg_.dtype == KVCacheDType::BF16) {
        const int threads = ((pool.head_dim & 3) == 0)
                                ? std::min(256, std::max(32, pool.head_dim >> 2))
                                : std::min(256, pool.head_dim);
        kernel_append_kv_f16<<<grid, threads, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            0, d_pos, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::FP8_E4M3) {
        kernel_append_kv_fp8<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            0, d_pos, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::Q8_0) {
        kernel_append_kv_q8<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            0, d_pos, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (cfg_.dtype == KVCacheDType::Q4_0) {
        kernel_append_kv_q4<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            0, d_pos, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k);
    } else if (is_kv_k8v4(cfg_.dtype)) {
        kernel_append_kv_k8v4<<<grid, 256, 0, stream>>>(
            d_k, d_v,
            pool.k_pool.as<uint8_t>(), pool.v_pool.as<uint8_t>(),
            pool.k_scales.as<float>(), pool.v_scales.as<float>(),
            pool.d_page_table.as<int32_t>(),
            pool.d_lru_stamps.as<uint32_t>(), d_lru_clock_.as<uint32_t>(),
            0, d_pos, n_tokens, cfg_.n_kv_heads, pool.head_dim,
            cfg_.page_tokens, pool.max_tokens, pool.page_bytes_k, pool.page_bytes_v);
    }

    if (!pool.is_swa && pool.sparse_k_min) {
        update_sparse_bboxes_gpu(layer, d_pos, n_tokens, stream);
    }
}

void* PagedKVCache::k_pool_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].k_pool.data();
}

void* PagedKVCache::v_pool_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].v_pool.data();
}

float* PagedKVCache::k_scale_pool_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].k_scales.as<float>();
}

float* PagedKVCache::v_scale_pool_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].v_scales.as<float>();
}

int32_t* PagedKVCache::d_page_table(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].d_page_table.as<int32_t>();
}

uint32_t* PagedKVCache::d_lru_stamps(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].d_lru_stamps.as<uint32_t>();
}

int32_t* PagedKVCache::d_lru_prev(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].d_lru_prev.as<int32_t>();
}

int32_t* PagedKVCache::d_lru_next(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].d_lru_next.as<int32_t>();
}

int32_t* PagedKVCache::d_lru_state(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].d_lru_state.as<int32_t>();
}

uint8_t* PagedKVCache::d_page_tier(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].d_page_tier.as<uint8_t>();
}

bool PagedKVCache::layer_has_sparse_index(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layer_meta_.size())) return false;
    const auto& pool = phys_layers_[layer_meta_[layer].physical_layer];
    return !pool.is_swa && static_cast<bool>(pool.sparse_k_min);
}

int8_t* PagedKVCache::sparse_k_min_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].sparse_k_min.as<int8_t>();
}

int8_t* PagedKVCache::sparse_k_max_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].sparse_k_max.as<int8_t>();
}

float* PagedKVCache::sparse_k_scale_ptr(int layer) const {
    return phys_layers_[layer_meta_[layer].physical_layer].sparse_k_scale.as<float>();
}

int PagedKVCache::match_prefix(const std::vector<int32_t>& tokens) const {
    if (seq_len_ <= 0 || cached_tokens_.empty()) return 0;
    const int limit = std::min<int>({seq_len_,
                                     static_cast<int>(cached_tokens_.size()),
                                     static_cast<int>(tokens.size())});
    int matched = 0;
    while (matched < limit && cached_tokens_[matched] == tokens[matched]) {
        ++matched;
    }
    if (matched == static_cast<int>(tokens.size()) && matched > 0) {
        --matched;
    }
    if (matched <= 0) return 0;

    for (const auto& pool : phys_layers_) {
        if (pool.is_swa && pool.max_tokens < cfg_.max_context) {
            const int safe_lag = std::max(0, pool.max_tokens - cfg_.swa_window - 1);
            if (seq_len_ - matched > safe_lag) {
                return 0;
            }
        }
    }
    return matched;
}

void PagedKVCache::record_prefix_tokens(const std::vector<int32_t>& tokens) {
    cached_tokens_ = tokens;
    prefix_hash_ = fnv1a_tokens(cached_tokens_);
}

namespace {
struct KVFileHeader {
    uint32_t magic = 0x564B4E53u; // "SNKV"
    uint32_t version = 1;         // 1: symmetric K/V page_bytes; 2: asymmetric K/V (K8V4)
    uint32_t n_phys_layers = 0;
    uint32_t dtype = 0;
    int32_t  seq_len = 0;
    uint32_t n_tokens = 0;
    uint64_t prefix_hash = 0;
};

constexpr size_t KV_IO_STAGE_BYTES = 8ULL * 1024 * 1024;

struct KvIoPool {
    std::mutex mu;
    bool initialized = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    uint8_t* stage[2] = {nullptr, nullptr};

    void ensure_init() {
        if (initialized) return;
        SONIC_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            SONIC_CUDA_CHECK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
            SONIC_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&stage[i]),
                                           KV_IO_STAGE_BYTES, cudaHostAllocDefault));
        }
        initialized = true;
    }
};

KvIoPool& kv_io_pool() {
    static KvIoPool* pool = new KvIoPool();
    return *pool;
}

#ifdef _WIN32
bool write_all_file(HANDLE h, const uint8_t* ptr, size_t nbytes) {
    size_t done = 0;
    while (done < nbytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 0x40000000ULL));
        DWORD w = 0;
        if (!WriteFile(h, ptr + done, chunk, &w, nullptr) || w == 0) return false;
        done += w;
    }
    return true;
}

size_t read_chunk_file(HANDLE h, uint8_t* ptr, size_t cap) {
    size_t total = 0;
    while (total < cap) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(cap - total, 0x40000000ULL));
        DWORD r = 0;
        if (!ReadFile(h, ptr + total, chunk, &r, nullptr)) return 0;
        if (r == 0) break;
        total += r;
    }
    return total;
}
#else
bool write_all_file(int fd, const uint8_t* ptr, size_t nbytes) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::write(fd, ptr + done, nbytes - done);
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

size_t read_chunk_file(int fd, uint8_t* ptr, size_t cap) {
    size_t total = 0;
    while (total < cap) {
        ssize_t r = ::read(fd, ptr + total, cap - total);
        if (r < 0) return 0;
        if (r == 0) break;
        total += static_cast<size_t>(r);
    }
    return total;
}
#endif

} // namespace

Status PagedKVCache::save_to_nvme(const std::string& path, const std::vector<int32_t>& tokens) const {
    auto& pool_io = kv_io_pool();
    std::lock_guard<std::mutex> lk(pool_io.mu);
    pool_io.ensure_init();

#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        return Status::Error(1, "Failed to open KV save file: " + path);
    }
    auto close_fh = [&]() { CloseHandle(fh); };
#else
    int fh = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fh < 0) return Status::Error(1, "Failed to open KV save file: " + path);
    auto close_fh = [&]() { ::close(fh); };
#endif

    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

    int cur = 0;
    size_t pos = 0;
    int pending_slot = -1;
    size_t pending_len = 0;
    bool io_ok = true;

    auto flush_slot = [&]() -> bool {
        if (pos == 0) return true;
        SONIC_CUDA_CHECK(cudaEventRecord(pool_io.ev[cur], pool_io.stream));
        if (pending_slot >= 0) {
            SONIC_CUDA_CHECK(cudaEventSynchronize(pool_io.ev[pending_slot]));
            if (!write_all_file(fh, pool_io.stage[pending_slot], pending_len)) {
                io_ok = false;
                return false;
            }
        }
        pending_slot = cur;
        pending_len = pos;
        cur = 1 - cur;
        pos = 0;
        return true;
    };

    auto emit_host = [&](const void* src, size_t nbytes) -> bool {
        const auto* p = static_cast<const uint8_t*>(src);
        size_t off = 0;
        while (off < nbytes) {
            const size_t space = KV_IO_STAGE_BYTES - pos;
            const size_t take = std::min(space, nbytes - off);
            std::memcpy(pool_io.stage[cur] + pos, p + off, take);
            pos += take;
            off += take;
            if (pos == KV_IO_STAGE_BYTES && !flush_slot()) return false;
        }
        return true;
    };

    auto emit_device = [&](const void* d_src, size_t nbytes) -> bool {
        const auto* p = static_cast<const uint8_t*>(d_src);
        size_t off = 0;
        while (off < nbytes) {
            const size_t space = KV_IO_STAGE_BYTES - pos;
            const size_t take = std::min(space, nbytes - off);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                pool_io.stage[cur] + pos, p + off, take,
                cudaMemcpyDeviceToHost, pool_io.stream));
            pos += take;
            off += take;
            if (pos == KV_IO_STAGE_BYTES && !flush_slot()) return false;
        }
        return true;
    };

    const bool asym = is_kv_k8v4(cfg_.dtype);
    KVFileHeader hdr;
    hdr.version = asym ? 2u : 1u;
    hdr.n_phys_layers = static_cast<uint32_t>(phys_layers_.size());
    hdr.dtype = static_cast<uint32_t>(cfg_.dtype);
    hdr.seq_len = seq_len_;
    hdr.n_tokens = static_cast<uint32_t>(tokens.size());
    hdr.prefix_hash = fnv1a_tokens(tokens);

    if (!emit_host(&hdr, sizeof(hdr))) { close_fh(); return Status::Error(2, "Failed writing KV header: " + path); }
    if (!tokens.empty() && !emit_host(tokens.data(), tokens.size() * sizeof(int32_t))) {
        close_fh();
        return Status::Error(2, "Failed writing KV tokens: " + path);
    }

    for (const auto& pool : phys_layers_) {
        const int active_tokens = std::min(seq_len_, pool.max_tokens);
        const int active_pages = (active_tokens + cfg_.page_tokens - 1) / cfg_.page_tokens;
        const size_t k_bytes = static_cast<size_t>(active_pages) * pool.page_bytes_k;
        const size_t v_bytes = static_cast<size_t>(active_pages) * pool.page_bytes_v;
        uint64_t kb64 = k_bytes;
        if (!emit_host(&kb64, sizeof(kb64))) break;
        if (asym) {
            uint64_t vb64 = v_bytes;
            if (!emit_host(&vb64, sizeof(vb64))) break;
        }
        if (k_bytes > 0 && !emit_device(pool.k_pool.data(), k_bytes)) break;
        if (v_bytes > 0 && !emit_device(pool.v_pool.data(), v_bytes)) break;
        uint64_t sc_bytes = static_cast<size_t>(active_pages) * pool.scale_elems_per_page * sizeof(float);
        if (!emit_host(&sc_bytes, sizeof(sc_bytes))) break;
        if (sc_bytes > 0) {
            if (!emit_device(pool.k_scales.data(), static_cast<size_t>(sc_bytes))) break;
            if (!emit_device(pool.v_scales.data(), static_cast<size_t>(sc_bytes))) break;
        }
    }

    if (io_ok) {
        if (pos > 0) {
            SONIC_CUDA_CHECK(cudaEventRecord(pool_io.ev[cur], pool_io.stream));
        }
        if (pending_slot >= 0) {
            SONIC_CUDA_CHECK(cudaEventSynchronize(pool_io.ev[pending_slot]));
            if (!write_all_file(fh, pool_io.stage[pending_slot], pending_len)) io_ok = false;
        }
        if (io_ok && pos > 0) {
            SONIC_CUDA_CHECK(cudaEventSynchronize(pool_io.ev[cur]));
            if (!write_all_file(fh, pool_io.stage[cur], pos)) io_ok = false;
        }
    }

    close_fh();
    return io_ok ? Status::Ok() : Status::Error(2, "Failed writing KV file: " + path);
}

Status PagedKVCache::load_from_nvme(const std::string& path, std::vector<int32_t>& out_tokens) {
    auto& pool_io = kv_io_pool();
    std::lock_guard<std::mutex> lk(pool_io.mu);
    pool_io.ensure_init();

    // Ensure any prior default-stream init/zero or compute-stream ops complete before pool_io.stream writes VRAM
    SONIC_CUDA_CHECK(cudaDeviceSynchronize());

#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        return Status::Error(1, "Failed to open KV file: " + path);
    }
    auto close_fh = [&]() { CloseHandle(fh); };
#else
    int fh = ::open(path.c_str(), O_RDONLY);
    if (fh < 0) return Status::Error(1, "Failed to open KV file: " + path);
#ifdef POSIX_FADV_SEQUENTIAL
    (void)posix_fadvise(fh, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    auto close_fh = [&]() { ::close(fh); };
#endif

    int cur = 0;
    size_t pos = 0;
    size_t filled = 0;
    bool in_flight[2] = {false, false};
    bool has_loaded_any = false;

    auto refill = [&]() -> bool {
        if (has_loaded_any) {
            SONIC_CUDA_CHECK(cudaEventRecord(pool_io.ev[cur], pool_io.stream));
            in_flight[cur] = true;
            cur = 1 - cur;
            if (in_flight[cur]) {
                SONIC_CUDA_CHECK(cudaEventSynchronize(pool_io.ev[cur]));
                in_flight[cur] = false;
            }
        }
        filled = read_chunk_file(fh, pool_io.stage[cur], KV_IO_STAGE_BYTES);
        pos = 0;
        has_loaded_any = true;
        return filled > 0;
    };

    auto read_host = [&](void* dst, size_t nbytes) -> bool {
        auto* p = static_cast<uint8_t*>(dst);
        size_t off = 0;
        while (off < nbytes) {
            if (pos == filled && !refill()) return false;
            const size_t take = std::min(filled - pos, nbytes - off);
            std::memcpy(p + off, pool_io.stage[cur] + pos, take);
            pos += take;
            off += take;
        }
        return true;
    };

    auto read_to_device = [&](void* d_dst, size_t nbytes) -> bool {
        auto* p = static_cast<uint8_t*>(d_dst);
        size_t off = 0;
        while (off < nbytes) {
            if (pos == filled && !refill()) return false;
            const size_t take = std::min(filled - pos, nbytes - off);
            SONIC_CUDA_CHECK(cudaMemcpyAsync(
                p + off, pool_io.stage[cur] + pos, take,
                cudaMemcpyHostToDevice, pool_io.stream));
            pos += take;
            off += take;
        }
        return true;
    };

    KVFileHeader hdr{};
    if (!read_host(&hdr, sizeof(hdr)) || hdr.magic != 0x564B4E53u) {
        close_fh();
        return Status::Error(2, "Invalid KV file header");
    }
    if (hdr.n_phys_layers != phys_layers_.size() || hdr.dtype != static_cast<uint32_t>(cfg_.dtype)) {
        close_fh();
        return Status::Error(3, "KV file incompatible with current model/dtype");
    }
    if (hdr.seq_len > cfg_.max_context) {
        close_fh();
        return Status::Error(4, "KV file seq_len exceeds current max_context");
    }

    out_tokens.resize(hdr.n_tokens);
    if (hdr.n_tokens > 0 && !read_host(out_tokens.data(), hdr.n_tokens * sizeof(int32_t))) {
        close_fh();
        return Status::Error(7, "Truncated KV file tokens");
    }

    const bool asym = (hdr.version >= 2u);
    for (auto& pool : phys_layers_) {
        uint64_t k_bytes = 0, v_bytes = 0;
        if (!read_host(&k_bytes, sizeof(k_bytes))) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
            close_fh();
            return Status::Error(7, "Truncated KV file layer size");
        }
        if (asym) {
            if (!read_host(&v_bytes, sizeof(v_bytes))) {
                SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
                close_fh();
                return Status::Error(7, "Truncated KV file V size");
            }
        } else {
            v_bytes = k_bytes;
        }
        if (k_bytes > pool.k_pool.size() || v_bytes > pool.v_pool.size()) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
            close_fh();
            return Status::Error(5, "KV page data exceeds pool");
        }
        if (k_bytes > 0 && !read_to_device(pool.k_pool.data(), static_cast<size_t>(k_bytes))) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
            close_fh();
            return Status::Error(7, "Truncated KV K page payload");
        }
        if (v_bytes > 0 && !read_to_device(pool.v_pool.data(), static_cast<size_t>(v_bytes))) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
            close_fh();
            return Status::Error(7, "Truncated KV V page payload");
        }
        uint64_t sc_bytes = 0;
        if (!read_host(&sc_bytes, sizeof(sc_bytes))) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
            close_fh();
            return Status::Error(7, "Truncated KV scale size");
        }
        if (sc_bytes > pool.k_scales.size()) {
            SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
            close_fh();
            return Status::Error(6, "KV scale data exceeds pool");
        }
        if (sc_bytes > 0) {
            if (!read_to_device(pool.k_scales.data(), static_cast<size_t>(sc_bytes)) ||
                !read_to_device(pool.v_scales.data(), static_cast<size_t>(sc_bytes))) {
                SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
                close_fh();
                return Status::Error(7, "Truncated KV scale payload");
            }
        }
    }

    set_seq_len(hdr.seq_len, pool_io.stream);
    rebuild_all_sparse_bboxes(pool_io.stream);
    SONIC_CUDA_CHECK(cudaStreamSynchronize(pool_io.stream));
    close_fh();

    cached_tokens_ = out_tokens;
    prefix_hash_ = hdr.prefix_hash;
    return Status::Ok();
}

} // namespace sonic
