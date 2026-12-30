// SPDX-License-Identifier: MIT
//
// formhp_ds41_streams.cuh -- DeepSeek-V4.1's hyper-connections over a prompt's streams as they travel from card to card: four a token in fp16, each with a power of two of its own. What a sublayer reads of them, already
// normed, and what they are behind it, without a copy in fp32 beside them: everything is computed in fp32 in the registers, memory sees fp16.
//
//   dots       every row's 24 products with the site's matrix and its sum of squares, a stream a block (its scale is one number a row then)
//   weights    of these: the read weights, the write weights and the balanced mixing matrix
//   collapse   the streams' sum by the read weights of the site BEFORE (DeepSeek-V4.1 carries them), RMS norm, the norm's weight -> fp16
//   spread     h_j = post_j y + sum_i comb_ij h_i in place, with the new scales: the power of two that brings a stream's largest value to 2^14 .. 2^15
//
// FROM: Basalt v0.10.0 (MIT, src/kernels/cuda/mhc.cu, itself after llama.cpp; its licence stands in formhp_ds41_attn.cuh): the products as a tiled fp32 GEMM over rows x 24 (hc_partial_tiled_kernel) and
// the weights' kernel (hc_coef_kernel). ExLlamaV3 1.7.5 (MIT, hc_mix.cu): the collapse by carried weights and the mixing in place. OURS: the streams in fp16 with their scales, read and written; 64 rows a
// block and six products by four rows a thread (a V100 has no cp.async: the next columns are fetched into registers); norm and collapse in one; the new scales.
//
// No tensor cores, nothing of one card alone: compiled into the libraries of formhp_ds41_attn.cu (sm_86, sm_120) and formhp_ds41_attn_sm70.cu, and over formhp_host_sim.h for the CPU tests.
// The including file defines FORMHP_DS41_GO(kernel, grid, threads, stream, args).
#pragma once
#include <cstddef>
#include <cstdint>

namespace formhp_ds41 {

constexpr int kStreams = 4, kMixes = 2 * kStreams + kStreams * kStreams, kPart = kMixes + 1;      // 24 products and the sum of squares
constexpr int kDotRows = 64, kDotCols = 32, kDotThreads = 64, kDotLd = kDotCols + 4;               // (rows 144 bytes apart: a warp's eight stand in eight banks)
constexpr int kColsRead = 40, kColsWrite = 20;                                                     // columns a thread holds

__device__ __forceinline__ float4 low4(uint4 v) {
    const float2 a = __half22float2(half2_of(v.x)), b = __half22float2(half2_of(v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 high4(uint4 v) {
    const float2 a = __half22float2(half2_of(v.z)), b = __half22float2(half2_of(v.w));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoid_of(float v) { return 1.0f / (1.0f + expf(-v)); }

// h fp16 [T][4][D], scale [T][4], fn fp32 [24][4 D] -> part [T][4][25]. Grid (4, ceil(T / 64)).
__global__ void __launch_bounds__(kDotThreads) dots(const uint16_t* __restrict__ h, const float* __restrict__ scale, const float* __restrict__ fn, float* __restrict__ part, int T, int D) {
    constexpr int kR = 4, kM = kMixes / 4;                    // a thread's rows tr + 16 i and products tc + 4 j
    __shared__ __align__(16) float xs[kDotRows][kDotLd];
    __shared__ __align__(16) float fs[kMixes][kDotLd];
    const int tid = (int) threadIdx.x, tr = tid >> 2, tc = tid & 3;
    const int s = (int) blockIdx.x, t0 = (int) blockIdx.y * kDotRows, steps = D / kDotCols;
    const uint4* rows[kR];
#pragma unroll
    for (int i = 0; i < kR; ++i) {
        const int t = t0 + tr + 16 * i;
        rows[i] = reinterpret_cast<const uint4*>(h + ((size_t) (t < T ? t : T - 1) * kStreams + s) * D) + tc;
    }
    const float4* of = reinterpret_cast<const float4*>(fn + (size_t) s * D);
    const size_t next_mix = (size_t) kStreams * D / 4;
    uint4 x[kR];
    float4 f[3];
    auto fetch = [&](int step) {
#pragma unroll
        for (int i = 0; i < kR; ++i) x[i] = rows[i][step * (kDotCols / 8)];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int q = tid + kDotThreads * i;              // [24 products][8 times four columns]
            f[i] = of[(size_t) (q >> 3) * next_mix + step * (kDotCols / 4) + (q & 7)];
        }
    };
    float acc[kR][kM], ss[kR];
#pragma unroll
    for (int i = 0; i < kR; ++i) {
        ss[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < kM; ++j) acc[i][j] = 0.0f;
    }
    fetch(0);
    for (int step = 0; step < steps; ++step) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kR; ++i) {
            const float4 a = low4(x[i]), b = high4(x[i]);
            float4* to = reinterpret_cast<float4*>(&xs[tr + 16 * i][tc * 8]);
            to[0] = a;
            to[1] = b;
            ss[i] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int q = tid + kDotThreads * i;
            *reinterpret_cast<float4*>(&fs[q >> 3][(q & 7) * 4]) = f[i];
        }
        if (step + 1 < steps) fetch(step + 1);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDotCols; k += 4) {
            float4 a[kR], b[kM];
#pragma unroll
            for (int i = 0; i < kR; ++i) a[i] = *reinterpret_cast<const float4*>(&xs[tr + 16 * i][k]);
#pragma unroll
            for (int j = 0; j < kM; ++j) b[j] = *reinterpret_cast<const float4*>(&fs[tc + 4 * j][k]);
#pragma unroll
            for (int i = 0; i < kR; ++i)
#pragma unroll
                for (int j = 0; j < kM; ++j) {
                    acc[i][j] = fmaf(a[i].x, b[j].x, acc[i][j]);
                    acc[i][j] = fmaf(a[i].y, b[j].y, acc[i][j]);
                    acc[i][j] = fmaf(a[i].z, b[j].z, acc[i][j]);
                    acc[i][j] = fmaf(a[i].w, b[j].w, acc[i][j]);
                }
        }
    }
#pragma unroll
    for (int i = 0; i < kR; ++i) {
        ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 1);
        ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], 2);
        const int t = t0 + tr + 16 * i;
        if (t < T) {
            const float u = scale[(size_t) t * kStreams + s];
            float* to = part + ((size_t) t * kStreams + s) * kPart;
#pragma unroll
            for (int j = 0; j < kM; ++j) to[tc + 4 * j] = acc[i][j] * u;
            if (tc == 0) to[kMixes] = ss[i] * u * u;
        }
    }
}

// part -> own [T][4], post [T][4], comb [T][4][4] (source, then destination). Four rows a block of 128 threads; lanes 0 .. 23 have a product each, 0 .. 15 and once more 16 .. 31 an entry of the mixing matrix.
__global__ void __launch_bounds__(128) weights(const float* __restrict__ part, const float* __restrict__ hc_scale, const float* __restrict__ base, float* __restrict__ own, float* __restrict__ post,
                                               float* __restrict__ comb, int T, int D, float rms_eps, float hc_eps, int iters) {
    __shared__ float mix[4][32];
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, t = (int) blockIdx.x * 4 + warp;
    const bool live = t < T;
    const float* p = part + (size_t) (live ? t : T - 1) * kStreams * kPart;
    float ss = 0.0f, m = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        ss += p[s * kPart + kMixes];
        if (lane < kMixes) m += p[s * kPart + lane];
    }
    mix[warp][lane] = m * rsqrtf(ss / (float) (kStreams * D) + rms_eps);
    __syncthreads();
    if (live && lane < kStreams) own[(size_t) t * kStreams + lane] = sigmoid_of(mix[warp][lane] * hc_scale[0] + base[lane]) + hc_eps;
    if (live && lane < kStreams) post[(size_t) t * kStreams + lane] = 2.0f * sigmoid_of(mix[warp][kStreams + lane] * hc_scale[1] + base[kStreams + lane]);
    const int e = lane & 15;
    float v = mix[warp][2 * kStreams + e] * hc_scale[2] + base[2 * kStreams + e];
    float most = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    v = expf(v - most);
    for (int it = 0; it < iters; ++it) {                      // the softmax and the columns; then rows and columns in turn
        float r = v + __shfl_xor_sync(0xffffffffu, v, 1);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        v = it ? v / (r + hc_eps) : v / r + hc_eps;
        float c = v + __shfl_xor_sync(0xffffffffu, v, 4);
        c += __shfl_xor_sync(0xffffffffu, c, 8);
        v = v / (c + hc_eps);
    }
    if (live && lane < 16) comb[(size_t) t * 16 + e] = v;
}

// x fp16 [T][D] = norm(sum_s pre_s h_s) * weight. A row a block of D / 40 threads.
__global__ void collapse(const uint16_t* __restrict__ h, const float* __restrict__ scale, const float* __restrict__ pre, const float* __restrict__ weight, uint16_t* __restrict__ x, int D, float rms_eps) {
    constexpr int kV = kColsRead / 8;
    __shared__ float red[4];
    const int tid = (int) threadIdx.x, threads = D / kColsRead;
    const size_t t = blockIdx.x;
    const uint4* rows = reinterpret_cast<const uint4*>(h + t * kStreams * D);
    float4 y[kV][2];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float u = pre[t * kStreams + s] * scale[t * kStreams + s];
#pragma unroll
        for (int v = 0; v < kV; ++v) {
            const uint4 b = rows[(size_t) s * (D / 8) + tid + v * threads];
            const float4 a[2] = {low4(b), high4(b)};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (s == 0) {
                    y[v][k] = make_float4(a[k].x * u, a[k].y * u, a[k].z * u, a[k].w * u);
                } else {
                    y[v][k] = make_float4(fmaf(a[k].x, u, y[v][k].x), fmaf(a[k].y, u, y[v][k].y), fmaf(a[k].z, u, y[v][k].z), fmaf(a[k].w, u, y[v][k].w));
                }
            }
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int v = 0; v < kV; ++v)
#pragma unroll
        for (int k = 0; k < 2; ++k) ss += y[v][k].x * y[v][k].x + y[v][k].y * y[v][k].y + y[v][k].z * y[v][k].z + y[v][k].w * y[v][k].w;
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
    for (int w = 0; w < threads / 32; ++w) ss += red[w];
    const float f = rsqrtf(ss / (float) D + rms_eps);
    uint4* to = reinterpret_cast<uint4*>(x + t * D);
#pragma unroll
    for (int v = 0; v < kV; ++v) {
        const int at = tid + v * threads;
        const float4 a = reinterpret_cast<const float4*>(weight)[2 * at], b = reinterpret_cast<const float4*>(weight)[2 * at + 1];
        to[at] = make_uint4(bits_of(__floats2half2_rn(y[v][0].x * f * a.x, y[v][0].y * f * a.y)), bits_of(__floats2half2_rn(y[v][0].z * f * a.z, y[v][0].w * f * a.w)),
                            bits_of(__floats2half2_rn(y[v][1].x * f * b.x, y[v][1].y * f * b.y)), bits_of(__floats2half2_rn(y[v][1].z * f * b.z, y[v][1].w * f * b.w)));
    }
}

// h, scale: the streams behind a sublayer whose update is y [T][D]. A row a block of D / 20 threads: it holds the whole row while its new scales are found.
template <bool kHalfY>
__global__ void spread(uint16_t* __restrict__ h, float* __restrict__ scale, const void* __restrict__ y, const float* __restrict__ post, const float* __restrict__ comb, int D) {
    constexpr int kV = kColsWrite / 4;
    __shared__ float red[8][kStreams];
    const int tid = (int) threadIdx.x, threads = D / kColsWrite;
    const size_t t = blockIdx.x;
    float c[kStreams][kStreams], q[kStreams];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) q[j] = post[t * kStreams + j];
#pragma unroll
    for (int i = 0; i < kStreams; ++i) {
        const float u = scale[t * kStreams + i];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) c[i][j] = comb[(t * kStreams + i) * kStreams + j] * u;
    }
    uint2* rows = reinterpret_cast<uint2*>(h + t * kStreams * D);
    float o[kStreams][kV][4], most[kStreams];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) most[j] = 0.0f;
#pragma unroll
    for (int v = 0; v < kV; ++v) {
        const int at = tid + v * threads;
        float a[kStreams][4], u[4];
#pragma unroll
        for (int i = 0; i < kStreams; ++i) {
            const uint2 b = rows[(size_t) i * (D / 4) + at];
            const float2 e = __half22float2(half2_of(b.x)), f = __half22float2(half2_of(b.y));
            a[i][0] = e.x; a[i][1] = e.y; a[i][2] = f.x; a[i][3] = f.y;
        }
        if (kHalfY) {
            const uint2 b = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(y) + t * D)[at];
            const float2 e = __half22float2(half2_of(b.x)), f = __half22float2(half2_of(b.y));
            u[0] = e.x; u[1] = e.y; u[2] = f.x; u[3] = f.y;
        } else {
            const float4 b = reinterpret_cast<const float4*>(static_cast<const float*>(y) + t * D)[at];
            u[0] = b.x; u[1] = b.y; u[2] = b.z; u[3] = b.w;
        }
#pragma unroll
        for (int j = 0; j < kStreams; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float z = q[j] * u[k];
#pragma unroll
                for (int i = 0; i < kStreams; ++i) z = fmaf(c[i][j], a[i][k], z);
                o[j][v][k] = z;
                most[j] = fmaxf(most[j], fabsf(z));
            }
    }
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
#pragma unroll
        for (int s = 16; s; s >>= 1) most[j] = fmaxf(most[j], __shfl_xor_sync(0xffffffffu, most[j], s));
        if ((tid & 31) == 0) red[tid >> 5][j] = most[j];
    }
    __syncthreads();                                          // (behind it every thread has read its part of the row)
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        float m = 1e-30f;
        for (int w = 0; w < threads / 32; ++w) m = fmaxf(m, red[w][j]);
        const int e = pow2_ceil_exp(m) - 15;
        const float down = pow2(254 - e);
        if (tid == 0) scale[t * kStreams + j] = pow2(e);
#pragma unroll
        for (int v = 0; v < kV; ++v)
            rows[(size_t) j * (D / 4) + tid + v * threads] =
                make_uint2(bits_of(__floats2half2_rn(o[j][v][0] * down, o[j][v][1] * down)), bits_of(__floats2half2_rn(o[j][v][2] * down, o[j][v][3] * down)));
    }
}

inline bool streams_fit(const void* h, int T, int D) { return T >= 1 && T <= 65535 && D >= 1280 && D <= 5120 && D % 1280 == 0 && ((uintptr_t) h & 15u) == 0; }

}  // namespace formhp_ds41

// 0, or a cudaError_t; -1 = arguments the kernels do not take. Nothing is launched then.
extern "C" int formhp_ds41_streams_read(const void* h, const float* scale, const float* pre, const float* fn, const float* hc_scale, const float* base, const float* weight, float rms_eps, float hc_eps, int iters,
                                        float* part, float* own, float* post, float* comb, void* x, int T, int D, void* stream) {
    using namespace formhp_ds41;
    if (!streams_fit(h, T, D) || iters < 1 || (((uintptr_t) fn | (uintptr_t) weight | (uintptr_t) x) & 15u)) return -1;
    const uint16_t* hs = static_cast<const uint16_t*>(h);
    FORMHP_DS41_GO((dots), (dim3(kStreams, (T + kDotRows - 1) / kDotRows)), kDotThreads, stream, (hs, scale, fn, part, T, D));
    FORMHP_DS41_GO((weights), (dim3((T + 3) / 4)), 128, stream, (part, hc_scale, base, own, post, comb, T, D, rms_eps, hc_eps, iters));
    FORMHP_DS41_GO((collapse), (dim3(T)), D / kColsRead, stream, (hs, scale, pre, weight, static_cast<uint16_t*>(x), D, rms_eps));
    return (int) cudaGetLastError();
}

extern "C" int formhp_ds41_streams_write(void* h, float* scale, const void* y, int y_half, const float* post, const float* comb, int T, int D, void* stream) {
    using namespace formhp_ds41;
    if (!streams_fit(h, T, D) || ((uintptr_t) y & 15u)) return -1;
    if (y_half) FORMHP_DS41_GO((spread<true>), (dim3(T)), D / kColsWrite, stream, (static_cast<uint16_t*>(h), scale, y, post, comb, D));
    else FORMHP_DS41_GO((spread<false>), (dim3(T)), D / kColsWrite, stream, (static_cast<uint16_t*>(h), scale, y, post, comb, D));
    return (int) cudaGetLastError();
}
