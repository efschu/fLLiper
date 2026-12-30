// SPDX-License-Identifier: MIT
//
// formhp_exl3_sm70.cu -- the launches of formhp_exl3_sm70_kernels.cuh (ExLlamaV3 1.7.5, MIT) on a Tesla V100 with a plain C ABI, one for each call of the installed extension the prompt's way uses; plus the two
// activations of an expert and a router's pick. Loaded by expfmt/kernel_impl/exl3_sm70.py, built by formhp_v100_launch (nvcc 12, sm_70). No sync, no allocation; the launch's stream is the last argument.
// -> 0, a cudaError_t, or -1 = arguments the kernels do not take (nothing is launched then).
#ifndef FORMHP_HOST_SIM                                         // (formhp_exl3_sm70_sim.cpp compiles this file over formhp_host_sim.h: the CPU tests run the kernels and these launches as they stand)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#define FORMHP_ALONE(...) __VA_ARGS__
#define FORMHP_GO(kernel, grid, threads, stream, args) FORMHP_ALONE kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>> args
#endif

#include "formhp_exl3_sm70_kernels.cuh"

namespace {
using namespace formhp_exl3_sm70;

// bits a value in halves (5 = 2.5 bits) -> f(whole bits, half or not) with the constants
template <typename F>
int by_rate(int half_bits, F&& f) {
#define FORMHP_RATE(n, k, h) case n: f(std::integral_constant<int, k>{}, std::integral_constant<bool, h>{}); return (int) cudaGetLastError();
    switch (half_bits) {
        FORMHP_RATE(2, 1, false) FORMHP_RATE(3, 1, true) FORMHP_RATE(4, 2, false) FORMHP_RATE(5, 2, true) FORMHP_RATE(6, 3, false) FORMHP_RATE(7, 3, true)
        FORMHP_RATE(8, 4, false) FORMHP_RATE(10, 5, false) FORMHP_RATE(12, 6, false) FORMHP_RATE(14, 7, false) FORMHP_RATE(16, 8, false)
        default: return -1;
    }
#undef FORMHP_RATE
}

// kind 0: silu(min(g, limit)) * clamp(u, limit), limit 0 = none; 1: (limit * tanh(relu(u) / limit))^2 (activation_kernels.cuh, exl3_moe_common.cuh)
template <int KIND>
__global__ void act_kernel(const half2* __restrict__ g, const half2* __restrict__ u, half2* __restrict__ out, long long pairs, float limit) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float2 b = __half22float2(u[i]);
    float x[2] = {b.x, b.y};
    if (KIND == 0) {
        const float2 a = __half22float2(g[i]);
        const float y[2] = {a.x, a.y};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float s = limit > 0.0f ? fminf(y[k], limit) : y[k], v = limit > 0.0f ? fminf(fmaxf(x[k], -limit), limit) : x[k];
            x[k] = s / (1.0f + __expf(-s)) * v;
        }
    } else {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float v = limit * tanhf(fmaxf(x[k], 0.0f) / limit);
            x[k] = v * v;
        }
    }
    out[i] = __floats2half2_rn(fminf(fmaxf(x[0], -65504.0f), 65504.0f), fminf(fmaxf(x[1], -65504.0f), 65504.0f));
}

// A row's K best of E experts: p = sqrt(softplus(s)), the order by p + bias, the weights p / sum * scale. One warp a row, E / 32 values a lane; K rounds of "the best that is left" (a tie: the lower number).
__global__ void route_kernel(const float* __restrict__ s, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ w, int rows, int E, int K, float scale) {
    constexpr int kMost = 16;                               // 512 experts
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= rows) return;
    float p[kMost], key[kMost], sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int e = j * 32 + lane;
        key[j] = -INFINITY;
        p[j] = 0.0f;
        if (e < E) {
            const float x = s[(size_t) t * E + e];
            p[j] = sqrtf(fmaxf(x, 0.0f) + log1pf(__expf(-fabsf(x))));
            key[j] = p[j] + bias[e];
            if (key[j] != key[j]) key[j] = INFINITY;        // (no number counts as the largest, as in torch.topk: the row's weights are none either, and whoever looks for that finds it)
        }
    }
    float got[8];
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY, val = 0.0f;
        int at = 1 << 30;
#pragma unroll
        for (int j = 0; j < kMost; ++j)
            if (key[j] > best) {
                best = key[j];
                at = j * 32 + lane;
                val = p[j];
            }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float b = __shfl_xor_sync(0xffffffffu, best, o), v = __shfl_xor_sync(0xffffffffu, val, o);
            const int a = __shfl_xor_sync(0xffffffffu, at, o);
            if (b > best || (b == best && a < at)) {
                best = b;
                at = a;
                val = v;
            }
        }
        if (at < E && (at & 31) == lane) key[at >> 5] = -INFINITY;
        if (lane == 0) ids[(size_t) t * K + k] = at;
        got[k] = val;
        sum += val;
    }
    if (lane < K) w[(size_t) t * K + lane] = got[lane] / (sum + 1e-20f) * scale;
}

}  // namespace

extern "C" int formhp_exl3_sm70_abi(void) { return 1; }

// w fp16 [k, n], the matrix' columns from n_offset on of all_n; svh at the first of them
extern "C" int formhp_exl3_sm70_recon(void* w, const void* trellis, const void* suh, const void* svh, int k, int n, int all_n, int n_offset, int half_bits, void* stream) {
    if (k <= 0 || n <= 0 || k % 128 || n % 128 || n_offset % 128 || n_offset < 0 || n_offset + n > all_n || !w || !trellis || !suh || !svh) return -1;
    return by_rate(half_bits, [&](auto K, auto H) {
        FORMHP_GO((reconstruct_had_kernel<decltype(K)::value, 2, decltype(H)::value>), (dim3(n / 128, k / 128)), RH_THREADS, stream, ((half*) w, (const uint16_t*) trellis, (const half*) suh, (const half*) svh, all_n / 16, n_offset / 16));
    });
}

// w fp16 [count, k, n]; the three tables hold count addresses
extern "C" int formhp_exl3_sm70_recon_batch(void* w, const void* trellis, const void* suh, const void* svh, int count, int k, int n, int half_bits, void* stream) {
    if (count <= 0 || count > 65535 || k <= 0 || n <= 0 || k % 128 || n % 128 || !w || !trellis || !suh || !svh) return -1;
    return by_rate(half_bits, [&](auto K, auto H) {
        FORMHP_GO((reconstruct_had_batch_kernel<decltype(K)::value, 2, decltype(H)::value>), (dim3(n / 128, k / 128, count)), RH_THREADS, stream, ((half*) w, (const uint16_t* const*) trellis, (const half* const*) suh, (const half* const*) svh, n / 16, (size_t) k * n));
    });
}

extern "C" int formhp_exl3_sm70_rows(const void* x, const void* token, const void* start, const void* count, void* out, int rows, int segs, int dim, void* stream) {
    if (rows <= 0 || segs <= 0 || dim <= 0 || dim % 8 || (((uintptr_t) x | (uintptr_t) out) & 15u)) return -1;
    FORMHP_GO((exl3_moe_rows_kernel<true>), (rows), MOE_ROWS_THREADS, stream, ((const half*) x, (const int64_t*) token, (const int64_t*) start, (const int64_t*) count, (half*) out, segs, dim));
    return (int) cudaGetLastError();
}

extern "C" int formhp_exl3_sm70_act(int kind, const void* g, const void* u, void* out, long long n, float limit, void* stream) {
    if (n < 0 || n % 2 || (kind != 0 && !(limit > 0.0f))) return -1;
    if (!n) return 0;
    const dim3 grid((unsigned) ((n / 2 + 255) / 256));
    if (kind == 0) FORMHP_GO((act_kernel<0>), (grid), 256, stream, ((const half2*) g, (const half2*) u, (half2*) out, n / 2, limit));
    else FORMHP_GO((act_kernel<1>), (grid), 256, stream, ((const half2*) u, (const half2*) u, (half2*) out, n / 2, limit));
    return (int) cudaGetLastError();
}

extern "C" int formhp_exl3_sm70_route(const void* s, const void* bias, void* ids, void* w, int rows, int experts, int k, float scale, void* stream) {
    if (rows < 0 || experts < k || experts > 512 || k < 1 || k > 8) return -1;
    if (!rows) return 0;
    FORMHP_GO((route_kernel), ((rows + 3) / 4), 128, stream, ((const float*) s, (const float*) bias, (int*) ids, (float*) w, rows, experts, k, scale));
    return (int) cudaGetLastError();
}

// hc_mix.cu: hc_mix_num_chunks, hc_mix_launch for four streams in fp32 with a mixing matrix and the read weights of the site before (``pre_in``; null = the first stream alone)
extern "C" int formhp_exl3_sm70_hc_chunks(int rows, int row_len) {
    if (row_len <= 0) return 0;
    const int chunks = std::min(128, std::max(1, 512 / std::max(rows, 1)));
    const int cols = ((row_len / chunks + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    return (row_len + cols - 1) / cols;
}

extern "C" int formhp_exl3_sm70_hc_mix(const void* h, const void* fn, const void* base, const void* scale, float rms_eps, float hc_eps, int iters, void* partials, int chunks, void* post, void* comb, void* out,
                                       const void* pre_in, void* pre_out, int rows, int dim, void* stream) {
    constexpr int H = 4, M = 2 * H + H * H;
    if (rows < 0 || dim <= 0 || dim % 4 || chunks < 1) return -1;
    if (!rows) return 0;
    const int len = H * dim, cols = ((len / chunks + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A), n = (len + cols - 1) / cols;
    if (n > chunks) return -1;
    if (rows > 32)
        FORMHP_GO((hc_mix_partials_tiled_kernel<H, M, float>), (dim3(n, (rows + HC_TILED_BM - 1) / HC_TILED_BM)), 256, stream, ((const float*) h, (const float*) fn, (float*) partials, rows, len, cols));
    else
        FORMHP_GO((hc_mix_partials_kernel<H, M, float>), (dim3(n, rows)), NUM_THREADS_A, stream, ((const float*) h, (const float*) fn, (float*) partials, len, cols));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int) e;
    const int c = std::min(32, std::max(1, 256 / rows)), wide = ((dim / c + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    FORMHP_GO((hc_mix_finalize_kernel<H, M, false, false>), (dim3((dim + wide - 1) / wide, rows)), NUM_THREADS, stream, (
        (const float*) h, (const float*) partials, (const float*) base, (const float*) scale, (float*) post, (float*) comb, out, dim, n, wide, rms_eps, hc_eps, iters, (const float*) pre_in, (float*) pre_out,
        pre_in ? 1 : 2, 0.0f, true));
    return (int) cudaGetLastError();
}

// hc_mix.cu, hc_apply for four streams: h = post_j y + sum_i comb_ij h_i in place; y fp32 or fp16
extern "C" int formhp_exl3_sm70_hc_apply(void* h, const void* y, int y_half, const void* post, const void* comb, int rows, int dim, void* stream) {
    if (rows < 0 || dim <= 0 || dim % 4 || !comb) return -1;
    if (!rows) return 0;
    const int c = std::min(32, std::max(1, 256 / rows)), wide = ((dim / c + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    const dim3 grid((dim + wide - 1) / wide, rows);
    if (y_half) FORMHP_GO((hc_apply_kernel<4, half, true, false>), (grid), NUM_THREADS, stream, ((float*) h, (const half*) y, (const float*) post, (const float*) comb, nullptr, nullptr, dim, wide));
    else FORMHP_GO((hc_apply_kernel<4, float, true, false>), (grid), NUM_THREADS, stream, ((float*) h, (const float*) y, (const float*) post, (const float*) comb, nullptr, nullptr, dim, wide));
    return (int) cudaGetLastError();
}
