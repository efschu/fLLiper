// jit_kernel/csrc/mamba/gdp_prompt_basalt.cuh -- v100 2b:
// the gated DeltaProduct of a PROMPT slice the way Basalt reads it -- the rows' q / k L2-normed and the
// decay / betas made ready in place (gdp_prep), per row and head the inner products k_i . k_j and k_j . q (gdp_gram), then ONE
// recurrence over the rows in order (gdp_scan_prompt: fp32, a producer warp feeding the rows through bulk copies and mbarriers, each
// row one reduction chain) -- no 3x expansion of the sequence, no chunked WY form.
//
// TAKEN OVER UNCHANGED from Basalt v0.10.0, commit a4cfc94 ("Basalt 0.10.0: changelog wording"), MIT, Copyright (c) 2026 Jesus Gulfo:
//   * src/models/mistral5/kernels/ops.cu:30-34      warp_sum
//   * src/models/mistral5/kernels/ops.cu:54         softplusf
//   * src/models/mistral5/kernels/ops.cu:463-495    warp_sum_multi, constexpr_pow2
//   * src/models/mistral5/kernels/ops.cu:497-539    gdp_gram_kernel
//   * src/models/mistral5/kernels/ops.cu:541-680    the scan's staging constants, the mbarrier / bulk-copy helpers, gdp_scan_prompt_kernel
//   * include/basalt/models/mistral5/kernels.hpp:24-25   kGdpK, kGdpV
//   * include/basalt/kernels/pdl.hpp (device part)       pdl_wait
// ADAPTED (main 2c (ii): bf16 inputs, marked where they stand):
//   * src/models/mistral5/kernels/ops.cu:293-357 -> gdp_conv_prep_rows_bf16_kernel (proj read as bf16; the decay's lower bound)
//   * src/models/mistral5/kernels/ops.cu:682-713 -> gdp_gate_norm_bf16_kernel (gate read as bf16, y written as bf16, no q8_1 codes)
//   * src/models/mistral5/kernels/ops.cu:196-224 -> gdp_prep_kernel (the decay's lower bound; + its comment, kPrepThreads)
// OURS (flliper, below the copy): the tvm-ffi launchers -- the grids, blocks and shared memory of Basalt's host functions
// (ops.cu:844-850 gdp_prep, :880-892 gdp_gram, :894-911 gdp_scan_prompt), launched the PLAIN way (no programmatic dependent launch:
// this tree keeps PDL off on sm_12x, jit_kernel/utils.py pdl_on_sm12_opted_in; pdl_wait() of a plainly launched kernel returns at once).
//
// MIT License
//
// Copyright (c) 2026 Jesús Gulfo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// ---- include/basalt/kernels/pdl.hpp (device part), unchanged -------------------------------------------------------------
namespace basalt::kernels {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

}  // namespace basalt::kernels

namespace basalt::models::mistral5 {

// ---- include/basalt/models/mistral5/kernels.hpp:24-25, unchanged ----------------------------------------------------------
constexpr int kGdpK = 128;           ///< the DeltaProduct's key width
constexpr int kGdpV = 64;            ///< its value width

namespace {

namespace bk = basalt::kernels;

// ---- src/models/mistral5/kernels/ops.cu:30-34, unchanged ------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- src/models/mistral5/kernels/ops.cu:54, unchanged ----------------------------------------------------------------------
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---- OURS: the decay of a head from its logit, exp(g) with g = -exp(a_log) softplus(x + dt_bias) and g not below `lower` -------------
// Basalt has no lower bound: its Mistral 5 is the Nano, whose params.json names none. Mistral 5 Flash has one (gdp.decay.lower_bound, -20). The reference clamps the LOG decay, behind
// the softplus and the head's factor, one number for every head (vllm mistral_large5/nvidia/gdp.py compute_log_decay, Apache-2.0: log_decay.clamp_min(lower_bound)).
// lower = -inf: no bound, the comparison is never true and the value is Basalt's. A logit that is no number stays one (fmaxf would hide it), as torch's clamp leaves it.
__device__ __forceinline__ float gdp_decay(float x, float a_log, float dt_bias, float lower) {
    const float g = -expf(a_log) * softplusf(x + dt_bias);
    return expf(g < lower ? lower : g);
}

// ---- src/models/mistral5/kernels/ops.cu:196-224, ADAPTED: the decay's lower bound (gdp_decay), nothing else --------------------------
// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n, float lower) {
    bk::pdl_wait();
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? gdp_decay(x, a_log[i], dt_bias[i], lower) : 1.0f / (1.0f + expf(-x));
    }
}

// ---- src/models/mistral5/kernels/ops.cu:463-495, unchanged -----------------------------------------------------------------

// MV values summed over the warp together (MV a power of two at most 16): each stage swaps half of a lane's values with its
// partner's, so a stage costs half the shuffles of the one before, then the last sums over the lanes left; value j ends in
// every lane as the sum of all lanes' x[j]. The values' sums associate in this order, not warp_sum's.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffu, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int constexpr_pow2(int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// ---- src/models/mistral5/kernels/ops.cu:497-539, unchanged -----------------------------------------------------------------
// A warp per (row, head): the inner products k_i . k_j (i < j) and k_j . q of the prepared rows, to the tail of the row's ab.
template <int N>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = N * (N - 1) / 2 + N, MV = constexpr_pow2(G);
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const float* cr = conv + (size_t) r * (qc + heads * N * kGdpK + heads * N * kGdpV);
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + (size_t) r * ld_ab;
        float v = 0.f;   // decay, betas, inner products, zero
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[heads + h * N + t - 1] : t <= N + G ? x[t - 1 - N] : 0.f;
            v = lane == t ? c : v;
        }
        ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * 16 + lane] = v;
    }
}

// ---- src/models/mistral5/kernels/ops.cu:541-680, unchanged -----------------------------------------------------------------
// gdp_scan_kernel's recurrence for a prompt slice: a row's dots of the state with k_0..k_{n-1} and q are taken together
// before the row's steps (the state before the steps, decayed after the sum), the steps' coupling is the inner products
// of gdp_gram: step j sees k_j . s + sum_{i<j} d_i (k_i . k_j), and the output is q . s + sum_j d_j (k_j . q).
// A state row (kGdpK values) is spread over 8 lanes, 16 values each (4 float4 chunks, chunk c of lane p at c * 8 + p), a warp
// holds 4 value rows, a block 4 warps: 16 value rows of one head. A fifth warp feeds them: a lane copies each row's q, k's,
// record and the block's v values to a ring of kScanStages rows in shared memory with bulk copies and an mbarrier a row, the
// consumers' arrivals on a second one freeing the slot; the consumers' per-row reads are shared-memory ones and their 8
// lanes' dots are summed in 3 shuffle steps.
constexpr int kScanStages = 8;
constexpr int kScanRec = 16;    // a row's decay, betas and inner products
constexpr int kScanBlkWarps = 4;
constexpr int kScanRowsWarp = 4;
constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;   // value rows of a block

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src),
                 "r"(bytes), "r"(su32(b))
                 : "memory");
}

template <int N>
__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                                   float* __restrict__ out) {
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, kScanBlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {   // the producer: one lane
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            float* dst = stage + (size_t) sl * RS;
            const float* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, RS * 4);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 4, full + sl);
            bulk_copy(dst + kGdpK, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 4, full + sl);
            bulk_copy(dst + REC, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec, kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + VOFF + j * kScanBlkRows, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0, kScanBlkRows * 4, full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const float* row = stage + (size_t) sl * RS;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * kScanBlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// ---- ADAPTED from src/models/mistral5/kernels/ops.cu:293-357 (gdp_conv_prep_rows_kernel -> gdp_conv_prep_rows_bf16_kernel) ---------
// ANGEPASST (2c (ii)): bf16-Eingang statt FP32 -- `proj` is read as bf16 (__bfloat162float at its two loads); the decay's
// lower bound (gdp_decay) is the only other change. Grund: unsere In-Projektion liefert bf16 (models.ml5_mxfp8.mx_linear); an FP32 output would hold 302 MB more a GDP layer at
// 8192 rows and write / read it once more. The sums, the SiLU, the L2 norms, the decay / beta prep and the row tiling are Basalt's.

// gdp_conv_prep for a prompt chunk: a block a 128-column vector of kConvRows consecutive rows, the convolution's taps
// sliding in registers (a window's row loads taps - 1 inputs the row before loaded too), the same sums and norms as
// conv_prep_row's (the bits of gdp_conv_prep_kernel).
constexpr int kConvRows = 8;
constexpr int kConvRowsFrom = 256;   // rows from which gdp_conv_prep runs kConvRows rows a block
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_bf16_kernel(const __nv_bfloat16* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                                                   const float* __restrict__ state, int cols, float* __restrict__ out,
                                                                   float* __restrict__ in_copy, float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows, float lower) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * kConvRows, r1 = min(r0 + kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? gdp_decay(x, a_log[i], dt_bias[i], lower) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = tt >= 0 ? __bfloat162float(proj[(size_t) tt * ld + c]) : state[(size_t) (TAPS - 1 + tt) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = __bfloat162float(proj[(size_t) r * ld + c]);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
        if (in_copy) in_copy[(size_t) r * cols + c] = xs[TAPS - 1];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        out[(size_t) r * cols + c] = y;
    }
}

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`): a block resolves
// its row's segment, then runs the row as its own window's.

// ---- ADAPTED from src/models/mistral5/kernels/ops.cu:682-713 (gdp_gate_norm_kernel -> gdp_gate_norm_bf16_kernel) ------------------------
// ANGEPASST (2c (ii)): bf16-Eingang statt FP32 for the gate (our in-projection's bf16 columns, read in place), y
// written as bf16 (the out-projection's input, where the torch chain rounded it), the q8_1 codes (Basalt's decode window input) dropped.
// The product x * silu(g), the per-head mean of squares, eps and the weights are Basalt's.
// A warp per (row, head): kGdpV values, 2 a lane.
__global__ void gdp_gate_norm_bf16_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, __nv_bfloat16* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const __nv_bfloat16* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = __bfloat162float(gr[lane + 32 * i]);
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    __nv_bfloat16* yr = y + ((size_t) r * heads + h) * kGdpV;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        yr[lane + 32 * i] = __float2bfloat16(v);
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace
}  // namespace basalt::models::mistral5

// ======================================== OURS (flliper): the tvm-ffi launchers ========================================
namespace {

namespace bm = basalt::models::mistral5;

void check_f32_2d(tvm::ffi::TensorView t, const char* what) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA, what, " must be a CUDA tensor");
  RuntimeCheck(t.dtype().code == kDLFloat && t.dtype().bits == 32, what, " must be float32");
  RuntimeCheck(t.ndim() == 2 && t.is_contiguous(), what, " must be a contiguous [rows, cols] tensor");
}

/// The decay's lower bound as the kernels take it: a negative number, -inf = the model names none.
float decay_bound(double lower) {
  using namespace host;
  RuntimeCheck(lower < 0.0, "the decay's lower bound must be a negative number (-inf = none), got ", lower);
  return (float) lower;
}

/// conv [rows, heads * (kGdpK + n * kGdpK + n * kGdpV)] fp32 (q | k | v as the conv left them), ab [rows, ld_ab] fp32 (the decay
/// inputs [heads] then the step inputs [heads * n]) -> both made ready in place (Basalt gdp_prep, ops.cu:844-850); `lower`: decay_bound.
void gdp_prompt_prep(tvm::ffi::TensorView conv, tvm::ffi::TensorView ab, tvm::ffi::TensorView a_log, tvm::ffi::TensorView dt_bias,
                     int64_t heads, int64_t n, double lower) {
  using namespace host;
  check_f32_2d(conv, "conv");
  check_f32_2d(ab, "ab");
  const int64_t rows = conv.size(0);
  RuntimeCheck(ab.size(0) == rows, "ab must have conv's rows");
  RuntimeCheck(conv.size(1) == heads * (bm::kGdpK + n * bm::kGdpK + n * bm::kGdpV), "conv's width is not q | k | v of the shape");
  RuntimeCheck(ab.size(1) >= heads * (1 + n), "ab too narrow for the decays and betas");
  RuntimeCheck(a_log.dtype().code == kDLFloat && a_log.dtype().bits == 32 && a_log.is_contiguous() && a_log.size(0) == heads,
               "a_log must be float32 [heads]");
  RuntimeCheck(dt_bias.dtype().code == kDLFloat && dt_bias.dtype().bits == 32 && dt_bias.is_contiguous() && dt_bias.size(0) == heads,
               "dt_bias must be float32 [heads]");
  const float bound = decay_bound(lower);
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(conv.device());
  bm::gdp_prep_kernel<<<dim3((unsigned) rows), dim3(bm::kPrepThreads), 0, st>>>(
      static_cast<float*>(conv.data_ptr()), static_cast<float*>(ab.data_ptr()), (int64_t) ab.size(1),
      static_cast<const float*>(a_log.data_ptr()), static_cast<const float*>(dt_bias.data_ptr()), (int) heads, (int) n, bound);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// The rows' records for the prompt scan into ab's tail (Basalt gdp_gram, ops.cu:880-892): ld_ab >= heads * (1 + n + 16), a multiple
/// of 4 (the scan's bulk copies).
void gdp_prompt_gram(tvm::ffi::TensorView conv, tvm::ffi::TensorView ab, int64_t heads, int64_t n) {
  using namespace host;
  check_f32_2d(conv, "conv");
  check_f32_2d(ab, "ab");
  const int64_t rows = conv.size(0);
  RuntimeCheck(ab.size(0) == rows && ab.size(1) >= heads * (1 + n + 16) && ab.size(1) % 4 == 0,
               "ab must hold [rows, >= heads * (1 + n + 16)] floats a row, a multiple of 4");
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(conv.device());
  const dim3 grid((unsigned) ((heads + 7) / 8), (unsigned) rows), blk(256);
  const float* c = static_cast<const float*>(conv.data_ptr());
  float* a = static_cast<float*>(ab.data_ptr());
  const int64_t ld = (int64_t) ab.size(1);
  switch (n) {
    case 1: bm::gdp_gram_kernel<1><<<grid, blk, 0, st>>>(c, a, ld, (int) heads); break;
    case 2: bm::gdp_gram_kernel<2><<<grid, blk, 0, st>>>(c, a, ld, (int) heads); break;
    case 3: bm::gdp_gram_kernel<3><<<grid, blk, 0, st>>>(c, a, ld, (int) heads); break;
    case 4: bm::gdp_gram_kernel<4><<<grid, blk, 0, st>>>(c, a, ld, (int) heads); break;
    default: RuntimeCheck(false, "gdp_prompt_gram: 1 to 4 Householder steps");
  }
  RuntimeDeviceCheck(cudaGetLastError());
}

/// The recurrence over the rows in order from `state` (fp32 [heads, kGdpV, kGdpK], contiguous) into `state_out` (may be `state`),
/// the rows' outputs state . q / sqrt(kGdpK) into out [rows, heads * kGdpV] fp32 (Basalt gdp_scan_prompt, ops.cu:894-911).
void gdp_prompt_scan(tvm::ffi::TensorView conv, tvm::ffi::TensorView ab, tvm::ffi::TensorView state, tvm::ffi::TensorView state_out,
                     tvm::ffi::TensorView out, int64_t heads, int64_t n) {
  using namespace host;
  check_f32_2d(conv, "conv");
  check_f32_2d(ab, "ab");
  check_f32_2d(out, "out");
  const int64_t rows = conv.size(0);
  RuntimeCheck(ab.size(0) == rows && ab.size(1) % 4 == 0, "ab must have conv's rows, a multiple of 4 floats a row");
  RuntimeCheck(out.size(0) == rows && out.size(1) == heads * bm::kGdpV, "out must be [rows, heads * kGdpV]");
  for (tvm::ffi::TensorView s : {state, state_out}) {
    RuntimeCheck(s.dtype().code == kDLFloat && s.dtype().bits == 32 && s.is_contiguous(), "the states must be contiguous float32");
    RuntimeCheck(s.ndim() == 3 && s.size(0) == heads && s.size(1) == bm::kGdpV && s.size(2) == bm::kGdpK,
                 "the states must be [heads, kGdpV, kGdpK]");
  }
  // the bulk copies read 16-byte aligned rows of conv / ab (Basalt's buffers are; a torch allocation is)
  RuntimeCheck(reinterpret_cast<uintptr_t>(conv.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(ab.data_ptr()) % 16 == 0,
               "conv and ab must be 16-byte aligned");
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(conv.device());
  const dim3 grid((unsigned) (heads * (bm::kGdpV / bm::kScanBlkRows)));
  const float* c = static_cast<const float*>(conv.data_ptr());
  const float* a = static_cast<const float*>(ab.data_ptr());
  const float* s0 = static_cast<const float*>(state.data_ptr());
  float* s1 = static_cast<float*>(state_out.data_ptr());
  float* o = static_cast<float*>(out.data_ptr());
  const int64_t ld = (int64_t) ab.size(1);
  const auto go = [&](auto kernel, int nn) {
    const size_t smem =
        (size_t) bm::kScanStages * (bm::kGdpK * (1 + nn) + bm::kScanRec + nn * bm::kScanBlkRows) * sizeof(float) + 2 * bm::kScanStages * 8;
    kernel<<<grid, dim3((bm::kScanBlkWarps + 1) * 32), smem, st>>>(c, a, ld, s0, s1, (int) rows, (int) heads, o);
  };
  switch (n) {
    case 1: go(bm::gdp_scan_prompt_kernel<1>, 1); break;
    case 2: go(bm::gdp_scan_prompt_kernel<2>, 2); break;
    case 3: go(bm::gdp_scan_prompt_kernel<3>, 3); break;
    case 4: go(bm::gdp_scan_prompt_kernel<4>, 4); break;
    default: RuntimeCheck(false, "gdp_prompt_scan: 1 to 4 Householder steps");
  }
  RuntimeDeviceCheck(cudaGetLastError());
}

template <typename T>
T* at_(tvm::ffi::TensorView t) {   // the view's first element (a DLPack view may carry its offset in byte_offset)
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

/// The causal conv (TAPS = 4) + SiLU of a prompt slice's raw rows `proj` (bf16 [rows, >= cols], row stride proj.stride(0), unit column
/// stride: the in-projection's q | k | v columns read in place) after `state` (fp32 [TAPS - 1, cols], oldest first), q / k L2-normed,
/// into `out` (fp32 [rows, cols]); the decay / step inputs in `ab` (fp32 [rows, ld_ab], first heads (1 + n) columns) made ready in place
/// (ADAPTED Basalt gdp_conv_prep rows path, ops.cu:788-816 rows >= kConvRowsFrom; here every row count: the kernel's tiling holds);
/// `lower`: decay_bound.
void gdp_prompt_conv_prep(tvm::ffi::TensorView proj, tvm::ffi::TensorView w, tvm::ffi::TensorView state, tvm::ffi::TensorView out,
                          tvm::ffi::TensorView ab, tvm::ffi::TensorView a_log, tvm::ffi::TensorView dt_bias, int64_t heads, int64_t n,
                          double lower) {
  using namespace host;
  check_f32_2d(out, "out");
  check_f32_2d(ab, "ab");
  const int64_t rows = out.size(0), cols = out.size(1);
  RuntimeCheck(proj.device().device_type == kDLCUDA && proj.dtype().code == kDLBfloat && proj.dtype().bits == 16, "proj must be bf16 CUDA");
  RuntimeCheck(proj.ndim() == 2 && proj.size(0) == rows && proj.size(1) >= cols && proj.stride(1) == 1, "proj must be [rows, >= cols], unit column stride");
  RuntimeCheck(cols == heads * (bm::kGdpK + n * bm::kGdpK + n * bm::kGdpV) && cols % bm::kGdpK == 0, "out's width is not q | k | v of the shape");
  RuntimeCheck(w.dtype().code == kDLFloat && w.dtype().bits == 32 && w.is_contiguous() && w.ndim() == 2 && w.size(0) == cols && w.size(1) == 4,
               "w must be float32 [cols, 4]");
  RuntimeCheck(state.dtype().code == kDLFloat && state.dtype().bits == 32 && state.is_contiguous() && state.ndim() == 2 && state.size(0) == 3 &&
               state.size(1) == cols, "state must be float32 [3, cols]");
  RuntimeCheck(ab.size(0) == rows && ab.size(1) >= heads * (1 + n), "ab must have out's rows and the decay / step columns");
  RuntimeCheck(a_log.dtype().code == kDLFloat && a_log.size(0) == heads && dt_bias.dtype().code == kDLFloat && dt_bias.size(0) == heads,
               "a_log / dt_bias must be float32 [heads]");
  const float bound = decay_bound(lower);
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(out.device());
  const dim3 grid((unsigned) (cols / bm::kGdpK + 1), (unsigned) ((rows + bm::kConvRows - 1) / bm::kConvRows));
  bm::gdp_conv_prep_rows_bf16_kernel<4><<<grid, dim3(bm::kGdpK), 0, st>>>(
      at_<const __nv_bfloat16>(proj), (int64_t) proj.stride(0), at_<const float>(w), at_<const float>(state), (int) cols, at_<float>(out),
      nullptr, at_<float>(ab), (int64_t) ab.size(1), at_<const float>(a_log), at_<const float>(dt_bias), (int) heads, (int) n, (int) rows,
      bound);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// y [rows, heads * kGdpV] bf16 = rms(x * silu(gate)) * w per head (eps): x fp32 [rows, heads * kGdpV] (the scan's outputs), gate bf16
/// [rows, >= heads * kGdpV] read in place (row stride gate.stride(0)), w fp32 [heads * kGdpV] (ADAPTED Basalt gdp_gate_norm, ops.cu:913-919).
void gdp_prompt_gate_norm(tvm::ffi::TensorView x, tvm::ffi::TensorView gate, tvm::ffi::TensorView w, double eps, int64_t heads,
                          tvm::ffi::TensorView y) {
  using namespace host;
  check_f32_2d(x, "x");
  const int64_t rows = x.size(0);
  RuntimeCheck(x.size(1) == heads * bm::kGdpV, "x must be [rows, heads * kGdpV]");
  RuntimeCheck(gate.dtype().code == kDLBfloat && gate.dtype().bits == 16 && gate.ndim() == 2 && gate.size(0) == rows &&
               gate.size(1) >= heads * bm::kGdpV && gate.stride(1) == 1, "gate must be bf16 [rows, >= heads * kGdpV], unit column stride");
  RuntimeCheck(w.dtype().code == kDLFloat && w.dtype().bits == 32 && w.is_contiguous() && w.size(0) == heads * bm::kGdpV, "w must be float32 [heads * kGdpV]");
  RuntimeCheck(y.dtype().code == kDLBfloat && y.dtype().bits == 16 && y.is_contiguous() && y.ndim() == 2 && y.size(0) == rows &&
               y.size(1) == heads * bm::kGdpV, "y must be contiguous bf16 [rows, heads * kGdpV]");
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(x.device());
  bm::gdp_gate_norm_bf16_kernel<<<dim3((unsigned) ((heads + 7) / 8), (unsigned) rows), dim3(256), 0, st>>>(
      at_<const float>(x), at_<const __nv_bfloat16>(gate), (int64_t) gate.stride(0), at_<const float>(w), (float) eps, (int) heads,
      at_<__nv_bfloat16>(y));
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
